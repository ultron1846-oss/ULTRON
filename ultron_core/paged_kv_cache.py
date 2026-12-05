"""Paged KV cache with copy-on-write prefix sharing, and the waste it removes.

A contiguous cache reserves ``max_sequence_length`` slots per sequence at the
moment the sequence starts, because it cannot know how long the sequence will run.
Most requests finish far short of the limit, so most of that reservation is never
touched: at 512 reserved and 37 used, 93% of the memory is waste, and the waste is
the reason a server can hold so few concurrent sequences.

Paged attention (Kwon et al., vLLM) fixes that by splitting the cache into
fixed-size blocks and giving a sequence only the blocks it has filled. Two
properties fall out and both are measured here:

* **Low internal waste.** A sequence wastes at most ``block_size - 1`` slots, so
  the waste is bounded by 15/16 of one block rather than by the prompt-length
  lottery. The test asserts the waste fraction against an analytic value and
  compares it with the contiguous allocation for the same trace.
* **Prefix sharing.** Requests that share a prompt (a system preamble, a shared
  document, a beam) point at the *same* physical blocks. Blocks are reference
  counted, and a write into a shared block copies it first, so sharing never
  leaks one sequence's tokens into another's.

The cache also exposes the numbers a scheduler needs - blocks in use, bytes
allocated, bytes that exist once but are referenced many times - because "paged
attention saves memory" is only useful if the saved bytes can be counted.

Deliberately not here: kernels. The gather is an index and a reshape; the point of
this module is the allocation policy, which is where the memory goes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

__all__ = [
    "PagedCacheError",
    "PageConfig",
    "MemoryReport",
    "PagedKVCache",
    "block_count",
    "contiguous_bytes",
    "internal_waste",
    "paged_bytes",
    "wasted_fraction_for_lengths",
    "contiguous_waste_fraction",
]


class PagedCacheError(ValueError):
    """A paged-cache operation is invalid."""


@dataclass(frozen=True)
class PageConfig:
    """Geometry of one layer's cache.

    ``block_size`` is the number of tokens per physical block. Sixteen is the usual
    choice: large enough that the per-block bookkeeping is negligible, small enough
    that the last-block waste stays small.
    """

    block_size: int = 16
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2

    def __post_init__(self) -> None:
        for name in ("block_size", "num_kv_heads", "head_dim", "dtype_bytes"):
            if getattr(self, name) <= 0:
                raise PagedCacheError(f"{name} must be positive")

    @property
    def per_token_bytes(self) -> int:
        """Bytes for one token's keys and values in one layer."""
        return 2 * self.num_kv_heads * self.head_dim * self.dtype_bytes

    @property
    def block_bytes(self) -> int:
        return self.block_size * self.per_token_bytes


def block_count(tokens: int, block_size: int) -> int:
    """Blocks needed for ``tokens`` tokens: ``ceil(tokens / block_size)``."""
    if tokens < 0:
        raise PagedCacheError("tokens cannot be negative")
    if block_size <= 0:
        raise PagedCacheError("block_size must be positive")
    return (tokens + block_size - 1) // block_size


def internal_waste(tokens: int, block_size: int) -> int:
    """Slots reserved but unused: ``blocks * block_size - tokens``."""
    return block_count(tokens, block_size) * block_size - tokens


def paged_bytes(sequence_lengths: list[int], config: PageConfig, layers: int = 1) -> int:
    """Bytes a paged cache needs for these sequence lengths."""
    if layers <= 0:
        raise PagedCacheError("layers must be positive")
    blocks = sum(block_count(length, config.block_size) for length in sequence_lengths)
    return blocks * config.block_bytes * layers


def contiguous_bytes(
    sequence_lengths: list[int], config: PageConfig, max_length: int, layers: int = 1
) -> int:
    """Bytes a contiguous cache needs when every sequence reserves ``max_length``."""
    if max_length <= 0:
        raise PagedCacheError("max_length must be positive")
    if layers <= 0:
        raise PagedCacheError("layers must be positive")
    return len(sequence_lengths) * max_length * config.per_token_bytes * layers


@dataclass(frozen=True)
class MemoryReport:
    """What the cache currently holds, in blocks, tokens and bytes.

    ``blocks`` and ``bytes_allocated`` are *physical*: a block shared by three
    sequences is counted once. ``slots`` and ``tokens`` are *logical*: every
    sequence's own view, so a shared block contributes to each holder's row. The
    waste fraction is logical, because that is the quantity a single sequence
    experiences; the byte counts are physical, because that is what the GPU has to
    hold. Conflating the two makes the waste fraction negative under sharing.
    """

    blocks: int
    slots: int
    tokens: int
    bytes_allocated: int
    bytes_referenced_extra: int
    shared_blocks: int

    @property
    def internal_waste_tokens(self) -> int:
        return self.slots - self.tokens

    @property
    def waste_fraction(self) -> float:
        return 0.0 if self.slots == 0 else self.internal_waste_tokens / self.slots

    @property
    def sharing_saving_bytes(self) -> int:
        """Bytes that would be allocated without prefix sharing."""
        return self.bytes_referenced_extra


@dataclass
class _Sequence:
    blocks: list[int] = field(default_factory=list)
    length: int = 0


class PagedKVCache:
    """Block table, reference counts and copy-on-write for one layer.

    ``max_blocks`` preallocates the physical storage. Growing the storage list per
    sequence is what a real allocator does with a memory pool; doing it here would
    make the tests measure Python list growth instead of the policy.
    """

    def __init__(self, config: PageConfig | None = None, max_blocks: int = 256):
        self.config = config or PageConfig()
        if max_blocks <= 0:
            raise PagedCacheError("max_blocks must be positive")
        width = self.config.num_kv_heads * self.config.head_dim
        self.keys = torch.zeros(max_blocks, self.config.block_size, width, dtype=torch.float32)
        self.values = torch.zeros_like(self.keys)
        self._refs: list[int] = [0] * max_blocks
        self._free: list[int] = list(range(max_blocks - 1, -1, -1))
        self._sequences: dict[int, _Sequence] = {}

    # -- allocation ------------------------------------------------------------

    def _take_block(self) -> int:
        if not self._free:
            raise PagedCacheError("out of blocks")
        block = self._free.pop()
        self._refs[block] = 1
        return block

    def _release(self, block: int) -> None:
        self._refs[block] -= 1
        if self._refs[block] < 0:
            raise PagedCacheError(f"block {block} released more times than allocated")
        if self._refs[block] == 0:
            self._free.append(block)

    def allocate(self, sequence: int) -> None:
        """Register an empty sequence."""
        if sequence in self._sequences:
            raise PagedCacheError(f"sequence {sequence} already exists")
        self._sequences[sequence] = _Sequence()

    def free(self, sequence: int) -> None:
        """Release every block this sequence holds."""
        if sequence not in self._sequences:
            raise PagedCacheError(f"unknown sequence {sequence}")
        for block in self._sequences.pop(sequence).blocks:
            self._release(block)

    def share_prefix(self, parent: int, child: int) -> int:
        """Give ``child`` the parent's current blocks; return how many were shared."""
        if parent not in self._sequences:
            raise PagedCacheError(f"unknown parent {parent}")
        if child in self._sequences:
            raise PagedCacheError(f"sequence {child} already exists")
        source = self._sequences[parent]
        for block in source.blocks:
            self._refs[block] += 1
        self._sequences[child] = _Sequence(blocks=list(source.blocks), length=source.length)
        return len(source.blocks)

    def _private_block(self, sequence: int, index: int) -> int:
        """Block ``index`` of ``sequence``, copied first if it is shared."""
        table = self._sequences[sequence].blocks
        block = table[index]
        if self._refs[block] == 1:
            return block
        copy = self._take_block()
        self.keys[copy] = self.keys[block]
        self.values[copy] = self.values[block]
        self._release(block)
        table[index] = copy
        return copy

    # -- writing ---------------------------------------------------------------

    def append(self, sequence: int, keys: torch.Tensor, values: torch.Tensor) -> int:
        """Append ``keys``/``values`` of shape ``[tokens, heads*head_dim]``."""
        if sequence not in self._sequences:
            raise PagedCacheError(f"unknown sequence {sequence}")
        if keys.shape != values.shape or keys.dim() != 2:
            raise PagedCacheError("keys and values must be 2-D and the same shape")
        width = self.config.num_kv_heads * self.config.head_dim
        if keys.shape[1] != width:
            raise PagedCacheError(f"expected width {width}, got {keys.shape[1]}")
        state = self._sequences[sequence]
        start = state.length
        for offset in range(keys.shape[0]):
            position = start + offset
            index, within = divmod(position, self.config.block_size)
            if index == len(state.blocks):
                state.blocks.append(self._take_block())
            elif within == 0:
                raise PagedCacheError("block table is inconsistent with the length")
            block = state.blocks[index]
            if self._refs[block] > 1:
                block = self._private_block(sequence, index)
            self.keys[block, within] = keys[offset]
            self.values[block, within] = values[offset]
        state.length = start + keys.shape[0]
        return state.length

    # -- reading ---------------------------------------------------------------

    def gather(self, sequence: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the valid keys and values as contiguous tensors."""
        if sequence not in self._sequences:
            raise PagedCacheError(f"unknown sequence {sequence}")
        state = self._sequences[sequence]
        if state.length == 0:
            width = self.config.num_kv_heads * self.config.head_dim
            empty = self.keys.new_zeros(0, width)
            return empty, empty.clone()
        keys = torch.cat([self.keys[block] for block in state.blocks], dim=0)
        values = torch.cat([self.values[block] for block in state.blocks], dim=0)
        return keys[: state.length], values[: state.length]

    def length(self, sequence: int) -> int:
        if sequence not in self._sequences:
            raise PagedCacheError(f"unknown sequence {sequence}")
        return self._sequences[sequence].length

    def block_table(self, sequence: int) -> list[int]:
        if sequence not in self._sequences:
            raise PagedCacheError(f"unknown sequence {sequence}")
        return list(self._sequences[sequence].blocks)

    # -- accounting ------------------------------------------------------------

    def report(self) -> MemoryReport:
        """Blocks, slots, tokens and bytes currently held."""
        blocks = sum(1 for ref in self._refs if ref > 0)
        tokens = sum(state.length for state in self._sequences.values())
        logical = sum(len(state.blocks) for state in self._sequences.values())
        shared = sum(1 for ref in self._refs if ref > 1)
        extra = sum((ref - 1) for ref in self._refs if ref > 1) * self.config.block_bytes
        return MemoryReport(
            blocks=blocks,
            slots=logical * self.config.block_size,
            tokens=tokens,
            bytes_allocated=blocks * self.config.block_bytes,
            bytes_referenced_extra=extra,
            shared_blocks=shared,
        )

    def reference_count(self, block: int) -> int:
        if not 0 <= block < len(self._refs):
            raise PagedCacheError(f"block {block} out of range")
        return self._refs[block]

    def sequences(self) -> list[int]:
        return sorted(self._sequences)

    def reset(self) -> None:
        """Drop every sequence and reclaim every block."""
        self._refs = [0] * self.keys.shape[0]
        self._free = list(range(self.keys.shape[0] - 1, -1, -1))
        self._sequences.clear()


def wasted_fraction_for_lengths(lengths: list[int], block_size: int) -> float:
    """Waste fraction a paged cache would show for these sequence lengths."""
    if not lengths:
        return 0.0
    slots = sum(block_count(length, block_size) for length in lengths) * block_size
    return 0.0 if slots == 0 else (slots - sum(lengths)) / slots


def contiguous_waste_fraction(lengths: list[int], max_length: int) -> float:
    """Waste fraction of the contiguous alternative for the same trace."""
    if not lengths or max_length <= 0:
        return 0.0
    slots = len(lengths) * max_length
    return (slots - sum(lengths)) / slots
