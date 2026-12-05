"""Sliding-window attention with sinks: constant cache, bounded receptive field.

Full attention costs memory in the sequence length, which is why a 128k context
needs tens of gigabytes of cache. Sliding-window attention (Mistral, Gemma 2/3)
caps each token's attention to the last ``window`` positions, so the cache is
``O(window)`` rather than ``O(sequence)`` and a long generation is as cheap at
step 100,000 as at step 100.

The window alone is not enough. A token at the start of a document holds the
instruction, the system prompt, the first mention of a name; a pure window forgets
it forever after ``window`` tokens. StreamingLLM's observation is that keeping the
first few positions ("attention sinks") plus the recent window preserves quality:
those early tokens absorb the unused attention mass, and they are the cheapest
possible long-range memory because there are only a handful of them.

Two quantities decide whether a window is adequate, and both are computed here:

* **Cache size**: ``2 · layers · kv_heads · head_dim · (window + sinks)`` bytes,
  independent of how long the sequence runs. Measured against a full cache at 128k
  tokens, a 4,096-token window is a 32x reduction.
* **Receptive field**: after ``L`` layers each token can be influenced by
  ``1 + L · (window - 1)`` positions, because each layer widens the reachable set
  by ``window - 1``. That is the number that says how many layers a 4,096-token
  window needs before the whole context is reachable - and it is exact for a
  windowed stack, not an estimate, which lets a test assert it.

Deliberately absent: any kernel. The mask is dense and small; the point of the
module is the eviction policy and the arithmetic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .attention import AttentionError

__all__ = [
    "LongContextError",
    "WindowConfig",
    "SlidingWindowCache",
    "windowed_attention_mask",
    "receptive_field",
    "layers_for_context",
    "windowed_cache_bytes",
    "full_cache_bytes",
    "memory_reduction",
    "evict_window",
    "influence_spread",
    "sink_positions",
    "explain_window",
]


class LongContextError(AttentionError):
    """A long-context configuration cannot work."""


@dataclass(frozen=True)
class WindowConfig:
    """Window geometry.

    ``window`` counts the recent positions a token may attend to, including
    itself; ``sinks`` is how many of the earliest positions are pinned.
    """

    window: int = 4096
    sinks: int = 4
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2

    def __post_init__(self) -> None:
        for name in ("window", "num_layers", "num_kv_heads", "head_dim", "dtype_bytes"):
            if getattr(self, name) <= 0:
                raise LongContextError(f"{name} must be positive")
        if self.sinks < 0:
            raise LongContextError("sinks cannot be negative")
        if self.sinks > self.window:
            raise LongContextError("sinks cannot exceed the window")

    @property
    def cache_tokens(self) -> int:
        """Positions the cache must hold: the window plus the pinned sink tokens."""
        return self.window + self.sinks


def sink_positions(config: WindowConfig) -> list[int]:
    """The pinned positions: the first ``sinks`` tokens of the sequence."""
    return list(range(config.sinks))


def windowed_attention_mask(
    sequence: int, window: int, sinks: int = 0
) -> torch.Tensor:
    """Boolean ``[sequence, sequence]`` mask: recent window plus pinned sinks.

    Row ``i`` may attend to columns ``[0, sinks)`` and ``[max(0, i - window + 1), i]``.
    Both ranges are causal by construction, so no separate causal mask is needed.
    """
    if sequence <= 0:
        raise LongContextError("sequence must be positive")
    if window <= 0:
        raise LongContextError("window must be positive")
    if sinks < 0:
        raise LongContextError("sinks cannot be negative")
    if sinks > window:
        raise LongContextError("sinks cannot exceed the window")
    rows = torch.arange(sequence).unsqueeze(1)
    columns = torch.arange(sequence).unsqueeze(0)
    recent = (columns <= rows) & (columns > rows - window)
    # Sinks are causal too: the first row must not see a sink it has not reached.
    pinned = (columns < sinks) & (columns <= rows)
    return recent | pinned


def receptive_field(layers: int, window: int) -> int:
    """Positions a token can be influenced by after ``layers`` windowed layers.

    Layer one reaches ``window`` positions; every further layer extends the reach by
    ``window - 1``, because the furthest token it can see already reaches
    ``window - 1`` back from itself.
    """
    if layers <= 0:
        raise LongContextError("layers must be positive")
    if window <= 0:
        raise LongContextError("window must be positive")
    return 1 + layers * (window - 1)


def layers_for_context(context: int, window: int) -> int:
    """Layers needed before the whole ``context`` is reachable."""
    if context <= 0:
        raise LongContextError("context must be positive")
    if window <= 1:
        raise LongContextError("a window of 1 can never widen the receptive field")
    if context == 1:
        return 1
    return math.ceil((context - 1) / (window - 1))


def windowed_cache_bytes(config: WindowConfig, sequence: int | None = None) -> int:
    """Bytes of a sliding-window cache, independent of ``sequence`` once it is long.

    ``sequence`` is accepted only so a caller can pass the current length; the
    result is ``min(sequence, window + sinks)`` positions, which is the point.
    """
    held = config.cache_tokens
    if sequence is not None:
        if sequence < 0:
            raise LongContextError("sequence cannot be negative")
        held = min(sequence, held)
    return 2 * config.num_layers * config.num_kv_heads * config.head_dim * held * config.dtype_bytes


def full_cache_bytes(config: WindowConfig, sequence: int) -> int:
    """Bytes of a full attention cache over the same sequence."""
    if sequence <= 0:
        raise LongContextError("sequence must be positive")
    return 2 * config.num_layers * config.num_kv_heads * config.head_dim * sequence * config.dtype_bytes


def memory_reduction(config: WindowConfig, sequence: int) -> float:
    """How many times smaller the windowed cache is at ``sequence`` tokens."""
    return full_cache_bytes(config, sequence) / windowed_cache_bytes(config, sequence)


def evict_window(
    keys: torch.Tensor, values: torch.Tensor, window: int, sinks: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the pinned sinks and the most recent ``window`` positions.

    ``keys`` and ``values`` are ``[..., sequence, dim]``. The result is
    ``[..., min(sequence, window + sinks), dim]``, with the sink block first and the
    recent block after it, which is the layout a rolling cache uses.
    """
    if window <= 0:
        raise LongContextError("window must be positive")
    if sinks < 0:
        raise LongContextError("sinks cannot be negative")
    if sinks > window:
        raise LongContextError("sinks cannot exceed the window")
    if keys.shape != values.shape:
        raise LongContextError("keys and values must have the same shape")
    if keys.dim() != 4:
        raise LongContextError("keys must be [batch, heads, tokens, head_dim]")
    sequence = keys.shape[-2]
    if sequence <= window + sinks:
        return keys, values
    sink_keys = keys[..., :sinks, :] if sinks else keys[..., :0, :]
    recent_keys = keys[..., sequence - window:, :]
    sink_values = values[..., :sinks, :] if sinks else values[..., :0, :]
    recent_values = values[..., sequence - window:, :]
    return (
        torch.cat([sink_keys, recent_keys], dim=-2),
        torch.cat([sink_values, recent_values], dim=-2),
    )


class SlidingWindowCache:
    """A rolling cache: sinks are pinned, everything else is a moving window.

    Written as a class rather than a function because the interesting behaviour is
    the boundary: when the window slides, the sink block must *not* slide, and the
    concatenation order must keep real positions recoverable.
    """

    def __init__(self, config: WindowConfig, batch_size: int = 1, dtype: torch.dtype = torch.float32):
        if batch_size <= 0:
            raise LongContextError("batch_size must be positive")
        self.config = config
        self.batch_size = batch_size
        self.dtype = dtype
        shape = (batch_size, config.num_kv_heads, 0, config.head_dim)
        self.keys = torch.zeros(shape, dtype=dtype)
        self.values = torch.zeros(shape, dtype=dtype)
        self.sink_keys: torch.Tensor | None = None
        self.sink_values: torch.Tensor | None = None
        self.total_tokens = 0

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Add positions, evicting old ones; return the cache view to attend over."""
        if keys.shape != values.shape:
            raise LongContextError("keys and values must have the same shape")
        if keys.dim() != 4:
            raise LongContextError("keys must be [batch, heads, tokens, head_dim]")
        if self.sink_keys is None:
            self.sink_keys = keys[..., : self.config.sinks, :].clone()
            self.sink_values = values[..., : self.config.sinks, :].clone()
            start = min(self.config.sinks, keys.shape[-2])
            keys = keys[..., start:, :]
            values = values[..., start:, :]
        self.keys = torch.cat([self.keys, keys], dim=-2)
        self.values = torch.cat([self.values, values], dim=-2)
        self.total_tokens += keys.shape[-2]
        if self.keys.shape[-2] > self.config.window:
            self.keys = self.keys[..., -self.config.window:, :]
            self.values = self.values[..., -self.config.window:, :]
        return self.view()

    def view(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Sinks first, then the window: the order a rolling attention expects."""
        if self.sink_keys is None:
            return self.keys, self.values
        return (
            torch.cat([self.sink_keys, self.keys], dim=-2),
            torch.cat([self.sink_values, self.values], dim=-2),
        )

    @property
    def held_tokens(self) -> int:
        sinks = 0 if self.sink_keys is None else self.sink_keys.shape[-2]
        return sinks + self.keys.shape[-2]

    def nbytes(self) -> int:
        held = self.held_tokens
        return 2 * self.batch_size * self.config.num_kv_heads * held * self.config.head_dim * 4

    def reset(self) -> None:
        shape = (self.batch_size, self.config.num_kv_heads, 0, self.config.head_dim)
        self.keys = torch.zeros(shape, dtype=self.dtype)
        self.values = torch.zeros(shape, dtype=self.dtype)
        self.sink_keys = None
        self.sink_values = None
        self.total_tokens = 0


def influence_spread(layers: int, window: int, sequence: int) -> list[int]:
    """For each position, how many positions can influence it after ``layers`` layers.

    Computed by multiplying the boolean influence matrix once per layer, which makes
    the closed form (:func:`receptive_field`) checkable rather than asserted.
    """
    if sequence <= 0:
        raise LongContextError("sequence must be positive")
    mask = windowed_attention_mask(sequence, window)
    # A token influences itself and everything it attends to; compose the relation.
    reach = mask.clone()
    for _ in range(layers - 1):
        reach = torch.clamp(reach.float() @ mask.float(), max=1.0).bool()
    return [int(row.sum()) for row in reach]


def explain_window(window: int, sinks: int, layers: int) -> dict[str, float]:
    """The numbers a reader wants before choosing a window, in one dict."""
    config = WindowConfig(window=window, sinks=sinks, num_layers=layers)
    return {
        "cache_tokens": float(config.cache_tokens),
        "receptive_field": float(receptive_field(layers, window)),
        "reduction_at_128k": float(memory_reduction(config, 131072)),
        "layers_for_128k": float(layers_for_context(131072, window)),
    }
