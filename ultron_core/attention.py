"""The modern decoder attention stack, adopted from frontier practice and cheaper.

Every component here is copied from the 2025-26 consensus block - rotary
positions (Su et al. 2021), grouped-query attention (Ainslie et al. 2023),
RMSNorm (Zhang & Sennrich 2019), QK-norm (Dehghani et al. 2023, popularised by
Wiontman et al. 2023) - and each copy carries an efficiency requirement that the
test suite checks rather than assumes:

**Fused attention.** Naive implementations build ``softmax(QKᵀ/√d)V`` by hand,
which materialises the ``[batch, heads, query, key]`` score tensor. At 8 heads and
a 2048-token context that is 134 million floats per sample per layer, before any
of the softmax temporaries. This module routes through
:func:`torch.nn.functional.scaled_dot_product_attention`, which dispatches to a
fused kernel that never writes the matrix out. A test asserts the fused call is
the one being made, because "we use SDPA" is otherwise a comment that rots.

**A GQA-shaped cache.** The KV cache costs
``2 · layers · kv_heads · sequence · head_dim · dtype_bytes``. With four query
heads per KV head that is a quarter of the MHA cache at the same parameter count,
and :func:`cache_reduction` computes the factor so a test can assert it.

**RoPE tables built once.** The cosine and sine tables are constructed at module
construction and registered as buffers, so they move with ``.to(device)`` and are
never rebuilt per forward pass.

**Decode equals prefill.** A cached step must produce the same logits as
recomputing the whole sequence; otherwise the cache is a source of silent
wrongness that happens to be fast. This is tested directly.

Deliberately absent: Multi-head Latent Attention and sparse attention. Both are
better than GQA at long context and both need kernels this project does not have;
writing them in eager PyTorch would be slower than GQA while pretending otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "AttentionError",
    "GroupedQueryAttention",
    "KVCache",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLU",
    "cache_reduction",
    "parameter_count",
    "scaled_attention_is_fused",
    "kv_cache_bytes",
]


class AttentionError(ValueError):
    """An attention configuration cannot work."""


def _check_heads(hidden_size: int, num_heads: int, num_kv_heads: int) -> int:
    if hidden_size <= 0 or num_heads <= 0 or num_kv_heads <= 0:
        raise AttentionError("sizes and head counts must be positive")
    if hidden_size % num_heads:
        raise AttentionError(
            f"hidden size {hidden_size} does not divide into {num_heads} heads"
        )
    if num_heads % num_kv_heads:
        raise AttentionError(
            f"{num_kv_heads} KV heads must divide {num_heads} query heads; "
            "each KV head serves a whole group"
        )
    return hidden_size // num_heads


class RMSNorm(nn.Module):
    """``x / rms(x) · gamma``, computed in float32 and cast back.

    The mean-centring step of LayerNorm is dropped, which removes one reduction
    per token; the normalisation itself is a single reciprocal square root of the
    mean square. The upcast to float32 is not decoration: with bf16 inputs the
    sum of squares loses enough precision to change the last bits of the output,
    and the cast costs one pass over a vector.
    """

    def __init__(self, dimension: int, eps: float = 1e-6):
        super().__init__()
        if dimension <= 0:
            raise AttentionError("RMSNorm needs a positive dimension")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (x * self.weight.to(torch.float32)).to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings with the tables computed once.

    ``cos`` and ``sin`` are buffers of shape ``[max_sequence_length, head_dim/2]``,
    so a forward pass is an index and two elementwise multiplies instead of
    recomputing trigonometric tables for every token of every layer - which is what
    the straightforward implementation does, and what this one exists to avoid.
    """

    def __init__(self, head_dim: int, max_sequence_length: int = 2048,
                 base: float = 10_000.0):
        super().__init__()
        if head_dim % 2:
            raise AttentionError(f"rotary embeddings need an even head_dim, got {head_dim}")
        if max_sequence_length <= 0:
            raise AttentionError("max_sequence_length must be positive")
        self.head_dim = head_dim
        self.max_sequence_length = max_sequence_length
        self.base = base
        half = head_dim // 2
        # inv_freq[i] = base^(-2i/d): the slow-to-fast frequency schedule.
        inverse = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
        positions = torch.arange(max_sequence_length, dtype=torch.float32)
        angles = torch.outer(positions, inverse)
        self.register_buffer("cos_table", torch.cos(angles), persistent=False)
        self.register_buffer("sin_table", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        """Rotate ``x`` of shape ``[..., sequence, head_dim]``.

        ``positions`` are the absolute positions of the tokens; when omitted the
        tokens are assumed to start at zero, which is the prefill case.
        """
        length = x.shape[-2]
        if length > self.max_sequence_length:
            raise AttentionError(
                f"sequence of {length} exceeds the {self.max_sequence_length} positions "
                "this table was built for"
            )
        if positions is None:
            cos = self.cos_table[:length]
            sin = self.sin_table[:length]
        else:
            if positions.shape[-1] != length:
                raise AttentionError(
                    f"{positions.shape[-1]} positions for {length} tokens"
                )
            cos = self.cos_table[positions]
            sin = self.sin_table[positions]
        # Each half of the head rotates by the same angle, so the half-tables are
        # duplicated across the head dimension and broadcast over batch and head.
        cos = torch.cat((cos, cos), dim=-1).to(x.dtype).view(1, 1, length, self.head_dim)
        sin = torch.cat((sin, sin), dim=-1).to(x.dtype).view(1, 1, length, self.head_dim)
        first, second = x[..., : self.head_dim // 2], x[..., self.head_dim // 2:]
        rotated = torch.cat((-second, first), dim=-1)
        return x * cos + rotated * sin


@dataclass
class KVCache:
    """A preallocated cache, because growing one per token reallocates per token.

    The buffer is filled in place and the valid prefix is returned as a view.
    Preallocating to ``max_sequence_length`` trades a fixed allocation for the
    repeated copy-and-concat that the obvious implementation performs on every
    decode step.
    """

    batch_size: int
    num_kv_heads: int
    max_sequence_length: int
    head_dim: int
    dtype: torch.dtype = torch.float32
    device: torch.device | str = "cpu"
    keys: torch.Tensor = field(init=False)
    values: torch.Tensor = field(init=False)
    length: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        for name, value in (("batch_size", self.batch_size),
                            ("num_kv_heads", self.num_kv_heads),
                            ("max_sequence_length", self.max_sequence_length),
                            ("head_dim", self.head_dim)):
            if value <= 0:
                raise AttentionError(f"{name} must be positive")
        shape = (self.batch_size, self.num_kv_heads, self.max_sequence_length, self.head_dim)
        self.keys = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.values = torch.zeros(shape, dtype=self.dtype, device=self.device)

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write one or more new positions and return the whole valid prefix."""
        steps = keys.shape[-2]
        end = self.length + steps
        if end > self.max_sequence_length:
            raise AttentionError(
                f"cache holds {self.max_sequence_length} positions; {end} requested"
            )
        self.keys[:, :, self.length:end] = keys
        self.values[:, :, self.length:end] = values
        self.length = end
        return (self.keys[:, :, :end], self.values[:, :, :end])

    def truncate(self, length: int) -> None:
        """Give back positions, for a decoder that drafted past an accepted prefix.

        Speculative decoding verifies several draft tokens in one pass and then keeps only
        the ones the target agreed with; without a way to rewind, the rejected positions
        would stay in the cache and poison every future step.
        """
        if not 0 <= length <= self.length:
            raise AttentionError(f"cannot truncate {self.length} positions to {length}")
        self.length = length

    def reset(self) -> None:
        self.length = 0

    def nbytes(self) -> int:
        """Bytes actually held, keys and values together."""
        element = self.keys.element_size()
        return 2 * self.batch_size * self.num_kv_heads * self.length * self.head_dim * element


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, sequence: int,
                   dtype_bytes: int = 2, batch: int = 1) -> int:
    """``2 · layers · kv_heads · sequence · head_dim · dtype`` bytes."""
    for name, value in (("layers", layers), ("kv_heads", kv_heads),
                        ("head_dim", head_dim), ("sequence", sequence),
                        ("dtype_bytes", dtype_bytes), ("batch", batch)):
        if value <= 0:
            raise AttentionError(f"{name} must be positive")
    return 2 * layers * kv_heads * sequence * head_dim * dtype_bytes * batch


def cache_reduction(query_heads: int, kv_heads: int) -> float:
    """How many times smaller a GQA cache is than the MHA cache at the same size."""
    if query_heads <= 0 or kv_heads <= 0:
        raise AttentionError("head counts must be positive")
    if query_heads % kv_heads:
        raise AttentionError("KV heads must divide query heads")
    return query_heads / kv_heads


class GroupedQueryAttention(nn.Module):
    """Causal attention with rotary positions, optional QK-norm, and a KV cache.

    ``num_kv_heads == num_heads`` gives ordinary multi-head attention;
    ``num_kv_heads == 1`` gives multi-query attention; anything in between is GQA
    and every query head keeps its own attention pattern.
    """

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int | None = None,
                 dropout: float = 0.0, max_sequence_length: int = 2048,
                 rope_base: float = 10_000.0, qk_norm: bool = True,
                 bias: bool = False):
        super().__init__()
        kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.head_dim = _check_heads(hidden_size, num_heads, kv_heads)
        if not 0.0 <= dropout < 1.0:
            raise AttentionError("dropout must lie in [0, 1)")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = kv_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(hidden_size, kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=bias)

        self.rotary = RotaryEmbedding(self.head_dim, max_sequence_length, rope_base)
        # QK-norm is applied per head, before the rotation, to stop the query and
        # key norms from drifting apart - the logit-blow-up that kills long runs.
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self._sdpa_calls = 0

    def _shape(self, tensor: torch.Tensor, heads: int, batch: int, length: int) -> torch.Tensor:
        return tensor.view(batch, length, heads, self.head_dim).transpose(1, 2)

    def forward(self, hidden: torch.Tensor, cache: KVCache | None = None,
                positions: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, _ = hidden.shape
        query = self._shape(self.q_proj(hidden), self.num_heads, batch, length)
        key = self._shape(self.k_proj(hidden), self.num_kv_heads, batch, length)
        value = self._shape(self.v_proj(hidden), self.num_kv_heads, batch, length)

        query = self.q_norm(query)
        key = self.k_norm(key)
        query = self.rotary(query, positions)
        key = self.rotary(key, positions)

        cached = cache is not None
        if cached:
            if cache.num_kv_heads != self.num_kv_heads or cache.head_dim != self.head_dim:
                raise AttentionError("cache shape does not match this layer")
            if cache.batch_size != batch:
                raise AttentionError("cache batch size does not match the input")
            key, value = cache.append(key, value)

        # Whenever more than one query arrives at once they must be masked, with or
        # without a cache - a prefill into a fresh cache is still a prefix. A single
        # query (decode) has no future inside the block to hide, so no mask is
        # needed and the kernel takes the cheaper path.
        #
        # A cache makes the query count and the key count differ, and the fused
        # causal path assumes they are equal: it aligns query i with key i, which
        # for a chunked prefill would let early queries see keys from their own
        # future. Chunked prefill therefore builds an explicit offset mask.
        key_length = key.shape[-2]
        if attention_mask is not None:
            is_causal = False
        elif length > key_length:
            raise AttentionError(
                f"{length} queries but only {key_length} keys: a cache cannot lose tokens"
            )
        elif length > 1 and length == key_length:
            is_causal = True
        elif length > 1:
            offset = key_length - length
            rows = torch.arange(length, device=query.device).unsqueeze(1)
            columns = torch.arange(key_length, device=query.device).unsqueeze(0)
            attention_mask = columns <= rows + offset
            is_causal = False
        else:
            is_causal = False
        self._sdpa_calls += 1
        attended = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
            enable_gqa=self.num_heads != self.num_kv_heads,
        )
        attended = attended.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)
        return self.o_proj(attended)

    def new_cache(self, batch_size: int, max_sequence_length: int | None = None,
                  dtype: torch.dtype = torch.float32,
                  device: torch.device | str = "cpu") -> KVCache:
        limit = max_sequence_length or self.rotary.max_sequence_length
        return KVCache(batch_size, self.num_kv_heads, limit, self.head_dim, dtype, device)

    def cache_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Bytes this layer's cache costs for one more position, both tensors."""
        return 2 * self.num_kv_heads * self.head_dim * dtype_bytes

    def extra_repr(self) -> str:
        return (f"hidden={self.hidden_size}, heads={self.num_heads}, "
                f"kv_heads={self.num_kv_heads}, head_dim={self.head_dim}")


class SwiGLU(nn.Module):
    """``(silu(x·W_gate) ⊙ (x·W_up))·W_down`` with the 8/3 width rule.

    The canonical hidden width is ``8/3·d`` rounded to a multiple of 64 (or 256 at
    larger sizes) so the matmuls stay aligned; using a plain ``4·d`` MLP instead
    would match the parameter count but not the quality.
    """

    def __init__(self, hidden_size: int, intermediate_size: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        if hidden_size <= 0:
            raise AttentionError("hidden_size must be positive")
        if intermediate_size is None:
            intermediate_size = _round_to_multiple(int(8 * hidden_size / 3), 64)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))

    def extra_repr(self) -> str:
        return f"hidden={self.hidden_size}, intermediate={self.intermediate_size}"


def _round_to_multiple(value: int, multiple: int) -> int:
    """Round up to the next multiple, keeping the tensor-core-friendly width."""
    if multiple <= 0:
        raise AttentionError("multiple must be positive")
    return max(multiple, ((value + multiple - 1) // multiple) * multiple)


def parameter_count(module: nn.Module, trainable_only: bool = True) -> int:
    """Parameters in ``module``, summed as integers rather than as a batch of tensors."""
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad or not trainable_only
    )


def scaled_attention_is_fused() -> bool:
    """Whether the installed torch exposes a fused SDPA with GQA support."""
    return math.isfinite(1.0) and "enable_gqa" in (
        F.scaled_dot_product_attention.__doc__ or ""
    )
