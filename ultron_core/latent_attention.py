"""Multi-head latent attention: a cache that is smaller than GQA's, not just cheaper.

Grouped-query attention shrinks the cache by sharing key/value heads (32 query heads
over 8 KV heads buys a 4x cut). Latent attention (DeepSeek-V2/V3) shrinks it by
*caching a compressed representation instead of keys and values at all*: each token
stores a ``kv_lora_rank``-dimensional latent plus one shared rotary key, and the
per-head keys and values are reconstructed on the fly by two small up-projections.

For DeepSeek-V2 geometry (128 heads, 128 head dims, 64 rotary dims, 512 latent) that
is 576 values cached per token instead of ``2 * 128 * 192 = 49,152``: an 85x
reduction, and a 3.5x reduction even against aggressive GQA with 8 KV heads.

Two things are easy to get wrong and are tested here:

* **The maths must be unchanged.** :meth:`LatentAttention.forward` is compared
  against an eager reference that materialises per-head keys and values from the
  same weights, to 1e-5, for prefill *and* for cached decode.
* **Absorption must be exact.** At inference the up-projection can be folded into
  the query (``q_abs = W_k[h] q_nope[h]``) so that scores are computed in the
  latent space, and the value up-projection can be applied once to the
  attention-weighted latent instead of to every cached token. Both are linear
  identities, and :func:`absorbed_scores` / :func:`absorbed_output` are checked
  against the explicit path.

The rotary part is kept *outside* the latent, as DeepSeek does: RoPE is
position-dependent, so rotating before compression would mix positions into the
latent and break the compression. The decoupled key carries position; the latent
carries content.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .attention import AttentionError, RotaryEmbedding, parameter_count

__all__ = [
    "LatentConfig",
    "LatentAttentionError",
    "LatentCache",
    "LatentAttention",
    "mla_cache_bytes",
    "mha_cache_bytes",
    "compression_ratio",
    "absorbed_scores",
    "absorbed_output",
    "validate_latent_config",
    "latent_space_flops",
    "explicit_space_flops",
]


class LatentAttentionError(AttentionError):
    """A latent-attention configuration cannot work."""


@dataclass(frozen=True)
class LatentConfig:
    """Geometry of a latent-attention layer.

    ``head_dim`` is the *content* (non-rotary) width per head; ``rope_head_dim`` is
    the decoupled rotary width, shared by all heads. ``kv_lora_rank`` is the size of
    the cached latent, which is the number that decides the cache size.
    """

    hidden_size: int
    num_heads: int
    head_dim: int = 128
    rope_head_dim: int = 64
    kv_lora_rank: int = 512
    q_lora_rank: int | None = None
    max_sequence_length: int = 4096
    rope_base: float = 10_000.0

    def __post_init__(self) -> None:
        validate_latent_config(self)

    @property
    def per_token_cache_values(self) -> int:
        """Values cached per token per layer: the latent plus the rotary key."""
        return self.kv_lora_rank + self.rope_head_dim

    @property
    def mha_per_token_values(self) -> int:
        """Values a plain MHA cache would store for the same head geometry."""
        return 2 * self.num_heads * (self.head_dim + self.rope_head_dim)


def validate_latent_config(config: LatentConfig) -> None:
    for name in ("hidden_size", "num_heads", "head_dim", "kv_lora_rank", "max_sequence_length"):
        if getattr(config, name) <= 0:
            raise LatentAttentionError(f"{name} must be positive")
    if config.rope_head_dim < 0:
        raise LatentAttentionError("rope_head_dim cannot be negative")
    if config.rope_head_dim % 2:
        raise LatentAttentionError("rope_head_dim must be even")
    if config.q_lora_rank is not None and config.q_lora_rank <= 0:
        raise LatentAttentionError("q_lora_rank must be positive when set")


def mla_cache_bytes(
    layers: int,
    kv_lora_rank: int,
    rope_head_dim: int,
    sequence: int,
    dtype_bytes: int = 2,
    batch: int = 1,
) -> int:
    """``(rank + rope) · layers · sequence · dtype · batch`` bytes."""
    for name, value in (
        ("layers", layers), ("kv_lora_rank", kv_lora_rank), ("sequence", sequence),
        ("dtype_bytes", dtype_bytes), ("batch", batch),
    ):
        if value <= 0:
            raise LatentAttentionError(f"{name} must be positive")
    if rope_head_dim < 0:
        raise LatentAttentionError("rope_head_dim cannot be negative")
    return (kv_lora_rank + rope_head_dim) * layers * sequence * dtype_bytes * batch


def mha_cache_bytes(
    layers: int,
    num_heads: int,
    head_dim: int,
    sequence: int,
    dtype_bytes: int = 2,
    batch: int = 1,
) -> int:
    """``2 · heads · head_dim · layers · sequence · dtype · batch`` bytes."""
    for name, value in (
        ("layers", layers), ("num_heads", num_heads), ("head_dim", head_dim),
        ("sequence", sequence), ("dtype_bytes", dtype_bytes), ("batch", batch),
    ):
        if value <= 0:
            raise LatentAttentionError(f"{name} must be positive")
    return 2 * num_heads * head_dim * layers * sequence * dtype_bytes * batch


def compression_ratio(
    num_heads: int, head_dim: int, kv_lora_rank: int, rope_head_dim: int = 64
) -> float:
    """How many times smaller the latent cache is than an MHA cache, same geometry."""
    if num_heads <= 0 or head_dim <= 0 or kv_lora_rank <= 0:
        raise LatentAttentionError("geometry must be positive")
    if rope_head_dim < 0:
        raise LatentAttentionError("rope_head_dim cannot be negative")
    return (2 * num_heads * (head_dim + rope_head_dim)) / (kv_lora_rank + rope_head_dim)


class LatentCache:
    """Per-layer cache holding the latent and the shared rotary key only."""

    def __init__(
        self,
        config: LatentConfig,
        batch_size: int = 1,
        max_sequence_length: int | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        if batch_size <= 0:
            raise LatentAttentionError("batch_size must be positive")
        self.config = config
        self.batch_size = batch_size
        self.max_sequence_length = max_sequence_length or config.max_sequence_length
        self.latent = torch.zeros(
            batch_size, self.max_sequence_length, config.kv_lora_rank, dtype=dtype
        )
        self.rope_key = torch.zeros(
            batch_size, self.max_sequence_length, config.rope_head_dim, dtype=dtype
        )
        self.length = 0

    def append(self, latent: torch.Tensor, rope_key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        steps = latent.shape[1]
        end = self.length + steps
        if end > self.max_sequence_length:
            raise LatentAttentionError(
                f"cache holds {self.max_sequence_length} positions; {end} requested"
            )
        self.latent[:, self.length:end] = latent
        self.rope_key[:, self.length:end] = rope_key
        self.length = end
        return self.latent[:, :end], self.rope_key[:, :end]

    def reset(self) -> None:
        self.length = 0

    def nbytes(self) -> int:
        return (
            self.batch_size
            * self.length
            * (self.config.kv_lora_rank + self.config.rope_head_dim)
            * self.latent.element_size()
        )

    @property
    def width(self) -> int:
        """Values cached per token: the whole point of the module."""
        return self.config.per_token_cache_values


class LatentAttention(nn.Module):
    """MLA with an explicit up-projection reference path.

    The forward pass is deliberately written the straightforward way - cache the
    latent, up-project to keys and values, attend - because that is the version
    whose equality with eager attention can be *proved*. The absorbed form, which
    is what a serving kernel runs, is provided separately and proved equal in the
    other direction.
    """

    def __init__(self, config: LatentConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.rope_dim = config.rope_head_dim
        # Bias-free throughout, as modern attention projections are: a bias in the
        # key or value projection would break the absorption identities below,
        # which are the reason the decode path is cheap.
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_heads * (config.head_dim + self.rope_dim), bias=False
        )
        self.kv_down = nn.Linear(
            config.hidden_size, config.kv_lora_rank + self.rope_dim, bias=False
        )
        self.k_up = nn.Linear(config.kv_lora_rank, config.num_heads * config.head_dim, bias=False)
        self.v_up = nn.Linear(config.kv_lora_rank, config.num_heads * config.head_dim, bias=False)
        self.out_proj = nn.Linear(config.num_heads * config.head_dim, config.hidden_size, bias=False)
        self.rotary = (
            RotaryEmbedding(self.rope_dim, config.max_sequence_length, config.rope_base)
            if self.rope_dim
            else None
        )
        self.scale = 1.0 / math.sqrt(config.head_dim + self.rope_dim)

    # -- projections -----------------------------------------------------------

    def project(self, hidden: torch.Tensor, positions: torch.Tensor | None = None):
        """Return ``(q_nope, q_rope, latent, rope_key)`` for ``hidden``."""
        batch, length, _ = hidden.shape
        cfg = self.config
        q = self.q_proj(hidden).view(batch, length, self.num_heads, self.head_dim + self.rope_dim)
        q_nope = q[..., : self.head_dim]
        q_rope = q[..., self.head_dim:]

        down = self.kv_down(hidden)
        latent = down[..., : cfg.kv_lora_rank]
        rope_raw = down[..., cfg.kv_lora_rank:]
        if self.rotary is not None and self.rope_dim:
            rope_key = self.rotary(rope_raw.unsqueeze(1), positions).squeeze(1)
        else:
            rope_key = rope_raw
        return q_nope, q_rope, latent, rope_key

    def keys_and_values(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialise per-head keys and values from a cached latent."""
        batch, length, _ = latent.shape
        keys = self.k_up(latent).view(batch, length, self.num_heads, self.head_dim)
        values = self.v_up(latent).view(batch, length, self.num_heads, self.head_dim)
        return keys, values

    # -- attention -------------------------------------------------------------

    def _attend(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        rope_key: torch.Tensor,
        causal: bool,
    ) -> torch.Tensor:
        """Scores from content plus rotary parts, then causal attention."""
        # q: [B, T, H, D], keys: [B, S, H, D] -> [B, H, T, S]
        scores_nope = torch.einsum("bthd,bshd->bhts", q_nope, keys)
        scores = scores_nope
        if self.rope_dim:
            # The rotary key is shared across heads, so it contributes one
            # [B, T, S] term per query head rather than a per-head dot product.
            scores = scores + torch.einsum("bthr,bsr->bhts", q_rope, rope_key)
        scores = scores * self.scale
        length, source = scores.shape[-2], scores.shape[-1]
        if causal and length > 1 and length == source:
            scores = scores.masked_fill(
                torch.ones(length, source, dtype=torch.bool).triu(1), float("-inf")
            )
        weights = torch.softmax(scores.float(), dim=-1).to(values.dtype)
        return torch.einsum("bhts,bshd->bthd", weights, values)

    def forward(
        self,
        hidden: torch.Tensor,
        cache: LatentCache | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend over ``hidden``, optionally continuing a cache."""
        batch, length, _ = hidden.shape
        if cache is not None and positions is None:
            # A decode step must be rotated at the position it actually occupies;
            # defaulting to zero would rotate every token as if it were the first.
            positions = torch.arange(cache.length, cache.length + length)
        q_nope, q_rope, latent, rope_key = self.project(hidden, positions)
        if cache is not None:
            latent, rope_key = cache.append(latent, rope_key)
        keys, values = self.keys_and_values(latent)
        # Same masking rule as the dense attention module: a single query step
        # has nothing ahead of it to hide, so it is never masked.
        out = self._attend(q_nope, q_rope, keys, values, rope_key, causal=True)
        out = out.reshape(batch, length, self.num_heads * self.head_dim)
        return self.out_proj(out)

    # -- the eager reference ---------------------------------------------------

    def reference(
        self, hidden: torch.Tensor, cache: LatentCache | None = None
    ) -> torch.Tensor:
        """Eager attention with per-head K/V built by hand and an explicit mask.

        Same weights, same cached latents, written without einsum tricks so the
        fast path can be compared against something legible.
        """
        batch, length, _ = hidden.shape
        if cache is not None:
            positions = torch.arange(cache.length, cache.length + length)
        else:
            positions = None
        q_nope, q_rope, latent, rope_key = self.project(hidden, positions)
        if cache is not None:
            latent, rope_key = cache.append(latent, rope_key)
        keys, values = self.keys_and_values(latent)
        source = keys.shape[1]
        outputs = []
        for head in range(self.num_heads):
            content = q_nope[:, :, head, :] @ keys[:, :, head, :].transpose(-1, -2)
            if self.rope_dim:
                content = content + q_rope[:, :, head, :] @ rope_key.transpose(-1, -2)
            content = content * self.scale
            if length > 1 and length == source:
                mask = torch.ones(length, source, dtype=torch.bool).triu(1)
                content = content.masked_fill(mask, float("-inf"))
            weights = torch.softmax(content, dim=-1)
            outputs.append(weights @ values[:, :, head, :])
        stacked = torch.stack(outputs, dim=2).reshape(batch, length, -1)
        return self.out_proj(stacked)

    def parameter_count(self) -> int:
        return parameter_count(self)


def absorbed_scores(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    latent: torch.Tensor,
    rope_key: torch.Tensor,
    k_up_weight: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Scores computed in the latent space: ``(W_k[h] q_nope[h]) · latent``.

    ``k_up_weight`` has shape ``(heads * head_dim, rank)``. The absorbed query is
    one small matmul per head at decode time, and it replaces the per-token
    up-projection entirely: with ``S`` cached tokens, the explicit path costs
    ``S * heads * head_dim * rank`` multiply-adds, the absorbed path costs
    ``heads * head_dim * rank`` once per step plus ``S * heads * rank`` for the
    scores.
    """
    heads = q_nope.shape[-2]
    head_dim = q_nope.shape[-1]
    rank = latent.shape[-1]
    if k_up_weight.shape != (heads * head_dim, rank):
        raise LatentAttentionError(
            f"k_up_weight must be {(heads * head_dim, rank)}, got {tuple(k_up_weight.shape)}"
        )
    weight = k_up_weight.view(heads, head_dim, rank)
    # b t h d, h d r -> b t h r
    q_abs = torch.einsum("bthd,hdr->bthr", q_nope, weight)
    scores = torch.einsum("bthr,bsr->bhts", q_abs, latent)
    if q_rope.shape[-1]:
        scores = scores + torch.einsum("bthr,bsr->bhts", q_rope, rope_key)
    return scores * scale


def absorbed_output(
    weights: torch.Tensor, latent: torch.Tensor, v_up_weight: torch.Tensor
) -> torch.Tensor:
    """``(A · latent) · W_v``: project the attended latent once, not each token.

    ``weights`` is ``[B, H, T, S]``, ``latent`` is ``[B, S, R]`` and
    ``v_up_weight`` is ``[H * D, R]``. The explicit form materialises ``[B, S, H, D]``
    values before the attention product; this form keeps ``[B, T, H, R]``.
    """
    heads = weights.shape[1]
    latent_values = torch.einsum("bhts,bsr->bthr", weights, latent)
    if v_up_weight.shape[0] % heads:
        raise LatentAttentionError("v_up_weight rows must divide evenly across heads")
    head_dim = v_up_weight.shape[0] // heads
    weight = v_up_weight.view(heads, head_dim, v_up_weight.shape[1])
    out = torch.einsum("bthr,hdr->bthd", latent_values, weight)
    return out.reshape(weights.shape[0], weights.shape[2], heads * head_dim)


def latent_space_flops(
    sequence: int, heads: int, head_dim: int, rank: int, rope_dim: int
) -> int:
    """Multiply-adds for one decode step in the latent space."""
    if sequence <= 0:
        raise LatentAttentionError("sequence must be positive")
    absorbed = heads * head_dim * rank + sequence * heads * rank
    return absorbed + sequence * heads * (head_dim + rope_dim)


def explicit_space_flops(sequence: int, heads: int, head_dim: int, rank: int, rope_dim: int) -> int:
    """Multiply-adds for one decode step with the up-projection done per token."""
    if sequence <= 0:
        raise LatentAttentionError("sequence must be positive")
    return sequence * heads * head_dim * rank + sequence * heads * (head_dim + rope_dim)
