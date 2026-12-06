"""The modern decoder block, assembled from the parts in :mod:`ultron_core.attention`.

This is the block the frontier stack actually uses, and the one this project was
missing: pre-norm RMSNorm around attention and around a SwiGLU feed-forward, with
rotary positions and grouped-query attention inside. Every piece was adopted in
``attention.py`` with a measured efficiency requirement; this module is where the
pieces are wired together and where the wiring itself is measured.

Two norm placements are supported because the frontier has not settled:

* ``pre`` - the Llama/Qwen convention: normalise the input to each sublayer and
  leave the residual stream unnormalised. Cheapest, and the default.
* ``pre_post`` - the Gemma 2 / OLMo 2 convention: additionally normalise *after*
  each sublayer, which costs one extra RMSNorm per sublayer and measurably damps
  the growth of the residual stream during long runs.

The residual stream statistics are exposed rather than assumed
(:meth:`TransformerBlock.residual_scale`), because "the residual stream grows over
training" is the kind of claim that should be measurable in one line.

Deliberately absent: any fused RMSNorm or FlashAttention-3 style kernel written
here. Torch already dispatches SDPA to a fused kernel; reimplementing one in eager
Python would be slower and would make the comparison meaningless.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .attention import (
    AttentionError,
    GroupedQueryAttention,
    KVCache,
    RMSNorm,
    SwiGLU,
    parameter_count,
)

__all__ = [
    "BlockConfig",
    "BlockConfigError",
    "TransformerBlock",
    "TransformerStack",
    "estimate_activation_bytes",
    "estimate_forward_flops",
    "naive_score_bytes",
    "validate_config",
]


class BlockConfigError(AttentionError):
    """A block configuration cannot work."""


@dataclass(frozen=True)
class BlockConfig:
    """Everything needed to build one block.

    Frozen so a stack cannot be built from a configuration that changes halfway
    through construction - which is exactly how half the layers end up with a
    different width from the other half.
    """

    hidden_size: int = 256
    num_heads: int = 8
    num_kv_heads: int = 2
    intermediate_size: int | None = None
    dropout: float = 0.0
    max_sequence_length: int = 2048
    rope_base: float = 10_000.0
    qk_norm: bool = True
    norm_style: str = "pre"
    bias: bool = False

    def __post_init__(self) -> None:
        validate_config(self)


def validate_config(config: BlockConfig) -> None:
    """Reject a configuration before any tensor is allocated."""
    if config.hidden_size <= 0:
        raise BlockConfigError("hidden_size must be positive")
    if config.num_heads <= 0 or config.num_kv_heads <= 0:
        raise BlockConfigError("head counts must be positive")
    if config.hidden_size % config.num_heads:
        raise BlockConfigError(
            f"hidden_size {config.hidden_size} does not divide into "
            f"{config.num_heads} heads"
        )
    if config.num_heads % config.num_kv_heads:
        raise BlockConfigError("KV heads must divide query heads")
    if config.intermediate_size is not None and config.intermediate_size <= 0:
        raise BlockConfigError("intermediate_size must be positive when given")
    if not 0.0 <= config.dropout < 1.0:
        raise BlockConfigError("dropout must lie in [0, 1)")
    if config.max_sequence_length <= 0:
        raise BlockConfigError("max_sequence_length must be positive")
    if config.rope_base <= 1.0:
        raise BlockConfigError("rope_base must exceed 1")
    if config.norm_style not in {"pre", "pre_post"}:
        raise BlockConfigError(
            f"unknown norm_style {config.norm_style!r}; expected 'pre' or 'pre_post'"
        )


class TransformerBlock(nn.Module):
    """One decoder block: norm, attention, residual, norm, feed-forward, residual."""

    def __init__(self, config: BlockConfig):
        super().__init__()
        self.config = config
        self.attention = GroupedQueryAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            dropout=config.dropout,
            max_sequence_length=config.max_sequence_length,
            rope_base=config.rope_base,
            qk_norm=config.qk_norm,
            bias=config.bias,
        )
        self.feed_forward = SwiGLU(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            dropout=config.dropout,
        )
        self.attention_norm = RMSNorm(config.hidden_size)
        self.feed_forward_norm = RMSNorm(config.hidden_size)
        self.attention_post_norm = (
            RMSNorm(config.hidden_size) if config.norm_style == "pre_post" else nn.Identity()
        )
        self.feed_forward_post_norm = (
            RMSNorm(config.hidden_size) if config.norm_style == "pre_post" else nn.Identity()
        )
        self._checkpointing = False

    def set_activation_checkpointing(self, enabled: bool) -> None:
        """Trade recomputation for memory; off by default because it is slower."""
        self._checkpointing = bool(enabled)

    def _sub_layer(self, layer: nn.Module, norm: nn.Module, post_norm: nn.Module,
                   hidden: torch.Tensor) -> torch.Tensor:
        def run(tensor: torch.Tensor) -> torch.Tensor:
            return post_norm(layer(norm(tensor)))

        if self._checkpointing and self.training and torch.is_grad_enabled():
            return activation_checkpoint(run, hidden, use_reentrant=False)
        return run(hidden)

    def forward(self, hidden: torch.Tensor, cache: KVCache | None = None,
                positions: torch.Tensor | None = None) -> torch.Tensor:
        if hidden.shape[-1] != self.config.hidden_size:
            raise BlockConfigError(
                f"input width {hidden.shape[-1]} does not match hidden_size "
                f"{self.config.hidden_size}"
            )
        # The attention sublayer needs the cache and positions, so it cannot go
        # through _sub_layer's single-tensor signature.
        def attend(tensor: torch.Tensor) -> torch.Tensor:
            return self.attention_post_norm(
                self.attention(self.attention_norm(tensor), cache=cache, positions=positions)
            )

        if self._checkpointing and self.training and torch.is_grad_enabled():
            hidden = hidden + activation_checkpoint(attend, hidden, use_reentrant=False)
        else:
            hidden = hidden + attend(hidden)
        return hidden + self._sub_layer(
            self.feed_forward, self.feed_forward_norm, self.feed_forward_post_norm, hidden
        )

    def residual_scale(self, hidden: torch.Tensor) -> float:
        """Root-mean-square of the residual stream entering this block.

        Exposed so a training run can report whether the stream is growing without
        anyone having to instrument the forward pass by hand.
        """
        return float(hidden.pow(2).mean().sqrt())

    def extra_repr(self) -> str:
        return (f"hidden={self.config.hidden_size}, norm={self.config.norm_style}, "
                f"params={parameter_count(self):,}")


class TransformerStack(nn.Module):
    """A stack of blocks with a final norm, and one cache per layer.

    The stack owns cache construction so that a caller cannot accidentally build
    caches with the wrong head count for layer 3 and get a silently wrong decode.
    """

    def __init__(self, config: BlockConfig, num_layers: int):
        super().__init__()
        if num_layers <= 0:
            raise BlockConfigError("a stack needs at least one layer")
        self.config = config
        self.num_layers = num_layers
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(num_layers))
        self.final_norm = RMSNorm(config.hidden_size)

    def new_caches(self, batch_size: int, max_sequence_length: int | None = None,
                   dtype: torch.dtype = torch.float32,
                   device: torch.device | str = "cpu",
                   quantized: bool = False) -> list[KVCache]:
        """Caches for every layer; ``quantized`` swaps in the int8 store from Gen 17."""
        if quantized:
            from .kv_quant import QuantizedKVCache

            return [
                QuantizedKVCache(batch_size=batch_size, num_kv_heads=block.attention.num_kv_heads,
                                 max_sequence_length=max_sequence_length
                                 or block.attention.rotary.max_sequence_length,
                                 head_dim=block.attention.head_dim, device=device)
                for block in self.blocks
            ]
        return [
            block.attention.new_cache(batch_size, max_sequence_length, dtype, device)
            for block in self.blocks
        ]

    def forward(self, hidden: torch.Tensor, caches: list[KVCache] | None = None,
                positions: torch.Tensor | None = None) -> torch.Tensor:
        if caches is not None and len(caches) != self.num_layers:
            raise BlockConfigError(
                f"{len(caches)} caches for {self.num_layers} layers"
            )
        for index, block in enumerate(self.blocks):
            cache = None if caches is None else caches[index]
            hidden = block(hidden, cache=cache, positions=positions)
        return self.final_norm(hidden)

    def reset_caches(self, caches: list[KVCache]) -> None:
        for cache in caches:
            cache.reset()

    def set_activation_checkpointing(self, enabled: bool) -> None:
        for block in self.blocks:
            block.set_activation_checkpointing(enabled)

    def cache_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Every layer contributes the same per-token cache cost in this design."""
        return sum(block.attention.cache_bytes_per_token(dtype_bytes) for block in self.blocks)

    def extra_repr(self) -> str:
        return (f"layers={self.num_layers}, hidden={self.config.hidden_size}, "
                f"params={parameter_count(self):,}")


def estimate_forward_flops(tokens: int, config: BlockConfig, num_layers: int) -> int:
    """Forward FLOPs, from the two dominant matmul families.

    Per token per layer: attention projections cost ``2·d·(d + 2·d_kv)``, the
    attention itself ``4·d·seq`` (scores and values), and the SwiGLU
    ``3·2·d·intermediate``. The estimate exists to make "this block is cheaper"
    checkable rather than rhetorical, so it counts matmul MACs as two FLOPs and
    ignores the norms, which are elementwise.
    """
    if tokens <= 0:
        raise BlockConfigError("tokens must be positive")
    d = config.hidden_size
    head_dim = d // config.num_heads
    d_kv = config.num_kv_heads * head_dim
    intermediate = config.intermediate_size or (8 * d // 3)
    projections = 2 * d * (d + 2 * d_kv)
    attention = 4 * d * config.max_sequence_length
    feed_forward = 3 * 2 * d * intermediate
    per_token = num_layers * (projections + attention + feed_forward)
    return tokens * per_token


def estimate_activation_bytes(batch: int, tokens: int, config: BlockConfig,
                              num_layers: int, dtype_bytes: int = 2) -> int:
    """Bytes of activation memory with checkpointing off.

    Counts the residual stream, one attention output, the SwiGLU intermediate
    (which is twice the intermediate width because the gate and up paths are
    both live), and the score matrix that SDPA never materialises - excluded here
    on purpose, with the note that a naive implementation would have to add
    ``batch · heads · tokens²· dtype_bytes`` per layer.
    """
    if batch <= 0 or tokens <= 0:
        raise BlockConfigError("batch and tokens must be positive")
    d = config.hidden_size
    intermediate = config.intermediate_size or (8 * d // 3)
    per_token = d + d + 2 * intermediate
    return batch * tokens * num_layers * per_token * dtype_bytes


def naive_score_bytes(batch: int, tokens: int, config: BlockConfig, num_layers: int,
                      dtype_bytes: int = 2) -> int:
    """What a hand-written softmax(QKᵀ)V would have to allocate, for comparison.

    This is the number that makes the fused kernel worth using, and it grows with
    the *square* of the context while everything else grows linearly.
    """
    return batch * config.num_heads * tokens * tokens * num_layers * dtype_bytes
