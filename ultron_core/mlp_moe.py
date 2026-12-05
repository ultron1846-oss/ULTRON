"""Fine-grained mixture-of-experts feed-forward, without an auxiliary loss.

The 2026 open-model recipe (DeepSeek-V3/R1, Llama 4, Qwen3-MoE) is a fine-grained
mixture of experts: many small experts, a top-k router over all of them, plus a
small number of *shared* experts that every token passes through. Fine-grained
routing gives better specialisation per parameter; shared experts absorb the
common structure so the routed experts are free to be specialists.

The routing objective is the part that changed. Older stacks added an auxiliary
balance loss to the training objective, which is a gradient that fights the
language-modelling gradient. Modern stacks leave the loss alone and instead nudge
a *bias* on the routing scores: tokens are dispatched on ``scores + bias``, the
mixture weights still come from ``scores`` alone, and the bias is updated by a
sign rule towards the target load. The bias is a buffer, never a parameter, so no
gradient ever flows through the balancing mechanism. This module implements that
scheme and measures it: :meth:`FineGrainedMoE.update_router_bias` plus
:func:`load_imbalance` lets a test watch the coefficient of variation fall while
the experts themselves never see a balancing gradient.

Efficiency requirements, both measured in the tests:

* **Sparse compute.** A token is processed by exactly ``top_k`` routed experts,
  never by all ``num_experts``. The naive reference (run every expert, mask by
  weight) costs ``num_experts / top_k`` times more expert FLOPs. The tests count
  token-expert pairs from forward hooks and compare against both the sparse and
  the dense budget.
* **One sort, not one mask per expert.** The dispatch sorts the flattened
  ``(token, slot)`` pairs by expert id once and walks contiguous slices. The
  reference implementation materialises ``num_experts`` boolean masks of length
  ``tokens``; for 8 experts and 4096 tokens that is 32k extra boolean elements and
  8 full-tensor passes before any expert arithmetic happens. The test asserts the
  single-sort property directly, and asserts that the two implementations agree
  numerically.

Deliberately absent: any custom kernel or grouped GEMM. On a CPU-only test box a
hand-written grouped matmul would be slower than the expert loop, so the claim
here is about *algorithmic* work (token-expert pairs, sort count), which is
measurable and does not depend on hardware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import nn

from .attention import AttentionError, SwiGLU, parameter_count
from .routing import router_z_loss

__all__ = [
    "MoEConfig",
    "MoEConfigError",
    "Router",
    "Expert",
    "FineGrainedMoE",
    "RouterStats",
    "load_imbalance",
    "moe_flops_per_token",
    "dense_flops_per_token",
    "validate_moe_config",
    "router_z_loss",
]


class MoEConfigError(AttentionError):
    """A mixture-of-experts configuration cannot work."""


@dataclass(frozen=True)
class MoEConfig:
    """Shape and routing parameters of a fine-grained MoE feed-forward.

    ``intermediate_size`` is the hidden width of *one* expert. Fine-grained means
    that width is much smaller than a dense model's feed-forward width while
    ``num_experts`` is large: DeepSeek-V3 pairs 256 routed experts of width 2048
    with hidden size 7168, and activates 8 of them per token.
    """

    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int = 2
    num_shared_experts: int = 1
    score_function: str = "softmax"
    norm_topk_prob: bool = True
    capacity_factor: float | None = None
    router_bias_rate: float = 1e-3
    z_loss_coef: float = 1e-3
    scale_dropped_tokens: bool = True
    bias: bool = False

    def __post_init__(self) -> None:
        validate_moe_config(self)

    def replace(self, **changes: object) -> "MoEConfig":
        """Return a copy with ``changes`` applied, re-validating."""
        return replace(self, **changes)

    @property
    def routed_parameters_per_expert(self) -> int:
        """Parameter count of one routed expert, ignoring bias."""
        h, i = self.hidden_size, self.intermediate_size
        return 3 * h * i

    @property
    def shared_parameters_per_expert(self) -> int:
        return self.routed_parameters_per_expert


def validate_moe_config(config: MoEConfig) -> None:
    """Raise :class:`MoEConfigError` if ``config`` cannot describe a real layer."""
    if config.hidden_size <= 0:
        raise MoEConfigError("hidden_size must be positive")
    if config.intermediate_size <= 0:
        raise MoEConfigError("intermediate_size must be positive")
    if config.num_experts <= 0:
        raise MoEConfigError("num_experts must be positive")
    if not 1 <= config.top_k <= config.num_experts:
        raise MoEConfigError(
            f"top_k={config.top_k} must be in [1, {config.num_experts}]"
        )
    if config.num_shared_experts < 0:
        raise MoEConfigError("num_shared_experts cannot be negative")
    if config.score_function not in {"softmax", "sigmoid"}:
        raise MoEConfigError("score_function must be 'softmax' or 'sigmoid'")
    if config.capacity_factor is not None and config.capacity_factor <= 0:
        raise MoEConfigError("capacity_factor must be positive when set")
    if not 0.0 <= config.router_bias_rate <= 1.0:
        raise MoEConfigError("router_bias_rate must be in [0, 1]")
    if config.z_loss_coef < 0:
        raise MoEConfigError("z_loss_coef cannot be negative")


class Router(nn.Module):
    """Top-k router with a loading bias that carries no gradient.

    The gate is a single bias-free linear map, so routing costs
    ``2 * tokens * hidden * experts`` FLOPs - negligible next to the experts, but
    it is the only place a balancing mechanism can act without touching the loss.
    """

    def __init__(self, hidden_size: int, num_experts: int, score_function: str = "softmax"):
        super().__init__()
        if score_function not in {"softmax", "sigmoid"}:
            raise MoEConfigError("score_function must be 'softmax' or 'sigmoid'")
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.score_function = score_function
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # A buffer, not a parameter: no gradient, no weight decay, but it moves
        # with .to(device) and is saved in the state dict.
        self.register_buffer("expert_bias", torch.zeros(num_experts))

    def _apply(self, fn, recurse: bool = True):
        """Keep the gate and the bias in float32 under any ``.to()``/``.half()``.

        The router is the one place where a bfloat16 rounding error changes a
        *discrete* decision (which expert runs), so the frontier stacks keep it
        in fp32 even in a bf16 model. Casting it back inside ``forward`` would
        copy 1.8M weights per step on a V3-sized router; doing it here costs
        nothing after the initial move.
        """
        super()._apply(fn, recurse)
        with torch.no_grad():
            self.gate.weight.data = self.gate.weight.data.float()
            self.gate.weight.grad = None
            self.expert_bias.data = self.expert_bias.data.float()
        return self

    def scores(self, tokens: torch.Tensor) -> torch.Tensor:
        """Raw affinity scores, computed in fp32 as the frontier stacks do."""
        return self.gate(tokens.float())

    def probs(self, scores: torch.Tensor) -> torch.Tensor:
        """Mixture weights before top-k selection."""
        if self.score_function == "softmax":
            return torch.softmax(scores, dim=-1)
        return torch.sigmoid(scores)

    def choices(self, scores: torch.Tensor) -> torch.Tensor:
        """Scores used only for *selection*: affinity plus the balancing bias."""
        return scores + self.expert_bias.to(scores.dtype)

    def route(self, tokens: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(indices, weights, z_loss)`` for ``tokens`` of shape ``(T, H)``."""
        if top_k < 1 or top_k > self.num_experts:
            raise MoEConfigError(f"top_k={top_k} out of range for {self.num_experts} experts")
        scores = self.scores(tokens)
        probs = self.probs(scores)
        indices = torch.topk(self.choices(scores), k=top_k, dim=-1).indices
        weights = probs.gather(1, indices)
        z_loss = router_z_loss(scores)
        return indices, weights, z_loss


class Expert(SwiGLU):
    """A single SwiGLU expert. Reuses the verified implementation.

    Fine-grained experts are narrow: DeepSeek-V3 uses width 2048 against a 7168
    hidden size, so one expert is a fraction of a dense feed-forward and the
    router has many more choices to specialise with.
    """

    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False):
        super().__init__(hidden_size, intermediate_size)
        if bias:
            self.gate_proj = nn.Linear(hidden_size, intermediate_size)
            self.up_proj = nn.Linear(hidden_size, intermediate_size)
            self.down_proj = nn.Linear(intermediate_size, hidden_size)


@dataclass(frozen=True)
class RouterStats:
    """Per-forward routing diagnostics."""

    tokens: int
    pairs: int
    counts: torch.Tensor
    dropped: float
    z_loss: torch.Tensor
    entropy: torch.Tensor

    @property
    def mean_load(self) -> float:
        return self.pairs / max(self.counts.numel(), 1)

    def imbalance(self) -> float:
        """Coefficient of variation of the per-expert load."""
        return float(load_imbalance(self.counts))


def load_imbalance(counts: torch.Tensor) -> torch.Tensor:
    """Coefficient of variation of expert load: 0 is perfect, grows without bound.

    ``std / mean`` rather than ``max / mean`` because it uses every expert, so a
    single collapsed expert cannot hide behind ``E - 1`` healthy ones. Returns 0
    for a single expert or an empty histogram.
    """
    counts = counts.float()
    if counts.numel() <= 1:
        return counts.new_zeros(())
    mean = counts.mean()
    if mean <= 0:
        return counts.new_zeros(())
    return counts.std(unbiased=False) / mean


class FineGrainedMoE(nn.Module):
    """Top-k routed experts plus always-on shared experts.

    Forward accepts any leading shape ``(..., hidden)`` and returns the same
    shape. The routed path is computed with a single sort over ``(token, slot)``
    pairs; see the module docstring for why that matters.
    """

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.router = Router(config.hidden_size, config.num_experts, config.score_function)
        self.experts = nn.ModuleList(
            Expert(config.hidden_size, config.intermediate_size, bias=config.bias)
            for _ in range(config.num_experts)
        )
        self.shared_experts = nn.ModuleList(
            Expert(config.hidden_size, config.intermediate_size, bias=config.bias)
            for _ in range(config.num_shared_experts)
        )

    # -- shape helpers ---------------------------------------------------------

    def _flatten(self, hidden: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
        if hidden.shape[-1] != self.config.hidden_size:
            raise MoEConfigError(
                f"expected last dimension {self.config.hidden_size}, got {hidden.shape[-1]}"
            )
        return hidden.reshape(-1, hidden.shape[-1]), hidden.shape[:-1]

    def _topk_weights(self, weights: torch.Tensor) -> torch.Tensor:
        if self.config.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return weights

    def capacity(self, tokens: int) -> int | None:
        """Per-expert token capacity, or ``None`` when dropping is disabled."""
        if self.config.capacity_factor is None:
            return None
        budget = self.config.capacity_factor * tokens * self.config.top_k / self.config.num_experts
        return max(1, math.ceil(budget))

    # -- routing ---------------------------------------------------------------

    def route(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, RouterStats]:
        """Route ``hidden`` and return ``(indices, weights, stats)``.

        ``indices`` and ``weights`` have shape ``(T, top_k)``; ``stats`` carries
        the diagnostics and the z-loss of this batch.
        """
        tokens, _ = self._flatten(hidden)
        indices, weights, z_fraction = self.router.route(tokens, self.config.top_k)
        weights = self._topk_weights(weights)
        counts = torch.bincount(indices.reshape(-1), minlength=self.config.num_experts)
        probs = self.router.probs(self.router.scores(tokens))
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean()
        stats = RouterStats(
            tokens=tokens.shape[0],
            pairs=tokens.shape[0] * self.config.top_k,
            counts=counts,
            dropped=0.0,
            z_loss=z_fraction * self.config.z_loss_coef,
            entropy=entropy,
        )
        return indices, weights, stats

    # -- dispatch --------------------------------------------------------------

    def _dispatch(self, tokens: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor):
        """Sort pairs by expert id once and run each expert on a contiguous slice.

        Returns ``(output, keep_stats)`` where ``output`` is ``(T, H)`` and the
        stats describe how many pairs survived the capacity filter.
        """
        cfg = self.config
        t, k = indices.shape
        flat_expert = indices.reshape(-1)
        flat_position = torch.arange(t, device=tokens.device).repeat_interleave(k)
        flat_weight = weights.reshape(-1)

        order = torch.argsort(flat_expert, stable=True)
        sorted_expert = flat_expert.index_select(0, order)
        counts = torch.bincount(sorted_expert, minlength=cfg.num_experts)
        offsets = torch.cumsum(counts, 0) - counts

        capacity = self.capacity(t)
        if capacity is None:
            keep = torch.ones_like(sorted_expert, dtype=torch.bool)
        else:
            within = torch.arange(sorted_expert.numel(), device=tokens.device) - offsets.index_select(
                0, sorted_expert
            )
            keep = within < capacity

        survivors = keep.nonzero().squeeze(-1)
        ordered_position = flat_position.index_select(0, order)
        ordered_weight = flat_weight.index_select(0, order)
        rows = ordered_position.index_select(0, survivors)
        w = ordered_weight.index_select(0, survivors)
        kept_expert = sorted_expert.index_select(0, survivors)
        kept_counts = torch.bincount(kept_expert, minlength=cfg.num_experts)
        dropped_fraction = 1.0 - rows.numel() / max(t * k, 1)

        routing_scale = 1.0
        if dropped_fraction > 0 and cfg.scale_dropped_tokens:
            routing_scale = 1.0 / max(1.0 - dropped_fraction, 1e-6)

        selected = tokens.index_select(0, rows)
        chunks = selected.split(kept_counts.tolist())
        w_chunks = w.split(kept_counts.tolist())

        out = tokens.new_zeros(tokens.shape)
        for expert_index, chunk in enumerate(chunks):
            if chunk.numel() == 0:
                continue
            expert_out = self.experts[expert_index](chunk)
            weight = w_chunks[expert_index].unsqueeze(-1).to(expert_out.dtype)
            start = int(kept_counts[:expert_index].sum())
            stop = start + int(kept_counts[expert_index])
            out.index_add_(0, rows[start:stop], expert_out * weight)
        if routing_scale != 1.0:
            out = out * routing_scale
        return out, counts, dropped_fraction

    # -- forward ---------------------------------------------------------------

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, RouterStats]:
        """Return ``(output, stats)``.

        Unlike a plain feed-forward this returns the diagnostics alongside the
        activations: the training loop needs the z-loss, and the logging needs the
        load histogram, so threading them through the return value avoids a
        second routing pass (which would double router FLOPs *and* could
        disagree with the pass that actually ran).
        """
        tokens, leading = self._flatten(hidden)
        indices, weights, stats = self.route(hidden)
        routed, counts, dropped = self._dispatch(tokens, indices, weights)
        out = routed
        for shared in self.shared_experts:
            out = out + shared(tokens)
        stats = RouterStats(
            tokens=stats.tokens,
            pairs=stats.pairs,
            counts=counts,
            dropped=dropped,
            z_loss=stats.z_loss,
            entropy=stats.entropy,
        )
        return out.reshape(*leading, self.config.hidden_size), stats

    def forward_dense(self, hidden: torch.Tensor) -> torch.Tensor:
        """Reference implementation: all experts, masked and weighted.

        Exists so the tests can prove the sparse path is numerically identical
        while doing ``num_experts / top_k`` times more expert work.
        """
        tokens, leading = self._flatten(hidden)
        indices, weights, _ = self.route(hidden)
        mask = torch.zeros(tokens.shape[0], self.config.num_experts, dtype=tokens.dtype)
        mask.scatter_(1, indices, weights)
        out = tokens.new_zeros(tokens.shape)
        for expert_index, expert in enumerate(self.experts):
            weight = mask[:, expert_index].unsqueeze(-1)
            out = out + expert(tokens) * weight
        for shared in self.shared_experts:
            out = out + shared(tokens)
        return out.reshape(*leading, self.config.hidden_size)

    # -- balancing without an auxiliary loss -----------------------------------

    @torch.no_grad()
    def update_router_bias(self, counts: torch.Tensor) -> torch.Tensor:
        """Move the routing bias towards uniform load. Returns the new bias.

        DeepSeek's rule: ``bias += rate * sign(target - load)`` with
        ``target = total_pairs / num_experts``. Sign rather than magnitude so a
        single oversized batch cannot swing the bias; the buffer is not a
        parameter, so this update is invisible to autograd and to weight decay.
        """
        target = counts.float().mean()
        direction = torch.sign(target - counts.float())
        self.router.expert_bias.add_(self.config.router_bias_rate * direction)
        return self.router.expert_bias

    @torch.no_grad()
    def reset_router_bias(self) -> None:
        self.router.expert_bias.zero_()

    # -- accounting ------------------------------------------------------------

    def routed_parameters(self) -> int:
        return parameter_count(self.experts)

    def shared_parameters(self) -> int:
        return parameter_count(self.shared_experts)

    def total_parameters(self) -> int:
        return self.routed_parameters() + self.shared_parameters() + parameter_count(self.router)

    def active_parameters(self) -> int:
        """Parameters touched by one token: top_k routed experts, all shared ones."""
        per_expert = self.config.routed_parameters_per_expert
        shared = parameter_count(self.shared_experts)
        return self.config.top_k * per_expert + shared + parameter_count(self.router)

    def sparsity(self) -> float:
        """Fraction of routed parameters a token does *not* touch."""
        routed = self.routed_parameters()
        if routed == 0:
            return 0.0
        return 1.0 - self.config.top_k / self.config.num_experts

    def flops_per_token(self) -> int:
        return moe_flops_per_token(self.config)


def moe_flops_per_token(config: MoEConfig) -> int:
    """Forward FLOPs for one token through the sparse mixture.

    Counts multiply-adds as two FLOPs. Routed part: ``top_k`` experts of
    ``3 * h * i`` weights each. Shared part: all shared experts. Router:
    ``h * E``. No attention, no KV cache - this is the feed-forward only.
    """
    routed = config.top_k * 2 * 3 * config.hidden_size * config.intermediate_size
    shared = config.num_shared_experts * 2 * 3 * config.hidden_size * config.intermediate_size
    router = 2 * config.hidden_size * config.num_experts
    return routed + shared + router


def dense_flops_per_token(config: MoEConfig) -> int:
    """Forward FLOPs for the naive alternative: every expert on every token."""
    routed = config.num_experts * 2 * 3 * config.hidden_size * config.intermediate_size
    shared = config.num_shared_experts * 2 * 3 * config.hidden_size * config.intermediate_size
    router = 2 * config.hidden_size * config.num_experts
    return routed + shared + router
