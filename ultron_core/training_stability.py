"""Training-time stabilisers: the cheap ones that replaced the expensive ones.

The 2026 stack does not stabilise a run with loss tricks and gradient surgery. It
uses four small, local mechanisms, each of which costs a rounding error's worth of
compute per step and each of which is measurable on its own:

* **QK-norm** - an RMSNorm on queries and keys *per head*, before the dot product.
  This is what lets a model train at high learning rate without attention logits
  exploding: the logits become bounded by ``head_dim`` instead of growing with the
  activation scale, so no temperature tuning and no logit clipping is needed.
* **z-loss** - ``coef * logsumexp(logits)^2`` on the output logits (and, in a
  mixture-of-experts, on the router). Keeps the softmax from saturating.
* **Scaled initialisation** - truncated-normal weights at std 0.02 (OLMo 2) plus a
  ``1/sqrt(2 * depth)`` scale on residual-output projections (GPT-2). Without the
  scale each residual add multiplies the stream variance by
  ``1 + std^2 * fan_in``, so the growth over ``n`` blocks is
  ``(1 + 0.0004 * fan_in)^(n/2)``: 4.6x at 256 hidden and 32 blocks, astronomically
  more at 7168 hidden. With the scale it is 1.03x, and the stream stays O(1).
* **Spike skipping** - monitor the loss, and when a step's loss jumps far above
  the recent median, skip that update instead of letting one bad batch move every
  weight. This is a no-op on a healthy run, which is exactly the point.

Everything here returns numbers rather than logging them, so a training loop can
assert on them and a test can check the mechanism in isolation. Nothing here owns
an optimiser or a dataloader; those live in ``training.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

import torch
from torch import nn

__all__ = [
    "StabilityError",
    "QKNorm",
    "logit_softcap",
    "lm_z_loss",
    "router_z_loss_from_logits",
    "init_linear",
    "init_transformer",
    "residual_std",
    "GradientClipper",
    "ClipReport",
    "LossSpikeGuard",
    "EMAWeights",
    "warmup_cosine",
    "wsd_schedule",
    "inverse_sqrt_schedule",
    "constant_schedule",
    "nonfinite_grad_names",
    "assert_finite_grads",
    "SpikeState",
    "total_grad_norm",
    "broadcast_schedule",
    "activation_scale",
    "softmax_saturation",
    "parameter_norm_report",
    "l2_normalise",
    "gradient_noise_scale",
    "clip_scale_for_norm",
    "cosine_between",
    "RESIDUAL_OUTPUT_NAMES",
]


class StabilityError(ValueError):
    """A stabiliser was configured with parameters that cannot work."""


# ---------------------------------------------------------------------------
# QK-norm
# ---------------------------------------------------------------------------


class QKNorm(nn.Module):
    """RMSNorm applied per head to queries and keys before the dot product.

    Input shape is ``(..., heads, tokens, head_dim)`` or any shape whose last
    dimension is ``head_dim``; the normalisation is over that last axis and the
    learnable gain is shared across heads (as in Qwen3 and OLMo 2).

    Why this bounds the logits: after normalisation each query/key component has
    RMS 1, so ``q·k`` is at most ``head_dim`` in magnitude (Cauchy-Schwarz with
    ``||q|| <= sqrt(d) * ||q||_rms``). Without it, ``q·k`` scales with the square
    of the activation scale, and a single large residual update can push the
    softmax into saturation for the rest of the run.
    """

    def __init__(self, head_dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        if head_dim <= 0:
            raise StabilityError("head_dim must be positive")
        if eps <= 0:
            raise StabilityError("eps must be positive")
        self.head_dim = head_dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(head_dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.head_dim:
            raise StabilityError(
                f"expected last dimension {self.head_dim}, got {x.shape[-1]}"
            )
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x * torch.rsqrt(variance + self.eps).to(x.dtype)
        if self.weight is not None:
            out = out * self.weight.to(out.dtype)
        return out

    def forward_both(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalise a query and a key tensor in one call, as a block does."""
        return self(q), self(k)

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, eps={self.eps}"


def logit_softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """Gemma 2's ``cap * tanh(x / cap)``: bounds every attention score."""
    if cap <= 0:
        raise StabilityError("cap must be positive")
    return cap * torch.tanh(logits / cap)


# ---------------------------------------------------------------------------
# z-loss
# ---------------------------------------------------------------------------


def lm_z_loss(logits: torch.Tensor, coef: float = 1e-4) -> torch.Tensor:
    """``coef * mean(logsumexp(logits)^2)`` over the vocabulary axis.

    The gradient of this term is proportional to the softmax distribution, so it
    only pushes back on logits that are already large - a healthy step pays
    almost nothing for it. Compute is one ``logsumexp`` over the vocabulary,
    which is O(V) against the O(V) cross-entropy that is already there.
    """
    if coef < 0:
        raise StabilityError("coef cannot be negative")
    if logits.dim() < 1:
        raise StabilityError("logits must have at least one dimension")
    return coef * torch.logsumexp(logits.float(), dim=-1).pow(2).mean()


def router_z_loss_from_logits(scores: torch.Tensor, coef: float = 1e-3) -> torch.Tensor:
    """The mixture-of-experts variant: same shape, different coefficient."""
    return lm_z_loss(scores, coef)


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

#: Attribute names of linear layers that write into the residual stream. Their
#: initial std is divided by ``sqrt(2 * depth)`` so the stream stays O(1).
RESIDUAL_OUTPUT_NAMES = ("down_proj", "o_proj", "out_proj", "c_proj", "proj_out")


def init_linear(linear: nn.Linear, std: float = 0.02, gain: float = 1.0) -> None:
    """Truncated-normal weights at ``std * gain``, zero bias.

    Truncated at three standard deviations: the untruncated Gaussian produces the
    occasional 5-sigma weight whose output dominates a whole feature at step zero.
    """
    if std <= 0:
        raise StabilityError("std must be positive")
    bound = 3.0 * std * gain
    with torch.no_grad():
        nn.init.trunc_normal_(linear.weight, mean=0.0, std=std * gain, a=-bound, b=bound)
        if linear.bias is not None:
            linear.bias.zero_()


def _norm_module(module: nn.Module) -> bool:
    return any(tag in type(module).__name__.lower() for tag in ("norm", "layernorm"))


def init_transformer(
    model: nn.Module,
    depth: int,
    std: float = 0.02,
    *,
    embedding_std: float | None = None,
    scale_residual: bool = True,
    norm_gain: float = 1.0,
) -> dict[str, int]:
    """Initialise every submodule of a decoder in place; return a census.

    The census (``{"linear": n, "residual_scaled": n, "norm": n, "embedding": n}``)
    is returned so a test can prove the residual projections were found rather
    than silently misspelt - the classic way this function fails is by matching
    zero names.
    """
    if depth <= 0:
        raise StabilityError("depth must be positive")
    if std <= 0:
        raise StabilityError("std must be positive")
    if embedding_std is not None and embedding_std <= 0:
        raise StabilityError("embedding_std must be positive")
    residual_gain = 1.0 / math.sqrt(2.0 * depth) if scale_residual else 1.0
    census = {"linear": 0, "residual_scaled": 0, "norm": 0, "embedding": 0}

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            is_residual = any(leaf.startswith(tag) for tag in RESIDUAL_OUTPUT_NAMES)
            init_linear(module, std, residual_gain if is_residual else 1.0)
            census["linear"] += 1
            if is_residual:
                census["residual_scaled"] += 1
        elif _norm_module(module) and getattr(module, "weight", None) is not None:
            with torch.no_grad():
                module.weight.fill_(norm_gain)
            census["norm"] += 1
        elif isinstance(module, nn.Embedding):
            with torch.no_grad():
                nn.init.trunc_normal_(
                    module.weight,
                    mean=0.0,
                    std=embedding_std if embedding_std is not None else std,
                    a=-3.0 * (embedding_std or std),
                    b=3.0 * (embedding_std or std),
                )
            census["embedding"] += 1
    return census


def residual_std(model: nn.Module, x: torch.Tensor) -> float:
    """Standard deviation of ``model(x)``. Used to show init keeps a stream sane."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model(x)
    model.train(was_training)
    return float(out.detach().float().std(unbiased=False))


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipReport:
    """The result of one clipping decision."""

    total_norm: float
    max_norm: float
    coefficient: float
    clipped: bool

    @property
    def post_clip_norm(self) -> float:
        return self.total_norm * self.coefficient


def total_grad_norm(parameters: Iterable[torch.Tensor]) -> torch.Tensor:
    """L2 norm of all gradients, computed in fp32 regardless of parameter dtype.

    Sums squares in fp32 because a bf16 accumulation over a billion gradients
    loses the small ones entirely - and the clipping decision is precisely about
    whether small gradients are being swamped.
    """
    total = torch.zeros((), dtype=torch.float32)
    for parameter in parameters:
        if parameter.grad is None:
            continue
        total = total + parameter.grad.detach().float().pow(2).sum()
    return total.sqrt()


class GradientClipper:
    """Global-norm gradient clipping with a per-step report and optional history.

    ``history`` stores the pre-clip norm of every step, which is the signal a
    training loop needs to notice a norm that is drifting upward long before it
    becomes a spike.
    """

    def __init__(self, max_norm: float = 1.0, history_size: int = 0):
        if max_norm <= 0:
            raise StabilityError("max_norm must be positive")
        if history_size < 0:
            raise StabilityError("history_size cannot be negative")
        self.max_norm = max_norm
        self.history_size = history_size
        self.history: list[float] = []
        self.clip_count = 0

    def parameters(self, model: nn.Module) -> Iterator[torch.Tensor]:
        return (p for p in model.parameters() if p.requires_grad)

    def clip(self, parameters: Iterable[torch.Tensor]) -> ClipReport:
        norm = total_grad_norm(parameters)
        coefficient = min(1.0, self.max_norm / (float(norm) + 1e-6))
        clipped = coefficient < 1.0
        if clipped:
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(coefficient)
            self.clip_count += 1
        report = ClipReport(
            total_norm=float(norm),
            max_norm=self.max_norm,
            coefficient=coefficient,
            clipped=clipped,
        )
        if self.history_size:
            self.history.append(report.total_norm)
            if len(self.history) > self.history_size:
                del self.history[0]
        return report

    def clip_model(self, model: nn.Module) -> ClipReport:
        return self.clip(self.parameters(model))


def nonfinite_grad_names(model: nn.Module) -> list[str]:
    """Names of parameters whose gradient contains NaN or Inf."""
    bad = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            bad.append(name)
    return bad


def assert_finite_grads(model: nn.Module) -> None:
    """Raise with the offending names instead of letting a NaN spread silently."""
    bad = nonfinite_grad_names(model)
    if bad:
        raise StabilityError(f"non-finite gradients in {len(bad)} tensors: {bad[:5]}")


# ---------------------------------------------------------------------------
# Loss-spike skipping
# ---------------------------------------------------------------------------


@dataclass
class SpikeState:
    """Running state of :class:`LossSpikeGuard`."""

    observed: int = 0
    skipped: int = 0
    consecutive: int = 0
    window: list[float] = field(default_factory=list)

    @property
    def skip_rate(self) -> float:
        return 0.0 if self.observed == 0 else self.skipped / self.observed


class LossSpikeGuard:
    """Skip an update when the loss jumps far above its recent median.

    OLMo 2 popularised this: the loss on a healthy run is smooth, so a step whose
    loss exceeds ``median * factor + min_delta`` after the median has been
    estimated over ``min_history`` steps is almost always a bad batch (a truncated
    document, a broken sequence) rather than a learning event. Skipping it costs
    one step; taking it can cost a run.
    """

    def __init__(
        self,
        window: int = 20,
        factor: float = 1.5,
        min_history: int = 5,
        max_consecutive: int = 3,
    ):
        if window <= 0:
            raise StabilityError("window must be positive")
        if factor <= 1.0:
            raise StabilityError("factor must be greater than 1")
        if min_history < 1:
            raise StabilityError("min_history must be at least 1")
        if max_consecutive < 0:
            raise StabilityError("max_consecutive cannot be negative")
        self.window = window
        self.factor = factor
        self.min_history = min(min_history, window)
        self.max_consecutive = max_consecutive
        self.state = SpikeState()

    def median(self) -> float | None:
        if len(self.state.window) < self.min_history:
            return None
        values = sorted(self.state.window)
        mid = len(values) // 2
        if len(values) % 2:
            return values[mid]
        return 0.5 * (values[mid - 1] + values[mid])

    def observe(self, loss: float) -> bool:
        """Record ``loss``; return ``True`` when the step should be skipped."""
        if not math.isfinite(loss):
            self.state.observed += 1
            self.state.skipped += 1
            self.state.consecutive += 1
            return True
        history = self.median()
        self.state.observed += 1
        skip = False
        if history is not None and history > 0 and loss > history * self.factor:
            if self.state.consecutive < self.max_consecutive:
                skip = True
        if skip:
            self.state.skipped += 1
            self.state.consecutive += 1
            return True
        self.state.consecutive = 0
        self.state.window.append(float(loss))
        if len(self.state.window) > self.window:
            del self.state.window[0]
        return False

    def reset(self) -> None:
        self.state = SpikeState()

    @property
    def skipped(self) -> int:
        return self.state.skipped


# ---------------------------------------------------------------------------
# Exponential moving average of weights
# ---------------------------------------------------------------------------


class EMAWeights:
    """Maintain an EMA of a model's parameters and swap it in for evaluation.

    Averaging is free at evaluation time and typically worth a point of accuracy
    on short runs; the alternative (averaging checkpoints offline) needs the same
    memory, so doing it live costs one extra copy of the weights and one lerp per
    step.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not 0.0 < decay < 1.0:
            raise StabilityError("decay must be in (0, 1)")
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            shadow = self.shadow.get(name)
            if shadow is None:
                self.shadow[name] = parameter.detach().clone()
                continue
            if shadow.shape != parameter.shape:
                raise StabilityError(f"shape change for {name}")
            shadow.mul_(self.decay).add_(parameter.detach().to(shadow.dtype), alpha=1.0 - self.decay)
        self.updates += 1

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                parameter.copy_(self.shadow[name])

    class _Swap:
        def __init__(self, ema: "EMAWeights", model: nn.Module):
            self.ema = ema
            self.model = model
            self.backup: dict[str, torch.Tensor] = {}

        @torch.no_grad()
        def __enter__(self) -> nn.Module:
            for name, parameter in self.model.named_parameters():
                if name in self.ema.shadow:
                    self.backup[name] = parameter.detach().clone()
                    parameter.copy_(self.ema.shadow[name])
            return self.model

        @torch.no_grad()
        def __exit__(self, *exc_info) -> None:
            for name, parameter in self.model.named_parameters():
                if name in self.backup:
                    parameter.copy_(self.backup[name])

    def swapped_into(self, model: nn.Module) -> "_Swap":
        """Context manager that temporarily installs the averaged weights."""
        return EMAWeights._Swap(self, model)


# ---------------------------------------------------------------------------
# Learning-rate schedules
# ---------------------------------------------------------------------------


def _check_schedule_args(peak: float, warmup: int, total: int, min_ratio: float) -> None:
    if peak <= 0:
        raise StabilityError("peak learning rate must be positive")
    if total <= 0:
        raise StabilityError("total steps must be positive")
    if warmup < 0 or warmup > total:
        raise StabilityError("warmup must be in [0, total]")
    if not 0.0 <= min_ratio <= 1.0:
        raise StabilityError("min_ratio must be in [0, 1]")


def warmup_cosine(
    step: int,
    warmup_steps: int,
    total_steps: int,
    peak: float = 1.0,
    min_ratio: float = 0.1,
) -> float:
    """Linear warmup then cosine decay to ``peak * min_ratio``.

    Warmup exists because the first steps see a randomly initialised model: full
    learning rate on a random loss surface moves the weights far, and the run
    never recovers. Because of that, ``step=0`` returns exactly 0.
    """
    _check_schedule_args(peak, warmup_steps, total_steps, min_ratio)
    if step <= 0:
        return 0.0
    if step < warmup_steps:
        return peak * step / warmup_steps
    if step >= total_steps:
        return peak * min_ratio
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (min_ratio + (1.0 - min_ratio) * cosine)


def wsd_schedule(
    step: int,
    warmup_steps: int,
    stable_steps: int,
    total_steps: int,
    peak: float = 1.0,
    min_ratio: float = 0.0,
    shape: str = "linear",
) -> float:
    """Warmup-stable-decay: hold the peak, then decay over the last few percent.

    ``stable_steps`` is the number of steps spent *at* the peak, so the decay tail
    is everything after ``max(warmup, total - stable_steps)``; ``stable_steps=0``
    decays immediately after warmup. The stable phase means the checkpoint at any
    point can be reused for a new run, which is why open recipes (MiniCPM, OLMo 2)
    prefer it to cosine: only the short decay tail is run-specific.
    """
    _check_schedule_args(peak, warmup_steps, total_steps, min_ratio)
    if stable_steps < 0 or stable_steps > total_steps:
        raise StabilityError("stable_steps must be in [0, total_steps]")
    if shape not in {"linear", "cosine", "exponential"}:
        raise StabilityError("shape must be linear, cosine or exponential")
    if step <= 0:
        return 0.0
    if step < warmup_steps:
        return peak * step / warmup_steps
    decay_start = warmup_steps if stable_steps == 0 else max(warmup_steps, total_steps - stable_steps)
    if step < decay_start:
        return peak
    if step >= total_steps:
        return peak * min_ratio
    progress = (step - decay_start) / max(total_steps - decay_start, 1)
    if shape == "linear":
        factor = 1.0 - progress
    elif shape == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        factor = math.exp(-5.0 * progress)
    return peak * (min_ratio + (1.0 - min_ratio) * factor)


def inverse_sqrt_schedule(
    step: int,
    warmup_steps: int,
    peak: float = 1.0,
    min_ratio: float = 0.0,
) -> float:
    """``peak * sqrt(warmup / step)`` after linear warmup.

    Still the default for runs whose length is unknown: unlike cosine it has no
    horizon, so training can continue past ``total_steps`` without a jump.
    """
    if peak <= 0:
        raise StabilityError("peak learning rate must be positive")
    if warmup_steps <= 0:
        raise StabilityError("inverse_sqrt needs a positive warmup")
    if not 0.0 <= min_ratio <= 1.0:
        raise StabilityError("min_ratio must be in [0, 1]")
    if step <= 0:
        return 0.0
    if step < warmup_steps:
        return peak * step / warmup_steps
    return max(peak * math.sqrt(warmup_steps / step), peak * min_ratio)


def constant_schedule(step: int, warmup_steps: int, peak: float = 1.0) -> float:
    """Linear warmup to a constant. Used for the decay run of a WSD model."""
    if peak <= 0:
        raise StabilityError("peak learning rate must be positive")
    if warmup_steps <= 0:
        raise StabilityError("warmup_steps must be positive")
    if step <= 0:
        return 0.0
    if step < warmup_steps:
        return peak * step / warmup_steps
    return peak


def broadcast_schedule(
    schedule: Sequence[float] | None,
    length: int,
) -> list[float] | None:
    """Broadcast a per-step schedule to ``length`` steps, or ``None``.

    A tiny helper so callers do not each re-derive the "one value or one per
    step" rule; returning ``None`` means "constant", which is what the optimiser
    expects when no schedule is given.
    """
    if schedule is None:
        return None
    values = list(schedule)
    if length <= 0:
        raise StabilityError("length must be positive")
    if not values:
        raise StabilityError("schedule cannot be empty")
    if len(values) == 1:
        return [values[0]] * length
    if len(values) != length:
        raise StabilityError(f"schedule has {len(values)} values for {length} steps")
    return values


def gradient_noise_scale(gradient: torch.Tensor) -> float:
    """``||g||^2 / ||g||_1``: a cheap proxy for how noisy a gradient direction is.

    Used only for diagnostics: the ratio is large when a few coordinates dominate
    (a sign of instability) and close to 1 when the gradient is spread evenly.
    """
    gradient = gradient.detach().float()
    l2 = gradient.pow(2).sum().sqrt()
    l1 = gradient.abs().sum()
    if float(l1) == 0.0:
        return 0.0
    return float(l2.pow(2) / l1)


def parameter_norm_report(model: nn.Module) -> dict[str, float]:
    """Per-parameter L2 norms, for spotting a layer that has run away."""
    return {
        name: float(parameter.detach().float().norm())
        for name, parameter in model.named_parameters()
    }


def activation_scale(x: torch.Tensor) -> float:
    """Root-mean-square of an activation tensor, in fp32."""
    return float(x.detach().float().pow(2).mean().sqrt())


def softmax_saturation(logits: torch.Tensor) -> float:
    """Fraction of the probability mass sitting on the argmax.

    1.0 means the softmax has fully collapsed onto one token; 1/V for a flat
    distribution. z-loss exists to keep this below 1.
    """
    probs = torch.softmax(logits.detach().float(), dim=-1)
    return float(probs.max(dim=-1).values.mean())


def l2_normalise(tensor: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Divide by the L2 norm; used to compare *directions* rather than scales."""
    return tensor / tensor.norm().clamp_min(eps)


def cosine_between(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity of two tensors, flattened. 1.0 means identical direction."""
    if a.shape != b.shape:
        raise StabilityError("cosine_between needs equal shapes")
    flat_a = a.detach().reshape(-1).float()
    flat_b = b.detach().reshape(-1).float()
    denom = (flat_a.norm() * flat_b.norm()).clamp_min(1e-12)
    return float((flat_a * flat_b).sum() / denom)


def clip_scale_for_norm(norm: float, max_norm: float) -> float:
    """The multiplier global clipping would apply to a gradient of ``norm``."""
    if max_norm <= 0:
        raise StabilityError("max_norm must be positive")
    if norm <= 0:
        return 1.0
    return min(1.0, max_norm / norm)
