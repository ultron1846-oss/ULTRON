"""Parameter, memory and FLOP accounting for models too large to allocate here.

The question this module answers is the one that decides whether a model can exist at
all: *how many bytes and how many FLOPs does a configuration of this shape need?*
It answers it three ways, each checkable against the others:

* **Analytically** - :func:`parameter_breakdown` derives every parameter from the
  configuration with the same rules the modules use (SwiGLU rounds its width, GQA
  shrinks the K/V projections, a tied head is counted once).
* **By construction** - :func:`build_meta_model` instantiates the model on torch's
  ``meta`` device, which allocates shapes but no storage, and reports the parameter
  count torch itself believes. A disagreement with the analytic count is a bug in one
  of the two, and the tests require exact agreement.
* **By footprint** - :func:`training_footprint` adds the optimiser state, gradients and
  an explicitly-modelled activation allowance, so "does this fit in the machine" has an
  arithmetic answer instead of an opinion.

A multi-billion-parameter model can be *described* this way on a laptop. It cannot be
*optimised* on one, and :func:`feasibility` is the function that says so with numbers
rather than adjectives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .attention import SwiGLU
from .lm import LMConfig, UltronLM

__all__ = [
    "ScaleError",
    "Footprint",
    "ScalingPoint",
    "parameter_breakdown",
    "predicted_loss",
    "resolve_intermediate_size",
    "verify_parameter_count",
    "build_meta_model",
    "forward_flops_per_token",
    "training_flops",
    "chinchilla_tokens",
    "activation_bytes",
    "training_footprint",
    "available_memory_bytes",
    "feasibility",
    "fit_scaling_law",
    "preset",
    "PRESETS",
]


class ScaleError(ValueError):
    """A configuration cannot be costed."""


def resolve_intermediate_size(hidden_size: int, explicit: int | None = None) -> int:
    """The SwiGLU width the module will actually build, without building it on CPU.

    Constructing the module on the meta device borrows the rounding rule from the code
    that owns it, so this cannot drift from what training would allocate.
    """
    if explicit is not None:
        return explicit
    with torch.device("meta"):
        return SwiGLU(hidden_size).intermediate_size


def parameter_breakdown(config: LMConfig) -> dict[str, int]:
    """Exact parameter count per component, from the configuration alone."""
    hidden = config.hidden_size
    head_dim = hidden // config.num_heads
    intermediate = resolve_intermediate_size(hidden, config.intermediate_size)
    attention = (
        2 * hidden * hidden
        + 2 * hidden * config.num_kv_heads * head_dim
    )
    feed_forward = 3 * hidden * intermediate
    block_norms = 2 * hidden
    qk_norms = 2 * head_dim
    per_block = attention + feed_forward + block_norms + qk_norms
    embedding = config.vocab_size * hidden
    head = 0 if config.tied_embeddings else config.vocab_size * hidden
    total = embedding + head + config.num_layers * per_block + hidden
    return {
        "embedding": embedding,
        "head": head,
        "per_block": per_block,
        "attention": config.num_layers * attention,
        "feed_forward": config.num_layers * feed_forward,
        "norms": config.num_layers * block_norms + config.num_layers * qk_norms + hidden,
        "total": total,
    }


def build_meta_model(config: LMConfig) -> UltronLM:
    """Instantiate the model's shapes without allocating storage."""
    with torch.device("meta"):
        model = UltronLM(config)
    devices = {parameter.device.type for parameter in model.parameters()}
    if devices != {"meta"}:
        raise ScaleError(f"expected a meta-device model, got {sorted(devices)}")
    return model


def verify_parameter_count(config: LMConfig) -> tuple[int, int]:
    """Return ``(analytic, torch)``; the two must be equal, and the tests insist."""
    analytic = parameter_breakdown(config)["total"]
    actual = build_meta_model(config).parameter_count()
    return analytic, actual


@dataclass(frozen=True)
class Footprint:
    """Bytes a training run needs, by component, for one configuration."""

    weights: int
    gradients: int
    optimiser: int
    activations: int

    @property
    def total(self) -> int:
        return self.weights + self.gradients + self.optimiser + self.activations

    def as_dict(self) -> dict[str, int]:
        return {
            "weights": self.weights,
            "gradients": self.gradients,
            "optimiser": self.optimiser,
            "activations": self.activations,
            "total": self.total,
        }

    def gib(self) -> dict[str, float]:
        return {name: value / 2**30 for name, value in self.as_dict().items()}


def forward_flops_per_token(config: LMConfig) -> int:
    """Forward-pass FLOPs per token: the matrix multiplies plus the attention term.

    ``2 · N`` is the usual approximation for the dense matmuls. Attention adds two
    products per key per layer - ``QKᵀ`` and ``AV`` - over the context, which only
    dominates at long sequence lengths, so it is computed rather than ignored.
    """
    hidden = config.hidden_size
    head_dim = hidden // config.num_heads
    dense = 2 * parameter_breakdown(config)["total"]
    key_width = config.num_kv_heads * head_dim
    attention = 4 * config.num_layers * config.context * (hidden + key_width)
    return dense + attention


def training_flops(config: LMConfig, tokens: int, *, include_attention: bool = True) -> int:
    """Total training FLOPs for ``tokens`` tokens: ``6 · N · D`` plus attention."""
    if tokens <= 0:
        raise ScaleError("tokens must be positive")
    parameters = parameter_breakdown(config)["total"]
    core = 6 * parameters * tokens
    if not include_attention:
        return core
    return core + 3 * tokens * (forward_flops_per_token(config) - 2 * parameters)


def chinchilla_tokens(parameters: int, ratio: float = 20.0) -> int:
    """Compute-optimal token count: the ``~20 tokens per parameter`` rule of thumb."""
    if parameters <= 0:
        raise ScaleError("parameters must be positive")
    if ratio <= 0:
        raise ScaleError("ratio must be positive")
    return int(parameters * ratio)


def activation_bytes(
    config: LMConfig,
    batch_size: int,
    sequence: int,
    *,
    bytes_per_element: int = 2,
    checkpointing: bool = True,
    per_token_live: int = 10,
) -> int:
    """An explicit, conservative allowance for live activations.

    With activation checkpointing only layer boundaries stay alive, so the stored set is
    ``2 · batch · sequence · hidden`` values per layer boundary and a small number of
    buffers per token while a block runs. ``per_token_live`` is the number of
    hidden-sized buffers the block holds at once (Q, K, V, attention output, the two
    SwiGLU halves, the residual); it is stated rather than hidden so the estimate can be
    argued with.
    """
    if batch_size <= 0 or sequence <= 0:
        raise ScaleError("batch size and sequence must be positive")
    if bytes_per_element <= 0:
        raise ScaleError("bytes per element must be positive")
    hidden = config.hidden_size
    layers_alive = 2 if checkpointing else config.num_layers
    stored = batch_size * sequence * hidden * bytes_per_element * layers_alive
    live = batch_size * sequence * hidden * bytes_per_element * per_token_live
    return stored + live


def training_footprint(
    config: LMConfig,
    batch_size: int,
    sequence: int,
    *,
    weights_bytes: int = 2,
    master_bytes: int = 4,
    gradient_bytes: int = 2,
    moment_bytes: int = 4,
    checkpointing: bool = True,
) -> Footprint:
    """Bytes needed to train, in mixed precision by default.

    The default is the standard AMP layout: bf16 weights for the forward pass, an fp32
    master copy for the update, bf16 gradients and two moments kept in fp32's
    compressed form (``moment_bytes`` per moment). Setting every argument to 4 gives the
    plain fp32 layout, which is what :func:`parameter_breakdown` arithmetic predicts
    (16 bytes per parameter with AdamW's two moments).
    """
    parameters = parameter_breakdown(config)["total"]
    weights = parameters * weights_bytes
    gradients = parameters * gradient_bytes
    # In a plain fp32 run the weights *are* the master copy; counting a separate
    # master would claim 20 bytes per parameter where AdamW needs 16.
    optimiser = parameters * (max(0, master_bytes - weights_bytes) + 2 * moment_bytes)
    activations = activation_bytes(
        config, batch_size, sequence, bytes_per_element=weights_bytes,
        checkpointing=checkpointing,
    )
    return Footprint(weights=weights, gradients=gradients, optimiser=optimiser,
                     activations=activations)


def available_memory_bytes(path: str | Path = "/proc/meminfo") -> int:
    """Bytes the kernel says are available without swapping."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise ScaleError(f"cannot read memory information: {error}") from error
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            kilobytes = int(line.split()[1])
            return kilobytes * 1024
    raise ScaleError("MemAvailable is missing from the memory information")


def feasibility(
    config: LMConfig,
    batch_size: int,
    sequence: int,
    *,
    available_bytes: int | None = None,
    **footprint_kwargs,
) -> dict[str, float | str]:
    """Compare the training footprint with the memory the machine actually has."""
    footprint = training_footprint(config, batch_size, sequence, **footprint_kwargs)
    available = available_memory_bytes() if available_bytes is None else available_bytes
    if available <= 0:
        raise ScaleError("available memory must be positive")
    ratio = footprint.total / available
    if ratio <= 1.0:
        verdict = "fits"
    elif ratio <= 4.0:
        verdict = "does not fit; would need paging or a smaller batch"
    else:
        verdict = "does not fit by a wide margin; needs different hardware"
    return {
        "parameters": float(parameter_breakdown(config)["total"]),
        "required_bytes": float(footprint.total),
        "available_bytes": float(available),
        "ratio": ratio,
        "verdict": verdict,
    }


@dataclass(frozen=True)
class ScalingPoint:
    """One measured (parameters, training tokens, held-out loss) triple."""

    parameters: float
    tokens: float
    loss: float

    def __post_init__(self) -> None:
        if self.parameters <= 0 or self.tokens <= 0:
            raise ScaleError("parameters and tokens must be positive")
        if not math.isfinite(self.loss):
            raise ScaleError("loss must be finite")


def fit_scaling_law(points: list[ScalingPoint]) -> dict[str, float]:
    """Fit ``L = E + A · N^-α`` to measured points, by exhaustive α search.

    Three parameters, a handful of noisy points: the fit is descriptive, not
    predictive. It is reported with its residuals and R², and the caller is expected to
    say so wherever the numbers are quoted.
    """
    if len(points) < 3:
        raise ScaleError("a three-parameter fit needs at least three points")
    sizes = torch.tensor([point.parameters for point in points], dtype=torch.float64)
    losses = torch.tensor([point.loss for point in points], dtype=torch.float64)
    best: tuple[float, float, float, float] | None = None
    low, high = 0.02, 1.18
    for step in range(2001):
        alpha = low + step * ((high - low) / 2000)
        feature = sizes.pow(-alpha)
        design = torch.stack([torch.ones_like(feature), feature], dim=1)
        solution = torch.linalg.lstsq(design, losses.unsqueeze(1)).solution.squeeze(1)
        irreducible, coefficient = float(solution[0]), float(solution[1])
        prediction = irreducible + coefficient * feature
        residual = float(((losses - prediction) ** 2).sum())
        if best is None or residual < best[0]:
            best = (residual, irreducible, coefficient, alpha)
    assert best is not None
    residual, irreducible, coefficient, alpha = best
    prediction = irreducible + coefficient * sizes.pow(-alpha)
    total_variance = float(((losses - losses.mean()) ** 2).sum())
    r_squared = 1.0 - residual / total_variance if total_variance > 0 else 1.0
    if coefficient == 0.0:
        raise ScaleError("degenerate fit: the size term vanished")
    # An optimum sitting on the edge of the search range means the data did not
    # determine the exponent; extrapolating from such a fit is numerology.
    boundary = alpha <= low + 1e-3 or alpha >= high - 1e-3
    return {
        "at_search_boundary": 1.0 if boundary else 0.0,
        "irreducible_loss": irreducible,
        "coefficient": coefficient,
        "exponent": alpha,
        "r_squared": r_squared,
        "rms_residual": math.sqrt(residual / len(points)),
        "points": float(len(points)),
        "largest_parameters": float(sizes.max()),
        "predicted_at_largest": float(prediction.max()),
    }


def predicted_loss(fit: dict[str, float], parameters: float) -> float:
    """Evaluate a fitted law; extrapolation beyond the measured range is a guess."""
    if parameters <= 0:
        raise ScaleError("parameters must be positive")
    return fit["irreducible_loss"] + fit["coefficient"] * parameters ** (-fit["exponent"])


#: Reference configurations, matching the shapes modern small models use, so a report
#: can compare like with like instead of inventing a shape.
PRESETS: dict[str, LMConfig] = {
    "1b": LMConfig(vocab_size=32_000, hidden_size=2048, num_layers=24, num_heads=16,
                   num_kv_heads=4, context=2048),
    "3b": LMConfig(vocab_size=32_000, hidden_size=3072, num_layers=26, num_heads=24,
                   num_kv_heads=8, context=2048),
    "7b": LMConfig(vocab_size=32_000, hidden_size=4096, num_layers=32, num_heads=32,
                   num_kv_heads=8, context=2048),
}


def preset(name: str) -> LMConfig:
    if name not in PRESETS:
        raise ScaleError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]
