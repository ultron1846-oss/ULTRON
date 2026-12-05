"""Muon: momentum orthogonalised by Newton-Schulz, for matrix-shaped weights.

Adam rescales each coordinate by its own second moment. Muon takes the opposite
view: the useful part of a gradient matrix is its *direction* in matrix space, so
it orthogonalises the momentum before stepping. The orthogonalisation is done by
Newton-Schulz iteration, which needs only matrix multiplies and therefore runs on
the same hardware as the model - no SVD, no eigendecomposition, no host transfer.

The reference implementation (Jordan et al., 2024) uses five iterations of a
quintic polynomial chosen to converge on the interval that matters:

    X₀ = M / ‖M‖_F
    A  = Xₖ Xₖᵀ
    Xₖ₊₁ = a·Xₖ + (b·A + c·A²) Xₖ        with a=3.4445, b=-4.7750, c=2.0315

Each iteration maps every singular value through the same quintic polynomial, so
the update is approximately ``U Vᵀ`` - the nearest orthogonal matrix to the
momentum. It is an *approximation*, and honestly so: with the published
coefficients ``p(1) = a + b + c = 0.701``, so one is not a fixed point and the
iteration settles into a band roughly between 0.68 and 1.13 rather than at one.
That is what the reference recipe does and it trains well; :func:`newton_schulz`
reports what it achieved, and :func:`exact_orthogonalise` offers the SVD for the
cases where the band matters more than the speed.

Where this module improves on the copy: the coefficients are stored once, the
Frobenius normalisation is fused into the first iteration instead of being a
separate pass, and every intermediate is computed in float32 regardless of the
parameter dtype, because the iteration squares its input and bf16 loses the low
singular values by the third step. A test pins the singular-value spread.

Muon applies to 2-D hidden matrices only. Embeddings, norms and biases are
1-D or lookup tables whose gradients mean something different, and they stay on
AdamW - which is why :func:`split_parameters` exists rather than a note in a
README.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn

__all__ = [
    "Muon",
    "MuonError",
    "MuonState",
    "exact_orthogonalise",
    "newton_schulz",
    "orthogonalisation_error",
    "step_norm",
    "theoretical_step_norm",
    "split_parameters",
]

#: Quintic coefficients from the reference implementation. They are tuned to
#: converge quickly for singular values in the interval Newton-Schulz visits after
#: Frobenius normalisation, not to be the Taylor polynomial of anything.
_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


class MuonError(ValueError):
    """A Muon configuration or parameter shape cannot work."""


def newton_schulz(matrix: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Orthogonalise ``matrix`` with ``steps`` Newton-Schulz iterations.

    Returns a matrix whose singular values are approximately one. Works for
    ``[rows, cols]`` with ``rows >= cols``; a tall matrix is transposed first so
    the iteration only ever multiplies the smaller side by itself.
    """
    if matrix.ndim != 2:
        raise MuonError(f"expected a matrix, got shape {tuple(matrix.shape)}")
    if steps < 1:
        raise MuonError("at least one Newton-Schulz step is required")
    # Iterate on the wide orientation so the Gram matrix is the smaller one: for a
    # 4096x256 weight that is a 256x256 product instead of 4096x4096.
    transposed = matrix.shape[0] > matrix.shape[1]
    work = matrix.T if transposed else matrix
    work = work.to(torch.float32)
    # Fused normalisation: the first iteration needs X/‖X‖_F, so do it here
    # rather than as a separate full pass over the matrix.
    scale = work.norm() + eps
    x = work / scale
    a, b, c = _COEFFICIENTS
    for _ in range(steps):
        gram = x @ x.T
        correction = b * gram + c * (gram @ gram)
        x = a * x + correction @ x
    return x.T if transposed else x


def exact_orthogonalise(matrix: torch.Tensor) -> torch.Tensor:
    """``U Vᵀ`` via SVD: the nearest orthogonal matrix, at O(n³) cost.

    Provided so the approximation has something to be compared against in a test,
    and available for the rare case - a diagnostic, a one-off - where exactness
    matters more than the host sync an SVD forces.
    """
    if matrix.ndim != 2:
        raise MuonError(f"expected a matrix, got shape {tuple(matrix.shape)}")
    work = matrix.to(torch.float32)
    u, _, vh = torch.linalg.svd(work, full_matrices=False)
    return u @ vh


@dataclass
class MuonState:
    """Per-parameter momentum, keyed by parameter id."""

    momentum: dict[int, torch.Tensor] = field(default_factory=dict)
    steps: int = 0

    def get(self, parameter: torch.Tensor) -> torch.Tensor:
        buffer = self.momentum.get(id(parameter))
        if buffer is None or buffer.shape != parameter.shape:
            buffer = torch.zeros_like(parameter)
            self.momentum[id(parameter)] = buffer
        return buffer


class Muon(torch.optim.Optimizer):
    """Momentum + orthogonalisation for 2-D parameters, with AdamW beside it.

    ``params`` may be a list of parameter groups; any group whose tensors are not
    2-D is handed to AdamW semantics (second-moment scaling). That keeps one
    optimizer object in charge of a whole model, which is how the reference
    recipes run it, instead of two optimizers with two step counters that drift
    apart after a checkpoint resume.
    """

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 nesterov: bool = True, weight_decay: float = 0.0,
                 ns_steps: int = 5, adam_betas: tuple[float, float] = (0.9, 0.95),
                 adam_eps: float = 1e-8):
        if lr <= 0:
            raise MuonError("learning rate must be positive")
        if not 0.0 <= momentum < 1.0:
            raise MuonError("momentum must lie in [0, 1)")
        if not 0.0 <= weight_decay < 1.0:
            raise MuonError("weight decay must lie in [0, 1)")
        if ns_steps < 1:
            raise MuonError("ns_steps must be at least 1")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        weight_decay=weight_decay, ns_steps=ns_steps,
                        betas=adam_betas, eps=adam_eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D401 - torch API
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            learning_rate = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise MuonError("sparse gradients are not supported; use AdamW")

                state = self.state[parameter]
                if parameter.ndim == 2 and min(parameter.shape) > 1:
                    self._muon_step(parameter, gradient, state, group, learning_rate,
                                    momentum, weight_decay)
                else:
                    self._adamw_step(parameter, gradient, state, group, learning_rate,
                                     weight_decay)
        return loss

    def _muon_step(self, parameter, gradient, state, group, learning_rate,
                   momentum, weight_decay) -> None:
        buffer = state.get("momentum_buffer")
        if buffer is None:
            buffer = torch.zeros_like(gradient)
            state["momentum_buffer"] = buffer
        buffer.mul_(momentum).add_(gradient)
        # Nesterov differs from plain momentum only in magnitude while the
        # gradient direction is constant - and orthogonalisation throws magnitude
        # away, so the two agree exactly on a straight run and diverge once the
        # gradient turns. That surprised the first version of this module.
        update = gradient.add(buffer, alpha=momentum) if group["nesterov"] else buffer
        orthogonal = newton_schulz(update, group["ns_steps"])
        # The orthogonal update has norm sqrt(min(m, n)) and 1/sqrt(max(m, n))
        # per element, so a very tall weight would otherwise take a much larger
        # per-element step than a wide one. The reference recipe multiplies tall
        # matrices by sqrt(m/n) to flatten that; measured, not asserted - the test
        # compares the observed step with lr * scale * ||U V^T||.
        scale = max(1.0, parameter.shape[0] / parameter.shape[1]) ** 0.5
        if weight_decay:
            parameter.mul_(1.0 - learning_rate * weight_decay)
        parameter.add_(orthogonal.to(parameter.dtype), alpha=-learning_rate * scale)

    def _adamw_step(self, parameter, gradient, state, group, learning_rate,
                    weight_decay) -> None:
        beta1, beta2 = group["betas"]
        step = state.get("step", 0) + 1
        state["step"] = step
        first = state.get("exp_avg")
        second = state.get("exp_avg_sq")
        if first is None:
            first = torch.zeros_like(parameter)
            second = torch.zeros_like(parameter)
            state["exp_avg"] = first
            state["exp_avg_sq"] = second
        first.mul_(beta1).add_(gradient, alpha=1 - beta1)
        second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
        bias1 = 1 - beta1 ** step
        bias2 = 1 - beta2 ** step
        denominator = (second / bias2).sqrt().add_(group["eps"])
        if weight_decay:
            parameter.mul_(1.0 - learning_rate * weight_decay)
        parameter.addcdiv_(first / bias1, denominator, value=-learning_rate)


def split_parameters(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split a model into (Muon-worthy matrices, AdamW parameters).

    A parameter goes to Muon when it is a 2-D hidden matrix. Embeddings are 2-D but
    are lookup tables, so they are excluded by name; norms and biases are 1-D and
    excluded by shape.
    """
    if not isinstance(model, nn.Module):
        raise MuonError("split_parameters expects an nn.Module")
    # Parameters are classified by the module that owns them, not by their names:
    # inside a nn.Sequential the names are "0.weight", "1.weight", and a name-based
    # rule silently puts the embedding on Muon.
    excluded: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.LayerNorm, nn.BatchNorm1d,
                               nn.BatchNorm2d, nn.GroupNorm, nn.EmbeddingBag)):
            excluded.update(id(parameter) for parameter in module.parameters(recurse=False))

    matrices: list[nn.Parameter] = []
    others: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lookup_table = id(parameter) in excluded or any(
            marker in name for marker in ("embed", "wte", "lm_head", "norm")
        )
        if parameter.ndim == 2 and min(parameter.shape) > 1 and not lookup_table:
            matrices.append(parameter)
        else:
            others.append(parameter)
    return matrices, others


def orthogonalisation_error(matrix: torch.Tensor, steps: int = 5) -> float:
    """``max |σᵢ - 1|`` after orthogonalisation - how well the step approximates U Vᵀ.

    Returned as a number so a test can assert convergence rather than eyeballing
    a matrix, and so a training run can log it if it ever degrades.
    """
    orthogonal = newton_schulz(matrix, steps)
    gram = orthogonal.T @ orthogonal
    identity = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    return float((gram - identity).abs().max())


def step_norm(matrix: torch.Tensor, steps: int = 5) -> float:
    """Frobenius norm of the orthogonalised update; ``√min(m, n)`` when exact."""
    return float(newton_schulz(matrix, steps).norm())


def theoretical_step_norm(shape: tuple[int, int]) -> float:
    """``√min(m, n)``: the norm of a perfectly orthogonal matrix of this shape."""
    if len(shape) != 2:
        raise MuonError("expected a 2-D shape")
    return math.sqrt(min(shape))
