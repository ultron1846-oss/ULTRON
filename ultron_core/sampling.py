"""Turn next-token logits into one decision, with the policy written down.

Greedy decoding is the safest default for a small model: it is deterministic and
it never invents a token the model did not rank first. It is also the reason a
model can only give one answer to a question it is unsure about, and why a
single bad ranking becomes a single bad answer with no way to notice.

This module adds the missing half of that story:

* temperature, top-k and nucleus (top-p) truncation, so several *different*
  completions can be drawn from the same model;
* a seeded generator, so a sampled run is reproducible and an evaluation can be
  replayed instead of eyeballed;
* the probability vector and its entropy, so "how sure was it" is a number that
  a caller can record rather than a feeling.

Everything here is pure tensor policy: it never touches a model, never mutates
the logits it is given, and never widens a distribution silently. Filters that
would remove every candidate are applied so that the single best token survives.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class SamplingParams:
    """A decoding policy.

    ``temperature == 0`` means greedy: the highest-logit token is taken and every
    other field is ignored, because a zero temperature is the limit in which all
    mass sits on the argmax.

    ``top_k == 0`` disables the top-k filter. ``top_p == 1.0`` disables nucleus
    truncation. Both are applied after temperature, in that order.
    """

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise TypeError("temperature must be a number")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("temperature must be finite and non-negative")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise TypeError("top_k must be an integer")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative (0 disables the filter)")
        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)):
            raise TypeError("top_p must be a number")
        if not math.isfinite(self.top_p) or not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be finite and in [0, 1]")
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise TypeError("seed must be an integer or None")
            if self.seed < 0:
                raise ValueError("seed must be non-negative")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0

    def describe(self) -> dict:
        return {
            "temperature": float(self.temperature),
            "top_k": int(self.top_k),
            "top_p": float(self.top_p),
            "seed": self.seed,
            "mode": "greedy" if self.greedy else "sample",
        }


def _as_flat_logits(logits: torch.Tensor) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.ndim == 2 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim != 1:
        raise ValueError("logits must be one-dimensional (or [1, vocabulary])")
    if logits.numel() == 0:
        raise ValueError("logits must not be empty")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must be finite before sampling")
    return logits


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Keep the ``top_k`` largest logits, mask the rest to ``-inf``."""
    if top_k <= 0 or top_k >= logits.numel():
        return logits
    threshold = torch.topk(logits, top_k).values[-1]
    return torch.where(logits >= threshold, logits, logits.new_full((), -math.inf))


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus truncation: keep the shortest descending prefix reaching ``top_p``.

    The prefix always keeps at least one token, so ``top_p=0.0`` degenerates to
    greedy rather than to an empty distribution.
    """
    if top_p >= 1.0:
        return logits
    ordered, order = torch.sort(logits, descending=True)
    cumulative = torch.softmax(ordered, dim=-1).cumsum(dim=-1)
    # Running probability mass below top_p keeps a token; the first token to
    # reach top_p is kept as well, and everything after it is removed.
    keep_sorted = cumulative <= top_p
    keep_sorted[0] = True
    keep = torch.zeros_like(keep_sorted)
    keep[order[keep_sorted]] = True
    return torch.where(keep, logits, logits.new_full((), -math.inf))


def probabilities(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Return the normalised next-token distribution implied by ``params``."""
    flat = _as_flat_logits(logits)
    if params.greedy:
        result = torch.zeros_like(flat, dtype=torch.float32)
        result[torch.argmax(flat)] = 1.0
        return result
    scaled = flat.to(torch.float32) / params.temperature
    filtered = apply_top_p(apply_top_k(scaled, params.top_k), params.top_p)
    return torch.softmax(filtered, dim=-1)


def entropy(probs: torch.Tensor) -> float:
    """Shannon entropy in nats of a probability vector (0.0 = certain)."""
    if not isinstance(probs, torch.Tensor) or probs.ndim != 1:
        raise ValueError("probs must be a one-dimensional tensor")
    if not torch.isfinite(probs).all() or bool((probs < 0).any()):
        raise ValueError("probs must be finite and non-negative")
    total = float(probs.sum())
    if abs(total - 1.0) > 1e-4:
        raise ValueError("probs must sum to 1")
    positive = probs[probs > 0]
    return float(-(positive * positive.log()).sum())


class Sampler:
    """Stateful decoder policy: one instance per generation, in draw order.

    A seeded sampler produces the same token sequence for the same logits every
    time. An unseeded one never claims reproducibility.
    """

    def __init__(self, params: SamplingParams | None = None):
        self.params = params if params is not None else SamplingParams()
        if not isinstance(self.params, SamplingParams):
            raise TypeError("params must be a SamplingParams instance")
        self.draws = 0
        self._generator: torch.Generator | None = None
        self._generator_device: str | None = None

    def _generator_for(self, device: torch.device) -> torch.Generator:
        device_type = device.type
        if self._generator is None or self._generator_device != device_type:
            self._generator = torch.Generator(device=device_type)
            if self.params.seed is not None:
                self._generator.manual_seed(self.params.seed)
            self._generator_device = device_type
        return self._generator

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return probabilities(logits, self.params)

    def next_token(self, logits: torch.Tensor) -> int:
        flat = _as_flat_logits(logits)
        if self.params.greedy:
            self.draws += 1
            return int(torch.argmax(flat).item())
        probs = probabilities(flat, self.params)
        generator = self._generator_for(flat.device)
        self.draws += 1
        return int(torch.multinomial(probs, 1, generator=generator).item())

    def describe(self) -> dict:
        return {
            "policy": self.params.describe(),
            "draws": self.draws,
            "reproducible": self.params.greedy or self.params.seed is not None,
        }
