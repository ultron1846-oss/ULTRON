"""What each rung of the ladder costs, measured on the machine that has to run it.

Scaling practice compares models at equal compute. This machine cannot do that above about
ten million parameters - a 63.7M model is roughly 11 hours an epoch on two cores - so the
honest version of the exercise is:

* **cost is measured exactly** at every rung: parameters, seconds a training step, tokens a
  second in inference, and bytes of state;
* **accuracy is measured only where a fixed budget is affordable**, and the rung where it is
  not says so instead of reporting an under-trained number as a result.

The rungs are built from the same vocabulary and context as the task, so a comparison between
them is a comparison between sizes and nothing else.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from .lm import LMConfig, UltronLM, estimate_parameters

__all__ = [
    "RungError",
    "Rung",
    "RUNGS",
    "build_model",
    "ceiling",
    "measure_step",
    "measure_inference",
    "measure_rung",
    "parameters",
    "rung_from_preset",
    "state_bytes",
]


class RungError(ValueError):
    """A rung was described in a way that cannot be built or measured."""


@dataclass(frozen=True)
class Rung:
    """One point on the ladder: a name, and the shape that produces it."""

    name: str
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int = 1

    def config(self, vocab_size: int, context: int) -> LMConfig:
        if self.hidden_size % self.num_heads:
            raise RungError(f"{self.name}: hidden size must divide by the head count")
        return LMConfig(vocab_size=vocab_size, context=context,
                        hidden_size=self.hidden_size, num_layers=self.num_layers,
                        num_heads=self.num_heads, num_kv_heads=self.num_kv_heads)


#: Three rungs around the model this repository actually trains. The 796k rung is the
#: checkpoint every other generation measures; the larger two keep the task's vocabulary and
#: context so the comparison is about size.
RUNGS: tuple[Rung, ...] = (
    Rung("796k", hidden_size=128, num_layers=4, num_heads=4),
    Rung("5.7M", hidden_size=256, num_layers=8, num_heads=4),
    Rung("27.7M", hidden_size=512, num_layers=10, num_heads=8),
)


def build_model(rung: Rung, vocab_size: int = 320, context: int = 48,
                seed: int = 0) -> UltronLM:
    model = UltronLM(rung.config(vocab_size, context), seed=seed)
    model.train()
    return model


def measure_step(model: UltronLM, batch_size: int = 4, context: int = 48,
                 steps: int = 12) -> float:
    """Seconds per training step: forward, backward and the optimiser, at a fixed shape.

    ``steps`` includes two warm-up steps that are timed and thrown away, because the first
    step on this machine is dominated by allocation and would otherwise be quoted as the
    steady state.
    """
    if batch_size < 1 or steps < 3:
        raise RungError("need a positive batch and at least three steps to warm up")
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens = torch.randint(0, model.config.vocab_size, (batch_size, context))
    for index in range(steps):
        if index == 2:
            started = time.perf_counter()
        _, loss = model(tokens, targets=tokens)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    return (time.perf_counter() - started) / (steps - 2)


def measure_inference(model: UltronLM, context: int = 48, steps: int = 8) -> float:
    """Tokens a second for a single-token decode step at this rung.

    Half the context is prefilled and the rest decoded one token at a time, which is the
    shape a chat model actually runs in. Decoding past the context raises in the cache, so
    the loop is bounded by the room left rather than by ``steps`` alone.
    """
    model.eval()
    caches = model.stack.new_caches(batch_size=1, max_sequence_length=model.config.context)
    prefill = max(1, context // 2)
    ids = torch.randint(0, model.config.vocab_size, (1, prefill))
    with torch.no_grad():
        model.forward(ids, caches=caches, positions=torch.arange(prefill))
        step = torch.tensor([[1]])
        for index in range(min(steps, model.config.context - prefill - 1)):
            if index == 2:
                started = time.perf_counter()
            model.forward(step, caches=caches,
                          positions=torch.tensor([caches[0].length]))
    decoded = min(steps, model.config.context - prefill - 1)
    if decoded <= 2:
        raise RungError("context too short to time a decode step")
    return (decoded - 2) / (time.perf_counter() - started)


def state_bytes(model: UltronLM) -> dict[str, int]:
    """Weights, gradients and optimiser state, which is what actually has to fit in RAM."""
    weights = sum(parameter.numel() * parameter.element_size()
                  for parameter in model.parameters())
    gradients = sum(parameter.numel() * parameter.element_size()
                    for parameter in model.parameters() if parameter.requires_grad)
    # AdamW keeps two accumulators per parameter, in the parameter's dtype.
    optimiser = 2 * gradients
    return {"weights": weights, "gradients": gradients, "optimiser": optimiser,
            "training_total": weights + gradients + optimiser}


def parameters(rung: Rung, vocab_size: int = 320, context: int = 48) -> int:
    return int(estimate_parameters(rung.config(vocab_size, context))["unique"])


def measure_rung(rung: Rung, vocab_size: int = 320, context: int = 48,
                 batch_size: int = 4, steps: int = 12,
                 on_progress: Callable[[str], None] | None = None) -> dict[str, object]:
    """Everything that can be measured without training to convergence."""
    model = build_model(rung, vocab_size, context)
    report = {
        "name": rung.name,
        "hidden_size": rung.hidden_size,
        "num_layers": rung.num_layers,
        "parameters": int(estimate_parameters(model.config)["unique"]),
        "step_seconds": round(measure_step(model, batch_size, context, steps), 3),
        "inference_tokens_per_second": round(measure_inference(model, context), 1),
        **{f"bytes_{key}": value for key, value in state_bytes(model).items()},
    }
    report["training_tokens_per_second"] = round(batch_size * context / report["step_seconds"], 1)
    if on_progress:
        on_progress(f"{rung.name}: {report['parameters']:,} parameters, "
                    f"{report['step_seconds']:.3f}s/step")
    return report


def rung_from_preset(path: str | Path) -> Rung:
    """Read a rung out of one of the repository's presets.

    Presets nest the model under ``model`` and carry a schema version; building an
    :class:`LMConfig` from the file directly fails, which is the sort of thing that is only
    discovered on the machine that tries it.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    model = payload.get("model", payload)
    try:
        return Rung(
            name=Path(path).stem,
            hidden_size=int(model["hidden_size"]),
            num_layers=int(model["num_layers"]),
            num_heads=int(model["num_heads"]),
            num_kv_heads=int(model.get("num_kv_heads", model["num_heads"])),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RungError(f"{path}: not a preset this build understands") from error


def ceiling(rows: list[dict[str, object]], seconds: float,
            bytes_available: int) -> dict[str, object]:
    """The largest measured rung that finishes ``steps`` worth of work in the given budget.

    Both limits are reported, because they fail differently: a rung can fit in memory and
    still be too slow to train, and the answer to "can we train this here" is whichever
    limit binds first.
    """
    if seconds <= 0 or bytes_available <= 0:
        raise RungError("a budget must be positive")
    fits = [row for row in rows if int(row["bytes_training_total"]) <= bytes_available]
    affordable = [row for row in fits if float(row["step_seconds"]) <= seconds]
    largest_fits = max(fits, key=lambda row: int(row["parameters"])) if fits else None
    largest_affordable = (max(affordable, key=lambda row: int(row["parameters"]))
                          if affordable else None)
    return {
        "memory_ceiling_parameters": int(largest_fits["parameters"]) if largest_fits else 0,
        "time_ceiling_parameters": int(largest_affordable["parameters"]) if largest_affordable else 0,
        "binding_limit": ("memory" if largest_fits is None else
                          "time" if largest_affordable is None else
                          "time" if (largest_affordable["parameters"] < largest_fits["parameters"])
                          else "memory"),
        "unaffordable": [row["name"] for row in rows if row not in affordable],
    }
