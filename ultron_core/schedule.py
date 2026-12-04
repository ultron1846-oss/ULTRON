"""Learning-rate schedules that can be stated, plotted and replayed.

The trainer has always accepted an `lr_scheduler` object, but nothing in this
repository ever created one: every run so far used a constant learning rate for
its whole duration. On a shared mixture-of-experts backbone that is the worst of
both worlds - the first steps take too large a bite, and the last steps cannot
settle, because the rate that found the basin is not the rate that stays in it.

This module supplies the two shapes that actually matter at this scale:

* a **warmup**, because router and memory parameters start from random
  projections and a full-size first step is the fastest way to a dead expert;
* a **cosine decay** to a small floor, because the tail of a run is where the
  model should be consolidating, not exploring.

Everything here is a pure function of the step index plus a thin factory around
`torch.optim.lr_scheduler.LambdaLR`. The multiplier is computed here rather than
inside PyTorch so it can be tested without an optimizer, plotted, and compared
against a run's recorded learning rates after the fact.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class LRSchedule:
    """Warmup followed by cosine decay to ``min_ratio`` of the base rate.

    ``warmup_steps == 0`` means no warmup: the schedule starts at full rate.
    ``total_steps`` is the point where the multiplier reaches ``min_ratio`` for
    good; a run that continues past it stays there rather than continuing to
    decay toward zero.
    """

    warmup_steps: int = 0
    total_steps: int = 1000
    min_ratio: float = 0.1

    def __post_init__(self) -> None:
        for name in ("warmup_steps", "total_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.total_steps < 1:
            raise ValueError("total_steps must be at least 1")
        if self.warmup_steps > self.total_steps:
            raise ValueError("warmup_steps must not exceed total_steps")
        if isinstance(self.min_ratio, bool) or not isinstance(self.min_ratio, (int, float)):
            raise TypeError("min_ratio must be a number")
        if not math.isfinite(self.min_ratio) or not 0.0 <= self.min_ratio <= 1.0:
            raise ValueError("min_ratio must be finite and in [0, 1]")

    def multiplier(self, step: int) -> float:
        """Return the fraction of the base learning rate used at ``step``.

        Step 0 is the first optimizer step, matching the trainer's counter. With
        warmup, step 0 uses ``1 / warmup_steps`` of the base rate rather than
        zero, because a zero-rate step still costs a full forward and backward
        while updating nothing.

        The warmup is deliberately *not* clamped to ``min_ratio``: the floor
        describes where decay settles, and applying it here would flatten the
        first ``min_ratio * warmup_steps`` steps into a constant, which is not a
        warmup at all.
        """
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("step must be an integer")
        if step < 0:
            raise ValueError("step must be non-negative")
        if self.warmup_steps and step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        if step >= self.total_steps:
            return self.min_ratio
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        return self.min_ratio + (1.0 - self.min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def describe(self) -> dict:
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_ratio": float(self.min_ratio),
            "multiplier_at_start": self.multiplier(0),
            "multiplier_at_end": self.multiplier(self.total_steps),
        }


def make_scheduler(optimizer, schedule: LRSchedule):
    """Wrap an optimizer in a ``LambdaLR`` that follows ``schedule``.

    The returned object is the standard PyTorch scheduler, so the training
    controller's existing resume path restores it unchanged: a run that resumes
    at step *n* continues on the same curve rather than restarting the warmup.
    """
    if not isinstance(schedule, LRSchedule):
        raise TypeError("schedule must be an LRSchedule")
    if not hasattr(optimizer, "param_groups"):
        raise TypeError("optimizer must expose param_groups")
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule.multiplier)


def learning_rate_at(base_rate: float, schedule: LRSchedule, step: int) -> float:
    """Convenience: the absolute learning rate the schedule implies at ``step``."""
    if isinstance(base_rate, bool) or not isinstance(base_rate, (int, float)):
        raise TypeError("base_rate must be a number")
    if not math.isfinite(base_rate) or base_rate <= 0:
        raise ValueError("base_rate must be finite and positive")
    return float(base_rate) * schedule.multiplier(step)
