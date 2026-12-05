"""The training loop: Muon on the matrices, AdamW on everything else, one schedule.

A training loop is where a model library becomes a model. Everything it needs is
already in this package - the block, the optimiser, the stabilisers - and the things
that can go wrong here are procedural:

* **Learning-rate schedule applied to every group.** Two optimisers with two
  schedules drift apart; a warmup that reaches the embedding but not the matrices
  leaves half the model at full rate on step one.
* **Clipping before the step, not after.** A clip applied after the parameters move
  has clipped nothing.
* **Checkpoint that restores the optimiser.** Saving weights only means a resumed run
  restarts with zero momentum, which shows up as a loss spike exactly at the resume.
* **Loss spikes skipped, not obeyed.** One bad batch can wreck a step; the guard
  from :mod:`ultron_core.training_stability` makes that step a no-op.

The loop records one row per logging interval: step, loss, learning rate, gradient
norm, tokens seen and tokens per second. That is the smallest set that can be plotted
into a loss curve and audited afterwards.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from .data_pipeline import DataError, TokenWindows
from .lm import LMConfig, UltronLM
from .muon import Muon, split_parameters
from .training_stability import (
    GradientClipper,
    LossSpikeGuard,
    total_grad_norm,
    warmup_cosine,
)

__all__ = [
    "TrainError",
    "TrainConfig",
    "TrainRecord",
    "TrainHistory",
    "Trainer",
    "bits_per_token_from_loss",
    "check_finite_model",
    "loss_improvement",
    "windows_from_tokens",
]


class TrainError(ValueError):
    """A training configuration or checkpoint cannot be honoured."""


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for one pretraining run."""

    steps: int = 200
    batch_size: int = 8
    learning_rate: float = 3e-3
    muon_learning_rate: float | None = None
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    log_every: int = 10
    eval_every: int = 50
    eval_batches: int = 4
    skip_spikes: bool = False
    spike_factor: float = 2.0
    seed: int = 0
    threads: int = 0

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise TrainError("steps must be at least 1")
        if self.batch_size < 1:
            raise TrainError("batch_size must be at least 1")
        if self.learning_rate <= 0:
            raise TrainError("learning_rate must be positive")
        if self.muon_learning_rate is not None and self.muon_learning_rate <= 0:
            raise TrainError("muon_learning_rate must be positive")
        if self.warmup_steps < 0 or self.warmup_steps > self.steps:
            raise TrainError("warmup_steps must lie in [0, steps]")
        if not 0.0 <= self.min_lr_ratio < 1.0:
            raise TrainError("min_lr_ratio must lie in [0, 1)")
        if self.grad_clip <= 0:
            raise TrainError("grad_clip must be positive")
        if self.log_every < 1 or self.eval_every < 1:
            raise TrainError("logging intervals must be positive")
        if self.eval_batches < 1:
            raise TrainError("eval_batches must be positive")
        if self.spike_factor <= 1.0:
            raise TrainError("spike_factor must exceed 1")
        if self.threads < 0:
            raise TrainError("threads cannot be negative")


@dataclass
class TrainRecord:
    """One logged interval."""

    step: int
    loss: float
    learning_rate: float
    grad_norm: float
    tokens: int
    elapsed: float
    skipped: int = 0

    @property
    def tokens_per_second(self) -> float:
        return 0.0 if self.elapsed <= 0 else self.tokens / self.elapsed


@dataclass
class TrainHistory:
    """Every recorded interval, plus the summary a report quotes."""

    records: list[TrainRecord] = field(default_factory=list)
    evaluations: list[tuple[int, float]] = field(default_factory=list)
    skipped_steps: int = 0

    def add(self, record: TrainRecord) -> None:
        self.records.append(record)

    @property
    def first_loss(self) -> float:
        return self.records[0].loss if self.records else 0.0

    @property
    def last_loss(self) -> float:
        return self.records[-1].loss if self.records else 0.0

    @property
    def best_loss(self) -> float:
        return min((record.loss for record in self.records), default=0.0)

    @property
    def tokens(self) -> int:
        return sum(record.tokens for record in self.records)

    @property
    def elapsed(self) -> float:
        return sum(record.elapsed for record in self.records)

    @property
    def tokens_per_second(self) -> float:
        return 0.0 if self.elapsed <= 0 else self.tokens / self.elapsed

    def summary(self) -> dict[str, float]:
        return {
            "records": float(len(self.records)),
            "first_loss": self.first_loss,
            "last_loss": self.last_loss,
            "best_loss": self.best_loss,
            "skipped_steps": float(self.skipped_steps),
            "tokens": float(self.tokens),
            "elapsed": self.elapsed,
            "tokens_per_second": 0.0 if self.elapsed <= 0 else self.tokens / self.elapsed,
            "final_eval_loss": self.evaluations[-1][1] if self.evaluations else 0.0,
        }


class Trainer:
    """Owns the optimisers, the schedule, the guard and the checkpoint."""

    def __init__(
        self,
        model: UltronLM,
        config: TrainConfig,
        train_windows: TokenWindows,
        validation_windows: TokenWindows | None = None,
    ):
        if not isinstance(model, UltronLM):
            raise TrainError("Trainer expects an UltronLM")
        if len(train_windows) == 0:
            raise TrainError("training needs at least one window")
        self.model = model
        self.config = config
        self.train_windows = train_windows
        self.validation_windows = validation_windows
        if config.threads:
            torch.set_num_threads(config.threads)
        torch.manual_seed(config.seed)
        self.history = TrainHistory()
        self.clipper = GradientClipper(max_norm=config.grad_clip, history_size=64)
        self.guard = LossSpikeGuard(factor=config.spike_factor, min_history=3) if config.skip_spikes else None

        matrices, others = split_parameters(model)
        if not matrices:
            raise TrainError("no matrix parameters found for Muon")
        self.muon = Muon(matrices, lr=config.muon_learning_rate or config.learning_rate,
                         weight_decay=config.weight_decay)
        self.adamw = torch.optim.AdamW(
            others, lr=config.learning_rate, weight_decay=config.weight_decay,
            betas=(0.9, 0.95), eps=1e-8,
        )
        self.step_count = 0

    # -- schedule --------------------------------------------------------------

    @property
    def base_rates(self) -> tuple[float, float]:
        return (
            self.config.muon_learning_rate or self.config.learning_rate,
            self.config.learning_rate,
        )

    def learning_rates(self, step: int) -> tuple[float, float]:
        """Muon and AdamW rates at ``step``; one schedule drives both."""
        muon_base, adamw_base = self.base_rates
        schedule = warmup_cosine(
            step, self.config.warmup_steps, self.config.steps,
            peak=1.0, min_ratio=self.config.min_lr_ratio,
        )
        return muon_base * schedule, adamw_base * schedule

    def _apply_schedule(self, step: int) -> float:
        muon_lr, adamw_lr = self.learning_rates(step)
        for group in self.muon.param_groups:
            group["lr"] = muon_lr
        for group in self.adamw.param_groups:
            group["lr"] = adamw_lr
        return adamw_lr

    # -- one step --------------------------------------------------------------

    def train_step(self, inputs: torch.Tensor, targets: torch.Tensor) -> tuple[float, float, bool]:
        """Run one optimisation step; return ``(loss, grad_norm, skipped)``."""
        self._apply_schedule(self.step_count)
        self.model.train()
        _, loss = self.model(inputs, targets)
        if loss is None or not torch.isfinite(loss):
            raise TrainError("the loss became non-finite")
        loss_value = float(loss.detach())
        skip = bool(self.guard is not None and self.guard.observe(loss_value))
        self.muon.zero_grad(set_to_none=True)
        self.adamw.zero_grad(set_to_none=True)
        loss.backward()
        norm = float(total_grad_norm(self.model.parameters()))
        if skip:
            # The guard only ever sees the loss, so a skipped step still has to
            # clear the gradients it accumulated.
            self.muon.zero_grad(set_to_none=True)
            self.adamw.zero_grad(set_to_none=True)
            self.history.skipped_steps += 1
            self.step_count += 1
            return loss_value, norm, True
        self.clipper.clip(self.model.parameters())
        self.muon.step()
        self.adamw.step()
        self.step_count += 1
        return loss_value, norm, False

    # -- evaluation ------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> float:
        """Mean loss over ``eval_batches`` validation batches."""
        windows = self.validation_windows or self.train_windows
        self.model.eval()
        losses = []
        for index, (inputs, targets) in enumerate(
            windows.batches(self.config.batch_size, seed=self.config.seed + 7, epoch=0)
        ):
            if index >= self.config.eval_batches:
                break
            _, loss = self.model(inputs, targets)
            losses.append(float(loss))
        if not losses:
            raise TrainError("validation produced no batches")
        return sum(losses) / len(losses)

    # -- the run ---------------------------------------------------------------

    def run(self) -> TrainHistory:
        """Train for ``config.steps`` steps, logging and evaluating on schedule."""
        batch_iterator = self._batches()
        step = 0
        loss_sum = 0.0
        norm_sum = 0.0
        tokens = 0
        skipped = 0
        since_log = 0
        started = time.time()
        while step < self.config.steps:
            inputs, targets = next(batch_iterator)
            loss, norm, was_skipped = self.train_step(inputs, targets)
            loss_sum += loss
            norm_sum += norm
            tokens += int(inputs.numel())
            skipped += int(was_skipped)
            since_log += 1
            step += 1
            if since_log == self.config.log_every or step == self.config.steps:
                self.history.add(TrainRecord(
                    step=step,
                    loss=loss_sum / since_log,
                    learning_rate=self.learning_rates(step)[1],
                    grad_norm=norm_sum / since_log,
                    tokens=tokens,
                    elapsed=time.time() - started,
                    skipped=skipped,
                ))
                loss_sum = 0.0
                norm_sum = 0.0
                tokens = 0
                skipped = 0
                since_log = 0
                started = time.time()
            if step % self.config.eval_every == 0 or step == self.config.steps:
                if self.validation_windows is not None:
                    self.history.evaluations.append((step, self.evaluate()))
        return self.history

    def _batches(self):
        """Endless deterministic stream of batches, reshuffled every epoch."""
        epoch = 0
        while True:
            produced = False
            for inputs, targets in self.train_windows.batches(
                self.config.batch_size, seed=self.config.seed, epoch=epoch
            ):
                produced = True
                yield inputs, targets
            if not produced:
                raise TrainError(
                    f"batch_size {self.config.batch_size} exceeds the {len(self.train_windows)}"
                    " available windows"
                )
            epoch += 1

    # -- checkpointing ---------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write weights, both optimiser states, the step and both configs."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": 1,
                "model": self.model.state_dict(),
                "muon": self.muon.state_dict(),
                "adamw": self.adamw.state_dict(),
                "step": self.step_count,
                "lm_config": asdict(self.model.config),
                "train_config": asdict(self.config),
                "history": [asdict(record) for record in self.history.records],
            },
            target,
        )
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        train_windows: TokenWindows,
        validation_windows: TokenWindows | None = None,
    ) -> "Trainer":
        """Rebuild a trainer whose next step continues the saved run."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format") != 1:
            raise TrainError(f"unsupported checkpoint format {payload.get('format')!r}")
        model = UltronLM(LMConfig(**payload["lm_config"]))
        model.load_state_dict(payload["model"])
        trainer = cls(model, TrainConfig(**payload["train_config"]), train_windows, validation_windows)
        trainer.muon.load_state_dict(payload["muon"])
        trainer.adamw.load_state_dict(payload["adamw"])
        trainer.step_count = int(payload["step"])
        for row in payload.get("history", []):
            trainer.history.add(TrainRecord(**row))
        return trainer

    def parameter_report(self) -> dict[str, float]:
        return {
            "parameters": float(self.model.parameter_count()),
            "muon_tensors": float(len(self.muon.param_groups[0]["params"])),
            "adamw_tensors": float(len(self.adamw.param_groups[0]["params"])),
            "context": float(self.train_windows.context),
            "windows": float(len(self.train_windows)),
        }


def loss_improvement(history: TrainHistory) -> float:
    """Fraction of the first loss that the last loss removed.

    The one number that answers "did it learn anything": a loop that runs without
    error and shows 0.02 here has trained nothing.
    """
    if not history.records:
        raise TrainError("history is empty")
    first = history.records[0].loss
    if first <= 0:
        raise TrainError("first loss must be positive")
    return 1.0 - history.records[-1].loss / first


def bits_per_token_from_loss(loss_nats: float) -> float:
    if not math.isfinite(loss_nats):
        raise TrainError("loss must be finite")
    return loss_nats / math.log(2.0)


def check_finite_model(model: nn.Module) -> None:
    """Raise if any parameter went non-finite; catches a diverged run early."""
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise TrainError(f"parameter {name} is not finite")


def windows_from_tokens(ids: list[int], context: int) -> TokenWindows:
    """Convenience wrapper so a caller does not import the pipeline too."""
    from .data_pipeline import pack_tokens

    try:
        return TokenWindows(pack_tokens(ids, context))
    except DataError as error:
        raise TrainError(str(error)) from error
