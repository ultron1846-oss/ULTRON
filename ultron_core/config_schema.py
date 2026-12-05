"""One validated home for the knobs that decide how a model is built and trained.

Before this module, the model shape and the training hyperparameters lived in three
places at once: the arguments of ``tools/train_ultron.py``, the defaults of
``LMConfig`` and ``TrainConfig``, and whatever a caller passed on the command line. That
is survivable for one script and poisonous for two, because nothing stops the command
line from describing a model the code cannot build (heads that do not divide the width)
or a run that cannot learn (a zero learning rate).

The rules here are deliberately strict, and they mirror the browser's
``runtime-config.js``:

* the file must carry the exact key set of the schema version - an unknown key is an
  error, not a field to ignore, because a typo that silently does nothing is worse than
  a crash;
* every value is range-checked with a message that names the field and the range;
* the resolved settings are frozen dataclasses, so a trainer cannot be reconfigured by
  accident halfway through a run;
* :func:`load_config` is the only thing that touches the filesystem, so the rest of the
  module is trivially testable.

A configuration file is data. It cannot authorise anything: there is no key here that
turns on remote execution or training of a model the caller did not ask for.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "ConfigError",
    "MODEL_KEYS",
    "TRAINING_KEYS",
    "SCHEMA_VERSION",
    "ModelSettings",
    "RunSettings",
    "TrainingRunConfig",
    "from_dict",
    "load_config",
    "default_config",
]

#: Bumped whenever the key set changes; a stale file must fail, not half-apply.
SCHEMA_VERSION = 2

MODEL_KEYS = (
    "vocab_size",
    "context",
    "hidden_size",
    "num_layers",
    "num_heads",
    "num_kv_heads",
    "intermediate_size",
    "rope_base",
)

TRAINING_KEYS = (
    "steps",
    "batch_size",
    "learning_rate",
    "warmup_steps",
    "weight_decay",
    "grad_clip",
    "eval_fraction",
    "eval_batches",
    "seed",
    "threads",
)


class ConfigError(ValueError):
    """A configuration payload cannot be honoured."""


def _require_int(payload: Mapping[str, Any], name: str, minimum: int, maximum: int) -> int:
    if name not in payload:
        raise ConfigError(f"missing field {name!r}")
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer, got {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be in [{minimum}, {maximum}], got {value}")
    return value


def _require_float(payload: Mapping[str, Any], name: str, minimum: float,
                   maximum: float, *, exclusive_min: bool = False) -> float:
    if name not in payload:
        raise ConfigError(f"missing field {name!r}")
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be finite")
    low_ok = value > minimum if exclusive_min else value >= minimum
    if not low_ok or value > maximum:
        operator = ">" if exclusive_min else ">="
        raise ConfigError(f"{name} must be {operator} {minimum} and <= {maximum}, got {value}")
    return value


def _require_exact_keys(payload: Mapping[str, Any], keys: tuple[str, ...], where: str) -> None:
    if not isinstance(payload, Mapping):
        raise ConfigError(f"{where} must be an object")
    missing = [key for key in keys if key not in payload]
    unknown = [key for key in payload if key not in keys]
    if missing:
        raise ConfigError(f"{where} is missing {missing}")
    if unknown:
        raise ConfigError(f"{where} has unknown keys {unknown}; schema version {SCHEMA_VERSION}")


@dataclass(frozen=True)
class ModelSettings:
    """The shape of the network; everything that changes the parameter count."""

    vocab_size: int = 1024
    context: int = 64
    hidden_size: int = 128
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 1
    intermediate_size: int | None = None
    rope_base: float = 10_000.0

    def __post_init__(self) -> None:
        if not 256 + 1 <= self.vocab_size <= 200_000:
            raise ConfigError("vocab_size must be in [257, 200000]: 256 byte tokens plus specials")
        if not 2 <= self.context <= 131_072:
            raise ConfigError("context must be in [2, 131072]")
        if not 8 <= self.hidden_size <= 16_384:
            raise ConfigError("hidden_size must be in [8, 16384]")
        if not 1 <= self.num_layers <= 256:
            raise ConfigError("num_layers must be in [1, 256]")
        if not 1 <= self.num_heads <= 256:
            raise ConfigError("num_heads must be in [1, 256]")
        if not 1 <= self.num_kv_heads <= self.num_heads:
            raise ConfigError("num_kv_heads must be in [1, num_heads]")
        if self.hidden_size % self.num_heads:
            raise ConfigError(
                f"hidden_size {self.hidden_size} does not divide into {self.num_heads} heads"
            )
        if self.num_heads % self.num_kv_heads:
            raise ConfigError("num_kv_heads must divide num_heads")
        if self.intermediate_size is not None and not 8 <= self.intermediate_size <= 262_144:
            raise ConfigError("intermediate_size must be in [8, 262144] or null (the 8/3 rule)")
        if not 1.0 <= self.rope_base <= 10_000_000.0:
            raise ConfigError("rope_base must be in [1, 1e7]")

    def as_dict(self) -> dict[str, int]:
        return {key: getattr(self, key) for key in MODEL_KEYS}

    def lm_config(self):
        """The ``LMConfig`` this describes; imported lazily to keep this module light."""
        from .lm import LMConfig

        return LMConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            intermediate_size=self.intermediate_size,
            context=self.context,
            rope_base=self.rope_base,
        )


@dataclass(frozen=True)
class RunSettings:
    """Everything that decides how the run proceeds, but not what it can represent."""

    steps: int = 1200
    batch_size: int = 8
    learning_rate: float = 3e-3
    warmup_steps: int = 60
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_fraction: float = 0.1
    eval_batches: int = 16
    seed: int = 0
    threads: int = 2

    def __post_init__(self) -> None:
        if not 1 <= self.steps <= 10_000_000:
            raise ConfigError("steps must be in [1, 10000000]")
        if not 1 <= self.batch_size <= 4096:
            raise ConfigError("batch_size must be in [1, 4096]")
        if not 0 < self.learning_rate <= 1.0:
            raise ConfigError("learning_rate must be in (0, 1]")
        if not 0 <= self.warmup_steps <= self.steps:
            raise ConfigError(
                f"warmup_steps ({self.warmup_steps}) must be in [0, steps ({self.steps})]"
            )
        if not 0.0 <= self.weight_decay < 1.0:
            raise ConfigError("weight_decay must be in [0, 1)")
        if not 0 < self.grad_clip <= 1e6:
            raise ConfigError("grad_clip must be in (0, 1e6]")
        if not 0.0 < self.eval_fraction < 1.0:
            raise ConfigError("eval_fraction must be in (0, 1)")
        if not 1 <= self.eval_batches <= 100_000:
            raise ConfigError("eval_batches must be in [1, 100000]")
        if not 0 <= self.seed <= 2**31 - 1:
            raise ConfigError("seed must be in [0, 2**31-1]")
        if not 0 <= self.threads <= 1024:
            raise ConfigError("threads must be in [0, 1024] (0 means torch decides)")

    def as_dict(self) -> dict[str, float | int]:
        return {key: getattr(self, key) for key in TRAINING_KEYS}

    def train_config(self):
        """The ``TrainConfig`` this describes, matching the trainer's own names."""
        from .pretrain import TrainConfig

        return TrainConfig(
            steps=self.steps,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            warmup_steps=self.warmup_steps,
            weight_decay=self.weight_decay,
            grad_clip=self.grad_clip,
            seed=self.seed,
            threads=self.threads,
        )


@dataclass(frozen=True)
class TrainingRunConfig:
    """A schema-versioned pair of settings."""

    model: ModelSettings
    training: RunSettings
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ConfigError(
                f"schema_version must be {SCHEMA_VERSION}, got {self.schema_version}"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model": self.model.as_dict(),
            "training": self.training.as_dict(),
        }

    def describe(self) -> dict[str, Any]:
        """A flat, printable summary - the thing a run should log."""
        summary: dict[str, Any] = {"schema_version": self.schema_version}
        summary.update({f"model.{key}": value for key, value in self.model.as_dict().items()})
        summary.update({f"training.{key}": value
                        for key, value in self.training.as_dict().items()})
        return summary


def from_dict(payload: Mapping[str, Any]) -> TrainingRunConfig:
    """Validate a decoded JSON payload into frozen settings."""
    if not isinstance(payload, Mapping):
        raise ConfigError("configuration must be a JSON object")
    _require_exact_keys(payload, ("schema_version", "model", "training"), "configuration")
    version = _require_int(payload, "schema_version", SCHEMA_VERSION, SCHEMA_VERSION)
    model_payload = payload["model"]
    training_payload = payload["training"]
    _require_exact_keys(model_payload, MODEL_KEYS, "model")
    _require_exact_keys(training_payload, TRAINING_KEYS, "training")
    model = ModelSettings(
        vocab_size=_require_int(model_payload, "vocab_size", 257, 200_000),
        context=_require_int(model_payload, "context", 2, 131_072),
        hidden_size=_require_int(model_payload, "hidden_size", 8, 16_384),
        num_layers=_require_int(model_payload, "num_layers", 1, 256),
        num_heads=_require_int(model_payload, "num_heads", 1, 256),
        num_kv_heads=_require_int(model_payload, "num_kv_heads", 1, 256),
        intermediate_size=(None if model_payload["intermediate_size"] is None
                           else _require_int(model_payload, "intermediate_size", 8, 262_144)),
        rope_base=_require_float(model_payload, "rope_base", 1.0, 1e7),
    )
    training = RunSettings(
        steps=_require_int(training_payload, "steps", 1, 10_000_000),
        batch_size=_require_int(training_payload, "batch_size", 1, 4096),
        learning_rate=_require_float(training_payload, "learning_rate", 0.0, 1.0,
                                     exclusive_min=True),
        warmup_steps=_require_int(training_payload, "warmup_steps", 0, 10_000_000),
        weight_decay=_require_float(training_payload, "weight_decay", 0.0, 1.0),
        grad_clip=_require_float(training_payload, "grad_clip", 0.0, 1e6, exclusive_min=True),
        eval_fraction=_require_float(training_payload, "eval_fraction", 0.0, 1.0,
                                     exclusive_min=True),
        eval_batches=_require_int(training_payload, "eval_batches", 1, 100_000),
        seed=_require_int(training_payload, "seed", 0, 2**31 - 1),
        threads=_require_int(training_payload, "threads", 0, 1024),
    )
    if training.weight_decay >= 1.0:
        raise ConfigError("weight_decay must be in [0, 1)")
    if training.eval_fraction >= 1.0:
        raise ConfigError("eval_fraction must be in (0, 1)")
    if training.warmup_steps > training.steps:
        raise ConfigError("warmup_steps cannot exceed steps")
    return TrainingRunConfig(model=model, training=training, schema_version=version)


def load_config(path: str | Path) -> TrainingRunConfig:
    """Read and validate a JSON configuration file."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"cannot read configuration {target}: {error}") from error
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ConfigError(f"{target} is not valid JSON: {error}") from error
    return from_dict(payload)


def default_config() -> TrainingRunConfig:
    """The shipped defaults, so a caller without a file gets the same object."""
    return TrainingRunConfig(model=ModelSettings(), training=RunSettings())
