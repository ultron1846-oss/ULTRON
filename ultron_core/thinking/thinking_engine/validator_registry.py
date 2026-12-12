"""
Validator registry engine for the thinking engine.

Provides validator registration, validator lookup, validation pipelines,
and validator configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import uuid


@dataclass
class ValidatorRegistration:
    """Registration of a validator."""

    validator_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    validator_type: str = "generic"  # generic, schema, range, type, custom
    handler: Optional[Callable] = None
    enabled: bool = True
    priority: int = 0

    def validate(self, data: Any) -> tuple[bool, Optional[str]]:
        """Validate data. Returns (is_valid, error_message)."""
        if not self.enabled:
            return True, None
        if self.handler is not None:
            return self.handler(data)
        return True, None

    def to_dict(self) -> dict[str, Any]:
        return {
            "validator_id": self.validator_id,
            "name": self.name,
            "validator_type": self.validator_type,
            "enabled": self.enabled,
            "priority": self.priority,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ValidatorRegistration":
        return cls(
            validator_id=data.get("validator_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            validator_type=data.get("validator_type", "generic"),
            enabled=data.get("enabled", True),
            priority=data.get("priority", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ValidatorRegistration):
            return NotImplemented
        return self.validator_id == other.validator_id

    def __hash__(self) -> int:
        return hash(self.validator_id)

    def __str__(self) -> str:
        return f"ValidatorRegistration({self.name}, type={self.validator_type})"


@dataclass
class ValidationPipeline:
    """A pipeline of validators."""

    pipeline_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    validators: list[ValidatorRegistration] = field(default_factory=list)
    stop_on_first_failure: bool = True

    def add_validator(self, validator: ValidatorRegistration) -> None:
        """Add a validator to the pipeline."""
        self.validators.append(validator)

    def remove_validator(self, validator_id: str) -> bool:
        """Remove a validator by ID. Returns True if removed."""
        for i, v in enumerate(self.validators):
            if v.validator_id == validator_id:
                del self.validators[i]
                return True
        return False

    def validate(self, data: Any) -> tuple[bool, list[str]]:
        """Validate data through all validators. Returns (is_valid, errors)."""
        errors: list[str] = []
        ordered = sorted(self.validators, key=lambda v: v.priority)
        for validator in ordered:
            is_valid, error = validator.validate(data)
            if not is_valid and error:
                errors.append(error)
                if self.stop_on_first_failure:
                    return False, errors
        return len(errors) == 0, errors

    def validator_count(self) -> int:
        """Return the number of validators."""
        return len(self.validators)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id,
            "name": self.name,
            "validators": [v.to_dict() for v in self.validators],
            "validator_count": self.validator_count(),
            "stop_on_first_failure": self.stop_on_first_failure,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ValidationPipeline":
        return cls(
            pipeline_id=data.get("pipeline_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            validators=[ValidatorRegistration.from_dict(v) for v in data.get("validators", [])],
            stop_on_first_failure=data.get("stop_on_first_failure", True),
        )

    def clone(self) -> "ValidationPipeline":
        return ValidationPipeline.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ValidationPipeline):
            return NotImplemented
        return self.pipeline_id == other.pipeline_id

    def __hash__(self) -> int:
        return hash(self.pipeline_id)

    def __str__(self) -> str:
        return f"ValidationPipeline({self.name}, validators={self.validator_count()})"


@dataclass
class ValidatorRegistryConfig:
    """Validator registry configuration."""

    config_id: str = ""
    auto_register_builtins: bool = True
    max_validators: int = 200

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "auto_register_builtins": self.auto_register_builtins,
            "max_validators": self.max_validators,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ValidatorRegistryConfig":
        return cls(
            config_id=data.get("config_id", ""),
            auto_register_builtins=data.get("auto_register_builtins", True),
            max_validators=data.get("max_validators", 200),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ValidatorRegistryConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ValidatorRegistryConfig(auto_register={self.auto_register_builtins}, max={self.max_validators})"


__all__ = [
    "ValidatorRegistration",
    "ValidationPipeline",
    "ValidatorRegistryConfig",
]