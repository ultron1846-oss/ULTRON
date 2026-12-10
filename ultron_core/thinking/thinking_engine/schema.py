"""
Schema engine for the thinking engine.

Provides schema definitions, schema fields, schema validation results,
and schema configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SchemaField:
    """A single field in a schema."""

    field_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    field_type: str = "string"  # string, int, float, bool, list, dict, any
    required: bool = False
    default: Any = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    pattern: Optional[str] = None
    enum_values: list[Any] = field(default_factory=list)

    def validate(self, value: Any) -> tuple[bool, Optional[str]]:
        """Validate a value against this field's constraints."""
        if value is None:
            if self.required:
                return False, f"field {self.name} is required"
            return True, None

        # Type check
        type_map = {
            "string": str,
            "int": int,
            "float": (int, float),
            "bool": bool,
            "list": list,
            "dict": dict,
        }
        expected_type = type_map.get(self.field_type)
        if expected_type and not isinstance(value, expected_type):
            return False, f"field {self.name} must be {self.field_type}"

        # Numeric constraints
        if self.field_type in ("int", "float") and isinstance(value, (int, float)):
            if self.min_value is not None and value < self.min_value:
                return False, f"field {self.name} below min {self.min_value}"
            if self.max_value is not None and value > self.max_value:
                return False, f"field {self.name} above max {self.max_value}"

        # Length constraints
        if isinstance(value, (str, list, dict)):
            length = len(value)
            if self.min_length is not None and length < self.min_length:
                return False, f"field {self.name} below min length {self.min_length}"
            if self.max_length is not None and length > self.max_length:
                return False, f"field {self.name} above max length {self.max_length}"

        # Enum check
        if self.enum_values and value not in self.enum_values:
            return False, f"field {self.name} not in allowed values {self.enum_values}"

        return True, None

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_id": self.field_id,
            "name": self.name,
            "field_type": self.field_type,
            "required": self.required,
            "default": self.default,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "min_length": self.min_length,
            "max_length": self.max_length,
            "pattern": self.pattern,
            "enum_values": self.enum_values,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SchemaField":
        return cls(
            field_id=data.get("field_id", str(uuid.uuid4())[:8]),
            name=data.get("name", ""),
            field_type=data.get("field_type", "string"),
            required=data.get("required", False),
            default=data.get("default"),
            min_value=data.get("min_value"),
            max_value=data.get("max_value"),
            min_length=data.get("min_length"),
            max_length=data.get("max_length"),
            pattern=data.get("pattern"),
            enum_values=data.get("enum_values", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SchemaField):
            return NotImplemented
        return self.field_id == other.field_id

    def __hash__(self) -> int:
        return hash(self.field_id)

    def __str__(self) -> str:
        return f"SchemaField({self.name}: {self.field_type}, required={self.required})"


import uuid  # noqa: E402


@dataclass
class SchemaDefinition:
    """A schema definition."""

    schema_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    version: str = "1.0.0"
    fields: list[SchemaField] = field(default_factory=list)
    additional_properties: bool = True

    def add_field(self, field: SchemaField) -> None:
        """Add a field to the schema."""
        self.fields.append(field)

    def get_field(self, name: str) -> Optional[SchemaField]:
        """Get a field by name."""
        for field in self.fields:
            if field.name == name:
                return field
        return None

    def validate(self, data: dict[str, Any]) -> tuple[bool, list[str]]:
        """Validate data against this schema. Returns (is_valid, errors)."""
        errors: list[str] = []
        for field in self.fields:
            value = data.get(field.name)
            if value is None and field.required:
                errors.append(f"field {field.name} is required")
                continue
            if value is not None:
                is_valid, error = field.validate(value)
                if not is_valid and error:
                    errors.append(error)
        return len(errors) == 0, errors

    def field_count(self) -> int:
        """Return the number of fields."""
        return len(self.fields)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "name": self.name,
            "version": self.version,
            "fields": [f.to_dict() for f in self.fields],
            "additional_properties": self.additional_properties,
            "field_count": self.field_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SchemaDefinition":
        return cls(
            schema_id=data.get("schema_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            version=data.get("version", "1.0.0"),
            fields=[SchemaField.from_dict(f) for f in data.get("fields", [])],
            additional_properties=data.get("additional_properties", True),
        )

    def clone(self) -> "SchemaDefinition":
        return SchemaDefinition.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SchemaDefinition):
            return NotImplemented
        return self.schema_id == other.schema_id

    def __hash__(self) -> int:
        return hash(self.schema_id)

    def __str__(self) -> str:
        return f"SchemaDefinition({self.name} v{self.version}, fields={self.field_count()})"


@dataclass
class SchemaConfig:
    """Schema configuration."""

    config_id: str = ""
    auto_validate: bool = True
    max_schemas: int = 100

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "auto_validate": self.auto_validate,
            "max_schemas": self.max_schemas,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SchemaConfig":
        return cls(
            config_id=data.get("config_id", ""),
            auto_validate=data.get("auto_validate", True),
            max_schemas=data.get("max_schemas", 100),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SchemaConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SchemaConfig(auto_validate={self.auto_validate}, max={self.max_schemas})"


__all__ = [
    "SchemaField",
    "SchemaDefinition",
    "SchemaConfig",
]