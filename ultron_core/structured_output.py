"""Lightweight JSON Schema validation for agent tool arguments.

Validates tool-call arguments against the input_schema declared on each
tool spec.  Supports the subset of JSON Schema used by ULTRON tool specs:

* ``type`` — object, string, integer, number, boolean, array
* ``properties`` — per-property schemas
* ``required`` — list of required property names
* ``enum`` — allowed values
* ``minimum`` / ``maximum`` — numeric bounds
* ``additionalProperties`` — whether extra keys are allowed

This keeps tool calls type-safe without adding an external dependency.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ValidationError",
    "validate_arguments",
    "json_mode",
]


class ValidationError(ValueError):
    """Raised when arguments fail schema validation."""


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "null"


def _check_type(value: Any, expected: str) -> None:
    actual = _type_name(value)
    type_map = {
        "integer": ("integer",),
        "number": ("integer", "number"),
        "string": ("string",),
        "boolean": ("boolean",),
        "array": ("array",),
        "object": ("object",),
    }
    allowed = type_map.get(expected, (expected,))
    if actual not in allowed:
        raise ValidationError(
            f"expected type {expected!r}, got {actual!r}"
        )


def validate_arguments(
    schema: dict[str, Any], arguments: dict[str, Any]
) -> dict[str, Any]:
    """Validate ``arguments`` against ``schema`` and return them.

    Raises :class:`ValidationError` on any schema violation.
    """
    if not isinstance(arguments, dict):
        raise ValidationError("arguments must be an object")

    expected_type = schema.get("type")
    if expected_type:
        _type_name(arguments)  # ensure it's a valid JSON type
        if expected_type != "object":
            raise ValidationError(
                f"schema expects {expected_type}, got object"
            )

    properties = schema.get("properties", {})
    required = schema.get("required", [])
    additional_allowed = schema.get("additionalProperties", True)

    # Check required properties.
    for name in required:
        if name not in arguments:
            raise ValidationError(f"missing required property: {name!r}")

    # Check each provided property.
    for name, value in arguments.items():
        if name in properties:
            prop_schema = properties[name]
            _validate_value(value, prop_schema, name)
        elif not additional_allowed:
            raise ValidationError(
                f"additional property not allowed: {name!r}"
            )

    return arguments


def _validate_value(value: Any, schema: dict[str, Any], name: str) -> None:
    """Validate a single value against a property schema."""
    expected_type = schema.get("type")
    if expected_type:
        _check_type(value, expected_type)

    # Enum check.
    if "enum" in schema:
        if value not in schema["enum"]:
            raise ValidationError(
                f"{name!r} value {value!r} not in enum {schema['enum']!r}"
            )

    # Numeric bounds.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValidationError(
                f"{name!r} value {value} below minimum {schema['minimum']}"
            )
        if "maximum" in schema and value > schema["maximum"]:
            raise ValidationError(
                f"{name!r} value {value} above maximum {schema['maximum']}"
            )

    # String checks.
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ValidationError(
                f"{name!r} too short: {len(value)} < {schema['minLength']}"
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ValidationError(
                f"{name!r} too long: {len(value)} > {schema['maxLength']}"
            )

    # Nested object validation.
    if isinstance(value, dict) and schema.get("type") == "object":
        validate_arguments(schema, value)


def json_mode(
    handler,
    schema: dict[str, Any],
) -> callable:
    """Wrap a tool handler with JSON schema validation.

    Returns a callable that validates arguments against ``schema`` before
    delegating to ``handler``.  Use this to enforce structured output for
    any agent tool.
    """

    def validated(arguments: dict[str, Any]) -> dict[str, Any]:
        validate_arguments(schema, arguments)
        return handler(arguments)

    validated.__name__ = getattr(handler, "__name__", "validated")
    validated.__doc__ = getattr(handler, "__doc__", None)
    return validated
