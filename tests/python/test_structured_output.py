"""Tests for structured output / JSON schema validation."""

from __future__ import annotations

import unittest

from ultron_core.structured_output import (
    ValidationError,
    validate_arguments,
    json_mode,
)


SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "score": {"type": "number"},
        "active": {"type": "boolean"},
        "tags": {"type": "array"},
        "role": {
            "type": "string",
            "enum": ["admin", "user", "guest"],
        },
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}


class ValidateArgumentsTests(unittest.TestCase):
    """Tests for validate_arguments."""

    def test_valid_arguments(self):
        result = validate_arguments(
            SCHEMA,
            {"name": "Alice", "age": 30, "active": True},
        )
        self.assertEqual(result["name"], "Alice")
        self.assertEqual(result["age"], 30)

    def test_missing_required(self):
        with self.assertRaises(ValidationError):
            validate_arguments(SCHEMA, {"age": 30})

    def test_wrong_type(self):
        with self.assertRaises(ValidationError):
            validate_arguments(SCHEMA, {"name": 123, "age": 30})

    def test_enum_violation(self):
        with self.assertRaises(ValidationError):
            validate_arguments(
                SCHEMA, {"name": "Alice", "age": 30, "role": "manager"}
            )

    def test_below_minimum(self):
        with self.assertRaises(ValidationError):
            validate_arguments(SCHEMA, {"name": "Alice", "age": -5})

    def test_above_maximum(self):
        with self.assertRaises(ValidationError):
            validate_arguments(SCHEMA, {"name": "Alice", "age": 200})

    def test_additional_property_rejected(self):
        with self.assertRaises(ValidationError):
            validate_arguments(
                SCHEMA, {"name": "Alice", "age": 30, "extra": "field"}
            )

    def test_boolean_is_not_integer(self):
        # bool is a subclass of int in Python but should not pass as integer
        with self.assertRaises(ValidationError):
            validate_arguments(SCHEMA, {"name": "Alice", "age": True})

    def test_arguments_not_dict(self):
        with self.assertRaises(ValidationError):
            validate_arguments(SCHEMA, "not a dict")


class JsonModeTests(unittest.TestCase):
    """Tests for the json_mode wrapper."""

    def test_json_mode_passes_valid(self):
        def handler(args):
            return {"ok": True, "args": args}

        wrapped = json_mode(handler, SCHEMA)
        result = wrapped({"name": "Bob", "age": 25})
        self.assertEqual(result["ok"], True)
        self.assertEqual(result["args"]["name"], "Bob")

    def test_json_mode_rejects_invalid(self):
        def handler(args):
            return {"ok": True}

        wrapped = json_mode(handler, SCHEMA)
        with self.assertRaises(ValidationError):
            wrapped({"age": 30})  # missing required 'name'


if __name__ == "__main__":
    unittest.main()
