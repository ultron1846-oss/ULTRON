"""Small allow-listed function tool registry for ULTRON's agent runtime.

The registry is intentionally explicit: tool names map to local callables and
unknown names are rejected. No arbitrary Python, shell, network, or eval tool
is exposed.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

from .math_solver_tool import run_math_solver
from .knowledge_bank import run_knowledge_search
from .web_research import run_web_research, WEB_RESEARCH_TOOL
from .science_solver import run_science_solve, SCIENCE_TOOL
from .web_browser import run_web_search, WEB_SEARCH_TOOL, run_assess_source, ASSESS_SOURCE_TOOL
from .code_executor import run_code_exec, CODE_EXEC_TOOL
from .multimodal import run_image_search, IMAGE_SEARCH_TOOL, run_describe_image, DESCRIBE_IMAGE_TOOL
from .structured_output import validate_arguments, ValidationError


MATH_SOLVER_TOOL: dict[str, Any] = {
    "name": "math_solver",
    "description": (
        "Solve supported linear equations, evaluate exact scalar arithmetic, "
        "or conservatively simplify supported mathematical expressions. "
        "Use this tool for deterministic math; it does not solve nonlinear "
        "equations or unsupported function calls."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["evaluate", "simplify", "solve"],
            },
            "expression": {
                "type": "string",
                "description": "A scalar arithmetic expression or one equality.",
            },
            "variables": {
                "type": "object",
                "description": (
                    "Bounded exact integer, rational, decimal, or scientific-notation "
                    "string bindings for evaluate: text at most 2048 characters, "
                    "decimal exponent magnitude at most 1024, reduced "
                    "numerator/denominator at most 4096 bits."
                ),
                "additionalProperties": {"type": ["integer", "string"]},
            },
            "variable": {
                "type": "string",
                "description": "Optional variable name for solving a linear equation.",
            },
        },
        "required": ["operation", "expression"],
        "additionalProperties": False,
    },
}


KNOWLEDGE_SEARCH_TOOL: dict[str, Any] = {
    "name": "knowledge_search",
    "description": ("Search ULTRON's curated 169-entry starter knowledge bank across school grades through university topics. Returns relevant statements with subject, level, kind, and verification status. Treat entries as context, not automatic proof."),
    "input_schema": {"type": "object", "properties": {"query": {"type": "string", "description": "Concept or topic to search."}, "subject": {"type": "string", "description": "Optional subject filter."}, "level": {"type": "string", "description": "Optional grade/university level filter."}, "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": ["query"], "additionalProperties": False},
}


_TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "math_solver": run_math_solver,
    "knowledge_search": run_knowledge_search,
    "web_research": run_web_research,
    "science_solve": run_science_solve,
    "web_search": run_web_search,
    "assess_source": run_assess_source,
    "code_exec": run_code_exec,
    "image_search": run_image_search,
    "describe_image": run_describe_image,
}


def get_tool_specs() -> list[dict[str, Any]]:
    """Return tool descriptions in agent function-calling format."""
    return [
        deepcopy(MATH_SOLVER_TOOL),
        deepcopy(KNOWLEDGE_SEARCH_TOOL),
        deepcopy(WEB_RESEARCH_TOOL),
        deepcopy(SCIENCE_TOOL),
        deepcopy(WEB_SEARCH_TOOL),
        deepcopy(ASSESS_SOURCE_TOOL),
        deepcopy(CODE_EXEC_TOOL),
        deepcopy(IMAGE_SEARCH_TOOL),
        deepcopy(DESCRIBE_IMAGE_TOOL),
    ]


#: Input schemas keyed by tool name, for structured-output validation.
_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    spec["name"]: spec["input_schema"] for spec in get_tool_specs()
}


def execute_tool(
    name: str,
    arguments: dict[str, Any],
    validate: bool = True,
) -> dict[str, Any]:
    """Dispatch a named agent tool through the local allow-list.

    Args:
        name: The tool name.
        arguments: The tool arguments.
        validate: If True, validate arguments against the tool's
            input_schema before calling the handler.
    """
    if not isinstance(name, str):
        raise TypeError("tool name must be a string")
    handler = _TOOL_HANDLERS.get(name)
    if handler is None:
        raise ValueError(f"unknown or unavailable tool: {name}")

    if validate:
        schema = _TOOL_SCHEMAS.get(name)
        if schema is not None:
            try:
                arguments = validate_arguments(schema, arguments)
            except ValidationError as exc:
                raise ValueError(str(exc)) from exc

    try:
        return handler(arguments)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        return {"tool": name, "error": str(exc)}
