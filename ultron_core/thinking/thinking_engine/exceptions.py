"""
Exception hierarchy for the thinking engine.

All thinking engine exceptions derive from ``ThinkingEngineError`` so that
callers can catch a single broad type or handle specific subclasses:

    try:
        engine.generate_with_thinking(prompt)
    except ThinkingConfigError as exc:
        # invalid configuration values
        ...
    except ThinkingResultError as exc:
        # result post-processing failed
        ...
    except BudgetExceededError as exc:
        # thinking budget would exceed context
        ...
    except ThinkingEngineError as exc:
        # any other thinking-engine error
        ...
"""

from __future__ import annotations

from typing import Optional


class ThinkingEngineError(Exception):
    """Base exception for all thinking engine errors.

    Attributes:
        message: Human-readable description of the error.
        generation: Optional generation identifier (e.g. ``"gen3"``) that
            triggered the error, if known.
        context: Optional additional diagnostic information.
    """

    def __init__(
        self,
        message: str,
        generation: Optional[str] = None,
        context: Optional[dict] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.generation = generation
        self.context = context or {}

    def __str__(self) -> str:
        parts = [self.message]
        if self.generation:
            parts.append(f"[generation={self.generation}]")
        if self.context:
            parts.append(f"context={self.context}")
        return " ".join(parts)


class ThinkingConfigError(ThinkingEngineError):
    """Raised when thinking engine configuration is invalid.

    This includes out-of-range values, incompatible option combinations,
    and missing required fields in ``ThinkingEngineConfig``.

    Attributes:
        field: Optional name of the configuration field that caused the
            error, if known.
        value: Optional offending value.
    """

    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        value: Optional[object] = None,
        generation: Optional[str] = None,
    ) -> None:
        super().__init__(message, generation=generation)
        self.field = field
        self.value = value

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.field:
            parts.append(f"field={self.field}")
        if self.value is not None:
            parts.append(f"value={self.value!r}")
        return " ".join(parts)


class ThinkingResultError(ThinkingEngineError):
    """Raised when thinking result processing fails.

    This covers failures in result validation, serialisation, cache
    deserialisation, and trace export.

    Attributes:
        result_id: Optional generation id associated with the failing
            result, if known.
    """

    def __init__(
        self,
        message: str,
        result_id: Optional[str] = None,
        generation: Optional[str] = None,
    ) -> None:
        super().__init__(message, generation=generation)
        self.result_id = result_id


class BudgetExceededError(ThinkingEngineError):
    """Raised when the thinking budget would exceed the model context.

    This is raised automatically by ``_run_generation`` when the requested
    thinking budget plus prompt and answer tokens would overflow the
    model's context window.

    Attributes:
        requested: The budget that was requested.
        available: The maximum budget that fits in context.
        context_tokens: Number of tokens already used by the prompt.
    """

    def __init__(
        self,
        message: str,
        requested: Optional[int] = None,
        available: Optional[int] = None,
        context_tokens: Optional[int] = None,
        generation: Optional[str] = None,
    ) -> None:
        super().__init__(message, generation=generation)
        self.requested = requested
        self.available = available
        self.context_tokens = context_tokens

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.requested is not None:
            parts.append(f"requested={self.requested}")
        if self.available is not None:
            parts.append(f"available={self.available}")
        if self.context_tokens is not None:
            parts.append(f"context_tokens={self.context_tokens}")
        return " ".join(parts)


__all__ = [
    "ThinkingEngineError",
    "ThinkingConfigError",
    "ThinkingResultError",
    "BudgetExceededError",
]
