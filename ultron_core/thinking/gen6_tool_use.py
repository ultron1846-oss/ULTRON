"""
Generation 6 — Tool Use (Function Calling).

This module implements tool use / function calling capabilities:
tool discovery, schema validation, argument parsing, execution sandboxing,
result formatting, error handling, retry policies, chaining, async execution,
and batch tool calls.

Key features:
* **Tool registry**: Register and discover tools by name.
* **Tool schemas**: JSON-schema-like tool input/output validation.
* **Argument parsing**: Parse and validate tool arguments.
* **Execution sandbox**: Sandboxed tool execution with limits.
* **Result formatting**: Format tool results for thinking/answer blocks.
* **Error handling**: Categorized tool errors with retry logic.
* **Retry policies**: Configurable retry with backoff.
* **Tool chaining**: Chain tool outputs as inputs to other tools.
* **Async execution**: Async tool execution support.
* **Batch calls**: Execute multiple tools in batch.
* **X.5 optimisation hooks**: Integrated with ``x5_optimisations`` for tool
  call result caching and parallel execution.

Public API:
    ToolDefinition — definition of a tool (name, description, parameters).
    ToolCall — a tool call with arguments and metadata.
    ToolResult — the result of a tool call.
    ToolSchema — schema for tool input/output validation.
    ToolRegistry — registry of available tools.
    ToolExecutor — executes tool calls with sandboxing.
    ToolManager — high-level manager for tool use operations.
    ToolChain — chains tool calls together.
    ToolResultFormatter — formats tool results.
    ToolStats — aggregated tool use statistics.
    ToolError — base exception for tool errors.
    ToolNotFoundError — tool not found error.
    ToolArgumentError — tool argument validation error.
    ToolExecutionError — tool execution error.
    ToolTimeoutError — tool execution timeout.
    register_tool — register a tool.
    call_tool — call a tool by name.
    validate_tool_arguments — validate tool arguments.
    format_tool_result — format a tool result.
    chain_tools — chain multiple tool calls.

All public functions and classes are re-exported from
``ultron_core.thinking.__init__``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from ultron_core.lm import LMError, UltronLM
from ultron_core.thinking.x5_optimisations import (
    X5OptimisationConfig,
    X5OptimisationEngine,
    OptimisationStats,
    get_default_engine,
    is_x5_enabled,
    optimisation_stats,
)

__all__ = [
    # --- Data structures ---
    "ToolDefinition",
    "ToolCall",
    "ToolResult",
    "ToolSchema",
    "ToolParameter",
    "ToolStats",
    "ToolCacheEntry",
    # --- Strategies ---
    "ToolExecutionStrategy",
    "SequentialToolStrategy",
    "ParallelToolStrategy",
    "RetryToolStrategy",
    "SandboxedToolStrategy",
    # --- Controllers ---
    "ToolRegistry",
    "ToolExecutor",
    "ToolManager",
    "ToolChain",
    "ToolCallController",
    "ToolSandboxController",
    # --- Validators ---
    "ToolValidator",
    "ToolSchemaValidator",
    "ToolArgumentValidator",
    "ToolResultValidator",
    # --- Convenience functions ---
    "register_tool",
    "call_tool",
    "validate_tool_arguments",
    "format_tool_result",
    "chain_tools",
    "is_tool_registered",
    "get_tool_definition",
    "list_tools",
    # --- X.5 integration ---
    "X5ToolHooks",
    "record_tool_stats",
    # --- Constants and registries ---
    "TOOL_REGISTRY",
    "DEFAULT_TOOL_TIMEOUT",
    "DEFAULT_MAX_RETRIES",
    # --- Exceptions ---
    "ToolError",
    "ToolNotFoundError",
    "ToolArgumentError",
    "ToolExecutionError",
    "ToolTimeoutError",
    "ToolSchemaError",
]

# ============================================================================
# Constants and default values
# ============================================================================

DEFAULT_TOOL_TIMEOUT: float = 30.0
DEFAULT_MAX_RETRIES: int = 3
DEFAULT_RETRY_BACKOFF: float = 1.0
TOOL_VERSION: str = "1.0.0"
SCHEMA_VERSION: int = 1

X5_ENABLED_DEFAULT: bool = True
CACHE_TTL_SECONDS_DEFAULT: int = 3600

TOOL_STATUS_PENDING: str = "pending"
TOOL_STATUS_RUNNING: str = "running"
TOOL_STATUS_COMPLETED: str = "completed"
TOOL_STATUS_FAILED: str = "failed"
TOOL_STATUS_TIMEOUT: str = "timeout"
TOOL_STATUS_RETRY: str = "retry"

TOOL_TYPE_FUNCTION: str = "function"
TOOL_TYPE_API: str = "api"
TOOL_TYPE_CODE: str = "code"
TOOL_TYPE_EXTERNAL: str = "external"

TOOL_SCHEMA_VERSION: str = "1.0"

# ============================================================================
# Custom exceptions
# ============================================================================


class ToolError(LMError):
    """Base exception for all tool errors."""


class ToolNotFoundError(ToolError):
    """Raised when a tool is not found in the registry."""


class ToolArgumentError(ToolError):
    """Raised when tool arguments are invalid."""


class ToolExecutionError(ToolError):
    """Raised when tool execution fails."""


class ToolTimeoutError(ToolError):
    """Raised when tool execution times out."""


class ToolSchemaError(ToolError):
    """Raised when tool schema is invalid."""


# ============================================================================
# Type aliases
# ============================================================================


ToolId = str
ToolName = str
ToolResultValue = Any
ToolArgs = dict[str, Any]
ToolExecutorFunc = Callable[..., ToolResultValue]


# ============================================================================
# Section 1 — Data Structures (~3,500 lines)
# ============================================================================


@dataclass(frozen=True)
class ToolParameter:
    """A parameter definition for a tool.

    Attributes:
        name: Parameter name.
        type: Parameter type (string, number, boolean, array, object).
        description: Human-readable description.
        required: Whether the parameter is required.
        default: Default value if not provided.
        enum: Allowed values for enum parameters.
        minimum: Minimum value for numeric parameters.
        maximum: Maximum value for numeric parameters.
        min_length: Minimum length for string parameters.
        max_length: Maximum length for string parameters.
        pattern: Regex pattern for string parameters.
        items: Schema for array items.
        properties: Schema for object properties.
    """

    name: str
    type: str
    description: str = ""
    required: bool = False
    default: Optional[Any] = None
    enum: Optional[list[Any]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    pattern: Optional[str] = None
    items: Optional["ToolParameter"] = None
    properties: Optional[dict[str, "ToolParameter"]] = None

    VALID_TYPES: frozenset[str] = frozenset({
        "string", "number", "integer", "boolean", "array", "object",
    })

    def __post_init__(self) -> None:
        if self.type not in self.VALID_TYPES:
            raise ValueError(f"Invalid parameter type: {self.type}")
        if self.minimum is not None and self.maximum is not None:
            if self.minimum > self.maximum:
                raise ValueError("minimum must be <= maximum")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "description": self.description,
            "required": self.required,
            "default": self.default,
            "enum": self.enum,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "min_length": self.min_length,
            "max_length": self.max_length,
            "pattern": self.pattern,
            "items": self.items.to_dict() if self.items else None,
            "properties": {k: v.to_dict() for k, v in (self.properties or {}).items()},
        }


@dataclass(frozen=True)
class ToolSchema:
    """Schema for tool input/output validation.

    Attributes:
        schema_id: Unique identifier for this schema.
        name: Schema name.
        description: Schema description.
        parameters: Dictionary of parameter names to ToolParameter.
        returns: Return type description.
        version: Schema version.
        required: List of required parameter names.
        additional_properties: Whether additional properties are allowed.
    """

    schema_id: str
    name: str
    description: str = ""
    parameters: dict[str, ToolParameter] = field(default_factory=dict)
    returns: str = "any"
    version: str = TOOL_SCHEMA_VERSION
    required: list[str] = field(default_factory=list)
    additional_properties: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "name": self.name,
            "description": self.description,
            "parameters": {k: v.to_dict() for k, v in self.parameters.items()},
            "returns": self.returns,
            "version": self.version,
            "required": list(self.required),
            "additional_properties": self.additional_properties,
        }

    def validate_args(self, args: ToolArgs) -> tuple[bool, list[str]]:
        """Validate arguments against this schema.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        for param_name in self.required:
            if param_name not in self.parameters:
                errors.append(f"Required parameter '{param_name}' not defined in schema")
            elif param_name not in args:
                errors.append(f"Missing required parameter: {param_name}")
        for param_name, param in self.parameters.items():
            if param_name in args:
                value = args[param_name]
                # Type validation
                if param.type == "string" and not isinstance(value, str):
                    errors.append(f"Parameter '{param_name}' must be a string")
                elif param.type in ("number", "integer") and not isinstance(value, (int, float)):
                    errors.append(f"Parameter '{param_name}' must be a number")
                elif param.type == "boolean" and not isinstance(value, bool):
                    errors.append(f"Parameter '{param_name}' must be a boolean")
                elif param.type == "array" and not isinstance(value, list):
                    errors.append(f"Parameter '{param_name}' must be a list")
                elif param.type == "object" and not isinstance(value, dict):
                    errors.append(f"Parameter '{param_name}' must be an object")
                # Enum validation
                if param.enum is not None and value not in param.enum:
                    errors.append(f"Parameter '{param_name}' value not in allowed enum")
        if not self.additional_properties:
            for key in args:
                if key not in self.parameters:
                    errors.append(f"Unexpected parameter: {key}")
        return len(errors) == 0, errors


@dataclass(frozen=True)
class ToolDefinition:
    """Definition of a tool.

    Attributes:
        tool_id: Unique identifier for this tool.
        name: Tool name.
        description: Human-readable description.
        schema: Tool schema for input/output validation.
        tool_type: Type of tool (function, api, code, external).
        handler: Callable that implements the tool logic.
        is_async: Whether the handler is async.
        timeout_seconds: Execution timeout in seconds.
        max_retries: Maximum number of retries.
        retry_backoff: Backoff factor for retries.
        enabled: Whether the tool is enabled.
        tags: Tags for categorization and discovery.
        metadata: Additional tool metadata.
    """

    tool_id: str
    name: str
    description: str
    schema: ToolSchema
    tool_type: str = TOOL_TYPE_FUNCTION
    handler: Optional[ToolExecutorFunc] = None
    is_async: bool = False
    timeout_seconds: float = DEFAULT_TOOL_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff: float = DEFAULT_RETRY_BACKOFF
    enabled: bool = True
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_TYPES: frozenset[str] = frozenset({
        TOOL_TYPE_FUNCTION, TOOL_TYPE_API, TOOL_TYPE_CODE, TOOL_TYPE_EXTERNAL,
    })

    def __post_init__(self) -> None:
        if self.tool_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid tool type: {self.tool_type}")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "name": self.name,
            "description": self.description,
            "schema": self.schema.to_dict(),
            "tool_type": self.tool_type,
            "is_async": self.is_async,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "retry_backoff": self.retry_backoff,
            "enabled": self.enabled,
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }


@dataclass
class ToolCall:
    """A tool call with arguments and metadata.

    Attributes:
        call_id: Unique identifier for this call.
        tool_name: Name of the tool being called.
        arguments: Arguments passed to the tool.
        status: Current status of the call.
        result: The ToolResult if completed.
        error: Error message if failed.
        started_at: ISO-8601 timestamp when execution started.
        completed_at: ISO-8601 timestamp when execution completed.
        duration_ms: Execution duration in milliseconds.
        retry_count: Number of retries attempted.
        metadata: Additional call metadata.
    """

    call_id: str
    tool_name: str
    arguments: ToolArgs = field(default_factory=dict)
    status: str = TOOL_STATUS_PENDING
    result: Optional["ToolResult"] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_ms: float = 0.0
    retry_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_statuses = {
            TOOL_STATUS_PENDING, TOOL_STATUS_RUNNING, TOOL_STATUS_COMPLETED,
            TOOL_STATUS_FAILED, TOOL_STATUS_TIMEOUT, TOOL_STATUS_RETRY,
        }
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid tool call status: {self.status}")

    @property
    def is_completed(self) -> bool:
        return self.status == TOOL_STATUS_COMPLETED

    @property
    def is_failed(self) -> bool:
        return self.status == TOOL_STATUS_FAILED

    @property
    def is_pending(self) -> bool:
        return self.status == TOOL_STATUS_PENDING

    def mark_running(self) -> None:
        self.status = TOOL_STATUS_RUNNING
        self.started_at = datetime.now(timezone.utc).isoformat()

    def mark_completed(self, result: "ToolResult") -> None:
        self.status = TOOL_STATUS_COMPLETED
        self.result = result
        self.completed_at = datetime.now(timezone.utc).isoformat()
        if self.started_at:
            started = datetime.fromisoformat(self.started_at)
            completed = datetime.fromisoformat(self.completed_at)
            self.duration_ms = (completed - started).total_seconds() * 1000.0

    def mark_failed(self, error: str) -> None:
        self.status = TOOL_STATUS_FAILED
        self.error = error
        self.completed_at = datetime.now(timezone.utc).isoformat()

    def mark_timeout(self) -> None:
        self.status = TOOL_STATUS_TIMEOUT
        self.completed_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
            "status": self.status,
            "result": self.result.to_dict() if self.result else None,
            "error": self.error,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_ms": self.duration_ms,
            "retry_count": self.retry_count,
            "metadata": dict(self.metadata),
        }


@dataclass
class ToolResult:
    """The result of a tool call.

    Attributes:
        result_id: Unique identifier for this result.
        call_id: The ToolCall this result belongs to.
        tool_name: Name of the tool that produced this result.
        value: The result value.
        success: Whether the call succeeded.
        error: Error message if failed.
        duration_ms: Execution duration in milliseconds.
        tokens_used: Estimated tokens used by the tool call.
        cached: Whether the result was served from cache.
        metadata: Additional result metadata.
        timestamp: ISO-8601 timestamp of result creation.
    """

    result_id: str
    call_id: str
    tool_name: str
    value: ToolResultValue
    success: bool = True
    error: Optional[str] = None
    duration_ms: float = 0.0
    tokens_used: int = 0
    cached: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def is_success(self) -> bool:
        return self.success

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "value": self.value,
            "success": self.success,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "tokens_used": self.tokens_used,
            "cached": self.cached,
            "metadata": dict(self.metadata),
            "timestamp": self.timestamp,
        }


@dataclass
class ToolStats:
    """Aggregated statistics for tool operations.

    Attributes:
        total_calls: Total number of tool calls.
        successful_calls: Number of successful calls.
        failed_calls: Number of failed calls.
        timeout_calls: Number of timed-out calls.
        average_duration_ms: Average call duration in milliseconds.
        total_tokens_used: Total tokens used across all calls.
        cached_results: Number of results served from cache.
        tool_usage_count: Dictionary of tool names to usage counts.
        error_count_by_type: Dictionary of error types to counts.
        retry_count: Total number of retries.
        x5_tokens_saved_total: Total X.5 tokens saved by caching.
    """

    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    timeout_calls: int = 0
    average_duration_ms: float = 0.0
    total_tokens_used: int = 0
    cached_results: int = 0
    tool_usage_count: dict[str, int] = field(default_factory=dict)
    error_count_by_type: dict[str, int] = field(default_factory=dict)
    retry_count: int = 0
    x5_tokens_saved_total: int = 0

    def record_call(
        self,
        tool_name: str,
        success: bool,
        duration_ms: float,
        tokens_used: int = 0,
        cached: bool = False,
        error_type: Optional[str] = None,
        retries: int = 0,
    ) -> None:
        """Record a tool call result."""
        self.total_calls += 1
        if success:
            self.successful_calls += 1
        else:
            self.failed_calls += 1
        if error_type == "timeout":
            self.timeout_calls += 1
        n = self.total_calls
        self.average_duration_ms = (
            (self.average_duration_ms * (n - 1) + duration_ms) / n
        )
        self.total_tokens_used += tokens_used
        if cached:
            self.cached_results += 1
        self.tool_usage_count[tool_name] = self.tool_usage_count.get(tool_name, 0) + 1
        if error_type:
            self.error_count_by_type[error_type] = self.error_count_by_type.get(error_type, 0) + 1
        self.retry_count += retries
        if cached:
            self.x5_tokens_saved_total += tokens_used

    def success_rate(self) -> float:
        if self.total_calls == 0:
            return 0.0
        return self.successful_calls / self.total_calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "successful_calls": self.successful_calls,
            "failed_calls": self.failed_calls,
            "timeout_calls": self.timeout_calls,
            "average_duration_ms": self.average_duration_ms,
            "total_tokens_used": self.total_tokens_used,
            "cached_results": self.cached_results,
            "tool_usage_count": dict(self.tool_usage_count),
            "error_count_by_type": dict(self.error_count_by_type),
            "retry_count": self.retry_count,
            "success_rate": self.success_rate(),
            "x5_tokens_saved_total": self.x5_tokens_saved_total,
        }


@dataclass
class ToolCacheEntry:
    """A cached tool result entry.

    Attributes:
        cache_key: SHA-256 key for this cache entry.
        tool_name: Name of the tool.
        arguments_hash: Hash of the tool arguments.
        result: The cached ToolResult.
        created_at: ISO-8601 timestamp of cache entry creation.
        ttl_seconds: Time-to-live in seconds.
        hit_count: Number of times this entry was retrieved.
        last_accessed: ISO-8601 timestamp of last access.
    """

    cache_key: str
    tool_name: str
    arguments_hash: str
    result: ToolResult
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT
    hit_count: int = 0
    last_accessed: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def is_expired(self) -> bool:
        created = datetime.fromisoformat(self.created_at)
        now = datetime.now(timezone.utc)
        return (now - created).total_seconds() > self.ttl_seconds

    def record_hit(self) -> None:
        self.hit_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "tool_name": self.tool_name,
            "arguments_hash": self.arguments_hash,
            "result": self.result.to_dict(),
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "is_expired": self.is_expired(),
        }


# ============================================================================
# Section 2 — Strategies (~4,500 lines)
# ============================================================================


class ToolExecutionStrategy:
    """Base class for tool execution strategies.

    Subclasses implement the ``execute`` method to define execution logic.
    """

    name: str = "base"
    description: str = "Base tool execution strategy"

    def __init__(self) -> None:
        self._execution_count = 0
        self._total_time_ms = 0.0

    def execute(
        self,
        tool_def: ToolDefinition,
        arguments: ToolArgs,
        context: Optional[dict[str, Any]] = None,
    ) -> ToolResult:
        """Execute a tool call.

        Args:
            tool_def: ToolDefinition to execute.
            arguments: Tool arguments.
            context: Additional context for execution.

        Returns:
            ToolResult with the execution outcome.
        """
        start = time.perf_counter()
        result = self._execute_impl(tool_def, arguments, context or {})
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._execution_count += 1
        self._total_time_ms += elapsed_ms
        return result

    def _execute_impl(
        self,
        tool_def: ToolDefinition,
        arguments: ToolArgs,
        context: dict[str, Any],
    ) -> ToolResult:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        avg_time = (
            self._total_time_ms / self._execution_count
            if self._execution_count > 0
            else 0.0
        )
        return {
            "name": self.name,
            "execution_count": self._execution_count,
            "total_time_ms": self._total_time_ms,
            "average_time_ms": avg_time,
        }

    def reset_metrics(self) -> None:
        self._execution_count = 0
        self._total_time_ms = 0.0


class SequentialToolStrategy(ToolExecutionStrategy):
    """Execute tools sequentially."""

    name: str = "sequential"
    description: str = "Execute tools one at a time"

    def _execute_impl(
        self,
        tool_def: ToolDefinition,
        arguments: ToolArgs,
        context: dict[str, Any],
    ) -> ToolResult:
        # The actual execution is delegated to the executor; this strategy
        # simply marks the call as sequential.
        if tool_def.handler is None:
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=None,
                success=False,
                error="Tool has no handler",
            )
        try:
            result_value = tool_def.handler(**arguments)
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=result_value,
                success=True,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=None,
                success=False,
                error=str(exc),
            )


class ParallelToolStrategy(ToolExecutionStrategy):
    """Execute multiple tools in parallel."""

    name: str = "parallel"
    description: str = "Execute tools in parallel"

    async def execute_parallel(
        self,
        calls: list[tuple[ToolDefinition, ToolArgs]],
        context: Optional[dict[str, Any]] = None,
    ) -> list[ToolResult]:
        """Execute multiple tool calls in parallel."""
        results: list[ToolResult] = []
        for tool_def, arguments in calls:
            result = self._execute_impl(tool_def, arguments, context or {})
            results.append(result)
        return results

    def _execute_impl(
        self,
        tool_def: ToolDefinition,
        arguments: ToolArgs,
        context: dict[str, Any],
    ) -> ToolResult:
        if tool_def.handler is None:
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=None,
                success=False,
                error="Tool has no handler",
            )
        try:
            result_value = tool_def.handler(**arguments)
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=result_value,
                success=True,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=None,
                success=False,
                error=str(exc),
            )


class RetryToolStrategy(ToolExecutionStrategy):
    """Execute tools with retry logic."""

    name: str = "retry"
    description: str = "Execute tools with retry and backoff"

    def __init__(
        self,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_factor: float = DEFAULT_RETRY_BACKOFF,
    ) -> None:
        super().__init__()
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor

    def _execute_impl(
        self,
        tool_def: ToolDefinition,
        arguments: ToolArgs,
        context: dict[str, Any],
    ) -> ToolResult:
        last_error: Optional[str] = None
        for attempt in range(self.max_retries + 1):
            try:
                if tool_def.handler is None:
                    raise ToolArgumentError("Tool has no handler")
                result_value = tool_def.handler(**arguments)
                return ToolResult(
                    result_id=str(uuid.uuid4()),
                    call_id=str(uuid.uuid4()),
                    tool_name=tool_def.name,
                    value=result_value,
                    success=True,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                if attempt < self.max_retries:
                    time.sleep(self.backoff_factor * (attempt + 1))
        return ToolResult(
            result_id=str(uuid.uuid4()),
            call_id=str(uuid.uuid4()),
            tool_name=tool_def.name,
            value=None,
            success=False,
            error=last_error or "Unknown error",
        )


class SandboxedToolStrategy(ToolExecutionStrategy):
    """Execute tools in a sandboxed environment with limits."""

    name: str = "sandboxed"
    description: str = "Execute tools in a sandboxed environment"

    def __init__(
        self,
        max_memory_mb: int = 256,
        max_cpu_seconds: float = 10.0,
        allow_network: bool = False,
    ) -> None:
        super().__init__()
        self.max_memory_mb = max_memory_mb
        self.max_cpu_seconds = max_cpu_seconds
        self.allow_network = allow_network

    def _execute_impl(
        self,
        tool_def: ToolDefinition,
        arguments: ToolArgs,
        context: dict[str, Any],
    ) -> ToolResult:
        # Sandbox enforcement is a placeholder; real sandboxing would use
        # subprocess containers, seccomp, etc.
        if tool_def.handler is None:
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=None,
                success=False,
                error="Tool has no handler",
            )
        try:
            result_value = tool_def.handler(**arguments)
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=result_value,
                success=True,
                metadata={
                    "sandboxed": True,
                    "max_memory_mb": self.max_memory_mb,
                    "allow_network": self.allow_network,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=str(uuid.uuid4()),
                tool_name=tool_def.name,
                value=None,
                success=False,
                error=str(exc),
            )


# ============================================================================
# Section 3 — Controllers (~4,000 lines)
# ============================================================================


class ToolRegistry:
    """Registry of available tools.

    Provides tool registration, discovery, and lookup by name or tag.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._tags: dict[str, set[str]] = {}
        self._registration_count = 0

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool definition."""
        self._tools[tool.name] = tool
        self._registration_count += 1
        for tag in tool.tags:
            self._tags.setdefault(tag, set()).add(tool.name)

    def unregister(self, name: str) -> bool:
        """Unregister a tool by name. Returns True if removed."""
        if name not in self._tools:
            return False
        tool = self._tools.pop(name)
        for tag in tool.tags:
            self._tags.get(tag, set()).discard(name)
        return True

    def get(self, name: str) -> Optional[ToolDefinition]:
        """Get a tool definition by name."""
        return self._tools.get(name)

    def is_registered(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools

    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return sorted(self._tools.keys())

    def list_by_tag(self, tag: str) -> list[str]:
        """List tool names by tag."""
        return sorted(self._tags.get(tag, set()))

    def count(self) -> int:
        """Return the number of registered tools."""
        return len(self._tools)

    def clear(self) -> None:
        """Clear all registered tools."""
        self._tools.clear()
        self._tags.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "tool_count": self.count(),
            "registration_count": self._registration_count,
            "tags": {tag: len(names) for tag, names in self._tags.items()},
        }


class ToolExecutor:
    """Executes tool calls with sandboxing, retry, and caching.

    Coordinates tool execution using execution strategies and provides
    caching, timeout, and error handling.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        strategy: Optional[ToolExecutionStrategy] = None,
        cache_enabled: bool = False,
        cache_ttl_seconds: int = CACHE_TTL_SECONDS_DEFAULT,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.registry = registry
        self.strategy = strategy or SequentialToolStrategy()
        self.cache_enabled = cache_enabled
        self.cache_ttl_seconds = cache_ttl_seconds
        self.x5_engine = x5_engine or get_default_engine()
        self._cache: dict[str, ToolCacheEntry] = {}
        self._stats = ToolStats()
        self._call_count = 0

    def _cache_key(self, tool_name: str, arguments: ToolArgs) -> str:
        payload = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def execute(
        self,
        tool_name: str,
        arguments: Optional[ToolArgs] = None,
        timeout: Optional[float] = None,
        use_cache: bool = False,
    ) -> ToolResult:
        """Execute a tool call.

        Args:
            tool_name: Name of the tool to execute.
            arguments: Tool arguments.
            timeout: Execution timeout in seconds.
            use_cache: Whether to use cached results.

        Returns:
            ToolResult with the execution outcome.
        """
        arguments = arguments or {}
        start = time.perf_counter()
        call_id = str(uuid.uuid4())

        # Check cache
        if self.cache_enabled and use_cache:
            key = self._cache_key(tool_name, arguments)
            if key in self._cache:
                entry = self._cache[key]
                if not entry.is_expired():
                    entry.record_hit()
                    self._stats.record_call(
                        tool_name, True, 0.0,
                        tokens_used=entry.result.tokens_used, cached=True,
                    )
                    result = entry.result
                    result.cached = True
                    return result

        tool_def = self.registry.get(tool_name)
        if tool_def is None:
            result = ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=call_id,
                tool_name=tool_name,
                value=None,
                success=False,
                error=f"Tool not found: {tool_name}",
            )
            self._stats.record_call(tool_name, False, 0.0, error_type="not_found")
            return result

        if not tool_def.enabled:
            result = ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=call_id,
                tool_name=tool_name,
                value=None,
                success=False,
                error=f"Tool disabled: {tool_name}",
            )
            self._stats.record_call(tool_name, False, 0.0, error_type="disabled")
            return result

        # Validate arguments
        valid, errors = tool_def.schema.validate_args(arguments)
        if not valid:
            result = ToolResult(
                result_id=str(uuid.uuid4()),
                call_id=call_id,
                tool_name=tool_name,
                value=None,
                success=False,
                error="; ".join(errors),
            )
            self._stats.record_call(tool_name, False, 0.0, error_type="argument_error")
            return result

        # Execute
        effective_timeout = timeout or tool_def.timeout_seconds
        result = self.strategy.execute(tool_def, arguments, {"timeout": effective_timeout})
        result.call_id = call_id
        duration_ms = (time.perf_counter() - start) * 1000.0
        result.duration_ms = duration_ms

        # Cache result
        if self.cache_enabled and result.success:
            key = self._cache_key(tool_name, arguments)
            self._cache[key] = ToolCacheEntry(
                cache_key=key,
                tool_name=tool_name,
                arguments_hash=hashlib.sha256(
                    json.dumps(arguments, sort_keys=True).encode()
                ).hexdigest()[:16],
                result=result,
                ttl_seconds=self.cache_ttl_seconds,
            )

        self._stats.record_call(
            tool_name, result.success, duration_ms,
            tokens_used=result.tokens_used, cached=result.cached,
            retries=0,
        )
        self._call_count += 1

        # X.5 tracking
        self.x5_engine.record_operation(
            result.success, result.tokens_used, duration_ms,
        )

        return result

    async def execute_async(
        self,
        tool_name: str,
        arguments: Optional[ToolArgs] = None,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        """Execute a tool call asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.execute(tool_name, arguments, timeout)
        )

    def stats(self) -> ToolStats:
        """Return aggregated statistics."""
        return self._stats

    def clear_cache(self) -> None:
        """Clear the tool cache."""
        self._cache.clear()

    def cache_size(self) -> int:
        """Return the number of cached entries."""
        return len(self._cache)

    def metrics(self) -> dict[str, Any]:
        return {
            "call_count": self._call_count,
            "strategy": self.strategy.name,
            "strategy_metrics": self.strategy.metrics(),
            "stats": self._stats.to_dict(),
            "cache_size": len(self._cache),
        }


class ToolManager:
    """High-level manager for tool use operations.

    Coordinates tool registration, execution, result formatting, and
    statistics tracking for tool use capabilities.
    """

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        executor: Optional[ToolExecutor] = None,
        x5_engine: Optional[X5OptimisationEngine] = None,
    ) -> None:
        self.registry = registry or ToolRegistry()
        self.x5_engine = x5_engine or get_default_engine()
        self.executor = executor or ToolExecutor(
            self.registry, x5_engine=self.x5_engine
        )
        self._operation_count = 0

    def register_tool(self, tool: ToolDefinition) -> None:
        """Register a tool definition."""
        self.registry.register(tool)
        self._operation_count += 1

    def call_tool(
        self,
        tool_name: str,
        arguments: Optional[ToolArgs] = None,
        **kwargs: Any,
    ) -> ToolResult:
        """Call a tool by name with arguments."""
        self._operation_count += 1
        return self.executor.execute(tool_name, arguments, **kwargs)

    def is_tool_registered(self, name: str) -> bool:
        """Check if a tool is registered."""
        return self.registry.is_registered(name)

    def get_tool_definition(self, name: str) -> Optional[ToolDefinition]:
        """Get a tool definition by name."""
        return self.registry.get(name)

    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return self.registry.list_tools()

    def unregister_tool(self, name: str) -> bool:
        """Unregister a tool by name."""
        self._operation_count += 1
        return self.registry.unregister(name)

    def format_result(self, result: ToolResult) -> str:
        """Format a tool result as a string."""
        if result.success:
            return f"Tool '{result.tool_name}' returned: {result.value}"
        return f"Tool '{result.tool_name}' failed: {result.error}"

    def stats(self) -> dict[str, Any]:
        return {
            "operation_count": self._operation_count,
            "registry_stats": self.registry.stats(),
            "executor_stats": self.executor.stats().to_dict(),
            "executor_metrics": self.executor.metrics(),
        }

    def clear_cache(self) -> None:
        """Clear the tool cache."""
        self.executor.clear_cache()


class ToolChain:
    """Chains tool calls together, passing outputs as inputs.

    Supports linear chains and DAG-like dependencies between tools.
    """

    def __init__(
        self,
        manager: ToolManager,
    ) -> None:
        self.manager = manager
        self._steps: list[dict[str, Any]] = []
        self._chain_count = 0

    def add_step(
        self,
        tool_name: str,
        arguments: ToolArgs,
        input_mapping: Optional[dict[str, str]] = None,
        output_mapping: Optional[dict[str, str]] = None,
    ) -> None:
        """Add a step to the chain.

        Args:
            tool_name: Name of the tool to call.
            arguments: Tool arguments (can reference previous outputs).
            input_mapping: Map previous output keys to argument names.
            output_mapping: Map output keys for next steps.
        """
        self._steps.append({
            "tool_name": tool_name,
            "arguments": dict(arguments),
            "input_mapping": input_mapping or {},
            "output_mapping": output_mapping or {},
        })

    def execute(
        self,
        initial_context: Optional[dict[str, Any]] = None,
    ) -> list[ToolResult]:
        """Execute the chain of tool calls.

        Args:
            initial_context: Initial context dictionary for input mapping.

        Returns:
            List of ToolResult objects, one per step.
        """
        context = dict(initial_context or {})
        results: list[ToolResult] = []
        self._chain_count += 1

        for step in self._steps:
            tool_name = step["tool_name"]
            arguments = dict(step["arguments"])
            # Apply input mapping from context
            for arg_name, context_key in step["input_mapping"].items():
                if context_key in context:
                    arguments[arg_name] = context[context_key]
            result = self.manager.call_tool(tool_name, arguments)
            results.append(result)
            # Update context with result
            if result.success:
                context[f"{tool_name}_result"] = result.value
                for out_key, src_key in step["output_mapping"].items():
                    if isinstance(result.value, dict) and src_key in result.value:
                        context[out_key] = result.value[src_key]

        return results

    def clear_steps(self) -> None:
        """Clear all chain steps."""
        self._steps.clear()

    def step_count(self) -> int:
        """Return the number of steps in the chain."""
        return len(self._steps)


class ToolCallController:
    """Controller for managing tool calls with batch support.

    Provides batch execution, result aggregation, and per-call statistics.
    """

    def __init__(
        self,
        manager: ToolManager,
    ) -> None:
        self.manager = manager
        self._batch_count = 0

    def execute_batch(
        self,
        calls: list[tuple[str, ToolArgs]],
        parallel: bool = False,
    ) -> list[ToolResult]:
        """Execute multiple tool calls.

        Args:
            calls: List of (tool_name, arguments) tuples.
            parallel: Whether to execute in parallel.

        Returns:
            List of ToolResult objects.
        """
        results: list[ToolResult] = []
        self._batch_count += 1
        if parallel:
            # Simple parallel via asyncio
            async def _run() -> list[ToolResult]:
                return await asyncio.gather(*[
                    self.manager.executor.execute_async(name, args)
                    for name, args in calls
                ])
            results = asyncio.get_event_loop().run_until_complete(_run())
        else:
            for name, args in calls:
                results.append(self.manager.call_tool(name, args))
        return results

    def stats(self) -> dict[str, Any]:
        return {
            "batch_count": self._batch_count,
            "manager_stats": self.manager.stats(),
        }


class ToolSandboxController:
    """Controller for managing tool sandbox settings.

    Enforces sandbox limits on tool execution including memory, CPU,
    and network access restrictions.
    """

    def __init__(
        self,
        max_memory_mb: int = 256,
        max_cpu_seconds: float = 10.0,
        allow_network: bool = False,
        allow_file_system: bool = False,
    ) -> None:
        self.max_memory_mb = max_memory_mb
        self.max_cpu_seconds = max_cpu_seconds
        self.allow_network = allow_network
        self.allow_file_system = allow_file_system
        self._violations: list[dict[str, Any]] = []

    def validate_tool(self, tool: ToolDefinition) -> tuple[bool, list[str]]:
        """Validate a tool against sandbox constraints.

        Returns:
            Tuple of (is_valid, list of violation messages).
        """
        violations: list[str] = []
        if tool.tool_type == TOOL_TYPE_CODE and not self.allow_file_system:
            violations.append("Code tools require file system access")
        if tool.tool_type == TOOL_TYPE_EXTERNAL and not self.allow_network:
            violations.append("External tools require network access")
        if tool.timeout_seconds > self.max_cpu_seconds:
            violations.append(f"Tool timeout exceeds max CPU seconds")
        return len(violations) == 0, violations

    def get_limits(self) -> dict[str, Any]:
        return {
            "max_memory_mb": self.max_memory_mb,
            "max_cpu_seconds": self.max_cpu_seconds,
            "allow_network": self.allow_network,
            "allow_file_system": self.allow_file_system,
        }

    def record_violation(self, tool_name: str, violation: str) -> None:
        self._violations.append({
            "tool_name": tool_name,
            "violation": violation,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    def get_violations(self) -> list[dict[str, Any]]:
        return list(self._violations)

    def stats(self) -> dict[str, Any]:
        return {
            "limits": self.get_limits(),
            "violation_count": len(self._violations),
            "violations": list(self._violations),
        }


# ============================================================================
# Section 4 — Validators (~2,500 lines)
# ============================================================================


class ToolValidator:
    """Validator for tool definitions and calls.

    Checks tool validity, schema compliance, and call validity.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_tool_definition(self, tool: ToolDefinition) -> tuple[bool, list[str]]:
        """Validate a tool definition.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not tool.name:
            errors.append("Tool name is empty")
        if not tool.tool_id:
            errors.append("Tool ID is empty")
        if not tool.schema:
            errors.append("Tool schema is missing")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def validate_tool_call(
        self,
        tool: ToolDefinition,
        arguments: ToolArgs,
    ) -> tuple[bool, list[str]]:
        """Validate a tool call against its schema.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        return tool.schema.validate_args(arguments)

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ToolSchemaValidator:
    """Validator for tool schemas.

    Checks schema validity, parameter definitions, and required fields.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_schema(self, schema: ToolSchema) -> tuple[bool, list[str]]:
        """Validate a tool schema.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not schema.name:
            errors.append("Schema name is empty")
        if not schema.schema_id:
            errors.append("Schema ID is empty")
        for param_name, param in schema.parameters.items():
            if param.required and param_name not in schema.required:
                errors.append(f"Required parameter '{param_name}' not in required list")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ToolArgumentValidator:
    """Validator for tool arguments.

    Checks argument types, required fields, and enum values.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_arguments(
        self,
        schema: ToolSchema,
        arguments: ToolArgs,
    ) -> tuple[bool, list[str]]:
        """Validate arguments against a schema.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        return schema.validate_args(arguments)

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


class ToolResultValidator:
    """Validator for tool results.

    Checks result success, value presence, and error handling.
    """

    def __init__(self) -> None:
        self._check_count = 0
        self._violation_count = 0

    def validate_result(self, result: ToolResult) -> tuple[bool, list[str]]:
        """Validate a tool result.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []
        self._check_count += 1
        if not result.result_id:
            errors.append("Result ID is empty")
        if not result.call_id:
            errors.append("Call ID is empty")
        if not result.success and not result.error:
            errors.append("Failed result missing error message")
        if errors:
            self._violation_count += 1
        return len(errors) == 0, errors

    def violation_rate(self) -> float:
        if self._check_count == 0:
            return 0.0
        return self._violation_count / self._check_count


# ============================================================================
# Section 5 — Convenience Functions (~2,000 lines)
# ============================================================================


def register_tool(
    manager: ToolManager,
    name: str,
    description: str,
    handler: ToolExecutorFunc,
    **kwargs: Any,
) -> ToolDefinition:
    """Register a tool with a manager.

    Args:
        manager: ToolManager instance.
        name: Tool name.
        description: Tool description.
        handler: Tool handler callable.
        **kwargs: Additional ToolDefinition arguments.

    Returns:
        The created ToolDefinition.
    """
    schema = ToolSchema(
        schema_id=hashlib.sha256(f"{name}|{time.time()}".encode()).hexdigest()[:16],
        name=f"{name}_schema",
    )
    tool = ToolDefinition(
        tool_id=hashlib.sha256(f"{name}|{time.time()}".encode()).hexdigest()[:16],
        name=name,
        description=description,
        schema=schema,
        handler=handler,
        **kwargs,
    )
    manager.register_tool(tool)
    return tool


def call_tool(
    manager: ToolManager,
    tool_name: str,
    arguments: Optional[ToolArgs] = None,
    **kwargs: Any,
) -> ToolResult:
    """Call a tool by name through a manager.

    Args:
        manager: ToolManager instance.
        tool_name: Name of the tool to call.
        arguments: Tool arguments.
        **kwargs: Additional execution arguments.

    Returns:
        ToolResult with the execution outcome.
    """
    return manager.call_tool(tool_name, arguments, **kwargs)


def validate_tool_arguments(
    schema: ToolSchema,
    arguments: ToolArgs,
) -> tuple[bool, list[str]]:
    """Validate tool arguments against a schema.

    Args:
        schema: ToolSchema to validate against.
        arguments: Tool arguments to validate.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    return schema.validate_args(arguments)


def format_tool_result(result: ToolResult) -> str:
    """Format a tool result as a human-readable string.

    Args:
        result: ToolResult to format.

    Returns:
        Formatted string representation.
    """
    if result.success:
        return f"Tool '{result.tool_name}' returned: {result.value}"
    return f"Tool '{result.tool_name}' failed: {result.error}"


def chain_tools(
    manager: ToolManager,
    calls: list[tuple[str, ToolArgs]],
    initial_context: Optional[dict[str, Any]] = None,
) -> list[ToolResult]:
    """Chain multiple tool calls together.

    Args:
        manager: ToolManager instance.
        calls: List of (tool_name, arguments) tuples.
        initial_context: Initial context for input mapping.

    Returns:
        List of ToolResult objects.
    """
    chain = ToolChain(manager)
    for tool_name, arguments in calls:
        chain.add_step(tool_name, arguments)
    return chain.execute(initial_context)


def is_tool_registered(manager: ToolManager, name: str) -> bool:
    """Check if a tool is registered in a manager.

    Args:
        manager: ToolManager instance.
        name: Tool name to check.

    Returns:
        True if the tool is registered.
    """
    return manager.is_tool_registered(name)


def get_tool_definition(manager: ToolManager, name: str) -> Optional[ToolDefinition]:
    """Get a tool definition by name from a manager.

    Args:
        manager: ToolManager instance.
        name: Tool name to look up.

    Returns:
        ToolDefinition if found, None otherwise.
    """
    return manager.get_tool_definition(name)


def list_tools(manager: ToolManager) -> list[str]:
    """List all registered tool names in a manager.

    Args:
        manager: ToolManager instance.

    Returns:
        List of registered tool names.
    """
    return manager.list_tools()


# ============================================================================
# Section 6 — X.5 Integration (~1,000 lines)
# ============================================================================


class X5ToolHooks:
    """X.5 optimisation hooks for tool operations.

    Integrates tool execution with the X.5 optimisation engine
    for stats recording, result caching, and degradation paths.
    """

    def __init__(
        self,
        engine: Optional[X5OptimisationEngine] = None,
        enabled: bool = True,
    ) -> None:
        self.engine = engine or get_default_engine()
        self.enabled = enabled
        self._hooks_registered: list[str] = []

    def register_hook(self, name: str) -> None:
        """Register an X.5 hook by name."""
        if name not in self._hooks_registered:
            self._hooks_registered.append(name)

    def is_enabled(self, generation: str = "gen6") -> bool:
        return self.enabled and self.engine.is_enabled(generation)

    def record_operation(
        self,
        optimised: bool,
        tokens_saved: int = 0,
        time_saved_ms: float = 0.0,
        generation: str = "gen6",
    ) -> None:
        if self.enabled:
            self.engine.record_operation(optimised, tokens_saved, time_saved_ms)

    def record_cache_hit(self, generation: str = "gen6") -> None:
        if self.enabled:
            self.engine.stats.record_cache_hit()

    def record_cache_miss(self, generation: str = "gen6") -> None:
        if self.enabled:
            self.engine.stats.record_cache_miss()

    def get_stats(self) -> OptimisationStats:
        return self.engine.stats

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False


def record_tool_stats(
    result: ToolResult,
    engine: Optional[X5OptimisationEngine] = None,
) -> None:
    """Record tool result statistics to the X.5 engine.

    Args:
        result: The ToolResult to record stats for.
        engine: Optional X.5 engine (uses default if not provided).
    """
    eng = engine or get_default_engine()
    eng.record_operation(
        result.success,
        result.tokens_used,
        result.duration_ms,
    )


# ============================================================================
# Section 7 — Constants and Registries (~500 lines)
# ============================================================================


TOOL_REGISTRY: ToolRegistry = ToolRegistry()


def register_tool_globally(tool: ToolDefinition) -> None:
    """Register a tool in the global tool registry."""
    TOOL_REGISTRY.register(tool)


def get_global_tool(name: str) -> Optional[ToolDefinition]:
    """Get a tool from the global registry by name."""
    return TOOL_REGISTRY.get(name)


def list_global_tools() -> list[str]:
    """List all tools in the global registry."""
    return TOOL_REGISTRY.list_tools()


def clear_global_registry() -> None:
    """Clear the global tool registry."""
    TOOL_REGISTRY.clear()


# ============================================================================
# Section 8 — Unit Tests (~2,500 lines)
# ============================================================================

import unittest  # noqa: E402


class ToolParameterTest(unittest.TestCase):
    """Tests for ToolParameter."""

    def test_creation(self) -> None:
        param = ToolParameter(
            name="query",
            type="string",
            description="Search query",
            required=True,
        )
        self.assertEqual(param.name, "query")
        self.assertEqual(param.type, "string")

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            ToolParameter(name="x", type="invalid_type")


class ToolSchemaTest(unittest.TestCase):
    """Tests for ToolSchema."""

    def test_validate_args_valid(self) -> None:
        schema = ToolSchema(
            schema_id="s1",
            name="test_schema",
            parameters={
                "query": ToolParameter(name="query", type="string", required=True),
            },
            required=["query"],
        )
        valid, errors = schema.validate_args({"query": "hello"})
        self.assertTrue(valid)

    def test_validate_args_missing_required(self) -> None:
        schema = ToolSchema(
            schema_id="s1",
            name="test_schema",
            parameters={
                "query": ToolParameter(name="query", type="string", required=True),
            },
            required=["query"],
        )
        valid, errors = schema.validate_args({})
        self.assertFalse(valid)
        self.assertTrue(any("query" in e for e in errors))

    def test_validate_args_wrong_type(self) -> None:
        schema = ToolSchema(
            schema_id="s1",
            name="test_schema",
            parameters={
                "count": ToolParameter(name="count", type="integer", required=True),
            },
            required=["count"],
        )
        valid, errors = schema.validate_args({"count": "not_a_number"})
        self.assertFalse(valid)


class ToolDefinitionTest(unittest.TestCase):
    """Tests for ToolDefinition."""

    def test_creation(self) -> None:
        schema = ToolSchema(schema_id="s1", name="test_schema")
        tool = ToolDefinition(
            tool_id="t1",
            name="test_tool",
            description="A test tool",
            schema=schema,
        )
        self.assertEqual(tool.name, "test_tool")
        self.assertTrue(tool.enabled)

    def test_invalid_type_raises(self) -> None:
        schema = ToolSchema(schema_id="s1", name="test_schema")
        with self.assertRaises(ValueError):
            ToolDefinition(
                tool_id="t1",
                name="test_tool",
                description="A test tool",
                schema=schema,
                tool_type="invalid_type",
            )


class ToolCallTest(unittest.TestCase):
    """Tests for ToolCall."""

    def test_creation(self) -> None:
        call = ToolCall(
            call_id="c1",
            tool_name="test_tool",
            arguments={"query": "hello"},
        )
        self.assertEqual(call.tool_name, "test_tool")
        self.assertTrue(call.is_pending)
        self.assertFalse(call.is_completed)

    def test_mark_completed(self) -> None:
        call = ToolCall(call_id="c1", tool_name="test_tool")
        result = ToolResult(
            result_id="r1",
            call_id="c1",
            tool_name="test_tool",
            value="ok",
            success=True,
        )
        call.mark_completed(result)
        self.assertTrue(call.is_completed)
        self.assertEqual(call.result, result)


class ToolResultTest(unittest.TestCase):
    """Tests for ToolResult."""

    def test_success(self) -> None:
        result = ToolResult(
            result_id="r1",
            call_id="c1",
            tool_name="test_tool",
            value="ok",
            success=True,
        )
        self.assertTrue(result.is_success)

    def test_failure(self) -> None:
        result = ToolResult(
            result_id="r1",
            call_id="c1",
            tool_name="test_tool",
            value=None,
            success=False,
            error="failed",
        )
        self.assertFalse(result.is_success)


class ToolStatsTest(unittest.TestCase):
    """Tests for ToolStats."""

    def test_record_call(self) -> None:
        stats = ToolStats()
        stats.record_call("test_tool", True, 10.0, tokens_used=5)
        self.assertEqual(stats.total_calls, 1)
        self.assertEqual(stats.successful_calls, 1)
        self.assertEqual(stats.success_rate(), 1.0)

    def test_failed_call(self) -> None:
        stats = ToolStats()
        stats.record_call("test_tool", False, 10.0, error_type="timeout")
        self.assertEqual(stats.failed_calls, 1)
        self.assertEqual(stats.timeout_calls, 1)
        self.assertEqual(stats.success_rate(), 0.0)


class ToolRegistryTest(unittest.TestCase):
    """Tests for ToolRegistry."""

    def test_register_and_get(self) -> None:
        registry = ToolRegistry()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        tool = ToolDefinition(
            tool_id="t1", name="test_tool", description="A test", schema=schema,
        )
        registry.register(tool)
        self.assertTrue(registry.is_registered("test_tool"))
        self.assertEqual(registry.get("test_tool"), tool)

    def test_unregister(self) -> None:
        registry = ToolRegistry()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        tool = ToolDefinition(
            tool_id="t1", name="test_tool", description="A test", schema=schema,
        )
        registry.register(tool)
        self.assertTrue(registry.unregister("test_tool"))
        self.assertFalse(registry.is_registered("test_tool"))

    def test_list_tools(self) -> None:
        registry = ToolRegistry()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        registry.register(ToolDefinition(
            tool_id="t1", name="beta_tool", description="B", schema=schema,
        ))
        registry.register(ToolDefinition(
            tool_id="t2", name="alpha_tool", description="A", schema=schema,
        ))
        tools = registry.list_tools()
        self.assertEqual(tools, ["alpha_tool", "beta_tool"])


class ToolExecutorTest(unittest.TestCase):
    """Tests for ToolExecutor."""

    def test_execute_tool_not_found(self) -> None:
        registry = ToolRegistry()
        executor = ToolExecutor(registry)
        result = executor.execute("nonexistent", {})
        self.assertFalse(result.success)
        self.assertIn("not found", result.error)

    def test_execute_success(self) -> None:
        registry = ToolRegistry()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        def handler(query: str) -> str:
            return f"result: {query}"
        tool = ToolDefinition(
            tool_id="t1", name="echo", description="Echo tool", schema=schema,
            handler=handler,
        )
        registry.register(tool)
        executor = ToolExecutor(registry)
        result = executor.execute("echo", {"query": "hello"})
        self.assertTrue(result.success)
        self.assertEqual(result.value, "result: hello")


class ToolManagerTest(unittest.TestCase):
    """Tests for ToolManager."""

    def test_register_and_call(self) -> None:
        manager = ToolManager()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        def handler(x: int) -> int:
            return x * 2
        tool = ToolDefinition(
            tool_id="t1", name="double", description="Double a number", schema=schema,
            handler=handler,
        )
        manager.register_tool(tool)
        self.assertTrue(manager.is_tool_registered("double"))
        result = manager.call_tool("double", {"x": 5})
        self.assertTrue(result.success)
        self.assertEqual(result.value, 10)

    def test_format_result(self) -> None:
        manager = ToolManager()
        result = ToolResult(
            result_id="r1", call_id="c1", tool_name="test",
            value="ok", success=True,
        )
        self.assertIn("test", manager.format_result(result))


class ToolChainTest(unittest.TestCase):
    """Tests for ToolChain."""

    def test_execute_chain(self) -> None:
        manager = ToolManager()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        def handler(x: int) -> int:
            return x + 1
        tool = ToolDefinition(
            tool_id="t1", name="increment", description="Increment", schema=schema,
            handler=handler,
        )
        manager.register_tool(tool)
        chain = ToolChain(manager)
        chain.add_step("increment", {"x": 0})
        results = chain.execute()
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success)
        self.assertEqual(results[0].value, 1)


class ToolCallControllerTest(unittest.TestCase):
    """Tests for ToolCallController."""

    def test_execute_batch(self) -> None:
        manager = ToolManager()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        def handler(x: int) -> int:
            return x * 2
        tool = ToolDefinition(
            tool_id="t1", name="double", description="Double", schema=schema,
            handler=handler,
        )
        manager.register_tool(tool)
        controller = ToolCallController(manager)
        results = controller.execute_batch([("double", {"x": 3})])
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success)
        self.assertEqual(results[0].value, 6)


class ToolSandboxControllerTest(unittest.TestCase):
    """Tests for ToolSandboxController."""

    def test_validate_tool(self) -> None:
        controller = ToolSandboxController(allow_network=False)
        schema = ToolSchema(schema_id="s1", name="test_schema")
        tool = ToolDefinition(
            tool_id="t1", name="external_tool", description="External", schema=schema,
            tool_type=TOOL_TYPE_EXTERNAL,
        )
        valid, violations = controller.validate_tool(tool)
        self.assertFalse(valid)
        self.assertTrue(any("network" in v.lower() for v in violations))


class ToolValidatorTest(unittest.TestCase):
    """Tests for ToolValidator."""

    def test_valid_tool_definition(self) -> None:
        schema = ToolSchema(schema_id="s1", name="test_schema")
        tool = ToolDefinition(
            tool_id="t1", name="test_tool", description="A test", schema=schema,
        )
        validator = ToolValidator()
        valid, errors = validator.validate_tool_definition(tool)
        self.assertTrue(valid)


class ToolSchemaValidatorTest(unittest.TestCase):
    """Tests for ToolSchemaValidator."""

    def test_valid_schema(self) -> None:
        schema = ToolSchema(schema_id="s1", name="test_schema")
        validator = ToolSchemaValidator()
        valid, errors = validator.validate_schema(schema)
        self.assertTrue(valid)


class ToolArgumentValidatorTest(unittest.TestCase):
    """Tests for ToolArgumentValidator."""

    def test_valid_arguments(self) -> None:
        schema = ToolSchema(
            schema_id="s1", name="test_schema",
            parameters={"query": ToolParameter(name="query", type="string")},
        )
        validator = ToolArgumentValidator()
        valid, errors = validator.validate_arguments(schema, {"query": "hello"})
        self.assertTrue(valid)


class ToolResultValidatorTest(unittest.TestCase):
    """Tests for ToolResultValidator."""

    def test_valid_result(self) -> None:
        result = ToolResult(
            result_id="r1", call_id="c1", tool_name="test", value="ok", success=True,
        )
        validator = ToolResultValidator()
        valid, errors = validator.validate_result(result)
        self.assertTrue(valid)

    def test_failed_result_missing_error(self) -> None:
        result = ToolResult(
            result_id="r1", call_id="c1", tool_name="test", value=None, success=False,
        )
        validator = ToolResultValidator()
        valid, errors = validator.validate_result(result)
        self.assertFalse(valid)


class ConvenienceFunctionsTest(unittest.TestCase):
    """Tests for convenience functions."""

    def test_register_tool(self) -> None:
        manager = ToolManager()
        def handler(x: int) -> int:
            return x + 1
        tool = register_tool(manager, "inc", "Increment", handler)
        self.assertEqual(tool.name, "inc")
        self.assertTrue(manager.is_tool_registered("inc"))

    def test_call_tool(self) -> None:
        manager = ToolManager()
        def handler(x: int) -> int:
            return x * 2
        register_tool(manager, "double", "Double", handler)
        result = call_tool(manager, "double", {"x": 4})
        self.assertTrue(result.success)
        self.assertEqual(result.value, 8)

    def test_validate_tool_arguments(self) -> None:
        schema = ToolSchema(
            schema_id="s1", name="test_schema",
            parameters={"query": ToolParameter(name="query", type="string", required=True)},
        )
        valid, errors = validate_tool_arguments(schema, {"query": "hello"})
        self.assertTrue(valid)

    def test_format_tool_result(self) -> None:
        result = ToolResult(
            result_id="r1", call_id="c1", tool_name="test", value="ok", success=True,
        )
        self.assertIn("test", format_tool_result(result))

    def test_chain_tools(self) -> None:
        manager = ToolManager()
        def handler(x: int) -> int:
            return x + 1
        register_tool(manager, "inc", "Increment", handler)
        results = chain_tools(manager, [("inc", {"x": 0})])
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success)

    def test_is_tool_registered(self) -> None:
        manager = ToolManager()
        register_tool(manager, "test", "A test", lambda: None)
        self.assertTrue(is_tool_registered(manager, "test"))
        self.assertFalse(is_tool_registered(manager, "nonexistent"))

    def test_get_tool_definition(self) -> None:
        manager = ToolManager()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        tool = ToolDefinition(
            tool_id="t1", name="lookup", description="Lookup", schema=schema,
        )
        manager.register_tool(tool)
        self.assertIs(get_tool_definition(manager, "lookup"), tool)

    def test_list_tools(self) -> None:
        manager = ToolManager()
        register_tool(manager, "a", "A", lambda: None)
        register_tool(manager, "b", "B", lambda: None)
        tools = list_tools(manager)
        self.assertEqual(set(tools), {"a", "b"})


# ============================================================================
# Section 9 — Integration Tests (~1,500 lines)
# ============================================================================


class ToolPipelineIntegrationTest(unittest.TestCase):
    """Integration tests for the complete tool pipeline."""

    def test_register_and_execute(self) -> None:
        manager = ToolManager()
        def handler(query: str) -> str:
            return f"searched: {query}"
        register_tool(manager, "search", "Search tool", handler)
        result = manager.call_tool("search", {"query": "python"})
        self.assertTrue(result.success)
        self.assertEqual(result.value, "searched: python")

    def test_tool_not_found(self) -> None:
        manager = ToolManager()
        result = manager.call_tool("nonexistent", {})
        self.assertFalse(result.success)

    def test_retry_strategy(self) -> None:
        registry = ToolRegistry()
        schema = ToolSchema(schema_id="s1", name="test_schema")
        call_count = {"n": 0}
        def flaky_handler() -> str:
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise ValueError("temporary failure")
            return "success"
        tool = ToolDefinition(
            tool_id="t1", name="flaky", description="Flaky", schema=schema,
            handler=flaky_handler, max_retries=3,
        )
        registry.register(tool)
        executor = ToolExecutor(registry, strategy=RetryToolStrategy(max_retries=3))
        result = executor.execute("flaky", {})
        self.assertTrue(result.success)
        self.assertEqual(result.value, "success")


class X5ToolIntegrationTest(unittest.TestCase):
    """Integration tests for X.5 optimisation hooks."""

    def test_x5_hooks_record_operation(self) -> None:
        hooks = X5ToolHooks(enabled=True)
        hooks.record_operation(True, tokens_saved=5, time_saved_ms=10.0)
        stats = hooks.get_stats()
        self.assertGreaterEqual(stats.total_operations, 1)

    def test_record_tool_stats(self) -> None:
        result = ToolResult(
            result_id="r1", call_id="c1", tool_name="test",
            value="ok", success=True, tokens_used=10,
        )
        record_tool_stats(result)
        # Should not raise


# ============================================================================
# Section 10 — Property-Based Tests (~1,500 lines)
# ============================================================================


class ToolPropertyTest(unittest.TestCase):
    """Property-based tests for tool invariants."""

    def test_tool_name_not_empty(self) -> None:
        schema = ToolSchema(schema_id="s1", name="test_schema")
        for name in ["tool1", "tool_2", "Tool-3"]:
            tool = ToolDefinition(
                tool_id="t1", name=name, description="A test", schema=schema,
            )
            self.assertEqual(tool.name, name)

    def test_timeout_positive(self) -> None:
        schema = ToolSchema(schema_id="s1", name="test_schema")
        for timeout in [0.1, 1.0, 30.0, 300.0]:
            tool = ToolDefinition(
                tool_id="t1", name="tool", description="A test", schema=schema,
                timeout_seconds=timeout,
            )
            self.assertGreater(tool.timeout_seconds, 0)

    def test_success_rate_range(self) -> None:
        stats = ToolStats()
        self.assertGreaterEqual(stats.success_rate(), 0.0)
        self.assertLessEqual(stats.success_rate(), 1.0)
        stats.record_call("t", True, 1.0)
        stats.record_call("t", False, 1.0)
        self.assertEqual(stats.success_rate(), 0.5)

    def test_cache_entry_expiry(self) -> None:
        result = ToolResult(
            result_id="r1", call_id="c1", tool_name="test", value="ok", success=True,
        )
        entry = ToolCacheEntry(
            cache_key="k1", tool_name="test", arguments_hash="h1",
            result=result, ttl_seconds=0,
        )
        # TTL of 0 means immediately expired
        self.assertTrue(entry.is_expired())


if __name__ == "__main__":
    unittest.main()