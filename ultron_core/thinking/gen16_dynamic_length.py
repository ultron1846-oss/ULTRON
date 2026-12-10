"""
Generation 16 — Dynamic thinking length.

Early-exit thinking and dynamic budget extension.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
import uuid
from typing import Any, Optional

from ultron_core.lm import UltronLM

# ---------------------------------------------------------------------------
# Expanded data structures (batch 1)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetSnapshot:
    """A snapshot of thinking budget state at a point in time."""

    snapshot_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    snapshot_type: str = "thinking_budget"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    budget_requested: int = 0
    budget_used: int = 0
    tokens_saved: int = 0
    early_exit: bool = False
    budget_extended: bool = False
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "session_id": self.session_id,
            "snapshot_type": self.snapshot_type,
            "timestamp": self.timestamp,
            "budget_requested": self.budget_requested,
            "budget_used": self.budget_used,
            "tokens_saved": self.tokens_saved,
            "early_exit": self.early_exit,
            "budget_extended": self.budget_extended,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetSnapshot":
        return cls(
            snapshot_id=data.get("snapshot_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            snapshot_type=data.get("snapshot_type", "thinking_budget"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            budget_requested=data.get("budget_requested", 0),
            budget_used=data.get("budget_used", 0),
            tokens_saved=data.get("tokens_saved", 0),
            early_exit=data.get("early_exit", False),
            budget_extended=data.get("budget_extended", False),
            state=data.get("state", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetSnapshot):
            return NotImplemented
        return self.snapshot_id == other.snapshot_id

    def __hash__(self) -> int:
        return hash(self.snapshot_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetSnapshot(type={self.snapshot_type}, used={self.budget_used})"


@dataclass
class ThinkingEarlyExitRecord:
    """A record of an early exit event."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    exit_type: str = "early_exit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    thinking_text: str = ""
    exit_reason: str = "early_exit_signaled"
    tokens_saved: int = 0
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "exit_type": self.exit_type,
            "timestamp": self.timestamp,
            "thinking_text": self.thinking_text,
            "exit_reason": self.exit_reason,
            "tokens_saved": self.tokens_saved,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            exit_type=data.get("exit_type", "early_exit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            thinking_text=data.get("thinking_text", ""),
            exit_reason=data.get("exit_reason", "early_exit_signaled"),
            tokens_saved=data.get("tokens_saved", 0),
            confidence=data.get("confidence", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitRecord(type={self.exit_type}, saved={self.tokens_saved})"


@dataclass
class ThinkingExtensionRecord:
    """A record of a budget extension event."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    extension_type: str = "budget_extension"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    original_budget: int = 0
    extension_amount: int = 0
    final_budget: int = 0
    tokens_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "extension_type": self.extension_type,
            "timestamp": self.timestamp,
            "original_budget": self.original_budget,
            "extension_amount": self.extension_amount,
            "final_budget": self.final_budget,
            "tokens_used": self.tokens_used,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            extension_type=data.get("extension_type", "budget_extension"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            original_budget=data.get("original_budget", 0),
            extension_amount=data.get("extension_amount", 0),
            final_budget=data.get("final_budget", 0),
            tokens_used=data.get("tokens_used", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionRecord(type={self.extension_type}, amount={self.extension_amount})"


@dataclass
class ThinkingLengthAdaptation:
    """A record of thinking length adaptation."""

    adaptation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    adaptation_type: str = "length_adaptation"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    requested: int = 0
    used: int = 0
    adapted: int = 0
    early_exit: bool = False
    extended: bool = False
    reason: str = "budget_exhausted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "adaptation_id": self.adaptation_id,
            "session_id": self.session_id,
            "adaptation_type": self.adaptation_type,
            "timestamp": self.timestamp,
            "requested": self.requested,
            "used": self.used,
            "adapted": self.adapted,
            "early_exit": self.early_exit,
            "extended": self.extended,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthAdaptation":
        return cls(
            adaptation_id=data.get("adaptation_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            adaptation_type=data.get("adaptation_type", "length_adaptation"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            requested=data.get("requested", 0),
            used=data.get("used", 0),
            adapted=data.get("adapted", 0),
            early_exit=data.get("early_exit", False),
            extended=data.get("extended", False),
            reason=data.get("reason", "budget_exhausted"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthAdaptation):
            return NotImplemented
        return self.adaptation_id == other.adaptation_id

    def __hash__(self) -> int:
        return hash(self.adaptation_id)

    def __str__(self) -> str:
        return f"ThinkingLengthAdaptation(type={self.adaptation_type}, adapted={self.adapted})"


@dataclass
class ThinkingTokenUsage:
    """A record of thinking token usage."""

    usage_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    usage_type: str = "token_usage"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tokens_requested: int = 0
    tokens_used: int = 0
    tokens_saved: int = 0
    efficiency: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "usage_id": self.usage_id,
            "session_id": self.session_id,
            "usage_type": self.usage_type,
            "timestamp": self.timestamp,
            "tokens_requested": self.tokens_requested,
            "tokens_used": self.tokens_used,
            "tokens_saved": self.tokens_saved,
            "efficiency": self.efficiency,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsage":
        return cls(
            usage_id=data.get("usage_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            usage_type=data.get("usage_type", "token_usage"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            tokens_requested=data.get("tokens_requested", 0),
            tokens_used=data.get("tokens_used", 0),
            tokens_saved=data.get("tokens_saved", 0),
            efficiency=data.get("efficiency", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsage):
            return NotImplemented
        return self.usage_id == other.usage_id

    def __hash__(self) -> int:
        return hash(self.usage_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsage(type={self.usage_type}, used={self.tokens_used})"


@dataclass
class ThinkingControlResult:
    """A result of thinking length control."""

    control_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    control_type: str = "length_control"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    early_exit: bool = False
    budget_extended: bool = False
    tokens_saved: int = 0
    final_budget: int = 0
    exit_reason: str = "budget_exhausted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_id": self.control_id,
            "session_id": self.session_id,
            "control_type": self.control_type,
            "timestamp": self.timestamp,
            "early_exit": self.early_exit,
            "budget_extended": self.budget_extended,
            "tokens_saved": self.tokens_saved,
            "final_budget": self.final_budget,
            "exit_reason": self.exit_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlResult":
        return cls(
            control_id=data.get("control_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            control_type=data.get("control_type", "length_control"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            early_exit=data.get("early_exit", False),
            budget_extended=data.get("budget_extended", False),
            tokens_saved=data.get("tokens_saved", 0),
            final_budget=data.get("final_budget", 0),
            exit_reason=data.get("exit_reason", "budget_exhausted"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlResult):
            return NotImplemented
        return self.control_id == other.control_id

    def __hash__(self) -> int:
        return hash(self.control_id)

    def __str__(self) -> str:
        return f"ThinkingControlResult(type={self.control_type}, saved={self.tokens_saved})"


@dataclass
class ThinkingGenerationMetrics:
    """Metrics for thinking generation."""

    metrics_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metrics_type: str = "generation_metrics"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_thinking_time_ms: float = 0.0
    total_tokens_used: int = 0
    total_tokens_saved: int = 0
    early_exit_count: int = 0
    extension_count: int = 0
    average_efficiency: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics_id": self.metrics_id,
            "session_id": self.session_id,
            "metrics_type": self.metrics_type,
            "timestamp": self.timestamp,
            "total_thinking_time_ms": self.total_thinking_time_ms,
            "total_tokens_used": self.total_tokens_used,
            "total_tokens_saved": self.total_tokens_saved,
            "early_exit_count": self.early_exit_count,
            "extension_count": self.extension_count,
            "average_efficiency": self.average_efficiency,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingGenerationMetrics":
        return cls(
            metrics_id=data.get("metrics_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metrics_type=data.get("metrics_type", "generation_metrics"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            total_thinking_time_ms=data.get("total_thinking_time_ms", 0.0),
            total_tokens_used=data.get("total_tokens_used", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            early_exit_count=data.get("early_exit_count", 0),
            extension_count=data.get("extension_count", 0),
            average_efficiency=data.get("average_efficiency", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingGenerationMetrics):
            return NotImplemented
        return self.metrics_id == other.metrics_id

    def __hash__(self) -> int:
        return hash(self.metrics_id)

    def __str__(self) -> str:
        return f"ThinkingGenerationMetrics(type={self.metrics_type}, used={self.total_tokens_used})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 1)
# ---------------------------------------------------------------------------


class ThinkingBudgetSnapshotStrategy:
    """Strategy for creating thinking budget snapshots."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_snapshot"

    def snapshot(
        self,
        budget_requested: int,
        budget_used: int,
        tokens_saved: int,
        early_exit: bool,
        budget_extended: bool,
        session_id: str = "",
    ) -> ThinkingBudgetSnapshot:
        """Create a thinking budget snapshot."""
        return ThinkingBudgetSnapshot(
            session_id=session_id,
            snapshot_type="thinking_budget",
            budget_requested=budget_requested,
            budget_used=budget_used,
            tokens_saved=tokens_saved,
            early_exit=early_exit,
            budget_extended=budget_extended,
        )


class ThinkingEarlyExitStrategy:
    """Strategy for recording early exit events."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_early_exit"

    def record(
        self,
        session_id: str,
        thinking_text: str,
        exit_reason: str,
        tokens_saved: int,
        confidence: float = 0.0,
    ) -> ThinkingEarlyExitRecord:
        """Record an early exit event."""
        return ThinkingEarlyExitRecord(
            session_id=session_id,
            exit_type="early_exit",
            thinking_text=thinking_text,
            exit_reason=exit_reason,
            tokens_saved=tokens_saved,
            confidence=confidence,
        )


class ThinkingExtensionStrategy:
    """Strategy for recording budget extension events."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_extension"

    def record(
        self,
        session_id: str,
        original_budget: int,
        extension_amount: int,
        final_budget: int,
        tokens_used: int,
    ) -> ThinkingExtensionRecord:
        """Record a budget extension event."""
        return ThinkingExtensionRecord(
            session_id=session_id,
            extension_type="budget_extension",
            original_budget=original_budget,
            extension_amount=extension_amount,
            final_budget=final_budget,
            tokens_used=tokens_used,
        )


class ThinkingLengthAdaptationStrategy:
    """Strategy for recording thinking length adaptations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_length_adaptation"

    def record(
        self,
        session_id: str,
        requested: int,
        used: int,
        adapted: int,
        early_exit: bool,
        extended: bool,
        reason: str,
    ) -> ThinkingLengthAdaptation:
        """Record a thinking length adaptation."""
        return ThinkingLengthAdaptation(
            session_id=session_id,
            adaptation_type="length_adaptation",
            requested=requested,
            used=used,
            adapted=adapted,
            early_exit=early_exit,
            extended=extended,
            reason=reason,
        )


class ThinkingTokenUsageStrategy:
    """Strategy for recording thinking token usage."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_token_usage"

    def record(
        self,
        session_id: str,
        tokens_requested: int,
        tokens_used: int,
        tokens_saved: int,
        efficiency: float = 0.0,
    ) -> ThinkingTokenUsage:
        """Record thinking token usage."""
        return ThinkingTokenUsage(
            session_id=session_id,
            usage_type="token_usage",
            tokens_requested=tokens_requested,
            tokens_used=tokens_used,
            tokens_saved=tokens_saved,
            efficiency=efficiency,
        )


class ThinkingControlResultStrategy:
    """Strategy for creating thinking control results."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_control_result"

    def create(
        self,
        session_id: str,
        early_exit: bool,
        budget_extended: bool,
        tokens_saved: int,
        final_budget: int,
        exit_reason: str,
    ) -> ThinkingControlResult:
        """Create a thinking control result."""
        return ThinkingControlResult(
            session_id=session_id,
            control_type="length_control",
            early_exit=early_exit,
            budget_extended=budget_extended,
            tokens_saved=tokens_saved,
            final_budget=final_budget,
            exit_reason=exit_reason,
        )


class ThinkingGenerationMetricsStrategy:
    """Strategy for creating thinking generation metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_generation_metrics"

    def create(
        self,
        session_id: str,
        total_thinking_time_ms: float,
        total_tokens_used: int,
        total_tokens_saved: int,
        early_exit_count: int,
        extension_count: int,
        average_efficiency: float,
    ) -> ThinkingGenerationMetrics:
        """Create thinking generation metrics."""
        return ThinkingGenerationMetrics(
            session_id=session_id,
            metrics_type="generation_metrics",
            total_thinking_time_ms=total_thinking_time_ms,
            total_tokens_used=total_tokens_used,
            total_tokens_saved=total_tokens_saved,
            early_exit_count=early_exit_count,
            extension_count=extension_count,
            average_efficiency=average_efficiency,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 1)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetSnapshot"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetSnapshot":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetSnapshotController:
    """Controls thinking budget snapshot creation."""

    _instance: Optional["ThinkingBudgetSnapshot"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetSnapshot":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetSnapshotStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetSnapshotStrategy()
        self._snapshot_count = 0

        self._initialized = True
    def snapshot(
        self,
        budget_requested: int,
        budget_used: int,
        tokens_saved: int,
        early_exit: bool,
        budget_extended: bool,
        session_id: str = "",
    ) -> ThinkingBudgetSnapshot:
        """Create a thinking budget snapshot."""
        self._snapshot_count += 1
        return self.strategy.snapshot(
            budget_requested, budget_used, tokens_saved, early_exit, budget_extended, session_id
        )

    def snapshot_count(self) -> int:
        return self._snapshot_count


    _instance: Optional["ThinkingEarlyExit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitController:
    """Controls early exit recording."""

    _instance: Optional["ThinkingEarlyExit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitStrategy()
        self._record_count = 0

        self._initialized = True
    def record(
        self,
        session_id: str,
        thinking_text: str,
        exit_reason: str,
        tokens_saved: int,
        confidence: float = 0.0,
    ) -> ThinkingEarlyExitRecord:
        """Record an early exit event."""
        self._record_count += 1
        return self.strategy.record(session_id, thinking_text, exit_reason, tokens_saved, confidence)

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingExtension"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtension":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionController:
    """Controls budget extension recording."""

    _instance: Optional["ThinkingExtension"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtension":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionStrategy()
        self._record_count = 0

        self._initialized = True
    def record(
        self,
        session_id: str,
        original_budget: int,
        extension_amount: int,
        final_budget: int,
        tokens_used: int,
    ) -> ThinkingExtensionRecord:
        """Record a budget extension event."""
        self._record_count += 1
        return self.strategy.record(session_id, original_budget, extension_amount, final_budget, tokens_used)

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingLengthAdaptation"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthAdaptation":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthAdaptationController:
    """Controls thinking length adaptation recording."""

    _instance: Optional["ThinkingLengthAdaptation"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthAdaptation":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthAdaptationStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthAdaptationStrategy()
        self._record_count = 0

        self._initialized = True
    def record(
        self,
        session_id: str,
        requested: int,
        used: int,
        adapted: int,
        early_exit: bool,
        extended: bool,
        reason: str,
    ) -> ThinkingLengthAdaptation:
        """Record a thinking length adaptation."""
        self._record_count += 1
        return self.strategy.record(
            session_id, requested, used, adapted, early_exit, extended, reason
        )

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingTokenUsage"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsage":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageController:
    """Controls thinking token usage recording."""

    _instance: Optional["ThinkingTokenUsage"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsage":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageStrategy()
        self._record_count = 0

        self._initialized = True
    def record(
        self,
        session_id: str,
        tokens_requested: int,
        tokens_used: int,
        tokens_saved: int,
        efficiency: float = 0.0,
    ) -> ThinkingTokenUsage:
        """Record thinking token usage."""
        self._record_count += 1
        return self.strategy.record(session_id, tokens_requested, tokens_used, tokens_saved, efficiency)

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingControlResult"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlResult":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlResultController:
    """Controls thinking control result creation."""

    _instance: Optional["ThinkingControlResult"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlResult":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlResultStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlResultStrategy()
        self._result_count = 0

        self._initialized = True
    def create(
        self,
        session_id: str,
        early_exit: bool,
        budget_extended: bool,
        tokens_saved: int,
        final_budget: int,
        exit_reason: str,
    ) -> ThinkingControlResult:
        """Create a thinking control result."""
        self._result_count += 1
        return self.strategy.create(
            session_id, early_exit, budget_extended, tokens_saved, final_budget, exit_reason
        )

    def result_count(self) -> int:
        return self._result_count


    _instance: Optional["ThinkingGenerationMetrics"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingGenerationMetrics":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingGenerationMetricsController:
    """Controls thinking generation metrics creation."""

    _instance: Optional["ThinkingGenerationMetrics"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingGenerationMetrics":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingGenerationMetricsStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingGenerationMetricsStrategy()
        self._metrics_count = 0

        self._initialized = True
    def create(
        self,
        session_id: str,
        total_thinking_time_ms: float,
        total_tokens_used: int,
        total_tokens_saved: int,
        early_exit_count: int,
        extension_count: int,
        average_efficiency: float,
    ) -> ThinkingGenerationMetrics:
        """Create thinking generation metrics."""
        self._metrics_count += 1
        return self.strategy.create(
            session_id,
            total_thinking_time_ms,
            total_tokens_used,
            total_tokens_saved,
            early_exit_count,
            extension_count,
            average_efficiency,
        )

    def metrics_count(self) -> int:
        return self._metrics_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 1)
# ---------------------------------------------------------------------------


class ThinkingBudgetSnapshotValidator:
    """Validates thinking budget snapshots."""

    @staticmethod
    def validate(snapshot: ThinkingBudgetSnapshot) -> list[str]:
        errors: list[str] = []
        if snapshot.budget_requested < 0:
            errors.append("budget_requested cannot be negative")
        if snapshot.budget_used < 0:
            errors.append("budget_used cannot be negative")
        if snapshot.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        return errors


class ThinkingEarlyExitValidator:
    """Validates early exit records."""

    @staticmethod
    def validate(record: ThinkingEarlyExitRecord) -> list[str]:
        errors: list[str] = []
        if not record.exit_reason:
            errors.append("exit_reason is required")
        if record.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if not (0.0 <= record.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        return errors


class ThinkingExtensionValidator:
    """Validates budget extension records."""

    @staticmethod
    def validate(record: ThinkingExtensionRecord) -> list[str]:
        errors: list[str] = []
        if record.original_budget < 0:
            errors.append("original_budget cannot be negative")
        if record.extension_amount < 0:
            errors.append("extension_amount cannot be negative")
        if record.final_budget < record.original_budget:
            errors.append("final_budget cannot be less than original_budget")
        return errors


class ThinkingLengthAdaptationValidator:
    """Validates thinking length adaptations."""

    @staticmethod
    def validate(adaptation: ThinkingLengthAdaptation) -> list[str]:
        errors: list[str] = []
        if adaptation.requested < 0:
            errors.append("requested cannot be negative")
        if adaptation.used < 0:
            errors.append("used cannot be negative")
        if adaptation.adapted < 0:
            errors.append("adapted cannot be negative")
        return errors


class ThinkingTokenUsageValidator:
    """Validates thinking token usage records."""

    @staticmethod
    def validate(record: ThinkingTokenUsage) -> list[str]:
        errors: list[str] = []
        if record.tokens_requested < 0:
            errors.append("tokens_requested cannot be negative")
        if record.tokens_used < 0:
            errors.append("tokens_used cannot be negative")
        if record.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if not (0.0 <= record.efficiency <= 1.0):
            errors.append("efficiency must be between 0 and 1")
        return errors


class ThinkingControlResultValidator:
    """Validates thinking control results."""

    @staticmethod
    def validate(result: ThinkingControlResult) -> list[str]:
        errors: list[str] = []
        if result.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if result.final_budget < 0:
            errors.append("final_budget cannot be negative")
        if not result.exit_reason:
            errors.append("exit_reason is required")
        return errors


class ThinkingGenerationMetricsValidator:
    """Validates thinking generation metrics."""

    @staticmethod
    def validate(metrics: ThinkingGenerationMetrics) -> list[str]:
        errors: list[str] = []
        if metrics.total_thinking_time_ms < 0:
            errors.append("total_thinking_time_ms cannot be negative")
        if metrics.total_tokens_used < 0:
            errors.append("total_tokens_used cannot be negative")
        if metrics.total_tokens_saved < 0:
            errors.append("total_tokens_saved cannot be negative")
        if metrics.early_exit_count < 0:
            errors.append("early_exit_count cannot be negative")
        if metrics.extension_count < 0:
            errors.append("extension_count cannot be negative")
        if not (0.0 <= metrics.average_efficiency <= 1.0):
            errors.append("average_efficiency must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 1)
# ---------------------------------------------------------------------------


def create_thinking_budget_snapshot(
    session_id: str,
    budget_requested: int,
    budget_used: int,
    tokens_saved: int,
    early_exit: bool,
    budget_extended: bool,
) -> ThinkingBudgetSnapshot:
    """Create a thinking budget snapshot."""
    return ThinkingBudgetSnapshot(
        session_id=session_id,
        budget_requested=budget_requested,
        budget_used=budget_used,
        tokens_saved=tokens_saved,
        early_exit=early_exit,
        budget_extended=budget_extended,
    )


def record_thinking_early_exit(
    session_id: str,
    thinking_text: str,
    exit_reason: str,
    tokens_saved: int,
    confidence: float = 0.0,
) -> ThinkingEarlyExitRecord:
    """Record an early exit event."""
    return ThinkingEarlyExitRecord(
        session_id=session_id,
        thinking_text=thinking_text,
        exit_reason=exit_reason,
        tokens_saved=tokens_saved,
        confidence=confidence,
    )


def record_thinking_extension(
    session_id: str,
    original_budget: int,
    extension_amount: int,
    final_budget: int,
    tokens_used: int,
) -> ThinkingExtensionRecord:
    """Record a budget extension event."""
    return ThinkingExtensionRecord(
        session_id=session_id,
        original_budget=original_budget,
        extension_amount=extension_amount,
        final_budget=final_budget,
        tokens_used=tokens_used,
    )


def record_thinking_length_adaptation(
    session_id: str,
    requested: int,
    used: int,
    adapted: int,
    early_exit: bool,
    extended: bool,
    reason: str,
) -> ThinkingLengthAdaptation:
    """Record a thinking length adaptation."""
    return ThinkingLengthAdaptation(
        session_id=session_id,
        requested=requested,
        used=used,
        adapted=adapted,
        early_exit=early_exit,
        extended=extended,
        reason=reason,
    )


def record_thinking_token_usage(
    session_id: str,
    tokens_requested: int,
    tokens_used: int,
    tokens_saved: int,
    efficiency: float = 0.0,
) -> ThinkingTokenUsage:
    """Record thinking token usage."""
    return ThinkingTokenUsage(
        session_id=session_id,
        tokens_requested=tokens_requested,
        tokens_used=tokens_used,
        tokens_saved=tokens_saved,
        efficiency=efficiency,
    )


def create_thinking_control_result(
    session_id: str,
    early_exit: bool,
    budget_extended: bool,
    tokens_saved: int,
    final_budget: int,
    exit_reason: str,
) -> ThinkingControlResult:
    """Create a thinking control result."""
    return ThinkingControlResult(
        session_id=session_id,
        early_exit=early_exit,
        budget_extended=budget_extended,
        tokens_saved=tokens_saved,
        final_budget=final_budget,
        exit_reason=exit_reason,
    )


def create_thinking_generation_metrics(
    session_id: str,
    total_thinking_time_ms: float,
    total_tokens_used: int,
    total_tokens_saved: int,
    early_exit_count: int,
    extension_count: int,
    average_efficiency: float,
) -> ThinkingGenerationMetrics:
    """Create thinking generation metrics."""
    return ThinkingGenerationMetrics(
        session_id=session_id,
        total_thinking_time_ms=total_thinking_time_ms,
        total_tokens_used=total_tokens_used,
        total_tokens_saved=total_tokens_saved,
        early_exit_count=early_exit_count,
        extension_count=extension_count,
        average_efficiency=average_efficiency,
    )


def snapshot_thinking_budget(
    budget_requested: int,
    budget_used: int,
    tokens_saved: int,
    early_exit: bool,
    budget_extended: bool,
    session_id: str = "",
) -> ThinkingBudgetSnapshot:
    """Create a thinking budget snapshot via controller."""
    controller = ThinkingBudgetSnapshotController()
    return controller.snapshot(budget_requested, budget_used, tokens_saved, early_exit, budget_extended, session_id)


def snapshot_thinking_early_exit(
    session_id: str,
    thinking_text: str,
    exit_reason: str,
    tokens_saved: int,
    confidence: float = 0.0,
) -> ThinkingEarlyExitRecord:
    """Record an early exit event via controller."""
    controller = ThinkingEarlyExitController()
    return controller.record(session_id, thinking_text, exit_reason, tokens_saved, confidence)


def snapshot_thinking_extension(
    session_id: str,
    original_budget: int,
    extension_amount: int,
    final_budget: int,
    tokens_used: int,
) -> ThinkingExtensionRecord:
    """Record a budget extension event via controller."""
    controller = ThinkingExtensionController()
    return controller.record(session_id, original_budget, extension_amount, final_budget, tokens_used)


def snapshot_thinking_length_adaptation(
    session_id: str,
    requested: int,
    used: int,
    adapted: int,
    early_exit: bool,
    extended: bool,
    reason: str,
) -> ThinkingLengthAdaptation:
    """Record a thinking length adaptation via controller."""
    controller = ThinkingLengthAdaptationController()
    return controller.record(session_id, requested, used, adapted, early_exit, extended, reason)


def snapshot_thinking_token_usage(
    session_id: str,
    tokens_requested: int,
    tokens_used: int,
    tokens_saved: int,
    efficiency: float = 0.0,
) -> ThinkingTokenUsage:
    """Record thinking token usage via controller."""
    controller = ThinkingTokenUsageController()
    return controller.record(session_id, tokens_requested, tokens_used, tokens_saved, efficiency)


def snapshot_thinking_control_result(
    session_id: str,
    early_exit: bool,
    budget_extended: bool,
    tokens_saved: int,
    final_budget: int,
    exit_reason: str,
) -> ThinkingControlResult:
    """Create a thinking control result via controller."""
    controller = ThinkingControlResultController()
    return controller.create(session_id, early_exit, budget_extended, tokens_saved, final_budget, exit_reason)


def snapshot_thinking_generation_metrics(
    session_id: str,
    total_thinking_time_ms: float,
    total_tokens_used: int,
    total_tokens_saved: int,
    early_exit_count: int,
    extension_count: int,
    average_efficiency: float,
) -> ThinkingGenerationMetrics:
    """Create thinking generation metrics via controller."""
    controller = ThinkingGenerationMetricsController()
    return controller.create(
        session_id,
        total_thinking_time_ms,
        total_tokens_used,
        total_tokens_saved,
        early_exit_count,
        extension_count,
        average_efficiency,
    )


def validate_thinking_budget_snapshot(
    snapshot: ThinkingBudgetSnapshot,
) -> list[str]:
    """Validate a thinking budget snapshot."""
    return ThinkingBudgetSnapshotValidator.validate(snapshot)


def validate_thinking_early_exit(
    record: ThinkingEarlyExitRecord,
) -> list[str]:
    """Validate an early exit record."""
    return ThinkingEarlyExitValidator.validate(record)


def validate_thinking_extension(
    record: ThinkingExtensionRecord,
) -> list[str]:
    """Validate a budget extension record."""
    return ThinkingExtensionValidator.validate(record)


def validate_thinking_length_adaptation(
    adaptation: ThinkingLengthAdaptation,
) -> list[str]:
    """Validate a thinking length adaptation."""
    return ThinkingLengthAdaptationValidator.validate(adaptation)


def validate_thinking_token_usage(
    record: ThinkingTokenUsage,
) -> list[str]:
    """Validate a thinking token usage record."""
    return ThinkingTokenUsageValidator.validate(record)


def validate_thinking_control_result(
    result: ThinkingControlResult,
) -> list[str]:
    """Validate a thinking control result."""
    return ThinkingControlResultValidator.validate(result)


def validate_thinking_generation_metrics(
    metrics: ThinkingGenerationMetrics,
) -> list[str]:
    """Validate thinking generation metrics."""
    return ThinkingGenerationMetricsValidator.validate(metrics)


def compute_thinking_snapshot_summary(
    snapshots: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking budget snapshots."""
    if not snapshots:
        return {"count": 0, "total_saved": 0}
    total_saved = sum(getattr(s, "tokens_saved", 0) for s in snapshots)
    return {"count": len(snapshots), "total_saved": total_saved}


def compute_thinking_early_exit_summary(
    records: list[Any],
) -> dict[str, Any]:
    """Compute a summary of early exit records."""
    if not records:
        return {"count": 0, "total_saved": 0}
    total_saved = sum(getattr(r, "tokens_saved", 0) for r in records)
    return {"count": len(records), "total_saved": total_saved}


def compute_thinking_extension_summary(
    records: list[Any],
) -> dict[str, Any]:
    """Compute a summary of extension records."""
    if not records:
        return {"count": 0, "total_extended": 0}
    total_extended = sum(getattr(r, "extension_amount", 0) for r in records)
    return {"count": len(records), "total_extended": total_extended}


def compute_thinking_adaptation_summary(
    adaptations: list[Any],
) -> dict[str, Any]:
    """Compute a summary of adaptations."""
    if not adaptations:
        return {"count": 0, "total_adapted": 0}
    total_adapted = sum(getattr(a, "adapted", 0) for a in adaptations)
    return {"count": len(adaptations), "total_adapted": total_adapted}


def compute_thinking_token_usage_summary(
    usages: list[Any],
) -> dict[str, Any]:
    """Compute a summary of token usage records."""
    if not usages:
        return {"count": 0, "total_used": 0, "total_saved": 0}
    total_used = sum(getattr(u, "tokens_used", 0) for u in usages)
    total_saved = sum(getattr(u, "tokens_saved", 0) for u in usages)
    return {"count": len(usages), "total_used": total_used, "total_saved": total_saved}


def compute_thinking_control_summary(
    results: list[Any],
) -> dict[str, Any]:
    """Compute a summary of control results."""
    if not results:
        return {"count": 0, "early_exit_count": 0, "extension_count": 0}
    early_exit_count = sum(1 for r in results if getattr(r, "early_exit", False))
    extension_count = sum(1 for r in results if getattr(r, "budget_extended", False))
    return {
        "count": len(results),
        "early_exit_count": early_exit_count,
        "extension_count": extension_count,
    }


def compute_thinking_metrics_summary(
    metrics_list: list[Any],
) -> dict[str, Any]:
    """Compute a summary of generation metrics."""
    if not metrics_list:
        return {"count": 0, "total_time_ms": 0.0}
    total_time = sum(getattr(m, "total_thinking_time_ms", 0.0) for m in metrics_list)
    return {"count": len(metrics_list), "total_time_ms": total_time}


def compute_thinking_overall_efficiency(
    results: list[ThinkingLengthResult],
) -> float:
    """Compute overall thinking efficiency from results."""
    if not results:
        return 0.0
    total_saved = sum(r.tokens_saved for r in results)
    total_requested = sum(r.thinking_budget_requested for r in results)
    if total_requested == 0:
        return 0.0
    return round(total_saved / total_requested, 4)


def compute_thinking_readiness_score(
    results: list[ThinkingLengthResult],
) -> float:
    """Compute thinking readiness score."""
    if not results:
        return 0.0
    early_exit_ratio = sum(1 for r in results if r.thinking_early_exit) / len(results)
    extension_ratio = sum(1 for r in results if r.budget_extended) / len(results)
    return round((early_exit_ratio + extension_ratio) / 2.0, 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 2)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetPolicy:
    """A policy for thinking budget management."""

    policy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    policy_name: str = "default_budget_policy"
    max_budget: int = 512
    extension_ratio: float = 0.5
    allow_early_exit: bool = True
    allow_extension: bool = True
    min_efficiency: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "max_budget": self.max_budget,
            "extension_ratio": self.extension_ratio,
            "allow_early_exit": self.allow_early_exit,
            "allow_extension": self.allow_extension,
            "min_efficiency": self.min_efficiency,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetPolicy":
        return cls(
            policy_id=data.get("policy_id", uuid.uuid4().hex[:16]),
            policy_name=data.get("policy_name", "default_budget_policy"),
            max_budget=data.get("max_budget", 512),
            extension_ratio=data.get("extension_ratio", 0.5),
            allow_early_exit=data.get("allow_early_exit", True),
            allow_extension=data.get("allow_extension", True),
            min_efficiency=data.get("min_efficiency", 0.0),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetPolicy(name={self.policy_name}, max={self.max_budget})"


@dataclass
class ThinkingEarlyExitPolicy:
    """A policy for early exit behavior."""

    policy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    policy_name: str = "default_early_exit_policy"
    enabled: bool = True
    threshold: float = 0.0
    max_early_exits: int = 10
    cooldown_ms: int = 100
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "enabled": self.enabled,
            "threshold": self.threshold,
            "max_early_exits": self.max_early_exits,
            "cooldown_ms": self.cooldown_ms,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitPolicy":
        return cls(
            policy_id=data.get("policy_id", uuid.uuid4().hex[:16]),
            policy_name=data.get("policy_name", "default_early_exit_policy"),
            enabled=data.get("enabled", True),
            threshold=data.get("threshold", 0.0),
            max_early_exits=data.get("max_early_exits", 10),
            cooldown_ms=data.get("cooldown_ms", 100),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitPolicy(name={self.policy_name}, enabled={self.enabled})"


@dataclass
class ThinkingExtensionPolicy:
    """A policy for budget extension behavior."""

    policy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    policy_name: str = "default_extension_policy"
    enabled: bool = True
    max_extension_ratio: float = 0.5
    max_extensions: int = 5
    min_tokens_for_extension: int = 10
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "enabled": self.enabled,
            "max_extension_ratio": self.max_extension_ratio,
            "max_extensions": self.max_extensions,
            "min_tokens_for_extension": self.min_tokens_for_extension,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionPolicy":
        return cls(
            policy_id=data.get("policy_id", uuid.uuid4().hex[:16]),
            policy_name=data.get("policy_name", "default_extension_policy"),
            enabled=data.get("enabled", True),
            max_extension_ratio=data.get("max_extension_ratio", 0.5),
            max_extensions=data.get("max_extensions", 5),
            min_tokens_for_extension=data.get("min_tokens_for_extension", 10),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionPolicy(name={self.policy_name}, enabled={self.enabled})"


@dataclass
class ThinkingLengthPolicy:
    """A policy for thinking length adaptation."""

    policy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    policy_name: str = "default_length_policy"
    min_length: int = 0
    max_length: int = 512
    target_length: int = 256
    adaptation_step: int = 32
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "min_length": self.min_length,
            "max_length": self.max_length,
            "target_length": self.target_length,
            "adaptation_step": self.adaptation_step,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthPolicy":
        return cls(
            policy_id=data.get("policy_id", uuid.uuid4().hex[:16]),
            policy_name=data.get("policy_name", "default_length_policy"),
            min_length=data.get("min_length", 0),
            max_length=data.get("max_length", 512),
            target_length=data.get("target_length", 256),
            adaptation_step=data.get("adaptation_step", 32),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"ThinkingLengthPolicy(name={self.policy_name}, target={self.target_length})"


@dataclass
class ThinkingTokenUsagePolicy:
    """A policy for thinking token usage tracking."""

    policy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    policy_name: str = "default_usage_policy"
    track_usage: bool = True
    min_efficiency_threshold: float = 0.0
    max_tokens_per_session: int = 10000
    reset_interval_ms: int = 3600000
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "track_usage": self.track_usage,
            "min_efficiency_threshold": self.min_efficiency_threshold,
            "max_tokens_per_session": self.max_tokens_per_session,
            "reset_interval_ms": self.reset_interval_ms,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsagePolicy":
        return cls(
            policy_id=data.get("policy_id", uuid.uuid4().hex[:16]),
            policy_name=data.get("policy_name", "default_usage_policy"),
            track_usage=data.get("track_usage", True),
            min_efficiency_threshold=data.get("min_efficiency_threshold", 0.0),
            max_tokens_per_session=data.get("max_tokens_per_session", 10000),
            reset_interval_ms=data.get("reset_interval_ms", 3600000),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsagePolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsagePolicy(name={self.policy_name}, track={self.track_usage})"


@dataclass
class ThinkingControlPolicy:
    """A policy for thinking length control."""

    policy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    policy_name: str = "default_control_policy"
    enable_control: bool = True
    control_interval_ms: int = 1000
    max_control_actions: int = 100
    default_exit_reason: str = "budget_exhausted"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "enable_control": self.enable_control,
            "control_interval_ms": self.control_interval_ms,
            "max_control_actions": self.max_control_actions,
            "default_exit_reason": self.default_exit_reason,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlPolicy":
        return cls(
            policy_id=data.get("policy_id", uuid.uuid4().hex[:16]),
            policy_name=data.get("policy_name", "default_control_policy"),
            enable_control=data.get("enable_control", True),
            control_interval_ms=data.get("control_interval_ms", 1000),
            max_control_actions=data.get("max_control_actions", 100),
            default_exit_reason=data.get("default_exit_reason", "budget_exhausted"),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"ThinkingControlPolicy(name={self.policy_name}, enabled={self.enable_control})"


@dataclass
class ThinkingGenerationMetricsPolicy:
    """A policy for thinking generation metrics collection."""

    policy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    policy_name: str = "default_metrics_policy"
    collect_metrics: bool = True
    metrics_interval_ms: int = 5000
    max_metrics_records: int = 1000
    export_enabled: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "collect_metrics": self.collect_metrics,
            "metrics_interval_ms": self.metrics_interval_ms,
            "max_metrics_records": self.max_metrics_records,
            "export_enabled": self.export_enabled,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingGenerationMetricsPolicy":
        return cls(
            policy_id=data.get("policy_id", uuid.uuid4().hex[:16]),
            policy_name=data.get("policy_name", "default_metrics_policy"),
            collect_metrics=data.get("collect_metrics", True),
            metrics_interval_ms=data.get("metrics_interval_ms", 5000),
            max_metrics_records=data.get("max_metrics_records", 1000),
            export_enabled=data.get("export_enabled", False),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingGenerationMetricsPolicy):
            return NotImplemented
        return self.policy_id == other.policy_id

    def __hash__(self) -> int:
        return hash(self.policy_id)

    def __str__(self) -> str:
        return f"ThinkingGenerationMetricsPolicy(name={self.policy_name}, collect={self.collect_metrics})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 2)
# ---------------------------------------------------------------------------


class ThinkingBudgetPolicyStrategy:
    """Strategy for managing thinking budget policies."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_policy"

    def create_policy(
        self,
        policy_name: str,
        max_budget: int,
        extension_ratio: float,
        allow_early_exit: bool,
        allow_extension: bool,
        min_efficiency: float,
    ) -> ThinkingBudgetPolicy:
        """Create a thinking budget policy."""
        return ThinkingBudgetPolicy(
            policy_name=policy_name,
            max_budget=max_budget,
            extension_ratio=extension_ratio,
            allow_early_exit=allow_early_exit,
            allow_extension=allow_extension,
            min_efficiency=min_efficiency,
        )


class ThinkingEarlyExitPolicyStrategy:
    """Strategy for managing early exit policies."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_early_exit_policy"

    def create_policy(
        self,
        policy_name: str,
        enabled: bool,
        threshold: float,
        max_early_exits: int,
        cooldown_ms: int,
    ) -> ThinkingEarlyExitPolicy:
        """Create an early exit policy."""
        return ThinkingEarlyExitPolicy(
            policy_name=policy_name,
            enabled=enabled,
            threshold=threshold,
            max_early_exits=max_early_exits,
            cooldown_ms=cooldown_ms,
        )


class ThinkingExtensionPolicyStrategy:
    """Strategy for managing extension policies."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_extension_policy"

    def create_policy(
        self,
        policy_name: str,
        enabled: bool,
        max_extension_ratio: float,
        max_extensions: int,
        min_tokens_for_extension: int,
    ) -> ThinkingExtensionPolicy:
        """Create an extension policy."""
        return ThinkingExtensionPolicy(
            policy_name=policy_name,
            enabled=enabled,
            max_extension_ratio=max_extension_ratio,
            max_extensions=max_extensions,
            min_tokens_for_extension=min_tokens_for_extension,
        )


class ThinkingLengthPolicyStrategy:
    """Strategy for managing length policies."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_length_policy"

    def create_policy(
        self,
        policy_name: str,
        min_length: int,
        max_length: int,
        target_length: int,
        adaptation_step: int,
    ) -> ThinkingLengthPolicy:
        """Create a length policy."""
        return ThinkingLengthPolicy(
            policy_name=policy_name,
            min_length=min_length,
            max_length=max_length,
            target_length=target_length,
            adaptation_step=adaptation_step,
        )


class ThinkingTokenUsagePolicyStrategy:
    """Strategy for managing token usage policies."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_token_usage_policy"

    def create_policy(
        self,
        policy_name: str,
        track_usage: bool,
        min_efficiency_threshold: float,
        max_tokens_per_session: int,
        reset_interval_ms: int,
    ) -> ThinkingTokenUsagePolicy:
        """Create a token usage policy."""
        return ThinkingTokenUsagePolicy(
            policy_name=policy_name,
            track_usage=track_usage,
            min_efficiency_threshold=min_efficiency_threshold,
            max_tokens_per_session=max_tokens_per_session,
            reset_interval_ms=reset_interval_ms,
        )


class ThinkingControlPolicyStrategy:
    """Strategy for managing control policies."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_control_policy"

    def create_policy(
        self,
        policy_name: str,
        enable_control: bool,
        control_interval_ms: int,
        max_control_actions: int,
        default_exit_reason: str,
    ) -> ThinkingControlPolicy:
        """Create a control policy."""
        return ThinkingControlPolicy(
            policy_name=policy_name,
            enable_control=enable_control,
            control_interval_ms=control_interval_ms,
            max_control_actions=max_control_actions,
            default_exit_reason=default_exit_reason,
        )


class ThinkingGenerationMetricsPolicyStrategy:
    """Strategy for managing metrics policies."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_generation_metrics_policy"

    def create_policy(
        self,
        policy_name: str,
        collect_metrics: bool,
        metrics_interval_ms: int,
        max_metrics_records: int,
        export_enabled: bool,
    ) -> ThinkingGenerationMetricsPolicy:
        """Create a metrics policy."""
        return ThinkingGenerationMetricsPolicy(
            policy_name=policy_name,
            collect_metrics=collect_metrics,
            metrics_interval_ms=metrics_interval_ms,
            max_metrics_records=max_metrics_records,
            export_enabled=export_enabled,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 2)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetPolicyController:
    """Controls thinking budget policy management."""

    _instance: Optional["ThinkingBudgetPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetPolicyStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetPolicyStrategy()
        self._policy_count = 0

        self._initialized = True
    def create_policy(
        self,
        policy_name: str,
        max_budget: int,
        extension_ratio: float,
        allow_early_exit: bool,
        allow_extension: bool,
        min_efficiency: float,
    ) -> ThinkingBudgetPolicy:
        """Create a thinking budget policy."""
        self._policy_count += 1
        return self.strategy.create_policy(
            policy_name, max_budget, extension_ratio, allow_early_exit, allow_extension, min_efficiency
        )

    def policy_count(self) -> int:
        return self._policy_count


    _instance: Optional["ThinkingEarlyExitPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitPolicyController:
    """Controls early exit policy management."""

    _instance: Optional["ThinkingEarlyExitPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitPolicyStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitPolicyStrategy()
        self._policy_count = 0

        self._initialized = True
    def create_policy(
        self,
        policy_name: str,
        enabled: bool,
        threshold: float,
        max_early_exits: int,
        cooldown_ms: int,
    ) -> ThinkingEarlyExitPolicy:
        """Create an early exit policy."""
        self._policy_count += 1
        return self.strategy.create_policy(
            policy_name, enabled, threshold, max_early_exits, cooldown_ms
        )

    def policy_count(self) -> int:
        return self._policy_count


    _instance: Optional["ThinkingExtensionPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionPolicyController:
    """Controls extension policy management."""

    _instance: Optional["ThinkingExtensionPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionPolicyStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionPolicyStrategy()
        self._policy_count = 0

        self._initialized = True
    def create_policy(
        self,
        policy_name: str,
        enabled: bool,
        max_extension_ratio: float,
        max_extensions: int,
        min_tokens_for_extension: int,
    ) -> ThinkingExtensionPolicy:
        """Create an extension policy."""
        self._policy_count += 1
        return self.strategy.create_policy(
            policy_name, enabled, max_extension_ratio, max_extensions, min_tokens_for_extension
        )

    def policy_count(self) -> int:
        return self._policy_count


    _instance: Optional["ThinkingLengthPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthPolicyController:
    """Controls length policy management."""

    _instance: Optional["ThinkingLengthPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthPolicyStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthPolicyStrategy()
        self._policy_count = 0

        self._initialized = True
    def create_policy(
        self,
        policy_name: str,
        min_length: int,
        max_length: int,
        target_length: int,
        adaptation_step: int,
    ) -> ThinkingLengthPolicy:
        """Create a length policy."""
        self._policy_count += 1
        return self.strategy.create_policy(
            policy_name, min_length, max_length, target_length, adaptation_step
        )

    def policy_count(self) -> int:
        return self._policy_count


    _instance: Optional["ThinkingTokenUsagePolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsagePolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsagePolicyController:
    """Controls token usage policy management."""

    _instance: Optional["ThinkingTokenUsagePolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsagePolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsagePolicyStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsagePolicyStrategy()
        self._policy_count = 0

        self._initialized = True
    def create_policy(
        self,
        policy_name: str,
        track_usage: bool,
        min_efficiency_threshold: float,
        max_tokens_per_session: int,
        reset_interval_ms: int,
    ) -> ThinkingTokenUsagePolicy:
        """Create a token usage policy."""
        self._policy_count += 1
        return self.strategy.create_policy(
            policy_name, track_usage, min_efficiency_threshold, max_tokens_per_session, reset_interval_ms
        )

    def policy_count(self) -> int:
        return self._policy_count


    _instance: Optional["ThinkingControlPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlPolicyController:
    """Controls control policy management."""

    _instance: Optional["ThinkingControlPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlPolicyStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlPolicyStrategy()
        self._policy_count = 0

        self._initialized = True
    def create_policy(
        self,
        policy_name: str,
        enable_control: bool,
        control_interval_ms: int,
        max_control_actions: int,
        default_exit_reason: str,
    ) -> ThinkingControlPolicy:
        """Create a control policy."""
        self._policy_count += 1
        return self.strategy.create_policy(
            policy_name, enable_control, control_interval_ms, max_control_actions, default_exit_reason
        )

    def policy_count(self) -> int:
        return self._policy_count


    _instance: Optional["ThinkingGenerationMetricsPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingGenerationMetricsPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingGenerationMetricsPolicyController:
    """Controls metrics policy management."""

    _instance: Optional["ThinkingGenerationMetricsPolicy"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingGenerationMetricsPolicy":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingGenerationMetricsPolicyStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingGenerationMetricsPolicyStrategy()
        self._policy_count = 0

        self._initialized = True
    def create_policy(
        self,
        policy_name: str,
        collect_metrics: bool,
        metrics_interval_ms: int,
        max_metrics_records: int,
        export_enabled: bool,
    ) -> ThinkingGenerationMetricsPolicy:
        """Create a metrics policy."""
        self._policy_count += 1
        return self.strategy.create_policy(
            policy_name, collect_metrics, metrics_interval_ms, max_metrics_records, export_enabled
        )

    def policy_count(self) -> int:
        return self._policy_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 2)
# ---------------------------------------------------------------------------


class ThinkingBudgetPolicyValidator:
    """Validates thinking budget policies."""

    @staticmethod
    def validate(policy: ThinkingBudgetPolicy) -> list[str]:
        errors: list[str] = []
        if not policy.policy_name:
            errors.append("policy_name is required")
        if policy.max_budget <= 0:
            errors.append("max_budget must be positive")
        if not (0.0 <= policy.extension_ratio <= 1.0):
            errors.append("extension_ratio must be between 0 and 1")
        if not (0.0 <= policy.min_efficiency <= 1.0):
            errors.append("min_efficiency must be between 0 and 1")
        return errors


class ThinkingEarlyExitPolicyValidator:
    """Validates early exit policies."""

    @staticmethod
    def validate(policy: ThinkingEarlyExitPolicy) -> list[str]:
        errors: list[str] = []
        if not policy.policy_name:
            errors.append("policy_name is required")
        if policy.max_early_exits < 0:
            errors.append("max_early_exits cannot be negative")
        if policy.cooldown_ms < 0:
            errors.append("cooldown_ms cannot be negative")
        return errors


class ThinkingExtensionPolicyValidator:
    """Validates extension policies."""

    @staticmethod
    def validate(policy: ThinkingExtensionPolicy) -> list[str]:
        errors: list[str] = []
        if not policy.policy_name:
            errors.append("policy_name is required")
        if not (0.0 <= policy.max_extension_ratio <= 1.0):
            errors.append("max_extension_ratio must be between 0 and 1")
        if policy.max_extensions < 0:
            errors.append("max_extensions cannot be negative")
        if policy.min_tokens_for_extension < 0:
            errors.append("min_tokens_for_extension cannot be negative")
        return errors


class ThinkingLengthPolicyValidator:
    """Validates length policies."""

    @staticmethod
    def validate(policy: ThinkingLengthPolicy) -> list[str]:
        errors: list[str] = []
        if not policy.policy_name:
            errors.append("policy_name is required")
        if policy.min_length < 0:
            errors.append("min_length cannot be negative")
        if policy.max_length <= 0:
            errors.append("max_length must be positive")
        if policy.target_length < policy.min_length or policy.target_length > policy.max_length:
            errors.append("target_length must be between min_length and max_length")
        if policy.adaptation_step <= 0:
            errors.append("adaptation_step must be positive")
        return errors


class ThinkingTokenUsagePolicyValidator:
    """Validates token usage policies."""

    @staticmethod
    def validate(policy: ThinkingTokenUsagePolicy) -> list[str]:
        errors: list[str] = []
        if not policy.policy_name:
            errors.append("policy_name is required")
        if not (0.0 <= policy.min_efficiency_threshold <= 1.0):
            errors.append("min_efficiency_threshold must be between 0 and 1")
        if policy.max_tokens_per_session <= 0:
            errors.append("max_tokens_per_session must be positive")
        if policy.reset_interval_ms <= 0:
            errors.append("reset_interval_ms must be positive")
        return errors


class ThinkingControlPolicyValidator:
    """Validates control policies."""

    @staticmethod
    def validate(policy: ThinkingControlPolicy) -> list[str]:
        errors: list[str] = []
        if not policy.policy_name:
            errors.append("policy_name is required")
        if policy.control_interval_ms <= 0:
            errors.append("control_interval_ms must be positive")
        if policy.max_control_actions <= 0:
            errors.append("max_control_actions must be positive")
        if not policy.default_exit_reason:
            errors.append("default_exit_reason is required")
        return errors


class ThinkingGenerationMetricsPolicyValidator:
    """Validates metrics policies."""

    @staticmethod
    def validate(policy: ThinkingGenerationMetricsPolicy) -> list[str]:
        errors: list[str] = []
        if not policy.policy_name:
            errors.append("policy_name is required")
        if policy.metrics_interval_ms <= 0:
            errors.append("metrics_interval_ms must be positive")
        if policy.max_metrics_records <= 0:
            errors.append("max_metrics_records must be positive")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 2)
# ---------------------------------------------------------------------------


def create_thinking_budget_policy(
    policy_name: str,
    max_budget: int,
    extension_ratio: float,
    allow_early_exit: bool,
    allow_extension: bool,
    min_efficiency: float,
) -> ThinkingBudgetPolicy:
    """Create a thinking budget policy."""
    return ThinkingBudgetPolicy(
        policy_name=policy_name,
        max_budget=max_budget,
        extension_ratio=extension_ratio,
        allow_early_exit=allow_early_exit,
        allow_extension=allow_extension,
        min_efficiency=min_efficiency,
    )


def create_thinking_early_exit_policy(
    policy_name: str,
    enabled: bool,
    threshold: float,
    max_early_exits: int,
    cooldown_ms: int,
) -> ThinkingEarlyExitPolicy:
    """Create an early exit policy."""
    return ThinkingEarlyExitPolicy(
        policy_name=policy_name,
        enabled=enabled,
        threshold=threshold,
        max_early_exits=max_early_exits,
        cooldown_ms=cooldown_ms,
    )


def create_thinking_extension_policy(
    policy_name: str,
    enabled: bool,
    max_extension_ratio: float,
    max_extensions: int,
    min_tokens_for_extension: int,
) -> ThinkingExtensionPolicy:
    """Create an extension policy."""
    return ThinkingExtensionPolicy(
        policy_name=policy_name,
        enabled=enabled,
        max_extension_ratio=max_extension_ratio,
        max_extensions=max_extensions,
        min_tokens_for_extension=min_tokens_for_extension,
    )


def create_thinking_length_policy(
    policy_name: str,
    min_length: int,
    max_length: int,
    target_length: int,
    adaptation_step: int,
) -> ThinkingLengthPolicy:
    """Create a length policy."""
    return ThinkingLengthPolicy(
        policy_name=policy_name,
        min_length=min_length,
        max_length=max_length,
        target_length=target_length,
        adaptation_step=adaptation_step,
    )


def create_thinking_token_usage_policy(
    policy_name: str,
    track_usage: bool,
    min_efficiency_threshold: float,
    max_tokens_per_session: int,
    reset_interval_ms: int,
) -> ThinkingTokenUsagePolicy:
    """Create a token usage policy."""
    return ThinkingTokenUsagePolicy(
        policy_name=policy_name,
        track_usage=track_usage,
        min_efficiency_threshold=min_efficiency_threshold,
        max_tokens_per_session=max_tokens_per_session,
        reset_interval_ms=reset_interval_ms,
    )


def create_thinking_control_policy(
    policy_name: str,
    enable_control: bool,
    control_interval_ms: int,
    max_control_actions: int,
    default_exit_reason: str,
) -> ThinkingControlPolicy:
    """Create a control policy."""
    return ThinkingControlPolicy(
        policy_name=policy_name,
        enable_control=enable_control,
        control_interval_ms=control_interval_ms,
        max_control_actions=max_control_actions,
        default_exit_reason=default_exit_reason,
    )


def create_thinking_generation_metrics_policy(
    policy_name: str,
    collect_metrics: bool,
    metrics_interval_ms: int,
    max_metrics_records: int,
    export_enabled: bool,
) -> ThinkingGenerationMetricsPolicy:
    """Create a metrics policy."""
    return ThinkingGenerationMetricsPolicy(
        policy_name=policy_name,
        collect_metrics=collect_metrics,
        metrics_interval_ms=metrics_interval_ms,
        max_metrics_records=max_metrics_records,
        export_enabled=export_enabled,
    )


def policy_thinking_budget(
    policy_name: str,
    max_budget: int,
    extension_ratio: float,
    allow_early_exit: bool,
    allow_extension: bool,
    min_efficiency: float,
) -> ThinkingBudgetPolicy:
    """Create a thinking budget policy via controller."""
    controller = ThinkingBudgetPolicyController()
    return controller.create_policy(
        policy_name, max_budget, extension_ratio, allow_early_exit, allow_extension, min_efficiency
    )


def policy_thinking_early_exit(
    policy_name: str,
    enabled: bool,
    threshold: float,
    max_early_exits: int,
    cooldown_ms: int,
) -> ThinkingEarlyExitPolicy:
    """Create an early exit policy via controller."""
    controller = ThinkingEarlyExitPolicyController()
    return controller.create_policy(policy_name, enabled, threshold, max_early_exits, cooldown_ms)


def policy_thinking_extension(
    policy_name: str,
    enabled: bool,
    max_extension_ratio: float,
    max_extensions: int,
    min_tokens_for_extension: int,
) -> ThinkingExtensionPolicy:
    """Create an extension policy via controller."""
    controller = ThinkingExtensionPolicyController()
    return controller.create_policy(
        policy_name, enabled, max_extension_ratio, max_extensions, min_tokens_for_extension
    )


def policy_thinking_length(
    policy_name: str,
    min_length: int,
    max_length: int,
    target_length: int,
    adaptation_step: int,
) -> ThinkingLengthPolicy:
    """Create a length policy via controller."""
    controller = ThinkingLengthPolicyController()
    return controller.create_policy(
        policy_name, min_length, max_length, target_length, adaptation_step
    )


def policy_thinking_token_usage(
    policy_name: str,
    track_usage: bool,
    min_efficiency_threshold: float,
    max_tokens_per_session: int,
    reset_interval_ms: int,
) -> ThinkingTokenUsagePolicy:
    """Create a token usage policy via controller."""
    controller = ThinkingTokenUsagePolicyController()
    return controller.create_policy(
        policy_name, track_usage, min_efficiency_threshold, max_tokens_per_session, reset_interval_ms
    )


def policy_thinking_control(
    policy_name: str,
    enable_control: bool,
    control_interval_ms: int,
    max_control_actions: int,
    default_exit_reason: str,
) -> ThinkingControlPolicy:
    """Create a control policy via controller."""
    controller = ThinkingControlPolicyController()
    return controller.create_policy(
        policy_name, enable_control, control_interval_ms, max_control_actions, default_exit_reason
    )


def policy_thinking_generation_metrics(
    policy_name: str,
    collect_metrics: bool,
    metrics_interval_ms: int,
    max_metrics_records: int,
    export_enabled: bool,
) -> ThinkingGenerationMetricsPolicy:
    """Create a metrics policy via controller."""
    controller = ThinkingGenerationMetricsPolicyController()
    return controller.create_policy(
        policy_name, collect_metrics, metrics_interval_ms, max_metrics_records, export_enabled
    )


def validate_thinking_budget_policy(
    policy: ThinkingBudgetPolicy,
) -> list[str]:
    """Validate a thinking budget policy."""
    return ThinkingBudgetPolicyValidator.validate(policy)


def validate_thinking_early_exit_policy(
    policy: ThinkingEarlyExitPolicy,
) -> list[str]:
    """Validate an early exit policy."""
    return ThinkingEarlyExitPolicyValidator.validate(policy)


def validate_thinking_extension_policy(
    policy: ThinkingExtensionPolicy,
) -> list[str]:
    """Validate an extension policy."""
    return ThinkingExtensionPolicyValidator.validate(policy)


def validate_thinking_length_policy(
    policy: ThinkingLengthPolicy,
) -> list[str]:
    """Validate a length policy."""
    return ThinkingLengthPolicyValidator.validate(policy)


def validate_thinking_token_usage_policy(
    policy: ThinkingTokenUsagePolicy,
) -> list[str]:
    """Validate a token usage policy."""
    return ThinkingTokenUsagePolicyValidator.validate(policy)


def validate_thinking_control_policy(
    policy: ThinkingControlPolicy,
) -> list[str]:
    """Validate a control policy."""
    return ThinkingControlPolicyValidator.validate(policy)


def validate_thinking_generation_metrics_policy(
    policy: ThinkingGenerationMetricsPolicy,
) -> list[str]:
    """Validate a metrics policy."""
    return ThinkingGenerationMetricsPolicyValidator.validate(policy)


def compute_thinking_policy_summary(
    policies: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking policies."""
    if not policies:
        return {"count": 0, "enabled_count": 0}
    enabled = sum(1 for p in policies if getattr(p, "enabled", getattr(p, "allow_early_exit", False)))
    return {"count": len(policies), "enabled_count": enabled}


def compute_thinking_budget_efficiency(
    results: list[ThinkingLengthResult],
) -> float:
    """Compute thinking budget efficiency."""
    if not results:
        return 0.0
    total_used = sum(r.thinking_budget_used for r in results)
    total_requested = sum(r.thinking_budget_requested for r in results)
    if total_requested == 0:
        return 0.0
    return round(1.0 - (total_used / total_requested), 4)


def compute_thinking_extension_rate(
    results: list[ThinkingLengthResult],
) -> float:
    """Compute thinking extension rate."""
    if not results:
        return 0.0
    return round(sum(1 for r in results if r.budget_extended) / len(results), 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 3)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetAudit:
    """An audit record for thinking budget operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "thinking_budget_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    budget_requested: int = 0
    budget_used: int = 0
    tokens_saved: int = 0
    issues_found: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "budget_requested": self.budget_requested,
            "budget_used": self.budget_used,
            "tokens_saved": self.tokens_saved,
            "issues_found": self.issues_found,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "thinking_budget_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            budget_requested=data.get("budget_requested", 0),
            budget_used=data.get("budget_used", 0),
            tokens_saved=data.get("tokens_saved", 0),
            issues_found=data.get("issues_found", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetAudit(type={self.audit_type}, issues={self.issues_found})"


@dataclass
class ThinkingEarlyExitAudit:
    """An audit record for early exit operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "early_exit_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    early_exits_audited: int = 0
    early_exits_valid: int = 0
    early_exits_invalid: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "early_exits_audited": self.early_exits_audited,
            "early_exits_valid": self.early_exits_valid,
            "early_exits_invalid": self.early_exits_invalid,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "early_exit_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            early_exits_audited=data.get("early_exits_audited", 0),
            early_exits_valid=data.get("early_exits_valid", 0),
            early_exits_invalid=data.get("early_exits_invalid", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitAudit(type={self.audit_type}, invalid={self.early_exits_invalid})"


@dataclass
class ThinkingExtensionAudit:
    """An audit record for extension operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "extension_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    extensions_audited: int = 0
    extensions_valid: int = 0
    extensions_invalid: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "extensions_audited": self.extensions_audited,
            "extensions_valid": self.extensions_valid,
            "extensions_invalid": self.extensions_invalid,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "extension_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            extensions_audited=data.get("extensions_audited", 0),
            extensions_valid=data.get("extensions_valid", 0),
            extensions_invalid=data.get("extensions_invalid", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionAudit(type={self.audit_type}, invalid={self.extensions_invalid})"


@dataclass
class ThinkingLengthAudit:
    """An audit record for length adaptation operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "length_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    adaptations_audited: int = 0
    adaptations_valid: int = 0
    adaptations_invalid: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "adaptations_audited": self.adaptations_audited,
            "adaptations_valid": self.adaptations_valid,
            "adaptations_invalid": self.adaptations_invalid,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "length_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            adaptations_audited=data.get("adaptations_audited", 0),
            adaptations_valid=data.get("adaptations_valid", 0),
            adaptations_invalid=data.get("adaptations_invalid", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"ThinkingLengthAudit(type={self.audit_type}, invalid={self.adaptations_invalid})"


@dataclass
class ThinkingTokenUsageAudit:
    """An audit record for token usage operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "token_usage_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    usage_records_audited: int = 0
    usage_records_valid: int = 0
    usage_records_invalid: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "usage_records_audited": self.usage_records_audited,
            "usage_records_valid": self.usage_records_valid,
            "usage_records_invalid": self.usage_records_invalid,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "token_usage_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            usage_records_audited=data.get("usage_records_audited", 0),
            usage_records_valid=data.get("usage_records_valid", 0),
            usage_records_invalid=data.get("usage_records_invalid", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageAudit(type={self.audit_type}, invalid={self.usage_records_invalid})"


@dataclass
class ThinkingControlAudit:
    """An audit record for control operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "control_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    control_actions_audited: int = 0
    control_actions_valid: int = 0
    control_actions_invalid: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "control_actions_audited": self.control_actions_audited,
            "control_actions_valid": self.control_actions_valid,
            "control_actions_invalid": self.control_actions_invalid,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "control_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            control_actions_audited=data.get("control_actions_audited", 0),
            control_actions_valid=data.get("control_actions_valid", 0),
            control_actions_invalid=data.get("control_actions_invalid", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"ThinkingControlAudit(type={self.audit_type}, invalid={self.control_actions_invalid})"


@dataclass
class ThinkingMetricsAudit:
    """An audit record for metrics operations."""

    audit_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    audit_type: str = "metrics_audit"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metrics_records_audited: int = 0
    metrics_records_valid: int = 0
    metrics_records_invalid: int = 0
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "session_id": self.session_id,
            "audit_type": self.audit_type,
            "timestamp": self.timestamp,
            "metrics_records_audited": self.metrics_records_audited,
            "metrics_records_valid": self.metrics_records_valid,
            "metrics_records_invalid": self.metrics_records_invalid,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsAudit":
        return cls(
            audit_id=data.get("audit_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            audit_type=data.get("audit_type", "metrics_audit"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metrics_records_audited=data.get("metrics_records_audited", 0),
            metrics_records_valid=data.get("metrics_records_valid", 0),
            metrics_records_invalid=data.get("metrics_records_invalid", 0),
            status=data.get("status", "completed"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsAudit):
            return NotImplemented
        return self.audit_id == other.audit_id

    def __hash__(self) -> int:
        return hash(self.audit_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsAudit(type={self.audit_type}, invalid={self.metrics_records_invalid})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 3)
# ---------------------------------------------------------------------------


class ThinkingBudgetAuditStrategy:
    """Strategy for auditing thinking budget operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_audit"

    def audit(
        self,
        session_id: str,
        budget_requested: int,
        budget_used: int,
        tokens_saved: int,
        issues_found: int,
    ) -> ThinkingBudgetAudit:
        """Audit thinking budget operations."""
        return ThinkingBudgetAudit(
            session_id=session_id,
            audit_type="thinking_budget_audit",
            budget_requested=budget_requested,
            budget_used=budget_used,
            tokens_saved=tokens_saved,
            issues_found=issues_found,
        )


class ThinkingEarlyExitAuditStrategy:
    """Strategy for auditing early exit operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_audit"

    def audit(
        self,
        session_id: str,
        early_exits_audited: int,
        early_exits_valid: int,
        early_exits_invalid: int,
    ) -> ThinkingEarlyExitAudit:
        """Audit early exit operations."""
        return ThinkingEarlyExitAudit(
            session_id=session_id,
            audit_type="early_exit_audit",
            early_exits_audited=early_exits_audited,
            early_exits_valid=early_exits_valid,
            early_exits_invalid=early_exits_invalid,
        )


class ThinkingExtensionAuditStrategy:
    """Strategy for auditing extension operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_audit"

    def audit(
        self,
        session_id: str,
        extensions_audited: int,
        extensions_valid: int,
        extensions_invalid: int,
    ) -> ThinkingExtensionAudit:
        """Audit extension operations."""
        return ThinkingExtensionAudit(
            session_id=session_id,
            audit_type="extension_audit",
            extensions_audited=extensions_audited,
            extensions_valid=extensions_valid,
            extensions_invalid=extensions_invalid,
        )


class ThinkingLengthAuditStrategy:
    """Strategy for auditing length adaptation operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_audit"

    def audit(
        self,
        session_id: str,
        adaptations_audited: int,
        adaptations_valid: int,
        adaptations_invalid: int,
    ) -> ThinkingLengthAudit:
        """Audit length adaptation operations."""
        return ThinkingLengthAudit(
            session_id=session_id,
            audit_type="length_audit",
            adaptations_audited=adaptations_audited,
            adaptations_valid=adaptations_valid,
            adaptations_invalid=adaptations_invalid,
        )


class ThinkingTokenUsageAuditStrategy:
    """Strategy for auditing token usage operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_audit"

    def audit(
        self,
        session_id: str,
        usage_records_audited: int,
        usage_records_valid: int,
        usage_records_invalid: int,
    ) -> ThinkingTokenUsageAudit:
        """Audit token usage operations."""
        return ThinkingTokenUsageAudit(
            session_id=session_id,
            audit_type="token_usage_audit",
            usage_records_audited=usage_records_audited,
            usage_records_valid=usage_records_valid,
            usage_records_invalid=usage_records_invalid,
        )


class ThinkingControlAuditStrategy:
    """Strategy for auditing control operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_audit"

    def audit(
        self,
        session_id: str,
        control_actions_audited: int,
        control_actions_valid: int,
        control_actions_invalid: int,
    ) -> ThinkingControlAudit:
        """Audit control operations."""
        return ThinkingControlAudit(
            session_id=session_id,
            audit_type="control_audit",
            control_actions_audited=control_actions_audited,
            control_actions_valid=control_actions_valid,
            control_actions_invalid=control_actions_invalid,
        )


class ThinkingMetricsAuditStrategy:
    """Strategy for auditing metrics operations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_audit"

    def audit(
        self,
        session_id: str,
        metrics_records_audited: int,
        metrics_records_valid: int,
        metrics_records_invalid: int,
    ) -> ThinkingMetricsAudit:
        """Audit metrics operations."""
        return ThinkingMetricsAudit(
            session_id=session_id,
            audit_type="metrics_audit",
            metrics_records_audited=metrics_records_audited,
            metrics_records_valid=metrics_records_valid,
            metrics_records_invalid=metrics_records_invalid,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 3)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetAuditController:
    """Controls thinking budget audit operations."""

    _instance: Optional["ThinkingBudgetAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        session_id: str,
        budget_requested: int,
        budget_used: int,
        tokens_saved: int,
        issues_found: int,
    ) -> ThinkingBudgetAudit:
        """Audit thinking budget operations."""
        self._audit_count += 1
        return self.strategy.audit(
            session_id, budget_requested, budget_used, tokens_saved, issues_found
        )

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["ThinkingEarlyExitAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitAuditController:
    """Controls early exit audit operations."""

    _instance: Optional["ThinkingEarlyExitAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        session_id: str,
        early_exits_audited: int,
        early_exits_valid: int,
        early_exits_invalid: int,
    ) -> ThinkingEarlyExitAudit:
        """Audit early exit operations."""
        self._audit_count += 1
        return self.strategy.audit(
            session_id, early_exits_audited, early_exits_valid, early_exits_invalid
        )

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["ThinkingExtensionAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionAuditController:
    """Controls extension audit operations."""

    _instance: Optional["ThinkingExtensionAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        session_id: str,
        extensions_audited: int,
        extensions_valid: int,
        extensions_invalid: int,
    ) -> ThinkingExtensionAudit:
        """Audit extension operations."""
        self._audit_count += 1
        return self.strategy.audit(
            session_id, extensions_audited, extensions_valid, extensions_invalid
        )

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["ThinkingLengthAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthAuditController:
    """Controls length audit operations."""

    _instance: Optional["ThinkingLengthAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        session_id: str,
        adaptations_audited: int,
        adaptations_valid: int,
        adaptations_invalid: int,
    ) -> ThinkingLengthAudit:
        """Audit length adaptation operations."""
        self._audit_count += 1
        return self.strategy.audit(
            session_id, adaptations_audited, adaptations_valid, adaptations_invalid
        )

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["ThinkingTokenUsageAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageAuditController:
    """Controls token usage audit operations."""

    _instance: Optional["ThinkingTokenUsageAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        session_id: str,
        usage_records_audited: int,
        usage_records_valid: int,
        usage_records_invalid: int,
    ) -> ThinkingTokenUsageAudit:
        """Audit token usage operations."""
        self._audit_count += 1
        return self.strategy.audit(
            session_id, usage_records_audited, usage_records_valid, usage_records_invalid
        )

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["ThinkingControlAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlAuditController:
    """Controls control audit operations."""

    _instance: Optional["ThinkingControlAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        session_id: str,
        control_actions_audited: int,
        control_actions_valid: int,
        control_actions_invalid: int,
    ) -> ThinkingControlAudit:
        """Audit control operations."""
        self._audit_count += 1
        return self.strategy.audit(
            session_id, control_actions_audited, control_actions_valid, control_actions_invalid
        )

    def audit_count(self) -> int:
        return self._audit_count


    _instance: Optional["ThinkingMetricsAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsAuditController:
    """Controls metrics audit operations."""

    _instance: Optional["ThinkingMetricsAudit"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsAudit":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsAuditStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsAuditStrategy()
        self._audit_count = 0

        self._initialized = True
    def audit(
        self,
        session_id: str,
        metrics_records_audited: int,
        metrics_records_valid: int,
        metrics_records_invalid: int,
    ) -> ThinkingMetricsAudit:
        """Audit metrics operations."""
        self._audit_count += 1
        return self.strategy.audit(
            session_id, metrics_records_audited, metrics_records_valid, metrics_records_invalid
        )

    def audit_count(self) -> int:
        return self._audit_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 3)
# ---------------------------------------------------------------------------


class ThinkingBudgetAuditValidator:
    """Validates thinking budget audit records."""

    @staticmethod
    def validate(audit: ThinkingBudgetAudit) -> list[str]:
        errors: list[str] = []
        if audit.budget_requested < 0:
            errors.append("budget_requested cannot be negative")
        if audit.budget_used < 0:
            errors.append("budget_used cannot be negative")
        if audit.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if audit.issues_found < 0:
            errors.append("issues_found cannot be negative")
        return errors


class ThinkingEarlyExitAuditValidator:
    """Validates early exit audit records."""

    @staticmethod
    def validate(audit: ThinkingEarlyExitAudit) -> list[str]:
        errors: list[str] = []
        if audit.early_exits_audited < 0:
            errors.append("early_exits_audited cannot be negative")
        if audit.early_exits_valid + audit.early_exits_invalid > audit.early_exits_audited:
            errors.append("valid + invalid cannot exceed audited")
        return errors


class ThinkingExtensionAuditValidator:
    """Validates extension audit records."""

    @staticmethod
    def validate(audit: ThinkingExtensionAudit) -> list[str]:
        errors: list[str] = []
        if audit.extensions_audited < 0:
            errors.append("extensions_audited cannot be negative")
        if audit.extensions_valid + audit.extensions_invalid > audit.extensions_audited:
            errors.append("valid + invalid cannot exceed audited")
        return errors


class ThinkingLengthAuditValidator:
    """Validates length audit records."""

    @staticmethod
    def validate(audit: ThinkingLengthAudit) -> list[str]:
        errors: list[str] = []
        if audit.adaptations_audited < 0:
            errors.append("adaptations_audited cannot be negative")
        if audit.adaptations_valid + audit.adaptations_invalid > audit.adaptations_audited:
            errors.append("valid + invalid cannot exceed audited")
        return errors


class ThinkingTokenUsageAuditValidator:
    """Validates token usage audit records."""

    @staticmethod
    def validate(audit: ThinkingTokenUsageAudit) -> list[str]:
        errors: list[str] = []
        if audit.usage_records_audited < 0:
            errors.append("usage_records_audited cannot be negative")
        if audit.usage_records_valid + audit.usage_records_invalid > audit.usage_records_audited:
            errors.append("valid + invalid cannot exceed audited")
        return errors


class ThinkingControlAuditValidator:
    """Validates control audit records."""

    @staticmethod
    def validate(audit: ThinkingControlAudit) -> list[str]:
        errors: list[str] = []
        if audit.control_actions_audited < 0:
            errors.append("control_actions_audited cannot be negative")
        if audit.control_actions_valid + audit.control_actions_invalid > audit.control_actions_audited:
            errors.append("valid + invalid cannot exceed audited")
        return errors


class ThinkingMetricsAuditValidator:
    """Validates metrics audit records."""

    @staticmethod
    def validate(audit: ThinkingMetricsAudit) -> list[str]:
        errors: list[str] = []
        if audit.metrics_records_audited < 0:
            errors.append("metrics_records_audited cannot be negative")
        if audit.metrics_records_valid + audit.metrics_records_invalid > audit.metrics_records_audited:
            errors.append("valid + invalid cannot exceed audited")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 3)
# ---------------------------------------------------------------------------


def create_thinking_budget_audit(
    session_id: str,
    budget_requested: int,
    budget_used: int,
    tokens_saved: int,
    issues_found: int,
) -> ThinkingBudgetAudit:
    """Create a thinking budget audit record."""
    return ThinkingBudgetAudit(
        session_id=session_id,
        budget_requested=budget_requested,
        budget_used=budget_used,
        tokens_saved=tokens_saved,
        issues_found=issues_found,
    )


def create_thinking_early_exit_audit(
    session_id: str,
    early_exits_audited: int,
    early_exits_valid: int,
    early_exits_invalid: int,
) -> ThinkingEarlyExitAudit:
    """Create an early exit audit record."""
    return ThinkingEarlyExitAudit(
        session_id=session_id,
        early_exits_audited=early_exits_audited,
        early_exits_valid=early_exits_valid,
        early_exits_invalid=early_exits_invalid,
    )


def create_thinking_extension_audit(
    session_id: str,
    extensions_audited: int,
    extensions_valid: int,
    extensions_invalid: int,
) -> ThinkingExtensionAudit:
    """Create an extension audit record."""
    return ThinkingExtensionAudit(
        session_id=session_id,
        extensions_audited=extensions_audited,
        extensions_valid=extensions_valid,
        extensions_invalid=extensions_invalid,
    )


def create_thinking_length_audit(
    session_id: str,
    adaptations_audited: int,
    adaptations_valid: int,
    adaptations_invalid: int,
) -> ThinkingLengthAudit:
    """Create a length audit record."""
    return ThinkingLengthAudit(
        session_id=session_id,
        adaptations_audited=adaptations_audited,
        adaptations_valid=adaptations_valid,
        adaptations_invalid=adaptations_invalid,
    )


def create_thinking_token_usage_audit(
    session_id: str,
    usage_records_audited: int,
    usage_records_valid: int,
    usage_records_invalid: int,
) -> ThinkingTokenUsageAudit:
    """Create a token usage audit record."""
    return ThinkingTokenUsageAudit(
        session_id=session_id,
        usage_records_audited=usage_records_audited,
        usage_records_valid=usage_records_valid,
        usage_records_invalid=usage_records_invalid,
    )


def create_thinking_control_audit(
    session_id: str,
    control_actions_audited: int,
    control_actions_valid: int,
    control_actions_invalid: int,
) -> ThinkingControlAudit:
    """Create a control audit record."""
    return ThinkingControlAudit(
        session_id=session_id,
        control_actions_audited=control_actions_audited,
        control_actions_valid=control_actions_valid,
        control_actions_invalid=control_actions_invalid,
    )


def create_thinking_metrics_audit(
    session_id: str,
    metrics_records_audited: int,
    metrics_records_valid: int,
    metrics_records_invalid: int,
) -> ThinkingMetricsAudit:
    """Create a metrics audit record."""
    return ThinkingMetricsAudit(
        session_id=session_id,
        metrics_records_audited=metrics_records_audited,
        metrics_records_valid=metrics_records_valid,
        metrics_records_invalid=metrics_records_invalid,
    )


def audit_thinking_budget(
    session_id: str,
    budget_requested: int,
    budget_used: int,
    tokens_saved: int,
    issues_found: int,
) -> ThinkingBudgetAudit:
    """Audit thinking budget operations via controller."""
    controller = ThinkingBudgetAuditController()
    return controller.audit(session_id, budget_requested, budget_used, tokens_saved, issues_found)


def audit_thinking_early_exit(
    session_id: str,
    early_exits_audited: int,
    early_exits_valid: int,
    early_exits_invalid: int,
) -> ThinkingEarlyExitAudit:
    """Audit early exit operations via controller."""
    controller = ThinkingEarlyExitAuditController()
    return controller.audit(session_id, early_exits_audited, early_exits_valid, early_exits_invalid)


def audit_thinking_extension(
    session_id: str,
    extensions_audited: int,
    extensions_valid: int,
    extensions_invalid: int,
) -> ThinkingExtensionAudit:
    """Audit extension operations via controller."""
    controller = ThinkingExtensionAuditController()
    return controller.audit(session_id, extensions_audited, extensions_valid, extensions_invalid)


def audit_thinking_length(
    session_id: str,
    adaptations_audited: int,
    adaptations_valid: int,
    adaptations_invalid: int,
) -> ThinkingLengthAudit:
    """Audit length adaptation operations via controller."""
    controller = ThinkingLengthAuditController()
    return controller.audit(session_id, adaptations_audited, adaptations_valid, adaptations_invalid)


def audit_thinking_token_usage(
    session_id: str,
    usage_records_audited: int,
    usage_records_valid: int,
    usage_records_invalid: int,
) -> ThinkingTokenUsageAudit:
    """Audit token usage operations via controller."""
    controller = ThinkingTokenUsageAuditController()
    return controller.audit(session_id, usage_records_audited, usage_records_valid, usage_records_invalid)


def audit_thinking_control(
    session_id: str,
    control_actions_audited: int,
    control_actions_valid: int,
    control_actions_invalid: int,
) -> ThinkingControlAudit:
    """Audit control operations via controller."""
    controller = ThinkingControlAuditController()
    return controller.audit(session_id, control_actions_audited, control_actions_valid, control_actions_invalid)


def audit_thinking_metrics(
    session_id: str,
    metrics_records_audited: int,
    metrics_records_valid: int,
    metrics_records_invalid: int,
) -> ThinkingMetricsAudit:
    """Audit metrics operations via controller."""
    controller = ThinkingMetricsAuditController()
    return controller.audit(session_id, metrics_records_audited, metrics_records_valid, metrics_records_invalid)


def validate_thinking_budget_audit(
    audit: ThinkingBudgetAudit,
) -> list[str]:
    """Validate a thinking budget audit record."""
    return ThinkingBudgetAuditValidator.validate(audit)


def validate_thinking_early_exit_audit(
    audit: ThinkingEarlyExitAudit,
) -> list[str]:
    """Validate an early exit audit record."""
    return ThinkingEarlyExitAuditValidator.validate(audit)


def validate_thinking_extension_audit(
    audit: ThinkingExtensionAudit,
) -> list[str]:
    """Validate an extension audit record."""
    return ThinkingExtensionAuditValidator.validate(audit)


def validate_thinking_length_audit(
    audit: ThinkingLengthAudit,
) -> list[str]:
    """Validate a length audit record."""
    return ThinkingLengthAuditValidator.validate(audit)


def validate_thinking_token_usage_audit(
    audit: ThinkingTokenUsageAudit,
) -> list[str]:
    """Validate a token usage audit record."""
    return ThinkingTokenUsageAuditValidator.validate(audit)


def validate_thinking_control_audit(
    audit: ThinkingControlAudit,
) -> list[str]:
    """Validate a control audit record."""
    return ThinkingControlAuditValidator.validate(audit)


def validate_thinking_metrics_audit(
    audit: ThinkingMetricsAudit,
) -> list[str]:
    """Validate a metrics audit record."""
    return ThinkingMetricsAuditValidator.validate(audit)


def compute_thinking_audit_summary(
    audits: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking audit records."""
    if not audits:
        return {"count": 0, "total_invalid": 0}
    total_invalid = sum(
        getattr(a, "issues_found", 0)
        + getattr(a, "early_exits_invalid", 0)
        + getattr(a, "extensions_invalid", 0)
        + getattr(a, "adaptations_invalid", 0)
        + getattr(a, "usage_records_invalid", 0)
        + getattr(a, "control_actions_invalid", 0)
        + getattr(a, "metrics_records_invalid", 0)
        for a in audits
    )
    return {"count": len(audits), "total_invalid": total_invalid}


def compute_thinking_audit_readiness(
    audits: list[Any],
) -> float:
    """Compute thinking audit readiness score."""
    if not audits:
        return 0.0
    total_audited = sum(
        getattr(a, "budget_requested", 0)
        + getattr(a, "early_exits_audited", 0)
        + getattr(a, "extensions_audited", 0)
        + getattr(a, "adaptations_audited", 0)
        + getattr(a, "usage_records_audited", 0)
        + getattr(a, "control_actions_audited", 0)
        + getattr(a, "metrics_records_audited", 0)
        for a in audits
    )
    if total_audited == 0:
        return 0.0
    return round(1.0, 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 4)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetReport:
    """A report of thinking budget usage."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "thinking_budget_report"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_budget_requested: int = 0
    total_budget_used: int = 0
    total_tokens_saved: int = 0
    early_exit_count: int = 0
    extension_count: int = 0
    average_efficiency: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "timestamp": self.timestamp,
            "total_budget_requested": self.total_budget_requested,
            "total_budget_used": self.total_budget_used,
            "total_tokens_saved": self.total_tokens_saved,
            "early_exit_count": self.early_exit_count,
            "extension_count": self.extension_count,
            "average_efficiency": self.average_efficiency,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "thinking_budget_report"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            total_budget_requested=data.get("total_budget_requested", 0),
            total_budget_used=data.get("total_budget_used", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            early_exit_count=data.get("early_exit_count", 0),
            extension_count=data.get("extension_count", 0),
            average_efficiency=data.get("average_efficiency", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetReport(type={self.report_type}, used={self.total_budget_used})"


@dataclass
class ThinkingEarlyExitReport:
    """A report of early exit activity."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "early_exit_report"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_early_exits: int = 0
    total_tokens_saved: int = 0
    average_confidence: float = 0.0
    exit_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "timestamp": self.timestamp,
            "total_early_exits": self.total_early_exits,
            "total_tokens_saved": self.total_tokens_saved,
            "average_confidence": self.average_confidence,
            "exit_reasons": self.exit_reasons,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "early_exit_report"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            total_early_exits=data.get("total_early_exits", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            average_confidence=data.get("average_confidence", 0.0),
            exit_reasons=data.get("exit_reasons", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitReport(type={self.report_type}, exits={self.total_early_exits})"


@dataclass
class ThinkingExtensionReport:
    """A report of extension activity."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "extension_report"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_extensions: int = 0
    total_extension_amount: int = 0
    total_tokens_used: int = 0
    average_extension: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "timestamp": self.timestamp,
            "total_extensions": self.total_extensions,
            "total_extension_amount": self.total_extension_amount,
            "total_tokens_used": self.total_tokens_used,
            "average_extension": self.average_extension,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "extension_report"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            total_extensions=data.get("total_extensions", 0),
            total_extension_amount=data.get("total_extension_amount", 0),
            total_tokens_used=data.get("total_tokens_used", 0),
            average_extension=data.get("average_extension", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionReport(type={self.report_type}, extensions={self.total_extensions})"


@dataclass
class ThinkingLengthReport:
    """A report of length adaptation activity."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "length_report"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_adaptations: int = 0
    total_tokens_adapted: int = 0
    early_exit_adaptations: int = 0
    extension_adaptations: int = 0
    average_adaptation: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "timestamp": self.timestamp,
            "total_adaptations": self.total_adaptations,
            "total_tokens_adapted": self.total_tokens_adapted,
            "early_exit_adaptations": self.early_exit_adaptations,
            "extension_adaptations": self.extension_adaptations,
            "average_adaptation": self.average_adaptation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "length_report"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            total_adaptations=data.get("total_adaptations", 0),
            total_tokens_adapted=data.get("total_tokens_adapted", 0),
            early_exit_adaptations=data.get("early_exit_adaptations", 0),
            extension_adaptations=data.get("extension_adaptations", 0),
            average_adaptation=data.get("average_adaptation", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"ThinkingLengthReport(type={self.report_type}, adaptations={self.total_adaptations})"


@dataclass
class ThinkingTokenUsageReport:
    """A report of token usage activity."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "token_usage_report"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_tokens_requested: int = 0
    total_tokens_used: int = 0
    total_tokens_saved: int = 0
    average_efficiency: float = 0.0
    peak_usage: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "timestamp": self.timestamp,
            "total_tokens_requested": self.total_tokens_requested,
            "total_tokens_used": self.total_tokens_used,
            "total_tokens_saved": self.total_tokens_saved,
            "average_efficiency": self.average_efficiency,
            "peak_usage": self.peak_usage,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "token_usage_report"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            total_tokens_requested=data.get("total_tokens_requested", 0),
            total_tokens_used=data.get("total_tokens_used", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            average_efficiency=data.get("average_efficiency", 0.0),
            peak_usage=data.get("peak_usage", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageReport(type={self.report_type}, used={self.total_tokens_used})"


@dataclass
class ThinkingControlReport:
    """A report of thinking control activity."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "control_report"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_control_actions: int = 0
    early_exit_actions: int = 0
    extension_actions: int = 0
    tokens_saved: int = 0
    average_action_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "timestamp": self.timestamp,
            "total_control_actions": self.total_control_actions,
            "early_exit_actions": self.early_exit_actions,
            "extension_actions": self.extension_actions,
            "tokens_saved": self.tokens_saved,
            "average_action_time_ms": self.average_action_time_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "control_report"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            total_control_actions=data.get("total_control_actions", 0),
            early_exit_actions=data.get("early_exit_actions", 0),
            extension_actions=data.get("extension_actions", 0),
            tokens_saved=data.get("tokens_saved", 0),
            average_action_time_ms=data.get("average_action_time_ms", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"ThinkingControlReport(type={self.report_type}, actions={self.total_control_actions})"


@dataclass
class ThinkingMetricsReport:
    """A report of thinking generation metrics."""

    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    report_type: str = "metrics_report"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_thinking_time_ms: float = 0.0
    total_tokens_used: int = 0
    total_tokens_saved: int = 0
    total_early_exits: int = 0
    total_extensions: int = 0
    overall_efficiency: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "session_id": self.session_id,
            "report_type": self.report_type,
            "timestamp": self.timestamp,
            "total_thinking_time_ms": self.total_thinking_time_ms,
            "total_tokens_used": self.total_tokens_used,
            "total_tokens_saved": self.total_tokens_saved,
            "total_early_exits": self.total_early_exits,
            "total_extensions": self.total_extensions,
            "overall_efficiency": self.overall_efficiency,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsReport":
        return cls(
            report_id=data.get("report_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            report_type=data.get("report_type", "metrics_report"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            total_thinking_time_ms=data.get("total_thinking_time_ms", 0.0),
            total_tokens_used=data.get("total_tokens_used", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            total_early_exits=data.get("total_early_exits", 0),
            total_extensions=data.get("total_extensions", 0),
            overall_efficiency=data.get("overall_efficiency", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsReport):
            return NotImplemented
        return self.report_id == other.report_id

    def __hash__(self) -> int:
        return hash(self.report_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsReport(type={self.report_type}, efficiency={self.overall_efficiency})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 4)
# ---------------------------------------------------------------------------


class ThinkingBudgetReportStrategy:
    """Strategy for creating thinking budget reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_report"

    def create_report(
        self,
        session_id: str,
        total_budget_requested: int,
        total_budget_used: int,
        total_tokens_saved: int,
        early_exit_count: int,
        extension_count: int,
        average_efficiency: float,
    ) -> ThinkingBudgetReport:
        """Create a thinking budget report."""
        return ThinkingBudgetReport(
            session_id=session_id,
            report_type="thinking_budget_report",
            total_budget_requested=total_budget_requested,
            total_budget_used=total_budget_used,
            total_tokens_saved=total_tokens_saved,
            early_exit_count=early_exit_count,
            extension_count=extension_count,
            average_efficiency=average_efficiency,
        )


class ThinkingEarlyExitReportStrategy:
    """Strategy for creating early exit reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_report"

    def create_report(
        self,
        session_id: str,
        total_early_exits: int,
        total_tokens_saved: int,
        average_confidence: float,
        exit_reasons: Optional[dict[str, int]] = None,
    ) -> ThinkingEarlyExitReport:
        """Create an early exit report."""
        return ThinkingEarlyExitReport(
            session_id=session_id,
            report_type="early_exit_report",
            total_early_exits=total_early_exits,
            total_tokens_saved=total_tokens_saved,
            average_confidence=average_confidence,
            exit_reasons=exit_reasons or {},
        )


class ThinkingExtensionReportStrategy:
    """Strategy for creating extension reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_report"

    def create_report(
        self,
        session_id: str,
        total_extensions: int,
        total_extension_amount: int,
        total_tokens_used: int,
        average_extension: float,
    ) -> ThinkingExtensionReport:
        """Create an extension report."""
        return ThinkingExtensionReport(
            session_id=session_id,
            report_type="extension_report",
            total_extensions=total_extensions,
            total_extension_amount=total_extension_amount,
            total_tokens_used=total_tokens_used,
            average_extension=average_extension,
        )


class ThinkingLengthReportStrategy:
    """Strategy for creating length reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_report"

    def create_report(
        self,
        session_id: str,
        total_adaptations: int,
        total_tokens_adapted: int,
        early_exit_adaptations: int,
        extension_adaptations: int,
        average_adaptation: float,
    ) -> ThinkingLengthReport:
        """Create a length report."""
        return ThinkingLengthReport(
            session_id=session_id,
            report_type="length_report",
            total_adaptations=total_adaptations,
            total_tokens_adapted=total_tokens_adapted,
            early_exit_adaptations=early_exit_adaptations,
            extension_adaptations=extension_adaptations,
            average_adaptation=average_adaptation,
        )


class ThinkingTokenUsageReportStrategy:
    """Strategy for creating token usage reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_report"

    def create_report(
        self,
        session_id: str,
        total_tokens_requested: int,
        total_tokens_used: int,
        total_tokens_saved: int,
        average_efficiency: float,
        peak_usage: int,
    ) -> ThinkingTokenUsageReport:
        """Create a token usage report."""
        return ThinkingTokenUsageReport(
            session_id=session_id,
            report_type="token_usage_report",
            total_tokens_requested=total_tokens_requested,
            total_tokens_used=total_tokens_used,
            total_tokens_saved=total_tokens_saved,
            average_efficiency=average_efficiency,
            peak_usage=peak_usage,
        )


class ThinkingControlReportStrategy:
    """Strategy for creating control reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_report"

    def create_report(
        self,
        session_id: str,
        total_control_actions: int,
        early_exit_actions: int,
        extension_actions: int,
        tokens_saved: int,
        average_action_time_ms: float,
    ) -> ThinkingControlReport:
        """Create a control report."""
        return ThinkingControlReport(
            session_id=session_id,
            report_type="control_report",
            total_control_actions=total_control_actions,
            early_exit_actions=early_exit_actions,
            extension_actions=extension_actions,
            tokens_saved=tokens_saved,
            average_action_time_ms=average_action_time_ms,
        )


class ThinkingMetricsReportStrategy:
    """Strategy for creating metrics reports."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_report"

    def create_report(
        self,
        session_id: str,
        total_thinking_time_ms: float,
        total_tokens_used: int,
        total_tokens_saved: int,
        total_early_exits: int,
        total_extensions: int,
        overall_efficiency: float,
    ) -> ThinkingMetricsReport:
        """Create a metrics report."""
        return ThinkingMetricsReport(
            session_id=session_id,
            report_type="metrics_report",
            total_thinking_time_ms=total_thinking_time_ms,
            total_tokens_used=total_tokens_used,
            total_tokens_saved=total_tokens_saved,
            total_early_exits=total_early_exits,
            total_extensions=total_extensions,
            overall_efficiency=overall_efficiency,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 4)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetReportController:
    """Controls thinking budget report creation."""

    _instance: Optional["ThinkingBudgetReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetReportStrategy()
        self._report_count = 0

        self._initialized = True
    def create_report(
        self,
        session_id: str,
        total_budget_requested: int,
        total_budget_used: int,
        total_tokens_saved: int,
        early_exit_count: int,
        extension_count: int,
        average_efficiency: float,
    ) -> ThinkingBudgetReport:
        """Create a thinking budget report."""
        self._report_count += 1
        return self.strategy.create_report(
            session_id,
            total_budget_requested,
            total_budget_used,
            total_tokens_saved,
            early_exit_count,
            extension_count,
            average_efficiency,
        )

    def report_count(self) -> int:
        return self._report_count


    _instance: Optional["ThinkingEarlyExitReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitReportController:
    """Controls early exit report creation."""

    _instance: Optional["ThinkingEarlyExitReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitReportStrategy()
        self._report_count = 0

        self._initialized = True
    def create_report(
        self,
        session_id: str,
        total_early_exits: int,
        total_tokens_saved: int,
        average_confidence: float,
        exit_reasons: Optional[dict[str, int]] = None,
    ) -> ThinkingEarlyExitReport:
        """Create an early exit report."""
        self._report_count += 1
        return self.strategy.create_report(
            session_id, total_early_exits, total_tokens_saved, average_confidence, exit_reasons
        )

    def report_count(self) -> int:
        return self._report_count


    _instance: Optional["ThinkingExtensionReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionReportController:
    """Controls extension report creation."""

    _instance: Optional["ThinkingExtensionReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionReportStrategy()
        self._report_count = 0

        self._initialized = True
    def create_report(
        self,
        session_id: str,
        total_extensions: int,
        total_extension_amount: int,
        total_tokens_used: int,
        average_extension: float,
    ) -> ThinkingExtensionReport:
        """Create an extension report."""
        self._report_count += 1
        return self.strategy.create_report(
            session_id, total_extensions, total_extension_amount, total_tokens_used, average_extension
        )

    def report_count(self) -> int:
        return self._report_count


    _instance: Optional["ThinkingLengthReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthReportController:
    """Controls length report creation."""

    _instance: Optional["ThinkingLengthReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthReportStrategy()
        self._report_count = 0

        self._initialized = True
    def create_report(
        self,
        session_id: str,
        total_adaptations: int,
        total_tokens_adapted: int,
        early_exit_adaptations: int,
        extension_adaptations: int,
        average_adaptation: float,
    ) -> ThinkingLengthReport:
        """Create a length report."""
        self._report_count += 1
        return self.strategy.create_report(
            session_id,
            total_adaptations,
            total_tokens_adapted,
            early_exit_adaptations,
            extension_adaptations,
            average_adaptation,
        )

    def report_count(self) -> int:
        return self._report_count


    _instance: Optional["ThinkingTokenUsageReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageReportController:
    """Controls token usage report creation."""

    _instance: Optional["ThinkingTokenUsageReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageReportStrategy()
        self._report_count = 0

        self._initialized = True
    def create_report(
        self,
        session_id: str,
        total_tokens_requested: int,
        total_tokens_used: int,
        total_tokens_saved: int,
        average_efficiency: float,
        peak_usage: int,
    ) -> ThinkingTokenUsageReport:
        """Create a token usage report."""
        self._report_count += 1
        return self.strategy.create_report(
            session_id,
            total_tokens_requested,
            total_tokens_used,
            total_tokens_saved,
            average_efficiency,
            peak_usage,
        )

    def report_count(self) -> int:
        return self._report_count


    _instance: Optional["ThinkingControlReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlReportController:
    """Controls control report creation."""

    _instance: Optional["ThinkingControlReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlReportStrategy()
        self._report_count = 0

        self._initialized = True
    def create_report(
        self,
        session_id: str,
        total_control_actions: int,
        early_exit_actions: int,
        extension_actions: int,
        tokens_saved: int,
        average_action_time_ms: float,
    ) -> ThinkingControlReport:
        """Create a control report."""
        self._report_count += 1
        return self.strategy.create_report(
            session_id,
            total_control_actions,
            early_exit_actions,
            extension_actions,
            tokens_saved,
            average_action_time_ms,
        )

    def report_count(self) -> int:
        return self._report_count


    _instance: Optional["ThinkingMetricsReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsReportController:
    """Controls metrics report creation."""

    _instance: Optional["ThinkingMetricsReport"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsReport":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsReportStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsReportStrategy()
        self._report_count = 0

        self._initialized = True
    def create_report(
        self,
        session_id: str,
        total_thinking_time_ms: float,
        total_tokens_used: int,
        total_tokens_saved: int,
        total_early_exits: int,
        total_extensions: int,
        overall_efficiency: float,
    ) -> ThinkingMetricsReport:
        """Create a metrics report."""
        self._report_count += 1
        return self.strategy.create_report(
            session_id,
            total_thinking_time_ms,
            total_tokens_used,
            total_tokens_saved,
            total_early_exits,
            total_extensions,
            overall_efficiency,
        )

    def report_count(self) -> int:
        return self._report_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 4)
# ---------------------------------------------------------------------------


class ThinkingBudgetReportValidator:
    """Validates thinking budget reports."""

    @staticmethod
    def validate(report: ThinkingBudgetReport) -> list[str]:
        errors: list[str] = []
        if report.total_budget_requested < 0:
            errors.append("total_budget_requested cannot be negative")
        if report.total_budget_used < 0:
            errors.append("total_budget_used cannot be negative")
        if report.total_tokens_saved < 0:
            errors.append("total_tokens_saved cannot be negative")
        if report.early_exit_count < 0:
            errors.append("early_exit_count cannot be negative")
        if report.extension_count < 0:
            errors.append("extension_count cannot be negative")
        if not (0.0 <= report.average_efficiency <= 1.0):
            errors.append("average_efficiency must be between 0 and 1")
        return errors


class ThinkingEarlyExitReportValidator:
    """Validates early exit reports."""

    @staticmethod
    def validate(report: ThinkingEarlyExitReport) -> list[str]:
        errors: list[str] = []
        if report.total_early_exits < 0:
            errors.append("total_early_exits cannot be negative")
        if report.total_tokens_saved < 0:
            errors.append("total_tokens_saved cannot be negative")
        if not (0.0 <= report.average_confidence <= 1.0):
            errors.append("average_confidence must be between 0 and 1")
        return errors


class ThinkingExtensionReportValidator:
    """Validates extension reports."""

    @staticmethod
    def validate(report: ThinkingExtensionReport) -> list[str]:
        errors: list[str] = []
        if report.total_extensions < 0:
            errors.append("total_extensions cannot be negative")
        if report.total_extension_amount < 0:
            errors.append("total_extension_amount cannot be negative")
        if report.total_tokens_used < 0:
            errors.append("total_tokens_used cannot be negative")
        if report.average_extension < 0:
            errors.append("average_extension cannot be negative")
        return errors


class ThinkingLengthReportValidator:
    """Validates length reports."""

    @staticmethod
    def validate(report: ThinkingLengthReport) -> list[str]:
        errors: list[str] = []
        if report.total_adaptations < 0:
            errors.append("total_adaptations cannot be negative")
        if report.total_tokens_adapted < 0:
            errors.append("total_tokens_adapted cannot be negative")
        if report.early_exit_adaptations < 0:
            errors.append("early_exit_adaptations cannot be negative")
        if report.extension_adaptations < 0:
            errors.append("extension_adaptations cannot be negative")
        if report.average_adaptation < 0:
            errors.append("average_adaptation cannot be negative")
        return errors


class ThinkingTokenUsageReportValidator:
    """Validates token usage reports."""

    @staticmethod
    def validate(report: ThinkingTokenUsageReport) -> list[str]:
        errors: list[str] = []
        if report.total_tokens_requested < 0:
            errors.append("total_tokens_requested cannot be negative")
        if report.total_tokens_used < 0:
            errors.append("total_tokens_used cannot be negative")
        if report.total_tokens_saved < 0:
            errors.append("total_tokens_saved cannot be negative")
        if not (0.0 <= report.average_efficiency <= 1.0):
            errors.append("average_efficiency must be between 0 and 1")
        if report.peak_usage < 0:
            errors.append("peak_usage cannot be negative")
        return errors


class ThinkingControlReportValidator:
    """Validates control reports."""

    @staticmethod
    def validate(report: ThinkingControlReport) -> list[str]:
        errors: list[str] = []
        if report.total_control_actions < 0:
            errors.append("total_control_actions cannot be negative")
        if report.early_exit_actions < 0:
            errors.append("early_exit_actions cannot be negative")
        if report.extension_actions < 0:
            errors.append("extension_actions cannot be negative")
        if report.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if report.average_action_time_ms < 0:
            errors.append("average_action_time_ms cannot be negative")
        return errors


class ThinkingMetricsReportValidator:
    """Validates metrics reports."""

    @staticmethod
    def validate(report: ThinkingMetricsReport) -> list[str]:
        errors: list[str] = []
        if report.total_thinking_time_ms < 0:
            errors.append("total_thinking_time_ms cannot be negative")
        if report.total_tokens_used < 0:
            errors.append("total_tokens_used cannot be negative")
        if report.total_tokens_saved < 0:
            errors.append("total_tokens_saved cannot be negative")
        if report.total_early_exits < 0:
            errors.append("total_early_exits cannot be negative")
        if report.total_extensions < 0:
            errors.append("total_extensions cannot be negative")
        if not (0.0 <= report.overall_efficiency <= 1.0):
            errors.append("overall_efficiency must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 4)
# ---------------------------------------------------------------------------


def create_thinking_budget_report(
    session_id: str,
    total_budget_requested: int,
    total_budget_used: int,
    total_tokens_saved: int,
    early_exit_count: int,
    extension_count: int,
    average_efficiency: float,
) -> ThinkingBudgetReport:
    """Create a thinking budget report."""
    return ThinkingBudgetReport(
        session_id=session_id,
        total_budget_requested=total_budget_requested,
        total_budget_used=total_budget_used,
        total_tokens_saved=total_tokens_saved,
        early_exit_count=early_exit_count,
        extension_count=extension_count,
        average_efficiency=average_efficiency,
    )


def create_thinking_early_exit_report(
    session_id: str,
    total_early_exits: int,
    total_tokens_saved: int,
    average_confidence: float,
    exit_reasons: Optional[dict[str, int]] = None,
) -> ThinkingEarlyExitReport:
    """Create an early exit report."""
    return ThinkingEarlyExitReport(
        session_id=session_id,
        total_early_exits=total_early_exits,
        total_tokens_saved=total_tokens_saved,
        average_confidence=average_confidence,
        exit_reasons=exit_reasons or {},
    )


def create_thinking_extension_report(
    session_id: str,
    total_extensions: int,
    total_extension_amount: int,
    total_tokens_used: int,
    average_extension: float,
) -> ThinkingExtensionReport:
    """Create an extension report."""
    return ThinkingExtensionReport(
        session_id=session_id,
        total_extensions=total_extensions,
        total_extension_amount=total_extension_amount,
        total_tokens_used=total_tokens_used,
        average_extension=average_extension,
    )


def create_thinking_length_report(
    session_id: str,
    total_adaptations: int,
    total_tokens_adapted: int,
    early_exit_adaptations: int,
    extension_adaptations: int,
    average_adaptation: float,
) -> ThinkingLengthReport:
    """Create a length report."""
    return ThinkingLengthReport(
        session_id=session_id,
        total_adaptations=total_adaptations,
        total_tokens_adapted=total_tokens_adapted,
        early_exit_adaptations=early_exit_adaptations,
        extension_adaptations=extension_adaptations,
        average_adaptation=average_adaptation,
    )


def create_thinking_token_usage_report(
    session_id: str,
    total_tokens_requested: int,
    total_tokens_used: int,
    total_tokens_saved: int,
    average_efficiency: float,
    peak_usage: int,
) -> ThinkingTokenUsageReport:
    """Create a token usage report."""
    return ThinkingTokenUsageReport(
        session_id=session_id,
        total_tokens_requested=total_tokens_requested,
        total_tokens_used=total_tokens_used,
        total_tokens_saved=total_tokens_saved,
        average_efficiency=average_efficiency,
        peak_usage=peak_usage,
    )


def create_thinking_control_report(
    session_id: str,
    total_control_actions: int,
    early_exit_actions: int,
    extension_actions: int,
    tokens_saved: int,
    average_action_time_ms: float,
) -> ThinkingControlReport:
    """Create a control report."""
    return ThinkingControlReport(
        session_id=session_id,
        total_control_actions=total_control_actions,
        early_exit_actions=early_exit_actions,
        extension_actions=extension_actions,
        tokens_saved=tokens_saved,
        average_action_time_ms=average_action_time_ms,
    )


def create_thinking_metrics_report(
    session_id: str,
    total_thinking_time_ms: float,
    total_tokens_used: int,
    total_tokens_saved: int,
    total_early_exits: int,
    total_extensions: int,
    overall_efficiency: float,
) -> ThinkingMetricsReport:
    """Create a metrics report."""
    return ThinkingMetricsReport(
        session_id=session_id,
        total_thinking_time_ms=total_thinking_time_ms,
        total_tokens_used=total_tokens_used,
        total_tokens_saved=total_tokens_saved,
        total_early_exits=total_early_exits,
        total_extensions=total_extensions,
        overall_efficiency=overall_efficiency,
    )


def report_thinking_budget(
    session_id: str,
    total_budget_requested: int,
    total_budget_used: int,
    total_tokens_saved: int,
    early_exit_count: int,
    extension_count: int,
    average_efficiency: float,
) -> ThinkingBudgetReport:
    """Create a thinking budget report via controller."""
    controller = ThinkingBudgetReportController()
    return controller.create_report(
        session_id,
        total_budget_requested,
        total_budget_used,
        total_tokens_saved,
        early_exit_count,
        extension_count,
        average_efficiency,
    )


def report_thinking_early_exit(
    session_id: str,
    total_early_exits: int,
    total_tokens_saved: int,
    average_confidence: float,
    exit_reasons: Optional[dict[str, int]] = None,
) -> ThinkingEarlyExitReport:
    """Create an early exit report via controller."""
    controller = ThinkingEarlyExitReportController()
    return controller.create_report(
        session_id, total_early_exits, total_tokens_saved, average_confidence, exit_reasons
    )


def report_thinking_extension(
    session_id: str,
    total_extensions: int,
    total_extension_amount: int,
    total_tokens_used: int,
    average_extension: float,
) -> ThinkingExtensionReport:
    """Create an extension report via controller."""
    controller = ThinkingExtensionReportController()
    return controller.create_report(
        session_id, total_extensions, total_extension_amount, total_tokens_used, average_extension
    )


def report_thinking_length(
    session_id: str,
    total_adaptations: int,
    total_tokens_adapted: int,
    early_exit_adaptations: int,
    extension_adaptations: int,
    average_adaptation: float,
) -> ThinkingLengthReport:
    """Create a length report via controller."""
    controller = ThinkingLengthReportController()
    return controller.create_report(
        session_id,
        total_adaptations,
        total_tokens_adapted,
        early_exit_adaptations,
        extension_adaptations,
        average_adaptation,
    )


def report_thinking_token_usage(
    session_id: str,
    total_tokens_requested: int,
    total_tokens_used: int,
    total_tokens_saved: int,
    average_efficiency: float,
    peak_usage: int,
) -> ThinkingTokenUsageReport:
    """Create a token usage report via controller."""
    controller = ThinkingTokenUsageReportController()
    return controller.create_report(
        session_id,
        total_tokens_requested,
        total_tokens_used,
        total_tokens_saved,
        average_efficiency,
        peak_usage,
    )


def report_thinking_control(
    session_id: str,
    total_control_actions: int,
    early_exit_actions: int,
    extension_actions: int,
    tokens_saved: int,
    average_action_time_ms: float,
) -> ThinkingControlReport:
    """Create a control report via controller."""
    controller = ThinkingControlReportController()
    return controller.create_report(
        session_id,
        total_control_actions,
        early_exit_actions,
        extension_actions,
        tokens_saved,
        average_action_time_ms,
    )


def report_thinking_metrics(
    session_id: str,
    total_thinking_time_ms: float,
    total_tokens_used: int,
    total_tokens_saved: int,
    total_early_exits: int,
    total_extensions: int,
    overall_efficiency: float,
) -> ThinkingMetricsReport:
    """Create a metrics report via controller."""
    controller = ThinkingMetricsReportController()
    return controller.create_report(
        session_id,
        total_thinking_time_ms,
        total_tokens_used,
        total_tokens_saved,
        total_early_exits,
        total_extensions,
        overall_efficiency,
    )


def validate_thinking_budget_report(
    report: ThinkingBudgetReport,
) -> list[str]:
    """Validate a thinking budget report."""
    return ThinkingBudgetReportValidator.validate(report)


def validate_thinking_early_exit_report(
    report: ThinkingEarlyExitReport,
) -> list[str]:
    """Validate an early exit report."""
    return ThinkingEarlyExitReportValidator.validate(report)


def validate_thinking_extension_report(
    report: ThinkingExtensionReport,
) -> list[str]:
    """Validate an extension report."""
    return ThinkingExtensionReportValidator.validate(report)


def validate_thinking_length_report(
    report: ThinkingLengthReport,
) -> list[str]:
    """Validate a length report."""
    return ThinkingLengthReportValidator.validate(report)


def validate_thinking_token_usage_report(
    report: ThinkingTokenUsageReport,
) -> list[str]:
    """Validate a token usage report."""
    return ThinkingTokenUsageReportValidator.validate(report)


def validate_thinking_control_report(
    report: ThinkingControlReport,
) -> list[str]:
    """Validate a control report."""
    return ThinkingControlReportValidator.validate(report)


def validate_thinking_metrics_report(
    report: ThinkingMetricsReport,
) -> list[str]:
    """Validate a metrics report."""
    return ThinkingMetricsReportValidator.validate(report)


def compute_thinking_report_summary(
    reports: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking reports."""
    if not reports:
        return {"count": 0, "types": []}
    types = list(set(getattr(r, "report_type", "unknown") for r in reports))
    return {"count": len(reports), "types": types}


def compute_thinking_overall_report_score(
    reports: list[Any],
) -> float:
    """Compute overall thinking report score."""
    if not reports:
        return 0.0
    efficiencies = [
        getattr(r, "average_efficiency", getattr(r, "overall_efficiency", 0.0))
        for r in reports
    ]
    if not efficiencies:
        return 0.0
    return round(sum(efficiencies) / len(efficiencies), 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 5)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetConfig:
    """Configuration for thinking budget management."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    config_name: str = "default_budget_config"
    default_budget: int = 256
    max_budget: int = 512
    extension_ratio: float = 0.5
    allow_early_exit: bool = True
    allow_extension: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_name": self.config_name,
            "default_budget": self.default_budget,
            "max_budget": self.max_budget,
            "extension_ratio": self.extension_ratio,
            "allow_early_exit": self.allow_early_exit,
            "allow_extension": self.allow_extension,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetConfig":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            config_name=data.get("config_name", "default_budget_config"),
            default_budget=data.get("default_budget", 256),
            max_budget=data.get("max_budget", 512),
            extension_ratio=data.get("extension_ratio", 0.5),
            allow_early_exit=data.get("allow_early_exit", True),
            allow_extension=data.get("allow_extension", True),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetConfig(name={self.config_name}, default={self.default_budget})"


@dataclass
class ThinkingEarlyExitConfig:
    """Configuration for early exit behavior."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    config_name: str = "default_early_exit_config"
    enabled: bool = True
    threshold: float = 0.0
    max_early_exits: int = 10
    cooldown_ms: int = 100
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_name": self.config_name,
            "enabled": self.enabled,
            "threshold": self.threshold,
            "max_early_exits": self.max_early_exits,
            "cooldown_ms": self.cooldown_ms,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitConfig":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            config_name=data.get("config_name", "default_early_exit_config"),
            enabled=data.get("enabled", True),
            threshold=data.get("threshold", 0.0),
            max_early_exits=data.get("max_early_exits", 10),
            cooldown_ms=data.get("cooldown_ms", 100),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitConfig(name={self.config_name}, enabled={self.enabled})"


@dataclass
class ThinkingExtensionConfig:
    """Configuration for budget extension behavior."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    config_name: str = "default_extension_config"
    enabled: bool = True
    max_extension_ratio: float = 0.5
    max_extensions: int = 5
    min_tokens_for_extension: int = 10
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_name": self.config_name,
            "enabled": self.enabled,
            "max_extension_ratio": self.max_extension_ratio,
            "max_extensions": self.max_extensions,
            "min_tokens_for_extension": self.min_tokens_for_extension,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionConfig":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            config_name=data.get("config_name", "default_extension_config"),
            enabled=data.get("enabled", True),
            max_extension_ratio=data.get("max_extension_ratio", 0.5),
            max_extensions=data.get("max_extensions", 5),
            min_tokens_for_extension=data.get("min_tokens_for_extension", 10),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionConfig(name={self.config_name}, enabled={self.enabled})"


@dataclass
class ThinkingLengthConfig:
    """Configuration for thinking length adaptation."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    config_name: str = "default_length_config"
    min_length: int = 0
    max_length: int = 512
    target_length: int = 256
    adaptation_step: int = 32
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_name": self.config_name,
            "min_length": self.min_length,
            "max_length": self.max_length,
            "target_length": self.target_length,
            "adaptation_step": self.adaptation_step,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthConfig":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            config_name=data.get("config_name", "default_length_config"),
            min_length=data.get("min_length", 0),
            max_length=data.get("max_length", 512),
            target_length=data.get("target_length", 256),
            adaptation_step=data.get("adaptation_step", 32),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ThinkingLengthConfig(name={self.config_name}, target={self.target_length})"


@dataclass
class ThinkingTokenUsageConfig:
    """Configuration for thinking token usage tracking."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    config_name: str = "default_usage_config"
    track_usage: bool = True
    min_efficiency_threshold: float = 0.0
    max_tokens_per_session: int = 10000
    reset_interval_ms: int = 3600000
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_name": self.config_name,
            "track_usage": self.track_usage,
            "min_efficiency_threshold": self.min_efficiency_threshold,
            "max_tokens_per_session": self.max_tokens_per_session,
            "reset_interval_ms": self.reset_interval_ms,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageConfig":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            config_name=data.get("config_name", "default_usage_config"),
            track_usage=data.get("track_usage", True),
            min_efficiency_threshold=data.get("min_efficiency_threshold", 0.0),
            max_tokens_per_session=data.get("max_tokens_per_session", 10000),
            reset_interval_ms=data.get("reset_interval_ms", 3600000),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageConfig(name={self.config_name}, track={self.track_usage})"


@dataclass
class ThinkingControlConfig:
    """Configuration for thinking length control."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    config_name: str = "default_control_config"
    enable_control: bool = True
    control_interval_ms: int = 1000
    max_control_actions: int = 100
    default_exit_reason: str = "budget_exhausted"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_name": self.config_name,
            "enable_control": self.enable_control,
            "control_interval_ms": self.control_interval_ms,
            "max_control_actions": self.max_control_actions,
            "default_exit_reason": self.default_exit_reason,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlConfig":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            config_name=data.get("config_name", "default_control_config"),
            enable_control=data.get("enable_control", True),
            control_interval_ms=data.get("control_interval_ms", 1000),
            max_control_actions=data.get("max_control_actions", 100),
            default_exit_reason=data.get("default_exit_reason", "budget_exhausted"),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ThinkingControlConfig(name={self.config_name}, enabled={self.enable_control})"


@dataclass
class ThinkingGenerationMetricsConfig:
    """Configuration for thinking generation metrics collection."""

    config_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    config_name: str = "default_metrics_config"
    collect_metrics: bool = True
    metrics_interval_ms: int = 5000
    max_metrics_records: int = 1000
    export_enabled: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_name": self.config_name,
            "collect_metrics": self.collect_metrics,
            "metrics_interval_ms": self.metrics_interval_ms,
            "max_metrics_records": self.max_metrics_records,
            "export_enabled": self.export_enabled,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingGenerationMetricsConfig":
        return cls(
            config_id=data.get("config_id", uuid.uuid4().hex[:16]),
            config_name=data.get("config_name", "default_metrics_config"),
            collect_metrics=data.get("collect_metrics", True),
            metrics_interval_ms=data.get("metrics_interval_ms", 5000),
            max_metrics_records=data.get("max_metrics_records", 1000),
            export_enabled=data.get("export_enabled", False),
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingGenerationMetricsConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ThinkingGenerationMetricsConfig(name={self.config_name}, collect={self.collect_metrics})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 5)
# ---------------------------------------------------------------------------


class ThinkingBudgetConfigStrategy:
    """Strategy for managing thinking budget configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_config"

    def create_config(
        self,
        config_name: str,
        default_budget: int,
        max_budget: int,
        extension_ratio: float,
        allow_early_exit: bool,
        allow_extension: bool,
    ) -> ThinkingBudgetConfig:
        """Create a thinking budget configuration."""
        return ThinkingBudgetConfig(
            config_name=config_name,
            default_budget=default_budget,
            max_budget=max_budget,
            extension_ratio=extension_ratio,
            allow_early_exit=allow_early_exit,
            allow_extension=allow_extension,
        )


class ThinkingEarlyExitConfigStrategy:
    """Strategy for managing early exit configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_early_exit_config"

    def create_config(
        self,
        config_name: str,
        enabled: bool,
        threshold: float,
        max_early_exits: int,
        cooldown_ms: int,
    ) -> ThinkingEarlyExitConfig:
        """Create an early exit configuration."""
        return ThinkingEarlyExitConfig(
            config_name=config_name,
            enabled=enabled,
            threshold=threshold,
            max_early_exits=max_early_exits,
            cooldown_ms=cooldown_ms,
        )


class ThinkingExtensionConfigStrategy:
    """Strategy for managing extension configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_extension_config"

    def create_config(
        self,
        config_name: str,
        enabled: bool,
        max_extension_ratio: float,
        max_extensions: int,
        min_tokens_for_extension: int,
    ) -> ThinkingExtensionConfig:
        """Create an extension configuration."""
        return ThinkingExtensionConfig(
            config_name=config_name,
            enabled=enabled,
            max_extension_ratio=max_extension_ratio,
            max_extensions=max_extensions,
            min_tokens_for_extension=min_tokens_for_extension,
        )


class ThinkingLengthConfigStrategy:
    """Strategy for managing length configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_length_config"

    def create_config(
        self,
        config_name: str,
        min_length: int,
        max_length: int,
        target_length: int,
        adaptation_step: int,
    ) -> ThinkingLengthConfig:
        """Create a length configuration."""
        return ThinkingLengthConfig(
            config_name=config_name,
            min_length=min_length,
            max_length=max_length,
            target_length=target_length,
            adaptation_step=adaptation_step,
        )


class ThinkingTokenUsageConfigStrategy:
    """Strategy for managing token usage configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_token_usage_config"

    def create_config(
        self,
        config_name: str,
        track_usage: bool,
        min_efficiency_threshold: float,
        max_tokens_per_session: int,
        reset_interval_ms: int,
    ) -> ThinkingTokenUsageConfig:
        """Create a token usage configuration."""
        return ThinkingTokenUsageConfig(
            config_name=config_name,
            track_usage=track_usage,
            min_efficiency_threshold=min_efficiency_threshold,
            max_tokens_per_session=max_tokens_per_session,
            reset_interval_ms=reset_interval_ms,
        )


class ThinkingControlConfigStrategy:
    """Strategy for managing control configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_control_config"

    def create_config(
        self,
        config_name: str,
        enable_control: bool,
        control_interval_ms: int,
        max_control_actions: int,
        default_exit_reason: str,
    ) -> ThinkingControlConfig:
        """Create a control configuration."""
        return ThinkingControlConfig(
            config_name=config_name,
            enable_control=enable_control,
            control_interval_ms=control_interval_ms,
            max_control_actions=max_control_actions,
            default_exit_reason=default_exit_reason,
        )


class ThinkingGenerationMetricsConfigStrategy:
    """Strategy for managing metrics configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_generation_metrics_config"

    def create_config(
        self,
        config_name: str,
        collect_metrics: bool,
        metrics_interval_ms: int,
        max_metrics_records: int,
        export_enabled: bool,
    ) -> ThinkingGenerationMetricsConfig:
        """Create a metrics configuration."""
        return ThinkingGenerationMetricsConfig(
            config_name=config_name,
            collect_metrics=collect_metrics,
            metrics_interval_ms=metrics_interval_ms,
            max_metrics_records=max_metrics_records,
            export_enabled=export_enabled,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 5)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetConfigController:
    """Controls thinking budget configuration management."""

    _instance: Optional["ThinkingBudgetConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetConfigStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetConfigStrategy()
        self._config_count = 0

        self._initialized = True
    def create_config(
        self,
        config_name: str,
        default_budget: int,
        max_budget: int,
        extension_ratio: float,
        allow_early_exit: bool,
        allow_extension: bool,
    ) -> ThinkingBudgetConfig:
        """Create a thinking budget configuration."""
        self._config_count += 1
        return self.strategy.create_config(
            config_name, default_budget, max_budget, extension_ratio, allow_early_exit, allow_extension
        )

    def config_count(self) -> int:
        return self._config_count


    _instance: Optional["ThinkingEarlyExitConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitConfigController:
    """Controls early exit configuration management."""

    _instance: Optional["ThinkingEarlyExitConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitConfigStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitConfigStrategy()
        self._config_count = 0

        self._initialized = True
    def create_config(
        self,
        config_name: str,
        enabled: bool,
        threshold: float,
        max_early_exits: int,
        cooldown_ms: int,
    ) -> ThinkingEarlyExitConfig:
        """Create an early exit configuration."""
        self._config_count += 1
        return self.strategy.create_config(
            config_name, enabled, threshold, max_early_exits, cooldown_ms
        )

    def config_count(self) -> int:
        return self._config_count


    _instance: Optional["ThinkingExtensionConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionConfigController:
    """Controls extension configuration management."""

    _instance: Optional["ThinkingExtensionConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionConfigStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionConfigStrategy()
        self._config_count = 0

        self._initialized = True
    def create_config(
        self,
        config_name: str,
        enabled: bool,
        max_extension_ratio: float,
        max_extensions: int,
        min_tokens_for_extension: int,
    ) -> ThinkingExtensionConfig:
        """Create an extension configuration."""
        self._config_count += 1
        return self.strategy.create_config(
            config_name, enabled, max_extension_ratio, max_extensions, min_tokens_for_extension
        )

    def config_count(self) -> int:
        return self._config_count


    _instance: Optional["ThinkingLengthConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthConfigController:
    """Controls length configuration management."""

    _instance: Optional["ThinkingLengthConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthConfigStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthConfigStrategy()
        self._config_count = 0

        self._initialized = True
    def create_config(
        self,
        config_name: str,
        min_length: int,
        max_length: int,
        target_length: int,
        adaptation_step: int,
    ) -> ThinkingLengthConfig:
        """Create a length configuration."""
        self._config_count += 1
        return self.strategy.create_config(
            config_name, min_length, max_length, target_length, adaptation_step
        )

    def config_count(self) -> int:
        return self._config_count


    _instance: Optional["ThinkingTokenUsageConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageConfigController:
    """Controls token usage configuration management."""

    _instance: Optional["ThinkingTokenUsageConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageConfigStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageConfigStrategy()
        self._config_count = 0

        self._initialized = True
    def create_config(
        self,
        config_name: str,
        track_usage: bool,
        min_efficiency_threshold: float,
        max_tokens_per_session: int,
        reset_interval_ms: int,
    ) -> ThinkingTokenUsageConfig:
        """Create a token usage configuration."""
        self._config_count += 1
        return self.strategy.create_config(
            config_name, track_usage, min_efficiency_threshold, max_tokens_per_session, reset_interval_ms
        )

    def config_count(self) -> int:
        return self._config_count


    _instance: Optional["ThinkingControlConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlConfigController:
    """Controls control configuration management."""

    _instance: Optional["ThinkingControlConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlConfigStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlConfigStrategy()
        self._config_count = 0

        self._initialized = True
    def create_config(
        self,
        config_name: str,
        enable_control: bool,
        control_interval_ms: int,
        max_control_actions: int,
        default_exit_reason: str,
    ) -> ThinkingControlConfig:
        """Create a control configuration."""
        self._config_count += 1
        return self.strategy.create_config(
            config_name, enable_control, control_interval_ms, max_control_actions, default_exit_reason
        )

    def config_count(self) -> int:
        return self._config_count


    _instance: Optional["ThinkingGenerationMetricsConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingGenerationMetricsConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingGenerationMetricsConfigController:
    """Controls metrics configuration management."""

    _instance: Optional["ThinkingGenerationMetricsConfig"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingGenerationMetricsConfig":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingGenerationMetricsConfigStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingGenerationMetricsConfigStrategy()
        self._config_count = 0

        self._initialized = True
    def create_config(
        self,
        config_name: str,
        collect_metrics: bool,
        metrics_interval_ms: int,
        max_metrics_records: int,
        export_enabled: bool,
    ) -> ThinkingGenerationMetricsConfig:
        """Create a metrics configuration."""
        self._config_count += 1
        return self.strategy.create_config(
            config_name, collect_metrics, metrics_interval_ms, max_metrics_records, export_enabled
        )

    def config_count(self) -> int:
        return self._config_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 5)
# ---------------------------------------------------------------------------


class ThinkingBudgetConfigValidator:
    """Validates thinking budget configurations."""

    @staticmethod
    def validate(config: ThinkingBudgetConfig) -> list[str]:
        errors: list[str] = []
        if not config.config_name:
            errors.append("config_name is required")
        if config.default_budget <= 0:
            errors.append("default_budget must be positive")
        if config.max_budget <= 0:
            errors.append("max_budget must be positive")
        if config.default_budget > config.max_budget:
            errors.append("default_budget cannot exceed max_budget")
        if not (0.0 <= config.extension_ratio <= 1.0):
            errors.append("extension_ratio must be between 0 and 1")
        return errors


class ThinkingEarlyExitConfigValidator:
    """Validates early exit configurations."""

    @staticmethod
    def validate(config: ThinkingEarlyExitConfig) -> list[str]:
        errors: list[str] = []
        if not config.config_name:
            errors.append("config_name is required")
        if config.max_early_exits < 0:
            errors.append("max_early_exits cannot be negative")
        if config.cooldown_ms < 0:
            errors.append("cooldown_ms cannot be negative")
        return errors


class ThinkingExtensionConfigValidator:
    """Validates extension configurations."""

    @staticmethod
    def validate(config: ThinkingExtensionConfig) -> list[str]:
        errors: list[str] = []
        if not config.config_name:
            errors.append("config_name is required")
        if not (0.0 <= config.max_extension_ratio <= 1.0):
            errors.append("max_extension_ratio must be between 0 and 1")
        if config.max_extensions < 0:
            errors.append("max_extensions cannot be negative")
        if config.min_tokens_for_extension < 0:
            errors.append("min_tokens_for_extension cannot be negative")
        return errors


class ThinkingLengthConfigValidator:
    """Validates length configurations."""

    @staticmethod
    def validate(config: ThinkingLengthConfig) -> list[str]:
        errors: list[str] = []
        if not config.config_name:
            errors.append("config_name is required")
        if config.min_length < 0:
            errors.append("min_length cannot be negative")
        if config.max_length <= 0:
            errors.append("max_length must be positive")
        if config.target_length < config.min_length or config.target_length > config.max_length:
            errors.append("target_length must be between min_length and max_length")
        if config.adaptation_step <= 0:
            errors.append("adaptation_step must be positive")
        return errors


class ThinkingTokenUsageConfigValidator:
    """Validates token usage configurations."""

    @staticmethod
    def validate(config: ThinkingTokenUsageConfig) -> list[str]:
        errors: list[str] = []
        if not config.config_name:
            errors.append("config_name is required")
        if not (0.0 <= config.min_efficiency_threshold <= 1.0):
            errors.append("min_efficiency_threshold must be between 0 and 1")
        if config.max_tokens_per_session <= 0:
            errors.append("max_tokens_per_session must be positive")
        if config.reset_interval_ms <= 0:
            errors.append("reset_interval_ms must be positive")
        return errors


class ThinkingControlConfigValidator:
    """Validates control configurations."""

    @staticmethod
    def validate(config: ThinkingControlConfig) -> list[str]:
        errors: list[str] = []
        if not config.config_name:
            errors.append("config_name is required")
        if config.control_interval_ms <= 0:
            errors.append("control_interval_ms must be positive")
        if config.max_control_actions <= 0:
            errors.append("max_control_actions must be positive")
        if not config.default_exit_reason:
            errors.append("default_exit_reason is required")
        return errors


class ThinkingGenerationMetricsConfigValidator:
    """Validates metrics configurations."""

    @staticmethod
    def validate(config: ThinkingGenerationMetricsConfig) -> list[str]:
        errors: list[str] = []
        if not config.config_name:
            errors.append("config_name is required")
        if config.metrics_interval_ms <= 0:
            errors.append("metrics_interval_ms must be positive")
        if config.max_metrics_records <= 0:
            errors.append("max_metrics_records must be positive")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 5)
# ---------------------------------------------------------------------------


def create_thinking_budget_config(
    config_name: str,
    default_budget: int,
    max_budget: int,
    extension_ratio: float,
    allow_early_exit: bool,
    allow_extension: bool,
) -> ThinkingBudgetConfig:
    """Create a thinking budget configuration."""
    return ThinkingBudgetConfig(
        config_name=config_name,
        default_budget=default_budget,
        max_budget=max_budget,
        extension_ratio=extension_ratio,
        allow_early_exit=allow_early_exit,
        allow_extension=allow_extension,
    )


def create_thinking_early_exit_config(
    config_name: str,
    enabled: bool,
    threshold: float,
    max_early_exits: int,
    cooldown_ms: int,
) -> ThinkingEarlyExitConfig:
    """Create an early exit configuration."""
    return ThinkingEarlyExitConfig(
        config_name=config_name,
        enabled=enabled,
        threshold=threshold,
        max_early_exits=max_early_exits,
        cooldown_ms=cooldown_ms,
    )


def create_thinking_extension_config(
    config_name: str,
    enabled: bool,
    max_extension_ratio: float,
    max_extensions: int,
    min_tokens_for_extension: int,
) -> ThinkingExtensionConfig:
    """Create an extension configuration."""
    return ThinkingExtensionConfig(
        config_name=config_name,
        enabled=enabled,
        max_extension_ratio=max_extension_ratio,
        max_extensions=max_extensions,
        min_tokens_for_extension=min_tokens_for_extension,
    )


def create_thinking_length_config(
    config_name: str,
    min_length: int,
    max_length: int,
    target_length: int,
    adaptation_step: int,
) -> ThinkingLengthConfig:
    """Create a length configuration."""
    return ThinkingLengthConfig(
        config_name=config_name,
        min_length=min_length,
        max_length=max_length,
        target_length=target_length,
        adaptation_step=adaptation_step,
    )


def create_thinking_token_usage_config(
    config_name: str,
    track_usage: bool,
    min_efficiency_threshold: float,
    max_tokens_per_session: int,
    reset_interval_ms: int,
) -> ThinkingTokenUsageConfig:
    """Create a token usage configuration."""
    return ThinkingTokenUsageConfig(
        config_name=config_name,
        track_usage=track_usage,
        min_efficiency_threshold=min_efficiency_threshold,
        max_tokens_per_session=max_tokens_per_session,
        reset_interval_ms=reset_interval_ms,
    )


def create_thinking_control_config(
    config_name: str,
    enable_control: bool,
    control_interval_ms: int,
    max_control_actions: int,
    default_exit_reason: str,
) -> ThinkingControlConfig:
    """Create a control configuration."""
    return ThinkingControlConfig(
        config_name=config_name,
        enable_control=enable_control,
        control_interval_ms=control_interval_ms,
        max_control_actions=max_control_actions,
        default_exit_reason=default_exit_reason,
    )


def create_thinking_generation_metrics_config(
    config_name: str,
    collect_metrics: bool,
    metrics_interval_ms: int,
    max_metrics_records: int,
    export_enabled: bool,
) -> ThinkingGenerationMetricsConfig:
    """Create a metrics configuration."""
    return ThinkingGenerationMetricsConfig(
        config_name=config_name,
        collect_metrics=collect_metrics,
        metrics_interval_ms=metrics_interval_ms,
        max_metrics_records=max_metrics_records,
        export_enabled=export_enabled,
    )


def config_thinking_budget(
    config_name: str,
    default_budget: int,
    max_budget: int,
    extension_ratio: float,
    allow_early_exit: bool,
    allow_extension: bool,
) -> ThinkingBudgetConfig:
    """Create a thinking budget configuration via controller."""
    controller = ThinkingBudgetConfigController()
    return controller.create_config(
        config_name, default_budget, max_budget, extension_ratio, allow_early_exit, allow_extension
    )


def config_thinking_early_exit(
    config_name: str,
    enabled: bool,
    threshold: float,
    max_early_exits: int,
    cooldown_ms: int,
) -> ThinkingEarlyExitConfig:
    """Create an early exit configuration via controller."""
    controller = ThinkingEarlyExitConfigController()
    return controller.create_config(config_name, enabled, threshold, max_early_exits, cooldown_ms)


def config_thinking_extension(
    config_name: str,
    enabled: bool,
    max_extension_ratio: float,
    max_extensions: int,
    min_tokens_for_extension: int,
) -> ThinkingExtensionConfig:
    """Create an extension configuration via controller."""
    controller = ThinkingExtensionConfigController()
    return controller.create_config(
        config_name, enabled, max_extension_ratio, max_extensions, min_tokens_for_extension
    )


def config_thinking_length(
    config_name: str,
    min_length: int,
    max_length: int,
    target_length: int,
    adaptation_step: int,
) -> ThinkingLengthConfig:
    """Create a length configuration via controller."""
    controller = ThinkingLengthConfigController()
    return controller.create_config(
        config_name, min_length, max_length, target_length, adaptation_step
    )


def config_thinking_token_usage(
    config_name: str,
    track_usage: bool,
    min_efficiency_threshold: float,
    max_tokens_per_session: int,
    reset_interval_ms: int,
) -> ThinkingTokenUsageConfig:
    """Create a token usage configuration via controller."""
    controller = ThinkingTokenUsageConfigController()
    return controller.create_config(
        config_name, track_usage, min_efficiency_threshold, max_tokens_per_session, reset_interval_ms
    )


def config_thinking_control(
    config_name: str,
    enable_control: bool,
    control_interval_ms: int,
    max_control_actions: int,
    default_exit_reason: str,
) -> ThinkingControlConfig:
    """Create a control configuration via controller."""
    controller = ThinkingControlConfigController()
    return controller.create_config(
        config_name, enable_control, control_interval_ms, max_control_actions, default_exit_reason
    )


def config_thinking_generation_metrics(
    config_name: str,
    collect_metrics: bool,
    metrics_interval_ms: int,
    max_metrics_records: int,
    export_enabled: bool,
) -> ThinkingGenerationMetricsConfig:
    """Create a metrics configuration via controller."""
    controller = ThinkingGenerationMetricsConfigController()
    return controller.create_config(
        config_name, collect_metrics, metrics_interval_ms, max_metrics_records, export_enabled
    )


def validate_thinking_budget_config(
    config: ThinkingBudgetConfig,
) -> list[str]:
    """Validate a thinking budget configuration."""
    return ThinkingBudgetConfigValidator.validate(config)


def validate_thinking_early_exit_config(
    config: ThinkingEarlyExitConfig,
) -> list[str]:
    """Validate an early exit configuration."""
    return ThinkingEarlyExitConfigValidator.validate(config)


def validate_thinking_extension_config(
    config: ThinkingExtensionConfig,
) -> list[str]:
    """Validate an extension configuration."""
    return ThinkingExtensionConfigValidator.validate(config)


def validate_thinking_length_config(
    config: ThinkingLengthConfig,
) -> list[str]:
    """Validate a length configuration."""
    return ThinkingLengthConfigValidator.validate(config)


def validate_thinking_token_usage_config(
    config: ThinkingTokenUsageConfig,
) -> list[str]:
    """Validate a token usage configuration."""
    return ThinkingTokenUsageConfigValidator.validate(config)


def validate_thinking_control_config(
    config: ThinkingControlConfig,
) -> list[str]:
    """Validate a control configuration."""
    return ThinkingControlConfigValidator.validate(config)


def validate_thinking_generation_metrics_config(
    config: ThinkingGenerationMetricsConfig,
) -> list[str]:
    """Validate a metrics configuration."""
    return ThinkingGenerationMetricsConfigValidator.validate(config)


def compute_thinking_config_summary(
    configs: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking configurations."""
    if not configs:
        return {"count": 0, "enabled_count": 0}
    enabled = sum(1 for c in configs if getattr(c, "enabled", getattr(c, "allow_early_exit", False)))
    return {"count": len(configs), "enabled_count": enabled}


def compute_thinking_default_budget(
    configs: list[ThinkingBudgetConfig],
) -> int:
    """Compute default budget from configurations."""
    if not configs:
        return 0
    return sum(c.default_budget for c in configs) // len(configs)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 6)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetInsight:
    """An insight about thinking budget behavior."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "thinking_budget_insight"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    insight_title: str = ""
    insight_description: str = ""
    confidence: float = 0.0
    impact: str = "low"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "timestamp": self.timestamp,
            "insight_title": self.insight_title,
            "insight_description": self.insight_description,
            "confidence": self.confidence,
            "impact": self.impact,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "thinking_budget_insight"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            insight_title=data.get("insight_title", ""),
            insight_description=data.get("insight_description", ""),
            confidence=data.get("confidence", 0.0),
            impact=data.get("impact", "low"),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetInsight(title={self.insight_title}, impact={self.impact})"


@dataclass
class ThinkingEarlyExitInsight:
    """An insight about early exit behavior."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "early_exit_insight"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    insight_title: str = ""
    insight_description: str = ""
    confidence: float = 0.0
    impact: str = "low"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "timestamp": self.timestamp,
            "insight_title": self.insight_title,
            "insight_description": self.insight_description,
            "confidence": self.confidence,
            "impact": self.impact,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "early_exit_insight"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            insight_title=data.get("insight_title", ""),
            insight_description=data.get("insight_description", ""),
            confidence=data.get("confidence", 0.0),
            impact=data.get("impact", "low"),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitInsight(title={self.insight_title}, impact={self.impact})"


@dataclass
class ThinkingExtensionInsight:
    """An insight about extension behavior."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "extension_insight"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    insight_title: str = ""
    insight_description: str = ""
    confidence: float = 0.0
    impact: str = "low"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "timestamp": self.timestamp,
            "insight_title": self.insight_title,
            "insight_description": self.insight_description,
            "confidence": self.confidence,
            "impact": self.impact,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "extension_insight"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            insight_title=data.get("insight_title", ""),
            insight_description=data.get("insight_description", ""),
            confidence=data.get("confidence", 0.0),
            impact=data.get("impact", "low"),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionInsight(title={self.insight_title}, impact={self.impact})"


@dataclass
class ThinkingLengthInsight:
    """An insight about length adaptation behavior."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "length_insight"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    insight_title: str = ""
    insight_description: str = ""
    confidence: float = 0.0
    impact: str = "low"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "timestamp": self.timestamp,
            "insight_title": self.insight_title,
            "insight_description": self.insight_description,
            "confidence": self.confidence,
            "impact": self.impact,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "length_insight"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            insight_title=data.get("insight_title", ""),
            insight_description=data.get("insight_description", ""),
            confidence=data.get("confidence", 0.0),
            impact=data.get("impact", "low"),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"ThinkingLengthInsight(title={self.insight_title}, impact={self.impact})"


@dataclass
class ThinkingTokenUsageInsight:
    """An insight about token usage behavior."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "token_usage_insight"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    insight_title: str = ""
    insight_description: str = ""
    confidence: float = 0.0
    impact: str = "low"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "timestamp": self.timestamp,
            "insight_title": self.insight_title,
            "insight_description": self.insight_description,
            "confidence": self.confidence,
            "impact": self.impact,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "token_usage_insight"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            insight_title=data.get("insight_title", ""),
            insight_description=data.get("insight_description", ""),
            confidence=data.get("confidence", 0.0),
            impact=data.get("impact", "low"),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageInsight(title={self.insight_title}, impact={self.impact})"


@dataclass
class ThinkingControlInsight:
    """An insight about control behavior."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "control_insight"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    insight_title: str = ""
    insight_description: str = ""
    confidence: float = 0.0
    impact: str = "low"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "timestamp": self.timestamp,
            "insight_title": self.insight_title,
            "insight_description": self.insight_description,
            "confidence": self.confidence,
            "impact": self.impact,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "control_insight"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            insight_title=data.get("insight_title", ""),
            insight_description=data.get("insight_description", ""),
            confidence=data.get("confidence", 0.0),
            impact=data.get("impact", "low"),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"ThinkingControlInsight(title={self.insight_title}, impact={self.impact})"


@dataclass
class ThinkingMetricsInsight:
    """An insight about metrics behavior."""

    insight_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    insight_type: str = "metrics_insight"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    insight_title: str = ""
    insight_description: str = ""
    confidence: float = 0.0
    impact: str = "low"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "session_id": self.session_id,
            "insight_type": self.insight_type,
            "timestamp": self.timestamp,
            "insight_title": self.insight_title,
            "insight_description": self.insight_description,
            "confidence": self.confidence,
            "impact": self.impact,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsInsight":
        return cls(
            insight_id=data.get("insight_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            insight_type=data.get("insight_type", "metrics_insight"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            insight_title=data.get("insight_title", ""),
            insight_description=data.get("insight_description", ""),
            confidence=data.get("confidence", 0.0),
            impact=data.get("impact", "low"),
            data=data.get("data", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsInsight):
            return NotImplemented
        return self.insight_id == other.insight_id

    def __hash__(self) -> int:
        return hash(self.insight_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsInsight(title={self.insight_title}, impact={self.impact})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 6)
# ---------------------------------------------------------------------------


class ThinkingBudgetInsightStrategy:
    """Strategy for generating thinking budget insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_insight"

    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetInsight:
        """Generate a thinking budget insight."""
        return ThinkingBudgetInsight(
            session_id=session_id,
            insight_type="thinking_budget_insight",
            insight_title=insight_title,
            insight_description=insight_description,
            confidence=confidence,
            impact=impact,
            data=data or {},
        )


class ThinkingEarlyExitInsightStrategy:
    """Strategy for generating early exit insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_insight"

    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitInsight:
        """Generate an early exit insight."""
        return ThinkingEarlyExitInsight(
            session_id=session_id,
            insight_type="early_exit_insight",
            insight_title=insight_title,
            insight_description=insight_description,
            confidence=confidence,
            impact=impact,
            data=data or {},
        )


class ThinkingExtensionInsightStrategy:
    """Strategy for generating extension insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_insight"

    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionInsight:
        """Generate an extension insight."""
        return ThinkingExtensionInsight(
            session_id=session_id,
            insight_type="extension_insight",
            insight_title=insight_title,
            insight_description=insight_description,
            confidence=confidence,
            impact=impact,
            data=data or {},
        )


class ThinkingLengthInsightStrategy:
    """Strategy for generating length insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_insight"

    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthInsight:
        """Generate a length insight."""
        return ThinkingLengthInsight(
            session_id=session_id,
            insight_type="length_insight",
            insight_title=insight_title,
            insight_description=insight_description,
            confidence=confidence,
            impact=impact,
            data=data or {},
        )


class ThinkingTokenUsageInsightStrategy:
    """Strategy for generating token usage insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_insight"

    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageInsight:
        """Generate a token usage insight."""
        return ThinkingTokenUsageInsight(
            session_id=session_id,
            insight_type="token_usage_insight",
            insight_title=insight_title,
            insight_description=insight_description,
            confidence=confidence,
            impact=impact,
            data=data or {},
        )


class ThinkingControlInsightStrategy:
    """Strategy for generating control insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_insight"

    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlInsight:
        """Generate a control insight."""
        return ThinkingControlInsight(
            session_id=session_id,
            insight_type="control_insight",
            insight_title=insight_title,
            insight_description=insight_description,
            confidence=confidence,
            impact=impact,
            data=data or {},
        )


class ThinkingMetricsInsightStrategy:
    """Strategy for generating metrics insights."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_insight"

    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsInsight:
        """Generate a metrics insight."""
        return ThinkingMetricsInsight(
            session_id=session_id,
            insight_type="metrics_insight",
            insight_title=insight_title,
            insight_description=insight_description,
            confidence=confidence,
            impact=impact,
            data=data or {},
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 6)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetInsightController:
    """Controls thinking budget insight generation."""

    _instance: Optional["ThinkingBudgetInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetInsight:
        """Generate a thinking budget insight."""
        self._insight_count += 1
        return self.strategy.generate(
            session_id, insight_title, insight_description, confidence, impact, data
        )

    def insight_count(self) -> int:
        return self._insight_count


    _instance: Optional["ThinkingEarlyExitInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitInsightController:
    """Controls early exit insight generation."""

    _instance: Optional["ThinkingEarlyExitInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitInsight:
        """Generate an early exit insight."""
        self._insight_count += 1
        return self.strategy.generate(
            session_id, insight_title, insight_description, confidence, impact, data
        )

    def insight_count(self) -> int:
        return self._insight_count


    _instance: Optional["ThinkingExtensionInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionInsightController:
    """Controls extension insight generation."""

    _instance: Optional["ThinkingExtensionInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionInsight:
        """Generate an extension insight."""
        self._insight_count += 1
        return self.strategy.generate(
            session_id, insight_title, insight_description, confidence, impact, data
        )

    def insight_count(self) -> int:
        return self._insight_count


    _instance: Optional["ThinkingLengthInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthInsightController:
    """Controls length insight generation."""

    _instance: Optional["ThinkingLengthInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthInsight:
        """Generate a length insight."""
        self._insight_count += 1
        return self.strategy.generate(
            session_id, insight_title, insight_description, confidence, impact, data
        )

    def insight_count(self) -> int:
        return self._insight_count


    _instance: Optional["ThinkingTokenUsageInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageInsightController:
    """Controls token usage insight generation."""

    _instance: Optional["ThinkingTokenUsageInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageInsight:
        """Generate a token usage insight."""
        self._insight_count += 1
        return self.strategy.generate(
            session_id, insight_title, insight_description, confidence, impact, data
        )

    def insight_count(self) -> int:
        return self._insight_count


    _instance: Optional["ThinkingControlInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlInsightController:
    """Controls control insight generation."""

    _instance: Optional["ThinkingControlInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlInsight:
        """Generate a control insight."""
        self._insight_count += 1
        return self.strategy.generate(
            session_id, insight_title, insight_description, confidence, impact, data
        )

    def insight_count(self) -> int:
        return self._insight_count


    _instance: Optional["ThinkingMetricsInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsInsightController:
    """Controls metrics insight generation."""

    _instance: Optional["ThinkingMetricsInsight"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsInsight":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsInsightStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsInsightStrategy()
        self._insight_count = 0

        self._initialized = True
    def generate(
        self,
        session_id: str,
        insight_title: str,
        insight_description: str,
        confidence: float,
        impact: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsInsight:
        """Generate a metrics insight."""
        self._insight_count += 1
        return self.strategy.generate(
            session_id, insight_title, insight_description, confidence, impact, data
        )

    def insight_count(self) -> int:
        return self._insight_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 6)
# ---------------------------------------------------------------------------


class ThinkingBudgetInsightValidator:
    """Validates thinking budget insights."""

    @staticmethod
    def validate(insight: ThinkingBudgetInsight) -> list[str]:
        errors: list[str] = []
        if not insight.insight_title:
            errors.append("insight_title is required")
        if not insight.insight_description:
            errors.append("insight_description is required")
        if not (0.0 <= insight.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if insight.impact not in ("low", "medium", "high"):
            errors.append("impact must be low, medium, or high")
        return errors


class ThinkingEarlyExitInsightValidator:
    """Validates early exit insights."""

    @staticmethod
    def validate(insight: ThinkingEarlyExitInsight) -> list[str]:
        errors: list[str] = []
        if not insight.insight_title:
            errors.append("insight_title is required")
        if not insight.insight_description:
            errors.append("insight_description is required")
        if not (0.0 <= insight.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if insight.impact not in ("low", "medium", "high"):
            errors.append("impact must be low, medium, or high")
        return errors


class ThinkingExtensionInsightValidator:
    """Validates extension insights."""

    @staticmethod
    def validate(insight: ThinkingExtensionInsight) -> list[str]:
        errors: list[str] = []
        if not insight.insight_title:
            errors.append("insight_title is required")
        if not insight.insight_description:
            errors.append("insight_description is required")
        if not (0.0 <= insight.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if insight.impact not in ("low", "medium", "high"):
            errors.append("impact must be low, medium, or high")
        return errors


class ThinkingLengthInsightValidator:
    """Validates length insights."""

    @staticmethod
    def validate(insight: ThinkingLengthInsight) -> list[str]:
        errors: list[str] = []
        if not insight.insight_title:
            errors.append("insight_title is required")
        if not insight.insight_description:
            errors.append("insight_description is required")
        if not (0.0 <= insight.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if insight.impact not in ("low", "medium", "high"):
            errors.append("impact must be low, medium, or high")
        return errors


class ThinkingTokenUsageInsightValidator:
    """Validates token usage insights."""

    @staticmethod
    def validate(insight: ThinkingTokenUsageInsight) -> list[str]:
        errors: list[str] = []
        if not insight.insight_title:
            errors.append("insight_title is required")
        if not insight.insight_description:
            errors.append("insight_description is required")
        if not (0.0 <= insight.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if insight.impact not in ("low", "medium", "high"):
            errors.append("impact must be low, medium, or high")
        return errors


class ThinkingControlInsightValidator:
    """Validates control insights."""

    @staticmethod
    def validate(insight: ThinkingControlInsight) -> list[str]:
        errors: list[str] = []
        if not insight.insight_title:
            errors.append("insight_title is required")
        if not insight.insight_description:
            errors.append("insight_description is required")
        if not (0.0 <= insight.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if insight.impact not in ("low", "medium", "high"):
            errors.append("impact must be low, medium, or high")
        return errors


class ThinkingMetricsInsightValidator:
    """Validates metrics insights."""

    @staticmethod
    def validate(insight: ThinkingMetricsInsight) -> list[str]:
        errors: list[str] = []
        if not insight.insight_title:
            errors.append("insight_title is required")
        if not insight.insight_description:
            errors.append("insight_description is required")
        if not (0.0 <= insight.confidence <= 1.0):
            errors.append("confidence must be between 0 and 1")
        if insight.impact not in ("low", "medium", "high"):
            errors.append("impact must be low, medium, or high")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 6)
# ---------------------------------------------------------------------------


def create_thinking_budget_insight(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetInsight:
    """Create a thinking budget insight."""
    return ThinkingBudgetInsight(
        session_id=session_id,
        insight_title=insight_title,
        insight_description=insight_description,
        confidence=confidence,
        impact=impact,
        data=data or {},
    )


def create_thinking_early_exit_insight(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitInsight:
    """Create an early exit insight."""
    return ThinkingEarlyExitInsight(
        session_id=session_id,
        insight_title=insight_title,
        insight_description=insight_description,
        confidence=confidence,
        impact=impact,
        data=data or {},
    )


def create_thinking_extension_insight(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionInsight:
    """Create an extension insight."""
    return ThinkingExtensionInsight(
        session_id=session_id,
        insight_title=insight_title,
        insight_description=insight_description,
        confidence=confidence,
        impact=impact,
        data=data or {},
    )


def create_thinking_length_insight(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingLengthInsight:
    """Create a length insight."""
    return ThinkingLengthInsight(
        session_id=session_id,
        insight_title=insight_title,
        insight_description=insight_description,
        confidence=confidence,
        impact=impact,
        data=data or {},
    )


def create_thinking_token_usage_insight(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageInsight:
    """Create a token usage insight."""
    return ThinkingTokenUsageInsight(
        session_id=session_id,
        insight_title=insight_title,
        insight_description=insight_description,
        confidence=confidence,
        impact=impact,
        data=data or {},
    )


def create_thinking_control_insight(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingControlInsight:
    """Create a control insight."""
    return ThinkingControlInsight(
        session_id=session_id,
        insight_title=insight_title,
        insight_description=insight_description,
        confidence=confidence,
        impact=impact,
        data=data or {},
    )


def create_thinking_metrics_insight(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsInsight:
    """Create a metrics insight."""
    return ThinkingMetricsInsight(
        session_id=session_id,
        insight_title=insight_title,
        insight_description=insight_description,
        confidence=confidence,
        impact=impact,
        data=data or {},
    )


def insight_thinking_budget(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetInsight:
    """Create a thinking budget insight via controller."""
    controller = ThinkingBudgetInsightController()
    return controller.generate(
        session_id, insight_title, insight_description, confidence, impact, data
    )


def insight_thinking_early_exit(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitInsight:
    """Create an early exit insight via controller."""
    controller = ThinkingEarlyExitInsightController()
    return controller.generate(
        session_id, insight_title, insight_description, confidence, impact, data
    )


def insight_thinking_extension(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionInsight:
    """Create an extension insight via controller."""
    controller = ThinkingExtensionInsightController()
    return controller.generate(
        session_id, insight_title, insight_description, confidence, impact, data
    )


def insight_thinking_length(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingLengthInsight:
    """Create a length insight via controller."""
    controller = ThinkingLengthInsightController()
    return controller.generate(
        session_id, insight_title, insight_description, confidence, impact, data
    )


def insight_thinking_token_usage(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageInsight:
    """Create a token usage insight via controller."""
    controller = ThinkingTokenUsageInsightController()
    return controller.generate(
        session_id, insight_title, insight_description, confidence, impact, data
    )


def insight_thinking_control(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingControlInsight:
    """Create a control insight via controller."""
    controller = ThinkingControlInsightController()
    return controller.generate(
        session_id, insight_title, insight_description, confidence, impact, data
    )


def insight_thinking_metrics(
    session_id: str,
    insight_title: str,
    insight_description: str,
    confidence: float,
    impact: str,
    data: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsInsight:
    """Create a metrics insight via controller."""
    controller = ThinkingMetricsInsightController()
    return controller.generate(
        session_id, insight_title, insight_description, confidence, impact, data
    )


def validate_thinking_budget_insight(
    insight: ThinkingBudgetInsight,
) -> list[str]:
    """Validate a thinking budget insight."""
    return ThinkingBudgetInsightValidator.validate(insight)


def validate_thinking_early_exit_insight(
    insight: ThinkingEarlyExitInsight,
) -> list[str]:
    """Validate an early exit insight."""
    return ThinkingEarlyExitInsightValidator.validate(insight)


def validate_thinking_extension_insight(
    insight: ThinkingExtensionInsight,
) -> list[str]:
    """Validate an extension insight."""
    return ThinkingExtensionInsightValidator.validate(insight)


def validate_thinking_length_insight(
    insight: ThinkingLengthInsight,
) -> list[str]:
    """Validate a length insight."""
    return ThinkingLengthInsightValidator.validate(insight)


def validate_thinking_token_usage_insight(
    insight: ThinkingTokenUsageInsight,
) -> list[str]:
    """Validate a token usage insight."""
    return ThinkingTokenUsageInsightValidator.validate(insight)


def validate_thinking_control_insight(
    insight: ThinkingControlInsight,
) -> list[str]:
    """Validate a control insight."""
    return ThinkingControlInsightValidator.validate(insight)


def validate_thinking_metrics_insight(
    insight: ThinkingMetricsInsight,
) -> list[str]:
    """Validate a metrics insight."""
    return ThinkingMetricsInsightValidator.validate(insight)


def compute_thinking_insight_summary(
    insights: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking insights."""
    if not insights:
        return {"count": 0, "impacts": {}}
    impacts: dict[str, int] = {}
    for i in insights:
        imp = getattr(i, "impact", "low")
        impacts[imp] = impacts.get(imp, 0) + 1
    return {"count": len(insights), "impacts": impacts}


def compute_thinking_overall_insight_score(
    insights: list[Any],
) -> float:
    """Compute overall thinking insight score."""
    if not insights:
        return 0.0
    confidences = [getattr(i, "confidence", 0.0) for i in insights]
    return round(sum(confidences) / len(confidences), 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 7)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetLog:
    """A log entry for thinking budget operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_type: str = "thinking_budget_log"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation: str = ""
    budget_before: int = 0
    budget_after: int = 0
    tokens_changed: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_type": self.log_type,
            "timestamp": self.timestamp,
            "operation": self.operation,
            "budget_before": self.budget_before,
            "budget_after": self.budget_after,
            "tokens_changed": self.tokens_changed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_type=data.get("log_type", "thinking_budget_log"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation=data.get("operation", ""),
            budget_before=data.get("budget_before", 0),
            budget_after=data.get("budget_after", 0),
            tokens_changed=data.get("tokens_changed", 0),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetLog(op={self.operation}, changed={self.tokens_changed})"


@dataclass
class ThinkingEarlyExitLog:
    """A log entry for early exit operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_type: str = "early_exit_log"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation: str = ""
    early_exits_before: int = 0
    early_exits_after: int = 0
    tokens_saved: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_type": self.log_type,
            "timestamp": self.timestamp,
            "operation": self.operation,
            "early_exits_before": self.early_exits_before,
            "early_exits_after": self.early_exits_after,
            "tokens_saved": self.tokens_saved,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_type=data.get("log_type", "early_exit_log"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation=data.get("operation", ""),
            early_exits_before=data.get("early_exits_before", 0),
            early_exits_after=data.get("early_exits_after", 0),
            tokens_saved=data.get("tokens_saved", 0),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitLog(op={self.operation}, saved={self.tokens_saved})"


@dataclass
class ThinkingExtensionLog:
    """A log entry for extension operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_type: str = "extension_log"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation: str = ""
    extensions_before: int = 0
    extensions_after: int = 0
    extension_amount: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_type": self.log_type,
            "timestamp": self.timestamp,
            "operation": self.operation,
            "extensions_before": self.extensions_before,
            "extensions_after": self.extensions_after,
            "extension_amount": self.extension_amount,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_type=data.get("log_type", "extension_log"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation=data.get("operation", ""),
            extensions_before=data.get("extensions_before", 0),
            extensions_after=data.get("extensions_after", 0),
            extension_amount=data.get("extension_amount", 0),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionLog(op={self.operation}, amount={self.extension_amount})"


@dataclass
class ThinkingLengthLog:
    """A log entry for length adaptation operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_type: str = "length_log"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation: str = ""
    length_before: int = 0
    length_after: int = 0
    tokens_adapted: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_type": self.log_type,
            "timestamp": self.timestamp,
            "operation": self.operation,
            "length_before": self.length_before,
            "length_after": self.length_after,
            "tokens_adapted": self.tokens_adapted,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_type=data.get("log_type", "length_log"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation=data.get("operation", ""),
            length_before=data.get("length_before", 0),
            length_after=data.get("length_after", 0),
            tokens_adapted=data.get("tokens_adapted", 0),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"ThinkingLengthLog(op={self.operation}, adapted={self.tokens_adapted})"


@dataclass
class ThinkingTokenUsageLog:
    """A log entry for token usage operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_type: str = "token_usage_log"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation: str = ""
    tokens_before: int = 0
    tokens_after: int = 0
    tokens_changed: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_type": self.log_type,
            "timestamp": self.timestamp,
            "operation": self.operation,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_changed": self.tokens_changed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_type=data.get("log_type", "token_usage_log"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation=data.get("operation", ""),
            tokens_before=data.get("tokens_before", 0),
            tokens_after=data.get("tokens_after", 0),
            tokens_changed=data.get("tokens_changed", 0),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageLog(op={self.operation}, changed={self.tokens_changed})"


@dataclass
class ThinkingControlLog:
    """A log entry for control operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_type: str = "control_log"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation: str = ""
    actions_before: int = 0
    actions_after: int = 0
    tokens_saved: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_type": self.log_type,
            "timestamp": self.timestamp,
            "operation": self.operation,
            "actions_before": self.actions_before,
            "actions_after": self.actions_after,
            "tokens_saved": self.tokens_saved,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_type=data.get("log_type", "control_log"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation=data.get("operation", ""),
            actions_before=data.get("actions_before", 0),
            actions_after=data.get("actions_after", 0),
            tokens_saved=data.get("tokens_saved", 0),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"ThinkingControlLog(op={self.operation}, saved={self.tokens_saved})"


@dataclass
class ThinkingMetricsLog:
    """A log entry for metrics operations."""

    log_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_type: str = "metrics_log"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation: str = ""
    metrics_before: int = 0
    metrics_after: int = 0
    tokens_changed: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "session_id": self.session_id,
            "log_type": self.log_type,
            "timestamp": self.timestamp,
            "operation": self.operation,
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
            "tokens_changed": self.tokens_changed,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsLog":
        return cls(
            log_id=data.get("log_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_type=data.get("log_type", "metrics_log"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation=data.get("operation", ""),
            metrics_before=data.get("metrics_before", 0),
            metrics_after=data.get("metrics_after", 0),
            tokens_changed=data.get("tokens_changed", 0),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsLog):
            return NotImplemented
        return self.log_id == other.log_id

    def __hash__(self) -> int:
        return hash(self.log_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsLog(op={self.operation}, changed={self.tokens_changed})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 7)
# ---------------------------------------------------------------------------


class ThinkingBudgetLogStrategy:
    """Strategy for creating thinking budget log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_log"

    def log(
        self,
        session_id: str,
        operation: str,
        budget_before: int,
        budget_after: int,
        tokens_changed: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetLog:
        """Create a thinking budget log entry."""
        return ThinkingBudgetLog(
            session_id=session_id,
            log_type="thinking_budget_log",
            operation=operation,
            budget_before=budget_before,
            budget_after=budget_after,
            tokens_changed=tokens_changed,
            details=details or {},
        )


class ThinkingEarlyExitLogStrategy:
    """Strategy for creating early exit log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_log"

    def log(
        self,
        session_id: str,
        operation: str,
        early_exits_before: int,
        early_exits_after: int,
        tokens_saved: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitLog:
        """Create an early exit log entry."""
        return ThinkingEarlyExitLog(
            session_id=session_id,
            log_type="early_exit_log",
            operation=operation,
            early_exits_before=early_exits_before,
            early_exits_after=early_exits_after,
            tokens_saved=tokens_saved,
            details=details or {},
        )


class ThinkingExtensionLogStrategy:
    """Strategy for creating extension log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_log"

    def log(
        self,
        session_id: str,
        operation: str,
        extensions_before: int,
        extensions_after: int,
        extension_amount: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionLog:
        """Create an extension log entry."""
        return ThinkingExtensionLog(
            session_id=session_id,
            log_type="extension_log",
            operation=operation,
            extensions_before=extensions_before,
            extensions_after=extensions_after,
            extension_amount=extension_amount,
            details=details or {},
        )


class ThinkingLengthLogStrategy:
    """Strategy for creating length log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_log"

    def log(
        self,
        session_id: str,
        operation: str,
        length_before: int,
        length_after: int,
        tokens_adapted: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthLog:
        """Create a length log entry."""
        return ThinkingLengthLog(
            session_id=session_id,
            log_type="length_log",
            operation=operation,
            length_before=length_before,
            length_after=length_after,
            tokens_adapted=tokens_adapted,
            details=details or {},
        )


class ThinkingTokenUsageLogStrategy:
    """Strategy for creating token usage log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_log"

    def log(
        self,
        session_id: str,
        operation: str,
        tokens_before: int,
        tokens_after: int,
        tokens_changed: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageLog:
        """Create a token usage log entry."""
        return ThinkingTokenUsageLog(
            session_id=session_id,
            log_type="token_usage_log",
            operation=operation,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_changed=tokens_changed,
            details=details or {},
        )


class ThinkingControlLogStrategy:
    """Strategy for creating control log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_log"

    def log(
        self,
        session_id: str,
        operation: str,
        actions_before: int,
        actions_after: int,
        tokens_saved: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlLog:
        """Create a control log entry."""
        return ThinkingControlLog(
            session_id=session_id,
            log_type="control_log",
            operation=operation,
            actions_before=actions_before,
            actions_after=actions_after,
            tokens_saved=tokens_saved,
            details=details or {},
        )


class ThinkingMetricsLogStrategy:
    """Strategy for creating metrics log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_log"

    def log(
        self,
        session_id: str,
        operation: str,
        metrics_before: int,
        metrics_after: int,
        tokens_changed: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsLog:
        """Create a metrics log entry."""
        return ThinkingMetricsLog(
            session_id=session_id,
            log_type="metrics_log",
            operation=operation,
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            tokens_changed=tokens_changed,
            details=details or {},
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 7)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetLogController:
    """Controls thinking budget log entry creation."""

    _instance: Optional["ThinkingBudgetLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        session_id: str,
        operation: str,
        budget_before: int,
        budget_after: int,
        tokens_changed: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetLog:
        """Create a thinking budget log entry."""
        self._log_count += 1
        return self.strategy.log(
            session_id, operation, budget_before, budget_after, tokens_changed, details
        )

    def log_count(self) -> int:
        return self._log_count


    _instance: Optional["ThinkingEarlyExitLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitLogController:
    """Controls early exit log entry creation."""

    _instance: Optional["ThinkingEarlyExitLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        session_id: str,
        operation: str,
        early_exits_before: int,
        early_exits_after: int,
        tokens_saved: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitLog:
        """Create an early exit log entry."""
        self._log_count += 1
        return self.strategy.log(
            session_id, operation, early_exits_before, early_exits_after, tokens_saved, details
        )

    def log_count(self) -> int:
        return self._log_count


    _instance: Optional["ThinkingExtensionLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionLogController:
    """Controls extension log entry creation."""

    _instance: Optional["ThinkingExtensionLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        session_id: str,
        operation: str,
        extensions_before: int,
        extensions_after: int,
        extension_amount: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionLog:
        """Create an extension log entry."""
        self._log_count += 1
        return self.strategy.log(
            session_id, operation, extensions_before, extensions_after, extension_amount, details
        )

    def log_count(self) -> int:
        return self._log_count


    _instance: Optional["ThinkingLengthLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthLogController:
    """Controls length log entry creation."""

    _instance: Optional["ThinkingLengthLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        session_id: str,
        operation: str,
        length_before: int,
        length_after: int,
        tokens_adapted: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthLog:
        """Create a length log entry."""
        self._log_count += 1
        return self.strategy.log(
            session_id, operation, length_before, length_after, tokens_adapted, details
        )

    def log_count(self) -> int:
        return self._log_count


    _instance: Optional["ThinkingTokenUsageLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageLogController:
    """Controls token usage log entry creation."""

    _instance: Optional["ThinkingTokenUsageLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        session_id: str,
        operation: str,
        tokens_before: int,
        tokens_after: int,
        tokens_changed: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageLog:
        """Create a token usage log entry."""
        self._log_count += 1
        return self.strategy.log(
            session_id, operation, tokens_before, tokens_after, tokens_changed, details
        )

    def log_count(self) -> int:
        return self._log_count


    _instance: Optional["ThinkingControlLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlLogController:
    """Controls control log entry creation."""

    _instance: Optional["ThinkingControlLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        session_id: str,
        operation: str,
        actions_before: int,
        actions_after: int,
        tokens_saved: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlLog:
        """Create a control log entry."""
        self._log_count += 1
        return self.strategy.log(
            session_id, operation, actions_before, actions_after, tokens_saved, details
        )

    def log_count(self) -> int:
        return self._log_count


    _instance: Optional["ThinkingMetricsLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsLogController:
    """Controls metrics log entry creation."""

    _instance: Optional["ThinkingMetricsLog"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsLog":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsLogStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsLogStrategy()
        self._log_count = 0

        self._initialized = True
    def log(
        self,
        session_id: str,
        operation: str,
        metrics_before: int,
        metrics_after: int,
        tokens_changed: int,
        details: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsLog:
        """Create a metrics log entry."""
        self._log_count += 1
        return self.strategy.log(
            session_id, operation, metrics_before, metrics_after, tokens_changed, details
        )

    def log_count(self) -> int:
        return self._log_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 7)
# ---------------------------------------------------------------------------


class ThinkingBudgetLogValidator:
    """Validates thinking budget log entries."""

    @staticmethod
    def validate(log_entry: ThinkingBudgetLog) -> list[str]:
        errors: list[str] = []
        if not log_entry.operation:
            errors.append("operation is required")
        if log_entry.budget_before < 0:
            errors.append("budget_before cannot be negative")
        if log_entry.budget_after < 0:
            errors.append("budget_after cannot be negative")
        return errors


class ThinkingEarlyExitLogValidator:
    """Validates early exit log entries."""

    @staticmethod
    def validate(log_entry: ThinkingEarlyExitLog) -> list[str]:
        errors: list[str] = []
        if not log_entry.operation:
            errors.append("operation is required")
        if log_entry.early_exits_before < 0:
            errors.append("early_exits_before cannot be negative")
        if log_entry.early_exits_after < 0:
            errors.append("early_exits_after cannot be negative")
        if log_entry.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        return errors


class ThinkingExtensionLogValidator:
    """Validates extension log entries."""

    @staticmethod
    def validate(log_entry: ThinkingExtensionLog) -> list[str]:
        errors: list[str] = []
        if not log_entry.operation:
            errors.append("operation is required")
        if log_entry.extensions_before < 0:
            errors.append("extensions_before cannot be negative")
        if log_entry.extensions_after < 0:
            errors.append("extensions_after cannot be negative")
        if log_entry.extension_amount < 0:
            errors.append("extension_amount cannot be negative")
        return errors


class ThinkingLengthLogValidator:
    """Validates length log entries."""

    @staticmethod
    def validate(log_entry: ThinkingLengthLog) -> list[str]:
        errors: list[str] = []
        if not log_entry.operation:
            errors.append("operation is required")
        if log_entry.length_before < 0:
            errors.append("length_before cannot be negative")
        if log_entry.length_after < 0:
            errors.append("length_after cannot be negative")
        if log_entry.tokens_adapted < 0:
            errors.append("tokens_adapted cannot be negative")
        return errors


class ThinkingTokenUsageLogValidator:
    """Validates token usage log entries."""

    @staticmethod
    def validate(log_entry: ThinkingTokenUsageLog) -> list[str]:
        errors: list[str] = []
        if not log_entry.operation:
            errors.append("operation is required")
        if log_entry.tokens_before < 0:
            errors.append("tokens_before cannot be negative")
        if log_entry.tokens_after < 0:
            errors.append("tokens_after cannot be negative")
        return errors


class ThinkingControlLogValidator:
    """Validates control log entries."""

    @staticmethod
    def validate(log_entry: ThinkingControlLog) -> list[str]:
        errors: list[str] = []
        if not log_entry.operation:
            errors.append("operation is required")
        if log_entry.actions_before < 0:
            errors.append("actions_before cannot be negative")
        if log_entry.actions_after < 0:
            errors.append("actions_after cannot be negative")
        if log_entry.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        return errors


class ThinkingMetricsLogValidator:
    """Validates metrics log entries."""

    @staticmethod
    def validate(log_entry: ThinkingMetricsLog) -> list[str]:
        errors: list[str] = []
        if not log_entry.operation:
            errors.append("operation is required")
        if log_entry.metrics_before < 0:
            errors.append("metrics_before cannot be negative")
        if log_entry.metrics_after < 0:
            errors.append("metrics_after cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 7)
# ---------------------------------------------------------------------------


def create_thinking_budget_log(
    session_id: str,
    operation: str,
    budget_before: int,
    budget_after: int,
    tokens_changed: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetLog:
    """Create a thinking budget log entry."""
    return ThinkingBudgetLog(
        session_id=session_id,
        operation=operation,
        budget_before=budget_before,
        budget_after=budget_after,
        tokens_changed=tokens_changed,
        details=details or {},
    )


def create_thinking_early_exit_log(
    session_id: str,
    operation: str,
    early_exits_before: int,
    early_exits_after: int,
    tokens_saved: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitLog:
    """Create an early exit log entry."""
    return ThinkingEarlyExitLog(
        session_id=session_id,
        operation=operation,
        early_exits_before=early_exits_before,
        early_exits_after=early_exits_after,
        tokens_saved=tokens_saved,
        details=details or {},
    )


def create_thinking_extension_log(
    session_id: str,
    operation: str,
    extensions_before: int,
    extensions_after: int,
    extension_amount: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionLog:
    """Create an extension log entry."""
    return ThinkingExtensionLog(
        session_id=session_id,
        operation=operation,
        extensions_before=extensions_before,
        extensions_after=extensions_after,
        extension_amount=extension_amount,
        details=details or {},
    )


def create_thinking_length_log(
    session_id: str,
    operation: str,
    length_before: int,
    length_after: int,
    tokens_adapted: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingLengthLog:
    """Create a length log entry."""
    return ThinkingLengthLog(
        session_id=session_id,
        operation=operation,
        length_before=length_before,
        length_after=length_after,
        tokens_adapted=tokens_adapted,
        details=details or {},
    )


def create_thinking_token_usage_log(
    session_id: str,
    operation: str,
    tokens_before: int,
    tokens_after: int,
    tokens_changed: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageLog:
    """Create a token usage log entry."""
    return ThinkingTokenUsageLog(
        session_id=session_id,
        operation=operation,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_changed=tokens_changed,
        details=details or {},
    )


def create_thinking_control_log(
    session_id: str,
    operation: str,
    actions_before: int,
    actions_after: int,
    tokens_saved: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingControlLog:
    """Create a control log entry."""
    return ThinkingControlLog(
        session_id=session_id,
        operation=operation,
        actions_before=actions_before,
        actions_after=actions_after,
        tokens_saved=tokens_saved,
        details=details or {},
    )


def create_thinking_metrics_log(
    session_id: str,
    operation: str,
    metrics_before: int,
    metrics_after: int,
    tokens_changed: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsLog:
    """Create a metrics log entry."""
    return ThinkingMetricsLog(
        session_id=session_id,
        operation=operation,
        metrics_before=metrics_before,
        metrics_after=metrics_after,
        tokens_changed=tokens_changed,
        details=details or {},
    )


def log_thinking_budget(
    session_id: str,
    operation: str,
    budget_before: int,
    budget_after: int,
    tokens_changed: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetLog:
    """Create a thinking budget log entry via controller."""
    controller = ThinkingBudgetLogController()
    return controller.log(
        session_id, operation, budget_before, budget_after, tokens_changed, details
    )


def log_thinking_early_exit(
    session_id: str,
    operation: str,
    early_exits_before: int,
    early_exits_after: int,
    tokens_saved: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitLog:
    """Create an early exit log entry via controller."""
    controller = ThinkingEarlyExitLogController()
    return controller.log(
        session_id, operation, early_exits_before, early_exits_after, tokens_saved, details
    )


def log_thinking_extension(
    session_id: str,
    operation: str,
    extensions_before: int,
    extensions_after: int,
    extension_amount: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionLog:
    """Create an extension log entry via controller."""
    controller = ThinkingExtensionLogController()
    return controller.log(
        session_id, operation, extensions_before, extensions_after, extension_amount, details
    )


def log_thinking_length(
    session_id: str,
    operation: str,
    length_before: int,
    length_after: int,
    tokens_adapted: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingLengthLog:
    """Create a length log entry via controller."""
    controller = ThinkingLengthLogController()
    return controller.log(
        session_id, operation, length_before, length_after, tokens_adapted, details
    )


def log_thinking_token_usage(
    session_id: str,
    operation: str,
    tokens_before: int,
    tokens_after: int,
    tokens_changed: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageLog:
    """Create a token usage log entry via controller."""
    controller = ThinkingTokenUsageLogController()
    return controller.log(
        session_id, operation, tokens_before, tokens_after, tokens_changed, details
    )


def log_thinking_control(
    session_id: str,
    operation: str,
    actions_before: int,
    actions_after: int,
    tokens_saved: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingControlLog:
    """Create a control log entry via controller."""
    controller = ThinkingControlLogController()
    return controller.log(
        session_id, operation, actions_before, actions_after, tokens_saved, details
    )


def log_thinking_metrics(
    session_id: str,
    operation: str,
    metrics_before: int,
    metrics_after: int,
    tokens_changed: int,
    details: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsLog:
    """Create a metrics log entry via controller."""
    controller = ThinkingMetricsLogController()
    return controller.log(
        session_id, operation, metrics_before, metrics_after, tokens_changed, details
    )


def validate_thinking_budget_log(
    log_entry: ThinkingBudgetLog,
) -> list[str]:
    """Validate a thinking budget log entry."""
    return ThinkingBudgetLogValidator.validate(log_entry)


def validate_thinking_early_exit_log(
    log_entry: ThinkingEarlyExitLog,
) -> list[str]:
    """Validate an early exit log entry."""
    return ThinkingEarlyExitLogValidator.validate(log_entry)


def validate_thinking_extension_log(
    log_entry: ThinkingExtensionLog,
) -> list[str]:
    """Validate an extension log entry."""
    return ThinkingExtensionLogValidator.validate(log_entry)


def validate_thinking_length_log(
    log_entry: ThinkingLengthLog,
) -> list[str]:
    """Validate a length log entry."""
    return ThinkingLengthLogValidator.validate(log_entry)


def validate_thinking_token_usage_log(
    log_entry: ThinkingTokenUsageLog,
) -> list[str]:
    """Validate a token usage log entry."""
    return ThinkingTokenUsageLogValidator.validate(log_entry)


def validate_thinking_control_log(
    log_entry: ThinkingControlLog,
) -> list[str]:
    """Validate a control log entry."""
    return ThinkingControlLogValidator.validate(log_entry)


def validate_thinking_metrics_log(
    log_entry: ThinkingMetricsLog,
) -> list[str]:
    """Validate a metrics log entry."""
    return ThinkingMetricsLogValidator.validate(log_entry)


def compute_thinking_log_summary(
    logs: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking logs."""
    if not logs:
        return {"count": 0, "types": []}
    types = list(set(getattr(l, "log_type", "unknown") for l in logs))
    return {"count": len(logs), "types": types}


def compute_thinking_overall_log_tokens(
    logs: list[Any],
) -> int:
    """Compute total tokens changed across all thinking logs."""
    if not logs:
        return 0
    return sum(
        getattr(l, "tokens_changed", 0)
        + getattr(l, "tokens_saved", 0)
        + getattr(l, "tokens_adapted", 0)
        for l in logs
    )


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 8)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetMetric:
    """A metric for thinking budget measurement."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "thinking_budget_metric"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    metric_value: float = 0.0
    unit: str = "tokens"
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "thinking_budget_metric"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            metric_value=data.get("metric_value", 0.0),
            unit=data.get("unit", "tokens"),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetMetric(name={self.metric_name}, value={self.metric_value})"


@dataclass
class ThinkingEarlyExitMetric:
    """A metric for early exit measurement."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "early_exit_metric"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    metric_value: float = 0.0
    unit: str = "count"
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "early_exit_metric"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            metric_value=data.get("metric_value", 0.0),
            unit=data.get("unit", "count"),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitMetric(name={self.metric_name}, value={self.metric_value})"


@dataclass
class ThinkingExtensionMetric:
    """A metric for extension measurement."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "extension_metric"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    metric_value: float = 0.0
    unit: str = "tokens"
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "extension_metric"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            metric_value=data.get("metric_value", 0.0),
            unit=data.get("unit", "tokens"),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionMetric(name={self.metric_name}, value={self.metric_value})"


@dataclass
class ThinkingLengthMetric:
    """A metric for length adaptation measurement."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "length_metric"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    metric_value: float = 0.0
    unit: str = "tokens"
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "length_metric"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            metric_value=data.get("metric_value", 0.0),
            unit=data.get("unit", "tokens"),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"ThinkingLengthMetric(name={self.metric_name}, value={self.metric_value})"


@dataclass
class ThinkingTokenUsageMetric:
    """A metric for token usage measurement."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "token_usage_metric"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    metric_value: float = 0.0
    unit: str = "tokens"
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "token_usage_metric"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            metric_value=data.get("metric_value", 0.0),
            unit=data.get("unit", "tokens"),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageMetric(name={self.metric_name}, value={self.metric_value})"


@dataclass
class ThinkingControlMetric:
    """A metric for control measurement."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "control_metric"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    metric_value: float = 0.0
    unit: str = "count"
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "control_metric"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            metric_value=data.get("metric_value", 0.0),
            unit=data.get("unit", "count"),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"ThinkingControlMetric(name={self.metric_name}, value={self.metric_value})"


@dataclass
class ThinkingMetricsMetric:
    """A metric for metrics measurement."""

    metric_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "metrics_metric"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    metric_value: float = 0.0
    unit: str = "count"
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsMetric":
        return cls(
            metric_id=data.get("metric_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "metrics_metric"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            metric_value=data.get("metric_value", 0.0),
            unit=data.get("unit", "count"),
            tags=data.get("tags", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsMetric):
            return NotImplemented
        return self.metric_id == other.metric_id

    def __hash__(self) -> int:
        return hash(self.metric_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsMetric(name={self.metric_name}, value={self.metric_value})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 8)
# ---------------------------------------------------------------------------


class ThinkingBudgetMetricStrategy:
    """Strategy for creating thinking budget metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_metric"

    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "tokens",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingBudgetMetric:
        """Create a thinking budget metric."""
        return ThinkingBudgetMetric(
            session_id=session_id,
            metric_type="thinking_budget_metric",
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            tags=tags or {},
        )


class ThinkingEarlyExitMetricStrategy:
    """Strategy for creating early exit metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_metric"

    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "count",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingEarlyExitMetric:
        """Create an early exit metric."""
        return ThinkingEarlyExitMetric(
            session_id=session_id,
            metric_type="early_exit_metric",
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            tags=tags or {},
        )


class ThinkingExtensionMetricStrategy:
    """Strategy for creating extension metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_metric"

    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "tokens",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingExtensionMetric:
        """Create an extension metric."""
        return ThinkingExtensionMetric(
            session_id=session_id,
            metric_type="extension_metric",
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            tags=tags or {},
        )


class ThinkingLengthMetricStrategy:
    """Strategy for creating length metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_metric"

    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "tokens",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingLengthMetric:
        """Create a length metric."""
        return ThinkingLengthMetric(
            session_id=session_id,
            metric_type="length_metric",
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            tags=tags or {},
        )


class ThinkingTokenUsageMetricStrategy:
    """Strategy for creating token usage metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_metric"

    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "tokens",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingTokenUsageMetric:
        """Create a token usage metric."""
        return ThinkingTokenUsageMetric(
            session_id=session_id,
            metric_type="token_usage_metric",
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            tags=tags or {},
        )


class ThinkingControlMetricStrategy:
    """Strategy for creating control metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_metric"

    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "count",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingControlMetric:
        """Create a control metric."""
        return ThinkingControlMetric(
            session_id=session_id,
            metric_type="control_metric",
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            tags=tags or {},
        )


class ThinkingMetricsMetricStrategy:
    """Strategy for creating metrics metrics."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_metric"

    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "count",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingMetricsMetric:
        """Create a metrics metric."""
        return ThinkingMetricsMetric(
            session_id=session_id,
            metric_type="metrics_metric",
            metric_name=metric_name,
            metric_value=metric_value,
            unit=unit,
            tags=tags or {},
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 8)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetMetricController:
    """Controls thinking budget metric creation."""

    _instance: Optional["ThinkingBudgetMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "tokens",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingBudgetMetric:
        """Create a thinking budget metric."""
        self._metric_count += 1
        return self.strategy.create_metric(
            session_id, metric_name, metric_value, unit, tags
        )

    def metric_count(self) -> int:
        return self._metric_count


    _instance: Optional["ThinkingEarlyExitMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitMetricController:
    """Controls early exit metric creation."""

    _instance: Optional["ThinkingEarlyExitMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "count",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingEarlyExitMetric:
        """Create an early exit metric."""
        self._metric_count += 1
        return self.strategy.create_metric(
            session_id, metric_name, metric_value, unit, tags
        )

    def metric_count(self) -> int:
        return self._metric_count


    _instance: Optional["ThinkingExtensionMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionMetricController:
    """Controls extension metric creation."""

    _instance: Optional["ThinkingExtensionMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "tokens",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingExtensionMetric:
        """Create an extension metric."""
        self._metric_count += 1
        return self.strategy.create_metric(
            session_id, metric_name, metric_value, unit, tags
        )

    def metric_count(self) -> int:
        return self._metric_count


    _instance: Optional["ThinkingLengthMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthMetricController:
    """Controls length metric creation."""

    _instance: Optional["ThinkingLengthMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "tokens",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingLengthMetric:
        """Create a length metric."""
        self._metric_count += 1
        return self.strategy.create_metric(
            session_id, metric_name, metric_value, unit, tags
        )

    def metric_count(self) -> int:
        return self._metric_count


    _instance: Optional["ThinkingTokenUsageMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageMetricController:
    """Controls token usage metric creation."""

    _instance: Optional["ThinkingTokenUsageMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "tokens",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingTokenUsageMetric:
        """Create a token usage metric."""
        self._metric_count += 1
        return self.strategy.create_metric(
            session_id, metric_name, metric_value, unit, tags
        )

    def metric_count(self) -> int:
        return self._metric_count


    _instance: Optional["ThinkingControlMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlMetricController:
    """Controls control metric creation."""

    _instance: Optional["ThinkingControlMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "count",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingControlMetric:
        """Create a control metric."""
        self._metric_count += 1
        return self.strategy.create_metric(
            session_id, metric_name, metric_value, unit, tags
        )

    def metric_count(self) -> int:
        return self._metric_count


    _instance: Optional["ThinkingMetricsMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsMetricController:
    """Controls metrics metric creation."""

    _instance: Optional["ThinkingMetricsMetric"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsMetric":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsMetricStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsMetricStrategy()
        self._metric_count = 0

        self._initialized = True
    def create_metric(
        self,
        session_id: str,
        metric_name: str,
        metric_value: float,
        unit: str = "count",
        tags: Optional[dict[str, str]] = None,
    ) -> ThinkingMetricsMetric:
        """Create a metrics metric."""
        self._metric_count += 1
        return self.strategy.create_metric(
            session_id, metric_name, metric_value, unit, tags
        )

    def metric_count(self) -> int:
        return self._metric_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 8)
# ---------------------------------------------------------------------------


class ThinkingBudgetMetricValidator:
    """Validates thinking budget metrics."""

    @staticmethod
    def validate(metric: ThinkingBudgetMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        if not metric.unit:
            errors.append("unit is required")
        return errors


class ThinkingEarlyExitMetricValidator:
    """Validates early exit metrics."""

    @staticmethod
    def validate(metric: ThinkingEarlyExitMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        if not metric.unit:
            errors.append("unit is required")
        return errors


class ThinkingExtensionMetricValidator:
    """Validates extension metrics."""

    @staticmethod
    def validate(metric: ThinkingExtensionMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        if not metric.unit:
            errors.append("unit is required")
        return errors


class ThinkingLengthMetricValidator:
    """Validates length metrics."""

    @staticmethod
    def validate(metric: ThinkingLengthMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        if not metric.unit:
            errors.append("unit is required")
        return errors


class ThinkingTokenUsageMetricValidator:
    """Validates token usage metrics."""

    @staticmethod
    def validate(metric: ThinkingTokenUsageMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        if not metric.unit:
            errors.append("unit is required")
        return errors


class ThinkingControlMetricValidator:
    """Validates control metrics."""

    @staticmethod
    def validate(metric: ThinkingControlMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        if not metric.unit:
            errors.append("unit is required")
        return errors


class ThinkingMetricsMetricValidator:
    """Validates metrics metrics."""

    @staticmethod
    def validate(metric: ThinkingMetricsMetric) -> list[str]:
        errors: list[str] = []
        if not metric.metric_name:
            errors.append("metric_name is required")
        if not metric.unit:
            errors.append("unit is required")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 8)
# ---------------------------------------------------------------------------


def create_thinking_budget_metric(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "tokens",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingBudgetMetric:
    """Create a thinking budget metric."""
    return ThinkingBudgetMetric(
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
        unit=unit,
        tags=tags or {},
    )


def create_thinking_early_exit_metric(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "count",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingEarlyExitMetric:
    """Create an early exit metric."""
    return ThinkingEarlyExitMetric(
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
        unit=unit,
        tags=tags or {},
    )


def create_thinking_extension_metric(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "tokens",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingExtensionMetric:
    """Create an extension metric."""
    return ThinkingExtensionMetric(
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
        unit=unit,
        tags=tags or {},
    )


def create_thinking_length_metric(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "tokens",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingLengthMetric:
    """Create a length metric."""
    return ThinkingLengthMetric(
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
        unit=unit,
        tags=tags or {},
    )


def create_thinking_token_usage_metric(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "tokens",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingTokenUsageMetric:
    """Create a token usage metric."""
    return ThinkingTokenUsageMetric(
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
        unit=unit,
        tags=tags or {},
    )


def create_thinking_control_metric(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "count",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingControlMetric:
    """Create a control metric."""
    return ThinkingControlMetric(
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
        unit=unit,
        tags=tags or {},
    )


def create_thinking_metrics_metric(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "count",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingMetricsMetric:
    """Create a metrics metric."""
    return ThinkingMetricsMetric(
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
        unit=unit,
        tags=tags or {},
    )


def metric_thinking_budget(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "tokens",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingBudgetMetric:
    """Create a thinking budget metric via controller."""
    controller = ThinkingBudgetMetricController()
    return controller.create_metric(session_id, metric_name, metric_value, unit, tags)


def metric_thinking_early_exit(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "count",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingEarlyExitMetric:
    """Create an early exit metric via controller."""
    controller = ThinkingEarlyExitMetricController()
    return controller.create_metric(session_id, metric_name, metric_value, unit, tags)


def metric_thinking_extension(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "tokens",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingExtensionMetric:
    """Create an extension metric via controller."""
    controller = ThinkingExtensionMetricController()
    return controller.create_metric(session_id, metric_name, metric_value, unit, tags)


def metric_thinking_length(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "tokens",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingLengthMetric:
    """Create a length metric via controller."""
    controller = ThinkingLengthMetricController()
    return controller.create_metric(session_id, metric_name, metric_value, unit, tags)


def metric_thinking_token_usage(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "tokens",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingTokenUsageMetric:
    """Create a token usage metric via controller."""
    controller = ThinkingTokenUsageMetricController()
    return controller.create_metric(session_id, metric_name, metric_value, unit, tags)


def metric_thinking_control(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "count",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingControlMetric:
    """Create a control metric via controller."""
    controller = ThinkingControlMetricController()
    return controller.create_metric(session_id, metric_name, metric_value, unit, tags)


def metric_thinking_metrics(
    session_id: str,
    metric_name: str,
    metric_value: float,
    unit: str = "count",
    tags: Optional[dict[str, str]] = None,
) -> ThinkingMetricsMetric:
    """Create a metrics metric via controller."""
    controller = ThinkingMetricsMetricController()
    return controller.create_metric(session_id, metric_name, metric_value, unit, tags)


def validate_thinking_budget_metric(
    metric: ThinkingBudgetMetric,
) -> list[str]:
    """Validate a thinking budget metric."""
    return ThinkingBudgetMetricValidator.validate(metric)


def validate_thinking_early_exit_metric(
    metric: ThinkingEarlyExitMetric,
) -> list[str]:
    """Validate an early exit metric."""
    return ThinkingEarlyExitMetricValidator.validate(metric)


def validate_thinking_extension_metric(
    metric: ThinkingExtensionMetric,
) -> list[str]:
    """Validate an extension metric."""
    return ThinkingExtensionMetricValidator.validate(metric)


def validate_thinking_length_metric(
    metric: ThinkingLengthMetric,
) -> list[str]:
    """Validate a length metric."""
    return ThinkingLengthMetricValidator.validate(metric)


def validate_thinking_token_usage_metric(
    metric: ThinkingTokenUsageMetric,
) -> list[str]:
    """Validate a token usage metric."""
    return ThinkingTokenUsageMetricValidator.validate(metric)


def validate_thinking_control_metric(
    metric: ThinkingControlMetric,
) -> list[str]:
    """Validate a control metric."""
    return ThinkingControlMetricValidator.validate(metric)


def validate_thinking_metrics_metric(
    metric: ThinkingMetricsMetric,
) -> list[str]:
    """Validate a metrics metric."""
    return ThinkingMetricsMetricValidator.validate(metric)


def compute_thinking_metric_summary(
    metrics: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking metrics."""
    if not metrics:
        return {"count": 0, "total_value": 0.0}
    total_value = sum(getattr(m, "metric_value", 0.0) for m in metrics)
    return {"count": len(metrics), "total_value": total_value}


def compute_thinking_average_metric_value(
    metrics: list[Any],
) -> float:
    """Compute average metric value."""
    if not metrics:
        return 0.0
    values = [getattr(m, "metric_value", 0.0) for m in metrics]
    return round(sum(values) / len(values), 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 9)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetComparison:
    """A comparison of thinking budget configurations."""

    comparison_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    comparison_type: str = "thinking_budget_comparison"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config_a: str = ""
    config_b: str = ""
    metric_a: float = 0.0
    metric_b: float = 0.0
    difference: float = 0.0
    winner: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "session_id": self.session_id,
            "comparison_type": self.comparison_type,
            "timestamp": self.timestamp,
            "config_a": self.config_a,
            "config_b": self.config_b,
            "metric_a": self.metric_a,
            "metric_b": self.metric_b,
            "difference": self.difference,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetComparison":
        return cls(
            comparison_id=data.get("comparison_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            comparison_type=data.get("comparison_type", "thinking_budget_comparison"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            config_a=data.get("config_a", ""),
            config_b=data.get("config_b", ""),
            metric_a=data.get("metric_a", 0.0),
            metric_b=data.get("metric_b", 0.0),
            difference=data.get("difference", 0.0),
            winner=data.get("winner", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetComparison):
            return NotImplemented
        return self.comparison_id == other.comparison_id

    def __hash__(self) -> int:
        return hash(self.comparison_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetComparison(type={self.comparison_type}, winner={self.winner})"


@dataclass
class ThinkingEarlyExitComparison:
    """A comparison of early exit configurations."""

    comparison_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    comparison_type: str = "early_exit_comparison"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config_a: str = ""
    config_b: str = ""
    metric_a: float = 0.0
    metric_b: float = 0.0
    difference: float = 0.0
    winner: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "session_id": self.session_id,
            "comparison_type": self.comparison_type,
            "timestamp": self.timestamp,
            "config_a": self.config_a,
            "config_b": self.config_b,
            "metric_a": self.metric_a,
            "metric_b": self.metric_b,
            "difference": self.difference,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitComparison":
        return cls(
            comparison_id=data.get("comparison_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            comparison_type=data.get("comparison_type", "early_exit_comparison"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            config_a=data.get("config_a", ""),
            config_b=data.get("config_b", ""),
            metric_a=data.get("metric_a", 0.0),
            metric_b=data.get("metric_b", 0.0),
            difference=data.get("difference", 0.0),
            winner=data.get("winner", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitComparison):
            return NotImplemented
        return self.comparison_id == other.comparison_id

    def __hash__(self) -> int:
        return hash(self.comparison_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitComparison(type={self.comparison_type}, winner={self.winner})"


@dataclass
class ThinkingExtensionComparison:
    """A comparison of extension configurations."""

    comparison_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    comparison_type: str = "extension_comparison"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config_a: str = ""
    config_b: str = ""
    metric_a: float = 0.0
    metric_b: float = 0.0
    difference: float = 0.0
    winner: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "session_id": self.session_id,
            "comparison_type": self.comparison_type,
            "timestamp": self.timestamp,
            "config_a": self.config_a,
            "config_b": self.config_b,
            "metric_a": self.metric_a,
            "metric_b": self.metric_b,
            "difference": self.difference,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionComparison":
        return cls(
            comparison_id=data.get("comparison_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            comparison_type=data.get("comparison_type", "extension_comparison"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            config_a=data.get("config_a", ""),
            config_b=data.get("config_b", ""),
            metric_a=data.get("metric_a", 0.0),
            metric_b=data.get("metric_b", 0.0),
            difference=data.get("difference", 0.0),
            winner=data.get("winner", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionComparison):
            return NotImplemented
        return self.comparison_id == other.comparison_id

    def __hash__(self) -> int:
        return hash(self.comparison_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionComparison(type={self.comparison_type}, winner={self.winner})"


@dataclass
class ThinkingLengthComparison:
    """A comparison of length configurations."""

    comparison_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    comparison_type: str = "length_comparison"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config_a: str = ""
    config_b: str = ""
    metric_a: float = 0.0
    metric_b: float = 0.0
    difference: float = 0.0
    winner: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "session_id": self.session_id,
            "comparison_type": self.comparison_type,
            "timestamp": self.timestamp,
            "config_a": self.config_a,
            "config_b": self.config_b,
            "metric_a": self.metric_a,
            "metric_b": self.metric_b,
            "difference": self.difference,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthComparison":
        return cls(
            comparison_id=data.get("comparison_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            comparison_type=data.get("comparison_type", "length_comparison"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            config_a=data.get("config_a", ""),
            config_b=data.get("config_b", ""),
            metric_a=data.get("metric_a", 0.0),
            metric_b=data.get("metric_b", 0.0),
            difference=data.get("difference", 0.0),
            winner=data.get("winner", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthComparison):
            return NotImplemented
        return self.comparison_id == other.comparison_id

    def __hash__(self) -> int:
        return hash(self.comparison_id)

    def __str__(self) -> str:
        return f"ThinkingLengthComparison(type={self.comparison_type}, winner={self.winner})"


@dataclass
class ThinkingTokenUsageComparison:
    """A comparison of token usage configurations."""

    comparison_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    comparison_type: str = "token_usage_comparison"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config_a: str = ""
    config_b: str = ""
    metric_a: float = 0.0
    metric_b: float = 0.0
    difference: float = 0.0
    winner: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "session_id": self.session_id,
            "comparison_type": self.comparison_type,
            "timestamp": self.timestamp,
            "config_a": self.config_a,
            "config_b": self.config_b,
            "metric_a": self.metric_a,
            "metric_b": self.metric_b,
            "difference": self.difference,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageComparison":
        return cls(
            comparison_id=data.get("comparison_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            comparison_type=data.get("comparison_type", "token_usage_comparison"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            config_a=data.get("config_a", ""),
            config_b=data.get("config_b", ""),
            metric_a=data.get("metric_a", 0.0),
            metric_b=data.get("metric_b", 0.0),
            difference=data.get("difference", 0.0),
            winner=data.get("winner", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageComparison):
            return NotImplemented
        return self.comparison_id == other.comparison_id

    def __hash__(self) -> int:
        return hash(self.comparison_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageComparison(type={self.comparison_type}, winner={self.winner})"


@dataclass
class ThinkingControlComparison:
    """A comparison of control configurations."""

    comparison_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    comparison_type: str = "control_comparison"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config_a: str = ""
    config_b: str = ""
    metric_a: float = 0.0
    metric_b: float = 0.0
    difference: float = 0.0
    winner: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "session_id": self.session_id,
            "comparison_type": self.comparison_type,
            "timestamp": self.timestamp,
            "config_a": self.config_a,
            "config_b": self.config_b,
            "metric_a": self.metric_a,
            "metric_b": self.metric_b,
            "difference": self.difference,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlComparison":
        return cls(
            comparison_id=data.get("comparison_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            comparison_type=data.get("comparison_type", "control_comparison"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            config_a=data.get("config_a", ""),
            config_b=data.get("config_b", ""),
            metric_a=data.get("metric_a", 0.0),
            metric_b=data.get("metric_b", 0.0),
            difference=data.get("difference", 0.0),
            winner=data.get("winner", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlComparison):
            return NotImplemented
        return self.comparison_id == other.comparison_id

    def __hash__(self) -> int:
        return hash(self.comparison_id)

    def __str__(self) -> str:
        return f"ThinkingControlComparison(type={self.comparison_type}, winner={self.winner})"


@dataclass
class ThinkingMetricsComparison:
    """A comparison of metrics configurations."""

    comparison_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    comparison_type: str = "metrics_comparison"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config_a: str = ""
    config_b: str = ""
    metric_a: float = 0.0
    metric_b: float = 0.0
    difference: float = 0.0
    winner: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "session_id": self.session_id,
            "comparison_type": self.comparison_type,
            "timestamp": self.timestamp,
            "config_a": self.config_a,
            "config_b": self.config_b,
            "metric_a": self.metric_a,
            "metric_b": self.metric_b,
            "difference": self.difference,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsComparison":
        return cls(
            comparison_id=data.get("comparison_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            comparison_type=data.get("comparison_type", "metrics_comparison"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            config_a=data.get("config_a", ""),
            config_b=data.get("config_b", ""),
            metric_a=data.get("metric_a", 0.0),
            metric_b=data.get("metric_b", 0.0),
            difference=data.get("difference", 0.0),
            winner=data.get("winner", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsComparison):
            return NotImplemented
        return self.comparison_id == other.comparison_id

    def __hash__(self) -> int:
        return hash(self.comparison_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsComparison(type={self.comparison_type}, winner={self.winner})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 9)
# ---------------------------------------------------------------------------


class ThinkingBudgetComparisonStrategy:
    """Strategy for comparing thinking budget configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_comparison"

    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingBudgetComparison:
        """Compare two thinking budget configurations."""
        difference = metric_b - metric_a
        winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
        return ThinkingBudgetComparison(
            session_id=session_id,
            comparison_type="thinking_budget_comparison",
            config_a=config_a,
            config_b=config_b,
            metric_a=metric_a,
            metric_b=metric_b,
            difference=difference,
            winner=winner,
        )


class ThinkingEarlyExitComparisonStrategy:
    """Strategy for comparing early exit configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_comparison"

    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingEarlyExitComparison:
        """Compare two early exit configurations."""
        difference = metric_b - metric_a
        winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
        return ThinkingEarlyExitComparison(
            session_id=session_id,
            comparison_type="early_exit_comparison",
            config_a=config_a,
            config_b=config_b,
            metric_a=metric_a,
            metric_b=metric_b,
            difference=difference,
            winner=winner,
        )


class ThinkingExtensionComparisonStrategy:
    """Strategy for comparing extension configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_comparison"

    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingExtensionComparison:
        """Compare two extension configurations."""
        difference = metric_b - metric_a
        winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
        return ThinkingExtensionComparison(
            session_id=session_id,
            comparison_type="extension_comparison",
            config_a=config_a,
            config_b=config_b,
            metric_a=metric_a,
            metric_b=metric_b,
            difference=difference,
            winner=winner,
        )


class ThinkingLengthComparisonStrategy:
    """Strategy for comparing length configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_comparison"

    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingLengthComparison:
        """Compare two length configurations."""
        difference = metric_b - metric_a
        winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
        return ThinkingLengthComparison(
            session_id=session_id,
            comparison_type="length_comparison",
            config_a=config_a,
            config_b=config_b,
            metric_a=metric_a,
            metric_b=metric_b,
            difference=difference,
            winner=winner,
        )


class ThinkingTokenUsageComparisonStrategy:
    """Strategy for comparing token usage configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_comparison"

    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingTokenUsageComparison:
        """Compare two token usage configurations."""
        difference = metric_b - metric_a
        winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
        return ThinkingTokenUsageComparison(
            session_id=session_id,
            comparison_type="token_usage_comparison",
            config_a=config_a,
            config_b=config_b,
            metric_a=metric_a,
            metric_b=metric_b,
            difference=difference,
            winner=winner,
        )


class ThinkingControlComparisonStrategy:
    """Strategy for comparing control configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_comparison"

    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingControlComparison:
        """Compare two control configurations."""
        difference = metric_b - metric_a
        winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
        return ThinkingControlComparison(
            session_id=session_id,
            comparison_type="control_comparison",
            config_a=config_a,
            config_b=config_b,
            metric_a=metric_a,
            metric_b=metric_b,
            difference=difference,
            winner=winner,
        )


class ThinkingMetricsComparisonStrategy:
    """Strategy for comparing metrics configurations."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_comparison"

    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingMetricsComparison:
        """Compare two metrics configurations."""
        difference = metric_b - metric_a
        winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
        return ThinkingMetricsComparison(
            session_id=session_id,
            comparison_type="metrics_comparison",
            config_a=config_a,
            config_b=config_b,
            metric_a=metric_a,
            metric_b=metric_b,
            difference=difference,
            winner=winner,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 9)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetComparisonController:
    """Controls thinking budget comparison."""

    _instance: Optional["ThinkingBudgetComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetComparisonStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetComparisonStrategy()
        self._comparison_count = 0

        self._initialized = True
    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingBudgetComparison:
        """Compare two thinking budget configurations."""
        self._comparison_count += 1
        return self.strategy.compare(
            session_id, config_a, config_b, metric_a, metric_b
        )

    def comparison_count(self) -> int:
        return self._comparison_count


    _instance: Optional["ThinkingEarlyExitComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitComparisonController:
    """Controls early exit comparison."""

    _instance: Optional["ThinkingEarlyExitComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitComparisonStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitComparisonStrategy()
        self._comparison_count = 0

        self._initialized = True
    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingEarlyExitComparison:
        """Compare two early exit configurations."""
        self._comparison_count += 1
        return self.strategy.compare(
            session_id, config_a, config_b, metric_a, metric_b
        )

    def comparison_count(self) -> int:
        return self._comparison_count


    _instance: Optional["ThinkingExtensionComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionComparisonController:
    """Controls extension comparison."""

    _instance: Optional["ThinkingExtensionComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionComparisonStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionComparisonStrategy()
        self._comparison_count = 0

        self._initialized = True
    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingExtensionComparison:
        """Compare two extension configurations."""
        self._comparison_count += 1
        return self.strategy.compare(
            session_id, config_a, config_b, metric_a, metric_b
        )

    def comparison_count(self) -> int:
        return self._comparison_count


    _instance: Optional["ThinkingLengthComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthComparisonController:
    """Controls length comparison."""

    _instance: Optional["ThinkingLengthComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthComparisonStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthComparisonStrategy()
        self._comparison_count = 0

        self._initialized = True
    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingLengthComparison:
        """Compare two length configurations."""
        self._comparison_count += 1
        return self.strategy.compare(
            session_id, config_a, config_b, metric_a, metric_b
        )

    def comparison_count(self) -> int:
        return self._comparison_count


    _instance: Optional["ThinkingTokenUsageComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageComparisonController:
    """Controls token usage comparison."""

    _instance: Optional["ThinkingTokenUsageComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageComparisonStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageComparisonStrategy()
        self._comparison_count = 0

        self._initialized = True
    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingTokenUsageComparison:
        """Compare two token usage configurations."""
        self._comparison_count += 1
        return self.strategy.compare(
            session_id, config_a, config_b, metric_a, metric_b
        )

    def comparison_count(self) -> int:
        return self._comparison_count


    _instance: Optional["ThinkingControlComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlComparisonController:
    """Controls control comparison."""

    _instance: Optional["ThinkingControlComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlComparisonStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlComparisonStrategy()
        self._comparison_count = 0

        self._initialized = True
    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingControlComparison:
        """Compare two control configurations."""
        self._comparison_count += 1
        return self.strategy.compare(
            session_id, config_a, config_b, metric_a, metric_b
        )

    def comparison_count(self) -> int:
        return self._comparison_count


    _instance: Optional["ThinkingMetricsComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsComparisonController:
    """Controls metrics comparison."""

    _instance: Optional["ThinkingMetricsComparison"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsComparison":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsComparisonStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsComparisonStrategy()
        self._comparison_count = 0

        self._initialized = True
    def compare(
        self,
        session_id: str,
        config_a: str,
        config_b: str,
        metric_a: float,
        metric_b: float,
    ) -> ThinkingMetricsComparison:
        """Compare two metrics configurations."""
        self._comparison_count += 1
        return self.strategy.compare(
            session_id, config_a, config_b, metric_a, metric_b
        )

    def comparison_count(self) -> int:
        return self._comparison_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 9)
# ---------------------------------------------------------------------------


class ThinkingBudgetComparisonValidator:
    """Validates thinking budget comparisons."""

    @staticmethod
    def validate(comparison: ThinkingBudgetComparison) -> list[str]:
        errors: list[str] = []
        if not comparison.config_a:
            errors.append("config_a is required")
        if not comparison.config_b:
            errors.append("config_b is required")
        if comparison.winner not in ("a", "b", "tie"):
            errors.append("winner must be a, b, or tie")
        return errors


class ThinkingEarlyExitComparisonValidator:
    """Validates early exit comparisons."""

    @staticmethod
    def validate(comparison: ThinkingEarlyExitComparison) -> list[str]:
        errors: list[str] = []
        if not comparison.config_a:
            errors.append("config_a is required")
        if not comparison.config_b:
            errors.append("config_b is required")
        if comparison.winner not in ("a", "b", "tie"):
            errors.append("winner must be a, b, or tie")
        return errors


class ThinkingExtensionComparisonValidator:
    """Validates extension comparisons."""

    @staticmethod
    def validate(comparison: ThinkingExtensionComparison) -> list[str]:
        errors: list[str] = []
        if not comparison.config_a:
            errors.append("config_a is required")
        if not comparison.config_b:
            errors.append("config_b is required")
        if comparison.winner not in ("a", "b", "tie"):
            errors.append("winner must be a, b, or tie")
        return errors


class ThinkingLengthComparisonValidator:
    """Validates length comparisons."""

    @staticmethod
    def validate(comparison: ThinkingLengthComparison) -> list[str]:
        errors: list[str] = []
        if not comparison.config_a:
            errors.append("config_a is required")
        if not comparison.config_b:
            errors.append("config_b is required")
        if comparison.winner not in ("a", "b", "tie"):
            errors.append("winner must be a, b, or tie")
        return errors


class ThinkingTokenUsageComparisonValidator:
    """Validates token usage comparisons."""

    @staticmethod
    def validate(comparison: ThinkingTokenUsageComparison) -> list[str]:
        errors: list[str] = []
        if not comparison.config_a:
            errors.append("config_a is required")
        if not comparison.config_b:
            errors.append("config_b is required")
        if comparison.winner not in ("a", "b", "tie"):
            errors.append("winner must be a, b, or tie")
        return errors


class ThinkingControlComparisonValidator:
    """Validates control comparisons."""

    @staticmethod
    def validate(comparison: ThinkingControlComparison) -> list[str]:
        errors: list[str] = []
        if not comparison.config_a:
            errors.append("config_a is required")
        if not comparison.config_b:
            errors.append("config_b is required")
        if comparison.winner not in ("a", "b", "tie"):
            errors.append("winner must be a, b, or tie")
        return errors


class ThinkingMetricsComparisonValidator:
    """Validates metrics comparisons."""

    @staticmethod
    def validate(comparison: ThinkingMetricsComparison) -> list[str]:
        errors: list[str] = []
        if not comparison.config_a:
            errors.append("config_a is required")
        if not comparison.config_b:
            errors.append("config_b is required")
        if comparison.winner not in ("a", "b", "tie"):
            errors.append("winner must be a, b, or tie")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 9)
# ---------------------------------------------------------------------------


def create_thinking_budget_comparison(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingBudgetComparison:
    """Create a thinking budget comparison."""
    difference = metric_b - metric_a
    winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
    return ThinkingBudgetComparison(
        session_id=session_id,
        config_a=config_a,
        config_b=config_b,
        metric_a=metric_a,
        metric_b=metric_b,
        difference=difference,
        winner=winner,
    )


def create_thinking_early_exit_comparison(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingEarlyExitComparison:
    """Create an early exit comparison."""
    difference = metric_b - metric_a
    winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
    return ThinkingEarlyExitComparison(
        session_id=session_id,
        config_a=config_a,
        config_b=config_b,
        metric_a=metric_a,
        metric_b=metric_b,
        difference=difference,
        winner=winner,
    )


def create_thinking_extension_comparison(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingExtensionComparison:
    """Create an extension comparison."""
    difference = metric_b - metric_a
    winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
    return ThinkingExtensionComparison(
        session_id=session_id,
        config_a=config_a,
        config_b=config_b,
        metric_a=metric_a,
        metric_b=metric_b,
        difference=difference,
        winner=winner,
    )


def create_thinking_length_comparison(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingLengthComparison:
    """Create a length comparison."""
    difference = metric_b - metric_a
    winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
    return ThinkingLengthComparison(
        session_id=session_id,
        config_a=config_a,
        config_b=config_b,
        metric_a=metric_a,
        metric_b=metric_b,
        difference=difference,
        winner=winner,
    )


def create_thinking_token_usage_comparison(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingTokenUsageComparison:
    """Create a token usage comparison."""
    difference = metric_b - metric_a
    winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
    return ThinkingTokenUsageComparison(
        session_id=session_id,
        config_a=config_a,
        config_b=config_b,
        metric_a=metric_a,
        metric_b=metric_b,
        difference=difference,
        winner=winner,
    )


def create_thinking_control_comparison(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingControlComparison:
    """Create a control comparison."""
    difference = metric_b - metric_a
    winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
    return ThinkingControlComparison(
        session_id=session_id,
        config_a=config_a,
        config_b=config_b,
        metric_a=metric_a,
        metric_b=metric_b,
        difference=difference,
        winner=winner,
    )


def create_thinking_metrics_comparison(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingMetricsComparison:
    """Create a metrics comparison."""
    difference = metric_b - metric_a
    winner = "a" if metric_a > metric_b else "b" if metric_b > metric_a else "tie"
    return ThinkingMetricsComparison(
        session_id=session_id,
        config_a=config_a,
        config_b=config_b,
        metric_a=metric_a,
        metric_b=metric_b,
        difference=difference,
        winner=winner,
    )


def compare_thinking_budget(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingBudgetComparison:
    """Compare two thinking budget configurations via controller."""
    controller = ThinkingBudgetComparisonController()
    return controller.compare(session_id, config_a, config_b, metric_a, metric_b)


def compare_thinking_early_exit(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingEarlyExitComparison:
    """Compare two early exit configurations via controller."""
    controller = ThinkingEarlyExitComparisonController()
    return controller.compare(session_id, config_a, config_b, metric_a, metric_b)


def compare_thinking_extension(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingExtensionComparison:
    """Compare two extension configurations via controller."""
    controller = ThinkingExtensionComparisonController()
    return controller.compare(session_id, config_a, config_b, metric_a, metric_b)


def compare_thinking_length(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingLengthComparison:
    """Compare two length configurations via controller."""
    controller = ThinkingLengthComparisonController()
    return controller.compare(session_id, config_a, config_b, metric_a, metric_b)


def compare_thinking_token_usage(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingTokenUsageComparison:
    """Compare two token usage configurations via controller."""
    controller = ThinkingTokenUsageComparisonController()
    return controller.compare(session_id, config_a, config_b, metric_a, metric_b)


def compare_thinking_control(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingControlComparison:
    """Compare two control configurations via controller."""
    controller = ThinkingControlComparisonController()
    return controller.compare(session_id, config_a, config_b, metric_a, metric_b)


def compare_thinking_metrics(
    session_id: str,
    config_a: str,
    config_b: str,
    metric_a: float,
    metric_b: float,
) -> ThinkingMetricsComparison:
    """Compare two metrics configurations via controller."""
    controller = ThinkingMetricsComparisonController()
    return controller.compare(session_id, config_a, config_b, metric_a, metric_b)


def validate_thinking_budget_comparison(
    comparison: ThinkingBudgetComparison,
) -> list[str]:
    """Validate a thinking budget comparison."""
    return ThinkingBudgetComparisonValidator.validate(comparison)


def validate_thinking_early_exit_comparison(
    comparison: ThinkingEarlyExitComparison,
) -> list[str]:
    """Validate an early exit comparison."""
    return ThinkingEarlyExitComparisonValidator.validate(comparison)


def validate_thinking_extension_comparison(
    comparison: ThinkingExtensionComparison,
) -> list[str]:
    """Validate an extension comparison."""
    return ThinkingExtensionComparisonValidator.validate(comparison)


def validate_thinking_length_comparison(
    comparison: ThinkingLengthComparison,
) -> list[str]:
    """Validate a length comparison."""
    return ThinkingLengthComparisonValidator.validate(comparison)


def validate_thinking_token_usage_comparison(
    comparison: ThinkingTokenUsageComparison,
) -> list[str]:
    """Validate a token usage comparison."""
    return ThinkingTokenUsageComparisonValidator.validate(comparison)


def validate_thinking_control_comparison(
    comparison: ThinkingControlComparison,
) -> list[str]:
    """Validate a control comparison."""
    return ThinkingControlComparisonValidator.validate(comparison)


def validate_thinking_metrics_comparison(
    comparison: ThinkingMetricsComparison,
) -> list[str]:
    """Validate a metrics comparison."""
    return ThinkingMetricsComparisonValidator.validate(comparison)


def compute_thinking_comparison_summary(
    comparisons: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking comparisons."""
    if not comparisons:
        return {"count": 0, "winners": {}}
    winners: dict[str, int] = {}
    for c in comparisons:
        w = getattr(c, "winner", "tie")
        winners[w] = winners.get(w, 0) + 1
    return {"count": len(comparisons), "winners": winners}


def compute_thinking_average_difference(
    comparisons: list[Any],
) -> float:
    """Compute average difference across comparisons."""
    if not comparisons:
        return 0.0
    diffs = [getattr(c, "difference", 0.0) for c in comparisons]
    return round(sum(diffs) / len(diffs), 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 10)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetBenchmark:
    """A benchmark result for thinking budget performance."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_type: str = "thinking_budget_benchmark"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    benchmark_name: str = ""
    config_used: str = ""
    tokens_processed: int = 0
    time_ms: float = 0.0
    tokens_per_second: float = 0.0
    efficiency_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_type": self.benchmark_type,
            "timestamp": self.timestamp,
            "benchmark_name": self.benchmark_name,
            "config_used": self.config_used,
            "tokens_processed": self.tokens_processed,
            "time_ms": self.time_ms,
            "tokens_per_second": self.tokens_per_second,
            "efficiency_score": self.efficiency_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_type=data.get("benchmark_type", "thinking_budget_benchmark"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            benchmark_name=data.get("benchmark_name", ""),
            config_used=data.get("config_used", ""),
            tokens_processed=data.get("tokens_processed", 0),
            time_ms=data.get("time_ms", 0.0),
            tokens_per_second=data.get("tokens_per_second", 0.0),
            efficiency_score=data.get("efficiency_score", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetBenchmark(name={self.benchmark_name}, efficiency={self.efficiency_score})"


@dataclass
class ThinkingEarlyExitBenchmark:
    """A benchmark result for early exit performance."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_type: str = "early_exit_benchmark"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    benchmark_name: str = ""
    config_used: str = ""
    early_exits_performed: int = 0
    tokens_saved: int = 0
    average_savings_per_exit: float = 0.0
    efficiency_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_type": self.benchmark_type,
            "timestamp": self.timestamp,
            "benchmark_name": self.benchmark_name,
            "config_used": self.config_used,
            "early_exits_performed": self.early_exits_performed,
            "tokens_saved": self.tokens_saved,
            "average_savings_per_exit": self.average_savings_per_exit,
            "efficiency_score": self.efficiency_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_type=data.get("benchmark_type", "early_exit_benchmark"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            benchmark_name=data.get("benchmark_name", ""),
            config_used=data.get("config_used", ""),
            early_exits_performed=data.get("early_exits_performed", 0),
            tokens_saved=data.get("tokens_saved", 0),
            average_savings_per_exit=data.get("average_savings_per_exit", 0.0),
            efficiency_score=data.get("efficiency_score", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitBenchmark(name={self.benchmark_name}, efficiency={self.efficiency_score})"


@dataclass
class ThinkingExtensionBenchmark:
    """A benchmark result for extension performance."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_type: str = "extension_benchmark"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    benchmark_name: str = ""
    config_used: str = ""
    extensions_performed: int = 0
    total_extension_amount: int = 0
    average_extension: float = 0.0
    efficiency_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_type": self.benchmark_type,
            "timestamp": self.timestamp,
            "benchmark_name": self.benchmark_name,
            "config_used": self.config_used,
            "extensions_performed": self.extensions_performed,
            "total_extension_amount": self.total_extension_amount,
            "average_extension": self.average_extension,
            "efficiency_score": self.efficiency_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_type=data.get("benchmark_type", "extension_benchmark"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            benchmark_name=data.get("benchmark_name", ""),
            config_used=data.get("config_used", ""),
            extensions_performed=data.get("extensions_performed", 0),
            total_extension_amount=data.get("total_extension_amount", 0),
            average_extension=data.get("average_extension", 0.0),
            efficiency_score=data.get("efficiency_score", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionBenchmark(name={self.benchmark_name}, efficiency={self.efficiency_score})"


@dataclass
class ThinkingLengthBenchmark:
    """A benchmark result for length adaptation performance."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_type: str = "length_benchmark"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    benchmark_name: str = ""
    config_used: str = ""
    adaptations_performed: int = 0
    total_tokens_adapted: int = 0
    average_adaptation: float = 0.0
    efficiency_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_type": self.benchmark_type,
            "timestamp": self.timestamp,
            "benchmark_name": self.benchmark_name,
            "config_used": self.config_used,
            "adaptations_performed": self.adaptations_performed,
            "total_tokens_adapted": self.total_tokens_adapted,
            "average_adaptation": self.average_adaptation,
            "efficiency_score": self.efficiency_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_type=data.get("benchmark_type", "length_benchmark"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            benchmark_name=data.get("benchmark_name", ""),
            config_used=data.get("config_used", ""),
            adaptations_performed=data.get("adaptations_performed", 0),
            total_tokens_adapted=data.get("total_tokens_adapted", 0),
            average_adaptation=data.get("average_adaptation", 0.0),
            efficiency_score=data.get("efficiency_score", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"ThinkingLengthBenchmark(name={self.benchmark_name}, efficiency={self.efficiency_score})"


@dataclass
class ThinkingTokenUsageBenchmark:
    """A benchmark result for token usage performance."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_type: str = "token_usage_benchmark"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    benchmark_name: str = ""
    config_used: str = ""
    tokens_requested: int = 0
    tokens_used: int = 0
    tokens_saved: int = 0
    efficiency_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_type": self.benchmark_type,
            "timestamp": self.timestamp,
            "benchmark_name": self.benchmark_name,
            "config_used": self.config_used,
            "tokens_requested": self.tokens_requested,
            "tokens_used": self.tokens_used,
            "tokens_saved": self.tokens_saved,
            "efficiency_score": self.efficiency_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_type=data.get("benchmark_type", "token_usage_benchmark"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            benchmark_name=data.get("benchmark_name", ""),
            config_used=data.get("config_used", ""),
            tokens_requested=data.get("tokens_requested", 0),
            tokens_used=data.get("tokens_used", 0),
            tokens_saved=data.get("tokens_saved", 0),
            efficiency_score=data.get("efficiency_score", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageBenchmark(name={self.benchmark_name}, efficiency={self.efficiency_score})"


@dataclass
class ThinkingControlBenchmark:
    """A benchmark result for control performance."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_type: str = "control_benchmark"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    benchmark_name: str = ""
    config_used: str = ""
    control_actions: int = 0
    tokens_saved: int = 0
    average_action_time_ms: float = 0.0
    efficiency_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_type": self.benchmark_type,
            "timestamp": self.timestamp,
            "benchmark_name": self.benchmark_name,
            "config_used": self.config_used,
            "control_actions": self.control_actions,
            "tokens_saved": self.tokens_saved,
            "average_action_time_ms": self.average_action_time_ms,
            "efficiency_score": self.efficiency_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_type=data.get("benchmark_type", "control_benchmark"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            benchmark_name=data.get("benchmark_name", ""),
            config_used=data.get("config_used", ""),
            control_actions=data.get("control_actions", 0),
            tokens_saved=data.get("tokens_saved", 0),
            average_action_time_ms=data.get("average_action_time_ms", 0.0),
            efficiency_score=data.get("efficiency_score", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"ThinkingControlBenchmark(name={self.benchmark_name}, efficiency={self.efficiency_score})"


@dataclass
class ThinkingMetricsBenchmark:
    """A benchmark result for metrics performance."""

    benchmark_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    benchmark_type: str = "metrics_benchmark"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    benchmark_name: str = ""
    config_used: str = ""
    metrics_collected: int = 0
    collection_time_ms: float = 0.0
    metrics_per_second: float = 0.0
    efficiency_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "session_id": self.session_id,
            "benchmark_type": self.benchmark_type,
            "timestamp": self.timestamp,
            "benchmark_name": self.benchmark_name,
            "config_used": self.config_used,
            "metrics_collected": self.metrics_collected,
            "collection_time_ms": self.collection_time_ms,
            "metrics_per_second": self.metrics_per_second,
            "efficiency_score": self.efficiency_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsBenchmark":
        return cls(
            benchmark_id=data.get("benchmark_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            benchmark_type=data.get("benchmark_type", "metrics_benchmark"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            benchmark_name=data.get("benchmark_name", ""),
            config_used=data.get("config_used", ""),
            metrics_collected=data.get("metrics_collected", 0),
            collection_time_ms=data.get("collection_time_ms", 0.0),
            metrics_per_second=data.get("metrics_per_second", 0.0),
            efficiency_score=data.get("efficiency_score", 0.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsBenchmark):
            return NotImplemented
        return self.benchmark_id == other.benchmark_id

    def __hash__(self) -> int:
        return hash(self.benchmark_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsBenchmark(name={self.benchmark_name}, efficiency={self.efficiency_score})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 10)
# ---------------------------------------------------------------------------


class ThinkingBudgetBenchmarkStrategy:
    """Strategy for creating thinking budget benchmarks."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_benchmark"

    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        tokens_processed: int,
        time_ms: float,
        tokens_per_second: float,
        efficiency_score: float,
    ) -> ThinkingBudgetBenchmark:
        """Create a thinking budget benchmark."""
        return ThinkingBudgetBenchmark(
            session_id=session_id,
            benchmark_type="thinking_budget_benchmark",
            benchmark_name=benchmark_name,
            config_used=config_used,
            tokens_processed=tokens_processed,
            time_ms=time_ms,
            tokens_per_second=tokens_per_second,
            efficiency_score=efficiency_score,
        )


class ThinkingEarlyExitBenchmarkStrategy:
    """Strategy for creating early exit benchmarks."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_benchmark"

    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        early_exits_performed: int,
        tokens_saved: int,
        average_savings_per_exit: float,
        efficiency_score: float,
    ) -> ThinkingEarlyExitBenchmark:
        """Create an early exit benchmark."""
        return ThinkingEarlyExitBenchmark(
            session_id=session_id,
            benchmark_type="early_exit_benchmark",
            benchmark_name=benchmark_name,
            config_used=config_used,
            early_exits_performed=early_exits_performed,
            tokens_saved=tokens_saved,
            average_savings_per_exit=average_savings_per_exit,
            efficiency_score=efficiency_score,
        )


class ThinkingExtensionBenchmarkStrategy:
    """Strategy for creating extension benchmarks."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_benchmark"

    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        extensions_performed: int,
        total_extension_amount: int,
        average_extension: float,
        efficiency_score: float,
    ) -> ThinkingExtensionBenchmark:
        """Create an extension benchmark."""
        return ThinkingExtensionBenchmark(
            session_id=session_id,
            benchmark_type="extension_benchmark",
            benchmark_name=benchmark_name,
            config_used=config_used,
            extensions_performed=extensions_performed,
            total_extension_amount=total_extension_amount,
            average_extension=average_extension,
            efficiency_score=efficiency_score,
        )


class ThinkingLengthBenchmarkStrategy:
    """Strategy for creating length benchmarks."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_benchmark"

    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        adaptations_performed: int,
        total_tokens_adapted: int,
        average_adaptation: float,
        efficiency_score: float,
    ) -> ThinkingLengthBenchmark:
        """Create a length benchmark."""
        return ThinkingLengthBenchmark(
            session_id=session_id,
            benchmark_type="length_benchmark",
            benchmark_name=benchmark_name,
            config_used=config_used,
            adaptations_performed=adaptations_performed,
            total_tokens_adapted=total_tokens_adapted,
            average_adaptation=average_adaptation,
            efficiency_score=efficiency_score,
        )


class ThinkingTokenUsageBenchmarkStrategy:
    """Strategy for creating token usage benchmarks."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_benchmark"

    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        tokens_requested: int,
        tokens_used: int,
        tokens_saved: int,
        efficiency_score: float,
    ) -> ThinkingTokenUsageBenchmark:
        """Create a token usage benchmark."""
        return ThinkingTokenUsageBenchmark(
            session_id=session_id,
            benchmark_type="token_usage_benchmark",
            benchmark_name=benchmark_name,
            config_used=config_used,
            tokens_requested=tokens_requested,
            tokens_used=tokens_used,
            tokens_saved=tokens_saved,
            efficiency_score=efficiency_score,
        )


class ThinkingControlBenchmarkStrategy:
    """Strategy for creating control benchmarks."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_benchmark"

    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        control_actions: int,
        tokens_saved: int,
        average_action_time_ms: float,
        efficiency_score: float,
    ) -> ThinkingControlBenchmark:
        """Create a control benchmark."""
        return ThinkingControlBenchmark(
            session_id=session_id,
            benchmark_type="control_benchmark",
            benchmark_name=benchmark_name,
            config_used=config_used,
            control_actions=control_actions,
            tokens_saved=tokens_saved,
            average_action_time_ms=average_action_time_ms,
            efficiency_score=efficiency_score,
        )


class ThinkingMetricsBenchmarkStrategy:
    """Strategy for creating metrics benchmarks."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_benchmark"

    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        metrics_collected: int,
        collection_time_ms: float,
        metrics_per_second: float,
        efficiency_score: float,
    ) -> ThinkingMetricsBenchmark:
        """Create a metrics benchmark."""
        return ThinkingMetricsBenchmark(
            session_id=session_id,
            benchmark_type="metrics_benchmark",
            benchmark_name=benchmark_name,
            config_used=config_used,
            metrics_collected=metrics_collected,
            collection_time_ms=collection_time_ms,
            metrics_per_second=metrics_per_second,
            efficiency_score=efficiency_score,
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 10)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetBenchmarkController:
    """Controls thinking budget benchmark creation."""

    _instance: Optional["ThinkingBudgetBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        tokens_processed: int,
        time_ms: float,
        tokens_per_second: float,
        efficiency_score: float,
    ) -> ThinkingBudgetBenchmark:
        """Create a thinking budget benchmark."""
        self._benchmark_count += 1
        return self.strategy.create_benchmark(
            session_id, benchmark_name, config_used, tokens_processed, time_ms, tokens_per_second, efficiency_score
        )

    def benchmark_count(self) -> int:
        return self._benchmark_count


    _instance: Optional["ThinkingEarlyExitBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitBenchmarkController:
    """Controls early exit benchmark creation."""

    _instance: Optional["ThinkingEarlyExitBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        early_exits_performed: int,
        tokens_saved: int,
        average_savings_per_exit: float,
        efficiency_score: float,
    ) -> ThinkingEarlyExitBenchmark:
        """Create an early exit benchmark."""
        self._benchmark_count += 1
        return self.strategy.create_benchmark(
            session_id, benchmark_name, config_used, early_exits_performed, tokens_saved, average_savings_per_exit, efficiency_score
        )

    def benchmark_count(self) -> int:
        return self._benchmark_count


    _instance: Optional["ThinkingExtensionBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionBenchmarkController:
    """Controls extension benchmark creation."""

    _instance: Optional["ThinkingExtensionBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        extensions_performed: int,
        total_extension_amount: int,
        average_extension: float,
        efficiency_score: float,
    ) -> ThinkingExtensionBenchmark:
        """Create an extension benchmark."""
        self._benchmark_count += 1
        return self.strategy.create_benchmark(
            session_id, benchmark_name, config_used, extensions_performed, total_extension_amount, average_extension, efficiency_score
        )

    def benchmark_count(self) -> int:
        return self._benchmark_count


    _instance: Optional["ThinkingLengthBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthBenchmarkController:
    """Controls length benchmark creation."""

    _instance: Optional["ThinkingLengthBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        adaptations_performed: int,
        total_tokens_adapted: int,
        average_adaptation: float,
        efficiency_score: float,
    ) -> ThinkingLengthBenchmark:
        """Create a length benchmark."""
        self._benchmark_count += 1
        return self.strategy.create_benchmark(
            session_id, benchmark_name, config_used, adaptations_performed, total_tokens_adapted, average_adaptation, efficiency_score
        )

    def benchmark_count(self) -> int:
        return self._benchmark_count


    _instance: Optional["ThinkingTokenUsageBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageBenchmarkController:
    """Controls token usage benchmark creation."""

    _instance: Optional["ThinkingTokenUsageBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        tokens_requested: int,
        tokens_used: int,
        tokens_saved: int,
        efficiency_score: float,
    ) -> ThinkingTokenUsageBenchmark:
        """Create a token usage benchmark."""
        self._benchmark_count += 1
        return self.strategy.create_benchmark(
            session_id, benchmark_name, config_used, tokens_requested, tokens_used, tokens_saved, efficiency_score
        )

    def benchmark_count(self) -> int:
        return self._benchmark_count


    _instance: Optional["ThinkingControlBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlBenchmarkController:
    """Controls control benchmark creation."""

    _instance: Optional["ThinkingControlBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        control_actions: int,
        tokens_saved: int,
        average_action_time_ms: float,
        efficiency_score: float,
    ) -> ThinkingControlBenchmark:
        """Create a control benchmark."""
        self._benchmark_count += 1
        return self.strategy.create_benchmark(
            session_id, benchmark_name, config_used, control_actions, tokens_saved, average_action_time_ms, efficiency_score
        )

    def benchmark_count(self) -> int:
        return self._benchmark_count


    _instance: Optional["ThinkingMetricsBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsBenchmarkController:
    """Controls metrics benchmark creation."""

    _instance: Optional["ThinkingMetricsBenchmark"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsBenchmark":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsBenchmarkStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsBenchmarkStrategy()
        self._benchmark_count = 0

        self._initialized = True
    def create_benchmark(
        self,
        session_id: str,
        benchmark_name: str,
        config_used: str,
        metrics_collected: int,
        collection_time_ms: float,
        metrics_per_second: float,
        efficiency_score: float,
    ) -> ThinkingMetricsBenchmark:
        """Create a metrics benchmark."""
        self._benchmark_count += 1
        return self.strategy.create_benchmark(
            session_id, benchmark_name, config_used, metrics_collected, collection_time_ms, metrics_per_second, efficiency_score
        )

    def benchmark_count(self) -> int:
        return self._benchmark_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 10)
# ---------------------------------------------------------------------------


class ThinkingBudgetBenchmarkValidator:
    """Validates thinking budget benchmarks."""

    @staticmethod
    def validate(benchmark: ThinkingBudgetBenchmark) -> list[str]:
        errors: list[str] = []
        if not benchmark.benchmark_name:
            errors.append("benchmark_name is required")
        if not benchmark.config_used:
            errors.append("config_used is required")
        if benchmark.tokens_processed < 0:
            errors.append("tokens_processed cannot be negative")
        if benchmark.time_ms < 0:
            errors.append("time_ms cannot be negative")
        if benchmark.efficiency_score < 0 or benchmark.efficiency_score > 1:
            errors.append("efficiency_score must be between 0 and 1")
        return errors


class ThinkingEarlyExitBenchmarkValidator:
    """Validates early exit benchmarks."""

    @staticmethod
    def validate(benchmark: ThinkingEarlyExitBenchmark) -> list[str]:
        errors: list[str] = []
        if not benchmark.benchmark_name:
            errors.append("benchmark_name is required")
        if not benchmark.config_used:
            errors.append("config_used is required")
        if benchmark.early_exits_performed < 0:
            errors.append("early_exits_performed cannot be negative")
        if benchmark.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if benchmark.efficiency_score < 0 or benchmark.efficiency_score > 1:
            errors.append("efficiency_score must be between 0 and 1")
        return errors


class ThinkingExtensionBenchmarkValidator:
    """Validates extension benchmarks."""

    @staticmethod
    def validate(benchmark: ThinkingExtensionBenchmark) -> list[str]:
        errors: list[str] = []
        if not benchmark.benchmark_name:
            errors.append("benchmark_name is required")
        if not benchmark.config_used:
            errors.append("config_used is required")
        if benchmark.extensions_performed < 0:
            errors.append("extensions_performed cannot be negative")
        if benchmark.total_extension_amount < 0:
            errors.append("total_extension_amount cannot be negative")
        if benchmark.efficiency_score < 0 or benchmark.efficiency_score > 1:
            errors.append("efficiency_score must be between 0 and 1")
        return errors


class ThinkingLengthBenchmarkValidator:
    """Validates length benchmarks."""

    @staticmethod
    def validate(benchmark: ThinkingLengthBenchmark) -> list[str]:
        errors: list[str] = []
        if not benchmark.benchmark_name:
            errors.append("benchmark_name is required")
        if not benchmark.config_used:
            errors.append("config_used is required")
        if benchmark.adaptations_performed < 0:
            errors.append("adaptations_performed cannot be negative")
        if benchmark.total_tokens_adapted < 0:
            errors.append("total_tokens_adapted cannot be negative")
        if benchmark.efficiency_score < 0 or benchmark.efficiency_score > 1:
            errors.append("efficiency_score must be between 0 and 1")
        return errors


class ThinkingTokenUsageBenchmarkValidator:
    """Validates token usage benchmarks."""

    @staticmethod
    def validate(benchmark: ThinkingTokenUsageBenchmark) -> list[str]:
        errors: list[str] = []
        if not benchmark.benchmark_name:
            errors.append("benchmark_name is required")
        if not benchmark.config_used:
            errors.append("config_used is required")
        if benchmark.tokens_requested < 0:
            errors.append("tokens_requested cannot be negative")
        if benchmark.tokens_used < 0:
            errors.append("tokens_used cannot be negative")
        if benchmark.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if benchmark.efficiency_score < 0 or benchmark.efficiency_score > 1:
            errors.append("efficiency_score must be between 0 and 1")
        return errors


class ThinkingControlBenchmarkValidator:
    """Validates control benchmarks."""

    @staticmethod
    def validate(benchmark: ThinkingControlBenchmark) -> list[str]:
        errors: list[str] = []
        if not benchmark.benchmark_name:
            errors.append("benchmark_name is required")
        if not benchmark.config_used:
            errors.append("config_used is required")
        if benchmark.control_actions < 0:
            errors.append("control_actions cannot be negative")
        if benchmark.tokens_saved < 0:
            errors.append("tokens_saved cannot be negative")
        if benchmark.average_action_time_ms < 0:
            errors.append("average_action_time_ms cannot be negative")
        if benchmark.efficiency_score < 0 or benchmark.efficiency_score > 1:
            errors.append("efficiency_score must be between 0 and 1")
        return errors


class ThinkingMetricsBenchmarkValidator:
    """Validates metrics benchmarks."""

    @staticmethod
    def validate(benchmark: ThinkingMetricsBenchmark) -> list[str]:
        errors: list[str] = []
        if not benchmark.benchmark_name:
            errors.append("benchmark_name is required")
        if not benchmark.config_used:
            errors.append("config_used is required")
        if benchmark.metrics_collected < 0:
            errors.append("metrics_collected cannot be negative")
        if benchmark.collection_time_ms < 0:
            errors.append("collection_time_ms cannot be negative")
        if benchmark.metrics_per_second < 0:
            errors.append("metrics_per_second cannot be negative")
        if benchmark.efficiency_score < 0 or benchmark.efficiency_score > 1:
            errors.append("efficiency_score must be between 0 and 1")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 10)
# ---------------------------------------------------------------------------


def create_thinking_budget_benchmark(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    tokens_processed: int,
    time_ms: float,
    tokens_per_second: float,
    efficiency_score: float,
) -> ThinkingBudgetBenchmark:
    """Create a thinking budget benchmark."""
    return ThinkingBudgetBenchmark(
        session_id=session_id,
        benchmark_name=benchmark_name,
        config_used=config_used,
        tokens_processed=tokens_processed,
        time_ms=time_ms,
        tokens_per_second=tokens_per_second,
        efficiency_score=efficiency_score,
    )


def create_thinking_early_exit_benchmark(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    early_exits_performed: int,
    tokens_saved: int,
    average_savings_per_exit: float,
    efficiency_score: float,
) -> ThinkingEarlyExitBenchmark:
    """Create an early exit benchmark."""
    return ThinkingEarlyExitBenchmark(
        session_id=session_id,
        benchmark_name=benchmark_name,
        config_used=config_used,
        early_exits_performed=early_exits_performed,
        tokens_saved=tokens_saved,
        average_savings_per_exit=average_savings_per_exit,
        efficiency_score=efficiency_score,
    )


def create_thinking_extension_benchmark(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    extensions_performed: int,
    total_extension_amount: int,
    average_extension: float,
    efficiency_score: float,
) -> ThinkingExtensionBenchmark:
    """Create an extension benchmark."""
    return ThinkingExtensionBenchmark(
        session_id=session_id,
        benchmark_name=benchmark_name,
        config_used=config_used,
        extensions_performed=extensions_performed,
        total_extension_amount=total_extension_amount,
        average_extension=average_extension,
        efficiency_score=efficiency_score,
    )


def create_thinking_length_benchmark(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    adaptations_performed: int,
    total_tokens_adapted: int,
    average_adaptation: float,
    efficiency_score: float,
) -> ThinkingLengthBenchmark:
    """Create a length benchmark."""
    return ThinkingLengthBenchmark(
        session_id=session_id,
        benchmark_name=benchmark_name,
        config_used=config_used,
        adaptations_performed=adaptations_performed,
        total_tokens_adapted=total_tokens_adapted,
        average_adaptation=average_adaptation,
        efficiency_score=efficiency_score,
    )


def create_thinking_token_usage_benchmark(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    tokens_requested: int,
    tokens_used: int,
    tokens_saved: int,
    efficiency_score: float,
) -> ThinkingTokenUsageBenchmark:
    """Create a token usage benchmark."""
    return ThinkingTokenUsageBenchmark(
        session_id=session_id,
        benchmark_name=benchmark_name,
        config_used=config_used,
        tokens_requested=tokens_requested,
        tokens_used=tokens_used,
        tokens_saved=tokens_saved,
        efficiency_score=efficiency_score,
    )


def create_thinking_control_benchmark(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    control_actions: int,
    tokens_saved: int,
    average_action_time_ms: float,
    efficiency_score: float,
) -> ThinkingControlBenchmark:
    """Create a control benchmark."""
    return ThinkingControlBenchmark(
        session_id=session_id,
        benchmark_name=benchmark_name,
        config_used=config_used,
        control_actions=control_actions,
        tokens_saved=tokens_saved,
        average_action_time_ms=average_action_time_ms,
        efficiency_score=efficiency_score,
    )


def create_thinking_metrics_benchmark(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    metrics_collected: int,
    collection_time_ms: float,
    metrics_per_second: float,
    efficiency_score: float,
) -> ThinkingMetricsBenchmark:
    """Create a metrics benchmark."""
    return ThinkingMetricsBenchmark(
        session_id=session_id,
        benchmark_name=benchmark_name,
        config_used=config_used,
        metrics_collected=metrics_collected,
        collection_time_ms=collection_time_ms,
        metrics_per_second=metrics_per_second,
        efficiency_score=efficiency_score,
    )


def benchmark_thinking_budget(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    tokens_processed: int,
    time_ms: float,
    tokens_per_second: float,
    efficiency_score: float,
) -> ThinkingBudgetBenchmark:
    """Create a thinking budget benchmark via controller."""
    controller = ThinkingBudgetBenchmarkController()
    return controller.create_benchmark(
        session_id, benchmark_name, config_used, tokens_processed, time_ms, tokens_per_second, efficiency_score
    )


def benchmark_thinking_early_exit(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    early_exits_performed: int,
    tokens_saved: int,
    average_savings_per_exit: float,
    efficiency_score: float,
) -> ThinkingEarlyExitBenchmark:
    """Create an early exit benchmark via controller."""
    controller = ThinkingEarlyExitBenchmarkController()
    return controller.create_benchmark(
        session_id, benchmark_name, config_used, early_exits_performed, tokens_saved, average_savings_per_exit, efficiency_score
    )


def benchmark_thinking_extension(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    extensions_performed: int,
    total_extension_amount: int,
    average_extension: float,
    efficiency_score: float,
) -> ThinkingExtensionBenchmark:
    """Create an extension benchmark via controller."""
    controller = ThinkingExtensionBenchmarkController()
    return controller.create_benchmark(
        session_id, benchmark_name, config_used, extensions_performed, total_extension_amount, average_extension, efficiency_score
    )


def benchmark_thinking_length(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    adaptations_performed: int,
    total_tokens_adapted: int,
    average_adaptation: float,
    efficiency_score: float,
) -> ThinkingLengthBenchmark:
    """Create a length benchmark via controller."""
    controller = ThinkingLengthBenchmarkController()
    return controller.create_benchmark(
        session_id, benchmark_name, config_used, adaptations_performed, total_tokens_adapted, average_adaptation, efficiency_score
    )


def benchmark_thinking_token_usage(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    tokens_requested: int,
    tokens_used: int,
    tokens_saved: int,
    efficiency_score: float,
) -> ThinkingTokenUsageBenchmark:
    """Create a token usage benchmark via controller."""
    controller = ThinkingTokenUsageBenchmarkController()
    return controller.create_benchmark(
        session_id, benchmark_name, config_used, tokens_requested, tokens_used, tokens_saved, efficiency_score
    )


def benchmark_thinking_control(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    control_actions: int,
    tokens_saved: int,
    average_action_time_ms: float,
    efficiency_score: float,
) -> ThinkingControlBenchmark:
    """Create a control benchmark via controller."""
    controller = ThinkingControlBenchmarkController()
    return controller.create_benchmark(
        session_id, benchmark_name, config_used, control_actions, tokens_saved, average_action_time_ms, efficiency_score
    )


def benchmark_thinking_metrics(
    session_id: str,
    benchmark_name: str,
    config_used: str,
    metrics_collected: int,
    collection_time_ms: float,
    metrics_per_second: float,
    efficiency_score: float,
) -> ThinkingMetricsBenchmark:
    """Create a metrics benchmark via controller."""
    controller = ThinkingMetricsBenchmarkController()
    return controller.create_benchmark(
        session_id, benchmark_name, config_used, metrics_collected, collection_time_ms, metrics_per_second, efficiency_score
    )


def validate_thinking_budget_benchmark(
    benchmark: ThinkingBudgetBenchmark,
) -> list[str]:
    """Validate a thinking budget benchmark."""
    return ThinkingBudgetBenchmarkValidator.validate(benchmark)


def validate_thinking_early_exit_benchmark(
    benchmark: ThinkingEarlyExitBenchmark,
) -> list[str]:
    """Validate an early exit benchmark."""
    return ThinkingEarlyExitBenchmarkValidator.validate(benchmark)


def validate_thinking_extension_benchmark(
    benchmark: ThinkingExtensionBenchmark,
) -> list[str]:
    """Validate an extension benchmark."""
    return ThinkingExtensionBenchmarkValidator.validate(benchmark)


def validate_thinking_length_benchmark(
    benchmark: ThinkingLengthBenchmark,
) -> list[str]:
    """Validate a length benchmark."""
    return ThinkingLengthBenchmarkValidator.validate(benchmark)


def validate_thinking_token_usage_benchmark(
    benchmark: ThinkingTokenUsageBenchmark,
) -> list[str]:
    """Validate a token usage benchmark."""
    return ThinkingTokenUsageBenchmarkValidator.validate(benchmark)


def validate_thinking_control_benchmark(
    benchmark: ThinkingControlBenchmark,
) -> list[str]:
    """Validate a control benchmark."""
    return ThinkingControlBenchmarkValidator.validate(benchmark)


def validate_thinking_metrics_benchmark(
    benchmark: ThinkingMetricsBenchmark,
) -> list[str]:
    """Validate a metrics benchmark."""
    return ThinkingMetricsBenchmarkValidator.validate(benchmark)


def compute_thinking_benchmark_summary(
    benchmarks: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking benchmarks."""
    if not benchmarks:
        return {"count": 0, "avg_efficiency": 0.0}
    avg_eff = sum(getattr(b, "efficiency_score", 0.0) for b in benchmarks) / len(benchmarks)
    return {"count": len(benchmarks), "avg_efficiency": round(avg_eff, 4)}


def compute_thinking_best_benchmark(
    benchmarks: list[Any],
) -> Optional[Any]:
    """Find the benchmark with the highest efficiency score."""
    if not benchmarks:
        return None
    return max(benchmarks, key=lambda b: getattr(b, "efficiency_score", 0.0))


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 11)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetProfile:
    """A profile of thinking budget behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "thinking_budget_profile"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    profile_name: str = ""
    average_budget: float = 0.0
    peak_budget: int = 0
    min_budget: int = 0
    total_operations: int = 0
    characteristics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "timestamp": self.timestamp,
            "profile_name": self.profile_name,
            "average_budget": self.average_budget,
            "peak_budget": self.peak_budget,
            "min_budget": self.min_budget,
            "total_operations": self.total_operations,
            "characteristics": self.characteristics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "thinking_budget_profile"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            profile_name=data.get("profile_name", ""),
            average_budget=data.get("average_budget", 0.0),
            peak_budget=data.get("peak_budget", 0),
            min_budget=data.get("min_budget", 0),
            total_operations=data.get("total_operations", 0),
            characteristics=data.get("characteristics", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetProfile(name={self.profile_name}, avg={self.average_budget})"


@dataclass
class ThinkingEarlyExitProfile:
    """A profile of early exit behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "early_exit_profile"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    profile_name: str = ""
    total_early_exits: int = 0
    total_tokens_saved: int = 0
    average_savings: float = 0.0
    exit_frequency: float = 0.0
    characteristics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "timestamp": self.timestamp,
            "profile_name": self.profile_name,
            "total_early_exits": self.total_early_exits,
            "total_tokens_saved": self.total_tokens_saved,
            "average_savings": self.average_savings,
            "exit_frequency": self.exit_frequency,
            "characteristics": self.characteristics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "early_exit_profile"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            profile_name=data.get("profile_name", ""),
            total_early_exits=data.get("total_early_exits", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            average_savings=data.get("average_savings", 0.0),
            exit_frequency=data.get("exit_frequency", 0.0),
            characteristics=data.get("characteristics", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitProfile(name={self.profile_name}, exits={self.total_early_exits})"


@dataclass
class ThinkingExtensionProfile:
    """A profile of extension behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "extension_profile"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    profile_name: str = ""
    total_extensions: int = 0
    total_extension_amount: int = 0
    average_extension: float = 0.0
    extension_frequency: float = 0.0
    characteristics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "timestamp": self.timestamp,
            "profile_name": self.profile_name,
            "total_extensions": self.total_extensions,
            "total_extension_amount": self.total_extension_amount,
            "average_extension": self.average_extension,
            "extension_frequency": self.extension_frequency,
            "characteristics": self.characteristics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "extension_profile"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            profile_name=data.get("profile_name", ""),
            total_extensions=data.get("total_extensions", 0),
            total_extension_amount=data.get("total_extension_amount", 0),
            average_extension=data.get("average_extension", 0.0),
            extension_frequency=data.get("extension_frequency", 0.0),
            characteristics=data.get("characteristics", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionProfile(name={self.profile_name}, extensions={self.total_extensions})"


@dataclass
class ThinkingLengthProfile:
    """A profile of length adaptation behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "length_profile"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    profile_name: str = ""
    total_adaptations: int = 0
    total_tokens_adapted: int = 0
    average_adaptation: float = 0.0
    adaptation_frequency: float = 0.0
    characteristics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "timestamp": self.timestamp,
            "profile_name": self.profile_name,
            "total_adaptations": self.total_adaptations,
            "total_tokens_adapted": self.total_tokens_adapted,
            "average_adaptation": self.average_adaptation,
            "adaptation_frequency": self.adaptation_frequency,
            "characteristics": self.characteristics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "length_profile"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            profile_name=data.get("profile_name", ""),
            total_adaptations=data.get("total_adaptations", 0),
            total_tokens_adapted=data.get("total_tokens_adapted", 0),
            average_adaptation=data.get("average_adaptation", 0.0),
            adaptation_frequency=data.get("adaptation_frequency", 0.0),
            characteristics=data.get("characteristics", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"ThinkingLengthProfile(name={self.profile_name}, adaptations={self.total_adaptations})"


@dataclass
class ThinkingTokenUsageProfile:
    """A profile of token usage behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "token_usage_profile"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    profile_name: str = ""
    total_tokens_requested: int = 0
    total_tokens_used: int = 0
    total_tokens_saved: int = 0
    average_efficiency: float = 0.0
    characteristics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "timestamp": self.timestamp,
            "profile_name": self.profile_name,
            "total_tokens_requested": self.total_tokens_requested,
            "total_tokens_used": self.total_tokens_used,
            "total_tokens_saved": self.total_tokens_saved,
            "average_efficiency": self.average_efficiency,
            "characteristics": self.characteristics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "token_usage_profile"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            profile_name=data.get("profile_name", ""),
            total_tokens_requested=data.get("total_tokens_requested", 0),
            total_tokens_used=data.get("total_tokens_used", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            average_efficiency=data.get("average_efficiency", 0.0),
            characteristics=data.get("characteristics", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageProfile(name={self.profile_name}, used={self.total_tokens_used})"


@dataclass
class ThinkingControlProfile:
    """A profile of control behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "control_profile"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    profile_name: str = ""
    total_control_actions: int = 0
    early_exit_actions: int = 0
    extension_actions: int = 0
    total_tokens_saved: int = 0
    characteristics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "timestamp": self.timestamp,
            "profile_name": self.profile_name,
            "total_control_actions": self.total_control_actions,
            "early_exit_actions": self.early_exit_actions,
            "extension_actions": self.extension_actions,
            "total_tokens_saved": self.total_tokens_saved,
            "characteristics": self.characteristics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "control_profile"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            profile_name=data.get("profile_name", ""),
            total_control_actions=data.get("total_control_actions", 0),
            early_exit_actions=data.get("early_exit_actions", 0),
            extension_actions=data.get("extension_actions", 0),
            total_tokens_saved=data.get("total_tokens_saved", 0),
            characteristics=data.get("characteristics", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"ThinkingControlProfile(name={self.profile_name}, actions={self.total_control_actions})"


@dataclass
class ThinkingMetricsProfile:
    """A profile of metrics behavior."""

    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    profile_type: str = "metrics_profile"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    profile_name: str = ""
    total_metrics_collected: int = 0
    total_collection_time_ms: float = 0.0
    average_collection_time_ms: float = 0.0
    metrics_per_second: float = 0.0
    characteristics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "session_id": self.session_id,
            "profile_type": self.profile_type,
            "timestamp": self.timestamp,
            "profile_name": self.profile_name,
            "total_metrics_collected": self.total_metrics_collected,
            "total_collection_time_ms": self.total_collection_time_ms,
            "average_collection_time_ms": self.average_collection_time_ms,
            "metrics_per_second": self.metrics_per_second,
            "characteristics": self.characteristics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsProfile":
        return cls(
            profile_id=data.get("profile_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            profile_type=data.get("profile_type", "metrics_profile"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            profile_name=data.get("profile_name", ""),
            total_metrics_collected=data.get("total_metrics_collected", 0),
            total_collection_time_ms=data.get("total_collection_time_ms", 0.0),
            average_collection_time_ms=data.get("average_collection_time_ms", 0.0),
            metrics_per_second=data.get("metrics_per_second", 0.0),
            characteristics=data.get("characteristics", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsProfile):
            return NotImplemented
        return self.profile_id == other.profile_id

    def __hash__(self) -> int:
        return hash(self.profile_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsProfile(name={self.profile_name}, collected={self.total_metrics_collected})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 11)
# ---------------------------------------------------------------------------


class ThinkingBudgetProfileStrategy:
    """Strategy for creating thinking budget profiles."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_profile"

    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        average_budget: float,
        peak_budget: int,
        min_budget: int,
        total_operations: int,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetProfile:
        """Create a thinking budget profile."""
        return ThinkingBudgetProfile(
            session_id=session_id,
            profile_type="thinking_budget_profile",
            profile_name=profile_name,
            average_budget=average_budget,
            peak_budget=peak_budget,
            min_budget=min_budget,
            total_operations=total_operations,
            characteristics=characteristics or {},
        )


class ThinkingEarlyExitProfileStrategy:
    """Strategy for creating early exit profiles."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_profile"

    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_early_exits: int,
        total_tokens_saved: int,
        average_savings: float,
        exit_frequency: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitProfile:
        """Create an early exit profile."""
        return ThinkingEarlyExitProfile(
            session_id=session_id,
            profile_type="early_exit_profile",
            profile_name=profile_name,
            total_early_exits=total_early_exits,
            total_tokens_saved=total_tokens_saved,
            average_savings=average_savings,
            exit_frequency=exit_frequency,
            characteristics=characteristics or {},
        )


class ThinkingExtensionProfileStrategy:
    """Strategy for creating extension profiles."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_profile"

    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_extensions: int,
        total_extension_amount: int,
        average_extension: float,
        extension_frequency: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionProfile:
        """Create an extension profile."""
        return ThinkingExtensionProfile(
            session_id=session_id,
            profile_type="extension_profile",
            profile_name=profile_name,
            total_extensions=total_extensions,
            total_extension_amount=total_extension_amount,
            average_extension=average_extension,
            extension_frequency=extension_frequency,
            characteristics=characteristics or {},
        )


class ThinkingLengthProfileStrategy:
    """Strategy for creating length profiles."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_profile"

    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_adaptations: int,
        total_tokens_adapted: int,
        average_adaptation: float,
        adaptation_frequency: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthProfile:
        """Create a length profile."""
        return ThinkingLengthProfile(
            session_id=session_id,
            profile_type="length_profile",
            profile_name=profile_name,
            total_adaptations=total_adaptations,
            total_tokens_adapted=total_tokens_adapted,
            average_adaptation=average_adaptation,
            adaptation_frequency=adaptation_frequency,
            characteristics=characteristics or {},
        )


class ThinkingTokenUsageProfileStrategy:
    """Strategy for creating token usage profiles."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_profile"

    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_tokens_requested: int,
        total_tokens_used: int,
        total_tokens_saved: int,
        average_efficiency: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageProfile:
        """Create a token usage profile."""
        return ThinkingTokenUsageProfile(
            session_id=session_id,
            profile_type="token_usage_profile",
            profile_name=profile_name,
            total_tokens_requested=total_tokens_requested,
            total_tokens_used=total_tokens_used,
            total_tokens_saved=total_tokens_saved,
            average_efficiency=average_efficiency,
            characteristics=characteristics or {},
        )


class ThinkingControlProfileStrategy:
    """Strategy for creating control profiles."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_profile"

    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_control_actions: int,
        early_exit_actions: int,
        extension_actions: int,
        total_tokens_saved: int,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlProfile:
        """Create a control profile."""
        return ThinkingControlProfile(
            session_id=session_id,
            profile_type="control_profile",
            profile_name=profile_name,
            total_control_actions=total_control_actions,
            early_exit_actions=early_exit_actions,
            extension_actions=extension_actions,
            total_tokens_saved=total_tokens_saved,
            characteristics=characteristics or {},
        )


class ThinkingMetricsProfileStrategy:
    """Strategy for creating metrics profiles."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_profile"

    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_metrics_collected: int,
        total_collection_time_ms: float,
        average_collection_time_ms: float,
        metrics_per_second: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsProfile:
        """Create a metrics profile."""
        return ThinkingMetricsProfile(
            session_id=session_id,
            profile_type="metrics_profile",
            profile_name=profile_name,
            total_metrics_collected=total_metrics_collected,
            total_collection_time_ms=total_collection_time_ms,
            average_collection_time_ms=average_collection_time_ms,
            metrics_per_second=metrics_per_second,
            characteristics=characteristics or {},
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 11)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetProfileController:
    """Controls thinking budget profile creation."""

    _instance: Optional["ThinkingBudgetProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        average_budget: float,
        peak_budget: int,
        min_budget: int,
        total_operations: int,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetProfile:
        """Create a thinking budget profile."""
        self._profile_count += 1
        return self.strategy.create_profile(
            session_id, profile_name, average_budget, peak_budget, min_budget, total_operations, characteristics
        )

    def profile_count(self) -> int:
        return self._profile_count


    _instance: Optional["ThinkingEarlyExitProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitProfileController:
    """Controls early exit profile creation."""

    _instance: Optional["ThinkingEarlyExitProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_early_exits: int,
        total_tokens_saved: int,
        average_savings: float,
        exit_frequency: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitProfile:
        """Create an early exit profile."""
        self._profile_count += 1
        return self.strategy.create_profile(
            session_id, profile_name, total_early_exits, total_tokens_saved, average_savings, exit_frequency, characteristics
        )

    def profile_count(self) -> int:
        return self._profile_count


    _instance: Optional["ThinkingExtensionProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionProfileController:
    """Controls extension profile creation."""

    _instance: Optional["ThinkingExtensionProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_extensions: int,
        total_extension_amount: int,
        average_extension: float,
        extension_frequency: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionProfile:
        """Create an extension profile."""
        self._profile_count += 1
        return self.strategy.create_profile(
            session_id, profile_name, total_extensions, total_extension_amount, average_extension, extension_frequency, characteristics
        )

    def profile_count(self) -> int:
        return self._profile_count


    _instance: Optional["ThinkingLengthProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthProfileController:
    """Controls length profile creation."""

    _instance: Optional["ThinkingLengthProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_adaptations: int,
        total_tokens_adapted: int,
        average_adaptation: float,
        adaptation_frequency: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthProfile:
        """Create a length profile."""
        self._profile_count += 1
        return self.strategy.create_profile(
            session_id, profile_name, total_adaptations, total_tokens_adapted, average_adaptation, adaptation_frequency, characteristics
        )

    def profile_count(self) -> int:
        return self._profile_count


    _instance: Optional["ThinkingTokenUsageProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageProfileController:
    """Controls token usage profile creation."""

    _instance: Optional["ThinkingTokenUsageProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_tokens_requested: int,
        total_tokens_used: int,
        total_tokens_saved: int,
        average_efficiency: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageProfile:
        """Create a token usage profile."""
        self._profile_count += 1
        return self.strategy.create_profile(
            session_id, profile_name, total_tokens_requested, total_tokens_used, total_tokens_saved, average_efficiency, characteristics
        )

    def profile_count(self) -> int:
        return self._profile_count


    _instance: Optional["ThinkingControlProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlProfileController:
    """Controls control profile creation."""

    _instance: Optional["ThinkingControlProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_control_actions: int,
        early_exit_actions: int,
        extension_actions: int,
        total_tokens_saved: int,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlProfile:
        """Create a control profile."""
        self._profile_count += 1
        return self.strategy.create_profile(
            session_id, profile_name, total_control_actions, early_exit_actions, extension_actions, total_tokens_saved, characteristics
        )

    def profile_count(self) -> int:
        return self._profile_count


    _instance: Optional["ThinkingMetricsProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsProfileController:
    """Controls metrics profile creation."""

    _instance: Optional["ThinkingMetricsProfile"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsProfile":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsProfileStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsProfileStrategy()
        self._profile_count = 0

        self._initialized = True
    def create_profile(
        self,
        session_id: str,
        profile_name: str,
        total_metrics_collected: int,
        total_collection_time_ms: float,
        average_collection_time_ms: float,
        metrics_per_second: float,
        characteristics: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsProfile:
        """Create a metrics profile."""
        self._profile_count += 1
        return self.strategy.create_profile(
            session_id, profile_name, total_metrics_collected, total_collection_time_ms, average_collection_time_ms, metrics_per_second, characteristics
        )

    def profile_count(self) -> int:
        return self._profile_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 11)
# ---------------------------------------------------------------------------


class ThinkingBudgetProfileValidator:
    """Validates thinking budget profiles."""

    @staticmethod
    def validate(profile: ThinkingBudgetProfile) -> list[str]:
        errors: list[str] = []
        if not profile.profile_name:
            errors.append("profile_name is required")
        if profile.average_budget < 0:
            errors.append("average_budget cannot be negative")
        if profile.peak_budget < 0:
            errors.append("peak_budget cannot be negative")
        if profile.min_budget < 0:
            errors.append("min_budget cannot be negative")
        if profile.total_operations < 0:
            errors.append("total_operations cannot be negative")
        return errors


class ThinkingEarlyExitProfileValidator:
    """Validates early exit profiles."""

    @staticmethod
    def validate(profile: ThinkingEarlyExitProfile) -> list[str]:
        errors: list[str] = []
        if not profile.profile_name:
            errors.append("profile_name is required")
        if profile.total_early_exits < 0:
            errors.append("total_early_exits cannot be negative")
        if profile.total_tokens_saved < 0:
            errors.append("total_tokens_saved cannot be negative")
        if profile.average_savings < 0:
            errors.append("average_savings cannot be negative")
        if profile.exit_frequency < 0:
            errors.append("exit_frequency cannot be negative")
        return errors


class ThinkingExtensionProfileValidator:
    """Validates extension profiles."""

    @staticmethod
    def validate(profile: ThinkingExtensionProfile) -> list[str]:
        errors: list[str] = []
        if not profile.profile_name:
            errors.append("profile_name is required")
        if profile.total_extensions < 0:
            errors.append("total_extensions cannot be negative")
        if profile.total_extension_amount < 0:
            errors.append("total_extension_amount cannot be negative")
        if profile.average_extension < 0:
            errors.append("average_extension cannot be negative")
        if profile.extension_frequency < 0:
            errors.append("extension_frequency cannot be negative")
        return errors


class ThinkingLengthProfileValidator:
    """Validates length profiles."""

    @staticmethod
    def validate(profile: ThinkingLengthProfile) -> list[str]:
        errors: list[str] = []
        if not profile.profile_name:
            errors.append("profile_name is required")
        if profile.total_adaptations < 0:
            errors.append("total_adaptations cannot be negative")
        if profile.total_tokens_adapted < 0:
            errors.append("total_tokens_adapted cannot be negative")
        if profile.average_adaptation < 0:
            errors.append("average_adaptation cannot be negative")
        if profile.adaptation_frequency < 0:
            errors.append("adaptation_frequency cannot be negative")
        return errors


class ThinkingTokenUsageProfileValidator:
    """Validates token usage profiles."""

    @staticmethod
    def validate(profile: ThinkingTokenUsageProfile) -> list[str]:
        errors: list[str] = []
        if not profile.profile_name:
            errors.append("profile_name is required")
        if profile.total_tokens_requested < 0:
            errors.append("total_tokens_requested cannot be negative")
        if profile.total_tokens_used < 0:
            errors.append("total_tokens_used cannot be negative")
        if profile.total_tokens_saved < 0:
            errors.append("total_tokens_saved cannot be negative")
        if not (0.0 <= profile.average_efficiency <= 1.0):
            errors.append("average_efficiency must be between 0 and 1")
        return errors


class ThinkingControlProfileValidator:
    """Validates control profiles."""

    @staticmethod
    def validate(profile: ThinkingControlProfile) -> list[str]:
        errors: list[str] = []
        if not profile.profile_name:
            errors.append("profile_name is required")
        if profile.total_control_actions < 0:
            errors.append("total_control_actions cannot be negative")
        if profile.early_exit_actions < 0:
            errors.append("early_exit_actions cannot be negative")
        if profile.extension_actions < 0:
            errors.append("extension_actions cannot be negative")
        if profile.total_tokens_saved < 0:
            errors.append("total_tokens_saved cannot be negative")
        return errors


class ThinkingMetricsProfileValidator:
    """Validates metrics profiles."""

    @staticmethod
    def validate(profile: ThinkingMetricsProfile) -> list[str]:
        errors: list[str] = []
        if not profile.profile_name:
            errors.append("profile_name is required")
        if profile.total_metrics_collected < 0:
            errors.append("total_metrics_collected cannot be negative")
        if profile.total_collection_time_ms < 0:
            errors.append("total_collection_time_ms cannot be negative")
        if profile.average_collection_time_ms < 0:
            errors.append("average_collection_time_ms cannot be negative")
        if profile.metrics_per_second < 0:
            errors.append("metrics_per_second cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 11)
# ---------------------------------------------------------------------------


def create_thinking_budget_profile(
    session_id: str,
    profile_name: str,
    average_budget: float,
    peak_budget: int,
    min_budget: int,
    total_operations: int,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetProfile:
    """Create a thinking budget profile."""
    return ThinkingBudgetProfile(
        session_id=session_id,
        profile_name=profile_name,
        average_budget=average_budget,
        peak_budget=peak_budget,
        min_budget=min_budget,
        total_operations=total_operations,
        characteristics=characteristics or {},
    )


def create_thinking_early_exit_profile(
    session_id: str,
    profile_name: str,
    total_early_exits: int,
    total_tokens_saved: int,
    average_savings: float,
    exit_frequency: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitProfile:
    """Create an early exit profile."""
    return ThinkingEarlyExitProfile(
        session_id=session_id,
        profile_name=profile_name,
        total_early_exits=total_early_exits,
        total_tokens_saved=total_tokens_saved,
        average_savings=average_savings,
        exit_frequency=exit_frequency,
        characteristics=characteristics or {},
    )


def create_thinking_extension_profile(
    session_id: str,
    profile_name: str,
    total_extensions: int,
    total_extension_amount: int,
    average_extension: float,
    extension_frequency: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionProfile:
    """Create an extension profile."""
    return ThinkingExtensionProfile(
        session_id=session_id,
        profile_name=profile_name,
        total_extensions=total_extensions,
        total_extension_amount=total_extension_amount,
        average_extension=average_extension,
        extension_frequency=extension_frequency,
        characteristics=characteristics or {},
    )


def create_thinking_length_profile(
    session_id: str,
    profile_name: str,
    total_adaptations: int,
    total_tokens_adapted: int,
    average_adaptation: float,
    adaptation_frequency: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingLengthProfile:
    """Create a length profile."""
    return ThinkingLengthProfile(
        session_id=session_id,
        profile_name=profile_name,
        total_adaptations=total_adaptations,
        total_tokens_adapted=total_tokens_adapted,
        average_adaptation=average_adaptation,
        adaptation_frequency=adaptation_frequency,
        characteristics=characteristics or {},
    )


def create_thinking_token_usage_profile(
    session_id: str,
    profile_name: str,
    total_tokens_requested: int,
    total_tokens_used: int,
    total_tokens_saved: int,
    average_efficiency: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageProfile:
    """Create a token usage profile."""
    return ThinkingTokenUsageProfile(
        session_id=session_id,
        profile_name=profile_name,
        total_tokens_requested=total_tokens_requested,
        total_tokens_used=total_tokens_used,
        total_tokens_saved=total_tokens_saved,
        average_efficiency=average_efficiency,
        characteristics=characteristics or {},
    )


def create_thinking_control_profile(
    session_id: str,
    profile_name: str,
    total_control_actions: int,
    early_exit_actions: int,
    extension_actions: int,
    total_tokens_saved: int,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingControlProfile:
    """Create a control profile."""
    return ThinkingControlProfile(
        session_id=session_id,
        profile_name=profile_name,
        total_control_actions=total_control_actions,
        early_exit_actions=early_exit_actions,
        extension_actions=extension_actions,
        total_tokens_saved=total_tokens_saved,
        characteristics=characteristics or {},
    )


def create_thinking_metrics_profile(
    session_id: str,
    profile_name: str,
    total_metrics_collected: int,
    total_collection_time_ms: float,
    average_collection_time_ms: float,
    metrics_per_second: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsProfile:
    """Create a metrics profile."""
    return ThinkingMetricsProfile(
        session_id=session_id,
        profile_name=profile_name,
        total_metrics_collected=total_metrics_collected,
        total_collection_time_ms=total_collection_time_ms,
        average_collection_time_ms=average_collection_time_ms,
        metrics_per_second=metrics_per_second,
        characteristics=characteristics or {},
    )


def profile_thinking_budget(
    session_id: str,
    profile_name: str,
    average_budget: float,
    peak_budget: int,
    min_budget: int,
    total_operations: int,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetProfile:
    """Create a thinking budget profile via controller."""
    controller = ThinkingBudgetProfileController()
    return controller.create_profile(
        session_id, profile_name, average_budget, peak_budget, min_budget, total_operations, characteristics
    )


def profile_thinking_early_exit(
    session_id: str,
    profile_name: str,
    total_early_exits: int,
    total_tokens_saved: int,
    average_savings: float,
    exit_frequency: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitProfile:
    """Create an early exit profile via controller."""
    controller = ThinkingEarlyExitProfileController()
    return controller.create_profile(
        session_id, profile_name, total_early_exits, total_tokens_saved, average_savings, exit_frequency, characteristics
    )


def profile_thinking_extension(
    session_id: str,
    profile_name: str,
    total_extensions: int,
    total_extension_amount: int,
    average_extension: float,
    extension_frequency: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionProfile:
    """Create an extension profile via controller."""
    controller = ThinkingExtensionProfileController()
    return controller.create_profile(
        session_id, profile_name, total_extensions, total_extension_amount, average_extension, extension_frequency, characteristics
    )


def profile_thinking_length(
    session_id: str,
    profile_name: str,
    total_adaptations: int,
    total_tokens_adapted: int,
    average_adaptation: float,
    adaptation_frequency: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingLengthProfile:
    """Create a length profile via controller."""
    controller = ThinkingLengthProfileController()
    return controller.create_profile(
        session_id, profile_name, total_adaptations, total_tokens_adapted, average_adaptation, adaptation_frequency, characteristics
    )


def profile_thinking_token_usage(
    session_id: str,
    profile_name: str,
    total_tokens_requested: int,
    total_tokens_used: int,
    total_tokens_saved: int,
    average_efficiency: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageProfile:
    """Create a token usage profile via controller."""
    controller = ThinkingTokenUsageProfileController()
    return controller.create_profile(
        session_id, profile_name, total_tokens_requested, total_tokens_used, total_tokens_saved, average_efficiency, characteristics
    )


def profile_thinking_control(
    session_id: str,
    profile_name: str,
    total_control_actions: int,
    early_exit_actions: int,
    extension_actions: int,
    total_tokens_saved: int,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingControlProfile:
    """Create a control profile via controller."""
    controller = ThinkingControlProfileController()
    return controller.create_profile(
        session_id, profile_name, total_control_actions, early_exit_actions, extension_actions, total_tokens_saved, characteristics
    )


def profile_thinking_metrics(
    session_id: str,
    profile_name: str,
    total_metrics_collected: int,
    total_collection_time_ms: float,
    average_collection_time_ms: float,
    metrics_per_second: float,
    characteristics: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsProfile:
    """Create a metrics profile via controller."""
    controller = ThinkingMetricsProfileController()
    return controller.create_profile(
        session_id, profile_name, total_metrics_collected, total_collection_time_ms, average_collection_time_ms, metrics_per_second, characteristics
    )


def validate_thinking_budget_profile(
    profile: ThinkingBudgetProfile,
) -> list[str]:
    """Validate a thinking budget profile."""
    return ThinkingBudgetProfileValidator.validate(profile)


def validate_thinking_early_exit_profile(
    profile: ThinkingEarlyExitProfile,
) -> list[str]:
    """Validate an early exit profile."""
    return ThinkingEarlyExitProfileValidator.validate(profile)


def validate_thinking_extension_profile(
    profile: ThinkingExtensionProfile,
) -> list[str]:
    """Validate an extension profile."""
    return ThinkingExtensionProfileValidator.validate(profile)


def validate_thinking_length_profile(
    profile: ThinkingLengthProfile,
) -> list[str]:
    """Validate a length profile."""
    return ThinkingLengthProfileValidator.validate(profile)


def validate_thinking_token_usage_profile(
    profile: ThinkingTokenUsageProfile,
) -> list[str]:
    """Validate a token usage profile."""
    return ThinkingTokenUsageProfileValidator.validate(profile)


def validate_thinking_control_profile(
    profile: ThinkingControlProfile,
) -> list[str]:
    """Validate a control profile."""
    return ThinkingControlProfileValidator.validate(profile)


def validate_thinking_metrics_profile(
    profile: ThinkingMetricsProfile,
) -> list[str]:
    """Validate a metrics profile."""
    return ThinkingMetricsProfileValidator.validate(profile)


def compute_thinking_profile_summary(
    profiles: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking profiles."""
    if not profiles:
        return {"count": 0, "types": []}
    types = list(set(getattr(p, "profile_type", "unknown") for p in profiles))
    return {"count": len(profiles), "types": types}


def compute_thinking_average_profile_efficiency(
    profiles: list[Any],
) -> float:
    """Compute average efficiency across profiles."""
    if not profiles:
        return 0.0
    efficiencies = [
        getattr(p, "average_efficiency", getattr(p, "efficiency_score", 0.0)) for p in profiles
    ]
    if not efficiencies:
        return 0.0
    return round(sum(efficiencies) / len(efficiencies), 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 12)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetLogEntry:
    """A detailed log entry for thinking budget operations."""

    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_entry_type: str = "thinking_budget_log_entry"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation_name: str = ""
    budget_before: int = 0
    budget_after: int = 0
    tokens_delta: int = 0
    success: bool = True
    error_message: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "session_id": self.session_id,
            "log_entry_type": self.log_entry_type,
            "timestamp": self.timestamp,
            "operation_name": self.operation_name,
            "budget_before": self.budget_before,
            "budget_after": self.budget_after,
            "tokens_delta": self.tokens_delta,
            "success": self.success,
            "error_message": self.error_message,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetLogEntry":
        return cls(
            entry_id=data.get("entry_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_entry_type=data.get("log_entry_type", "thinking_budget_log_entry"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation_name=data.get("operation_name", ""),
            budget_before=data.get("budget_before", 0),
            budget_after=data.get("budget_after", 0),
            tokens_delta=data.get("tokens_delta", 0),
            success=data.get("success", True),
            error_message=data.get("error_message", ""),
            context=data.get("context", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetLogEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetLogEntry(op={self.operation_name}, delta={self.tokens_delta})"


@dataclass
class ThinkingEarlyExitLogEntry:
    """A detailed log entry for early exit operations."""

    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_entry_type: str = "early_exit_log_entry"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation_name: str = ""
    early_exits_before: int = 0
    early_exits_after: int = 0
    tokens_saved_delta: int = 0
    success: bool = True
    error_message: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "session_id": self.session_id,
            "log_entry_type": self.log_entry_type,
            "timestamp": self.timestamp,
            "operation_name": self.operation_name,
            "early_exits_before": self.early_exits_before,
            "early_exits_after": self.early_exits_after,
            "tokens_saved_delta": self.tokens_saved_delta,
            "success": self.success,
            "error_message": self.error_message,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitLogEntry":
        return cls(
            entry_id=data.get("entry_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_entry_type=data.get("log_entry_type", "early_exit_log_entry"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation_name=data.get("operation_name", ""),
            early_exits_before=data.get("early_exits_before", 0),
            early_exits_after=data.get("early_exits_after", 0),
            tokens_saved_delta=data.get("tokens_saved_delta", 0),
            success=data.get("success", True),
            error_message=data.get("error_message", ""),
            context=data.get("context", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitLogEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitLogEntry(op={self.operation_name}, saved_delta={self.tokens_saved_delta})"


@dataclass
class ThinkingExtensionLogEntry:
    """A detailed log entry for extension operations."""

    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_entry_type: str = "extension_log_entry"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation_name: str = ""
    extensions_before: int = 0
    extensions_after: int = 0
    extension_amount_delta: int = 0
    success: bool = True
    error_message: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "session_id": self.session_id,
            "log_entry_type": self.log_entry_type,
            "timestamp": self.timestamp,
            "operation_name": self.operation_name,
            "extensions_before": self.extensions_before,
            "extensions_after": self.extensions_after,
            "extension_amount_delta": self.extension_amount_delta,
            "success": self.success,
            "error_message": self.error_message,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionLogEntry":
        return cls(
            entry_id=data.get("entry_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_entry_type=data.get("log_entry_type", "extension_log_entry"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation_name=data.get("operation_name", ""),
            extensions_before=data.get("extensions_before", 0),
            extensions_after=data.get("extensions_after", 0),
            extension_amount_delta=data.get("extension_amount_delta", 0),
            success=data.get("success", True),
            error_message=data.get("error_message", ""),
            context=data.get("context", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionLogEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionLogEntry(op={self.operation_name}, amount_delta={self.extension_amount_delta})"


@dataclass
class ThinkingLengthLogEntry:
    """A detailed log entry for length adaptation operations."""

    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_entry_type: str = "length_log_entry"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation_name: str = ""
    length_before: int = 0
    length_after: int = 0
    tokens_adapted_delta: int = 0
    success: bool = True
    error_message: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "session_id": self.session_id,
            "log_entry_type": self.log_entry_type,
            "timestamp": self.timestamp,
            "operation_name": self.operation_name,
            "length_before": self.length_before,
            "length_after": self.length_after,
            "tokens_adapted_delta": self.tokens_adapted_delta,
            "success": self.success,
            "error_message": self.error_message,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthLogEntry":
        return cls(
            entry_id=data.get("entry_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_entry_type=data.get("log_entry_type", "length_log_entry"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation_name=data.get("operation_name", ""),
            length_before=data.get("length_before", 0),
            length_after=data.get("length_after", 0),
            tokens_adapted_delta=data.get("tokens_adapted_delta", 0),
            success=data.get("success", True),
            error_message=data.get("error_message", ""),
            context=data.get("context", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthLogEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"ThinkingLengthLogEntry(op={self.operation_name}, adapted_delta={self.tokens_adapted_delta})"


@dataclass
class ThinkingTokenUsageLogEntry:
    """A detailed log entry for token usage operations."""

    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_entry_type: str = "token_usage_log_entry"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation_name: str = ""
    tokens_before: int = 0
    tokens_after: int = 0
    tokens_used_delta: int = 0
    success: bool = True
    error_message: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "session_id": self.session_id,
            "log_entry_type": self.log_entry_type,
            "timestamp": self.timestamp,
            "operation_name": self.operation_name,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_used_delta": self.tokens_used_delta,
            "success": self.success,
            "error_message": self.error_message,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageLogEntry":
        return cls(
            entry_id=data.get("entry_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_entry_type=data.get("log_entry_type", "token_usage_log_entry"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation_name=data.get("operation_name", ""),
            tokens_before=data.get("tokens_before", 0),
            tokens_after=data.get("tokens_after", 0),
            tokens_used_delta=data.get("tokens_used_delta", 0),
            success=data.get("success", True),
            error_message=data.get("error_message", ""),
            context=data.get("context", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageLogEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageLogEntry(op={self.operation_name}, used_delta={self.tokens_used_delta})"


@dataclass
class ThinkingControlLogEntry:
    """A detailed log entry for control operations."""

    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_entry_type: str = "control_log_entry"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation_name: str = ""
    actions_before: int = 0
    actions_after: int = 0
    actions_delta: int = 0
    success: bool = True
    error_message: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "session_id": self.session_id,
            "log_entry_type": self.log_entry_type,
            "timestamp": self.timestamp,
            "operation_name": self.operation_name,
            "actions_before": self.actions_before,
            "actions_after": self.actions_after,
            "actions_delta": self.actions_delta,
            "success": self.success,
            "error_message": self.error_message,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlLogEntry":
        return cls(
            entry_id=data.get("entry_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_entry_type=data.get("log_entry_type", "control_log_entry"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation_name=data.get("operation_name", ""),
            actions_before=data.get("actions_before", 0),
            actions_after=data.get("actions_after", 0),
            actions_delta=data.get("actions_delta", 0),
            success=data.get("success", True),
            error_message=data.get("error_message", ""),
            context=data.get("context", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlLogEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"ThinkingControlLogEntry(op={self.operation_name}, actions_delta={self.actions_delta})"


@dataclass
class ThinkingMetricsLogEntry:
    """A detailed log entry for metrics operations."""

    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    log_entry_type: str = "metrics_log_entry"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    operation_name: str = ""
    metrics_before: int = 0
    metrics_after: int = 0
    metrics_delta: int = 0
    success: bool = True
    error_message: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "session_id": self.session_id,
            "log_entry_type": self.log_entry_type,
            "timestamp": self.timestamp,
            "operation_name": self.operation_name,
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
            "metrics_delta": self.metrics_delta,
            "success": self.success,
            "error_message": self.error_message,
            "context": self.context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsLogEntry":
        return cls(
            entry_id=data.get("entry_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            log_entry_type=data.get("log_entry_type", "metrics_log_entry"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            operation_name=data.get("operation_name", ""),
            metrics_before=data.get("metrics_before", 0),
            metrics_after=data.get("metrics_after", 0),
            metrics_delta=data.get("metrics_delta", 0),
            success=data.get("success", True),
            error_message=data.get("error_message", ""),
            context=data.get("context", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsLogEntry):
            return NotImplemented
        return self.entry_id == other.entry_id

    def __hash__(self) -> int:
        return hash(self.entry_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsLogEntry(op={self.operation_name}, metrics_delta={self.metrics_delta})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 12)
# ---------------------------------------------------------------------------


class ThinkingBudgetLogEntryStrategy:
    """Strategy for creating thinking budget log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_log_entry"

    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        budget_before: int,
        budget_after: int,
        tokens_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetLogEntry:
        """Create a thinking budget log entry."""
        return ThinkingBudgetLogEntry(
            session_id=session_id,
            log_entry_type="thinking_budget_log_entry",
            operation_name=operation_name,
            budget_before=budget_before,
            budget_after=budget_after,
            tokens_delta=tokens_delta,
            success=success,
            error_message=error_message,
            context=context or {},
        )


class ThinkingEarlyExitLogEntryStrategy:
    """Strategy for creating early exit log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_log_entry"

    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        early_exits_before: int,
        early_exits_after: int,
        tokens_saved_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitLogEntry:
        """Create an early exit log entry."""
        return ThinkingEarlyExitLogEntry(
            session_id=session_id,
            log_entry_type="early_exit_log_entry",
            operation_name=operation_name,
            early_exits_before=early_exits_before,
            early_exits_after=early_exits_after,
            tokens_saved_delta=tokens_saved_delta,
            success=success,
            error_message=error_message,
            context=context or {},
        )


class ThinkingExtensionLogEntryStrategy:
    """Strategy for creating extension log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_log_entry"

    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        extensions_before: int,
        extensions_after: int,
        extension_amount_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionLogEntry:
        """Create an extension log entry."""
        return ThinkingExtensionLogEntry(
            session_id=session_id,
            log_entry_type="extension_log_entry",
            operation_name=operation_name,
            extensions_before=extensions_before,
            extensions_after=extensions_after,
            extension_amount_delta=extension_amount_delta,
            success=success,
            error_message=error_message,
            context=context or {},
        )


class ThinkingLengthLogEntryStrategy:
    """Strategy for creating length log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_log_entry"

    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        length_before: int,
        length_after: int,
        tokens_adapted_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthLogEntry:
        """Create a length log entry."""
        return ThinkingLengthLogEntry(
            session_id=session_id,
            log_entry_type="length_log_entry",
            operation_name=operation_name,
            length_before=length_before,
            length_after=length_after,
            tokens_adapted_delta=tokens_adapted_delta,
            success=success,
            error_message=error_message,
            context=context or {},
        )


class ThinkingTokenUsageLogEntryStrategy:
    """Strategy for creating token usage log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_log_entry"

    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        tokens_before: int,
        tokens_after: int,
        tokens_used_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageLogEntry:
        """Create a token usage log entry."""
        return ThinkingTokenUsageLogEntry(
            session_id=session_id,
            log_entry_type="token_usage_log_entry",
            operation_name=operation_name,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_used_delta=tokens_used_delta,
            success=success,
            error_message=error_message,
            context=context or {},
        )


class ThinkingControlLogEntryStrategy:
    """Strategy for creating control log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_log_entry"

    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        actions_before: int,
        actions_after: int,
        actions_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlLogEntry:
        """Create a control log entry."""
        return ThinkingControlLogEntry(
            session_id=session_id,
            log_entry_type="control_log_entry",
            operation_name=operation_name,
            actions_before=actions_before,
            actions_after=actions_after,
            actions_delta=actions_delta,
            success=success,
            error_message=error_message,
            context=context or {},
        )


class ThinkingMetricsLogEntryStrategy:
    """Strategy for creating metrics log entries."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_log_entry"

    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        metrics_before: int,
        metrics_after: int,
        metrics_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsLogEntry:
        """Create a metrics log entry."""
        return ThinkingMetricsLogEntry(
            session_id=session_id,
            log_entry_type="metrics_log_entry",
            operation_name=operation_name,
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            metrics_delta=metrics_delta,
            success=success,
            error_message=error_message,
            context=context or {},
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 12)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetLogEntryController:
    """Controls thinking budget log entry creation."""

    _instance: Optional["ThinkingBudgetLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetLogEntryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetLogEntryStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        budget_before: int,
        budget_after: int,
        tokens_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetLogEntry:
        """Create a thinking budget log entry."""
        self._entry_count += 1
        return self.strategy.create_entry(
            session_id, operation_name, budget_before, budget_after, tokens_delta, success, error_message, context
        )

    def entry_count(self) -> int:
        return self._entry_count


    _instance: Optional["ThinkingEarlyExitLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitLogEntryController:
    """Controls early exit log entry creation."""

    _instance: Optional["ThinkingEarlyExitLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitLogEntryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitLogEntryStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        early_exits_before: int,
        early_exits_after: int,
        tokens_saved_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitLogEntry:
        """Create an early exit log entry."""
        self._entry_count += 1
        return self.strategy.create_entry(
            session_id, operation_name, early_exits_before, early_exits_after, tokens_saved_delta, success, error_message, context
        )

    def entry_count(self) -> int:
        return self._entry_count


    _instance: Optional["ThinkingExtensionLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionLogEntryController:
    """Controls extension log entry creation."""

    _instance: Optional["ThinkingExtensionLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionLogEntryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionLogEntryStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        extensions_before: int,
        extensions_after: int,
        extension_amount_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionLogEntry:
        """Create an extension log entry."""
        self._entry_count += 1
        return self.strategy.create_entry(
            session_id, operation_name, extensions_before, extensions_after, extension_amount_delta, success, error_message, context
        )

    def entry_count(self) -> int:
        return self._entry_count


    _instance: Optional["ThinkingLengthLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthLogEntryController:
    """Controls length log entry creation."""

    _instance: Optional["ThinkingLengthLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthLogEntryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthLogEntryStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        length_before: int,
        length_after: int,
        tokens_adapted_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthLogEntry:
        """Create a length log entry."""
        self._entry_count += 1
        return self.strategy.create_entry(
            session_id, operation_name, length_before, length_after, tokens_adapted_delta, success, error_message, context
        )

    def entry_count(self) -> int:
        return self._entry_count


    _instance: Optional["ThinkingTokenUsageLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageLogEntryController:
    """Controls token usage log entry creation."""

    _instance: Optional["ThinkingTokenUsageLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageLogEntryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageLogEntryStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        tokens_before: int,
        tokens_after: int,
        tokens_used_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageLogEntry:
        """Create a token usage log entry."""
        self._entry_count += 1
        return self.strategy.create_entry(
            session_id, operation_name, tokens_before, tokens_after, tokens_used_delta, success, error_message, context
        )

    def entry_count(self) -> int:
        return self._entry_count


    _instance: Optional["ThinkingControlLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlLogEntryController:
    """Controls control log entry creation."""

    _instance: Optional["ThinkingControlLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlLogEntryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlLogEntryStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        actions_before: int,
        actions_after: int,
        actions_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlLogEntry:
        """Create a control log entry."""
        self._entry_count += 1
        return self.strategy.create_entry(
            session_id, operation_name, actions_before, actions_after, actions_delta, success, error_message, context
        )

    def entry_count(self) -> int:
        return self._entry_count


    _instance: Optional["ThinkingMetricsLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsLogEntryController:
    """Controls metrics log entry creation."""

    _instance: Optional["ThinkingMetricsLogEntry"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsLogEntry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsLogEntryStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsLogEntryStrategy()
        self._entry_count = 0

        self._initialized = True
    def create_entry(
        self,
        session_id: str,
        operation_name: str,
        metrics_before: int,
        metrics_after: int,
        metrics_delta: int,
        success: bool = True,
        error_message: str = "",
        context: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsLogEntry:
        """Create a metrics log entry."""
        self._entry_count += 1
        return self.strategy.create_entry(
            session_id, operation_name, metrics_before, metrics_after, metrics_delta, success, error_message, context
        )

    def entry_count(self) -> int:
        return self._entry_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 12)
# ---------------------------------------------------------------------------


class ThinkingBudgetLogEntryValidator:
    """Validates thinking budget log entries."""

    @staticmethod
    def validate(entry: ThinkingBudgetLogEntry) -> list[str]:
        errors: list[str] = []
        if not entry.operation_name:
            errors.append("operation_name is required")
        if entry.budget_before < 0:
            errors.append("budget_before cannot be negative")
        if entry.budget_after < 0:
            errors.append("budget_after cannot be negative")
        return errors


class ThinkingEarlyExitLogEntryValidator:
    """Validates early exit log entries."""

    @staticmethod
    def validate(entry: ThinkingEarlyExitLogEntry) -> list[str]:
        errors: list[str] = []
        if not entry.operation_name:
            errors.append("operation_name is required")
        if entry.early_exits_before < 0:
            errors.append("early_exits_before cannot be negative")
        if entry.early_exits_after < 0:
            errors.append("early_exits_after cannot be negative")
        if entry.tokens_saved_delta < 0:
            errors.append("tokens_saved_delta cannot be negative")
        return errors


class ThinkingExtensionLogEntryValidator:
    """Validates extension log entries."""

    @staticmethod
    def validate(entry: ThinkingExtensionLogEntry) -> list[str]:
        errors: list[str] = []
        if not entry.operation_name:
            errors.append("operation_name is required")
        if entry.extensions_before < 0:
            errors.append("extensions_before cannot be negative")
        if entry.extensions_after < 0:
            errors.append("extensions_after cannot be negative")
        if entry.extension_amount_delta < 0:
            errors.append("extension_amount_delta cannot be negative")
        return errors


class ThinkingLengthLogEntryValidator:
    """Validates length log entries."""

    @staticmethod
    def validate(entry: ThinkingLengthLogEntry) -> list[str]:
        errors: list[str] = []
        if not entry.operation_name:
            errors.append("operation_name is required")
        if entry.length_before < 0:
            errors.append("length_before cannot be negative")
        if entry.length_after < 0:
            errors.append("length_after cannot be negative")
        if entry.tokens_adapted_delta < 0:
            errors.append("tokens_adapted_delta cannot be negative")
        return errors


class ThinkingTokenUsageLogEntryValidator:
    """Validates token usage log entries."""

    @staticmethod
    def validate(entry: ThinkingTokenUsageLogEntry) -> list[str]:
        errors: list[str] = []
        if not entry.operation_name:
            errors.append("operation_name is required")
        if entry.tokens_before < 0:
            errors.append("tokens_before cannot be negative")
        if entry.tokens_after < 0:
            errors.append("tokens_after cannot be negative")
        return errors


class ThinkingControlLogEntryValidator:
    """Validates control log entries."""

    @staticmethod
    def validate(entry: ThinkingControlLogEntry) -> list[str]:
        errors: list[str] = []
        if not entry.operation_name:
            errors.append("operation_name is required")
        if entry.actions_before < 0:
            errors.append("actions_before cannot be negative")
        if entry.actions_after < 0:
            errors.append("actions_after cannot be negative")
        return errors


class ThinkingMetricsLogEntryValidator:
    """Validates metrics log entries."""

    @staticmethod
    def validate(entry: ThinkingMetricsLogEntry) -> list[str]:
        errors: list[str] = []
        if not entry.operation_name:
            errors.append("operation_name is required")
        if entry.metrics_before < 0:
            errors.append("metrics_before cannot be negative")
        if entry.metrics_after < 0:
            errors.append("metrics_after cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 12)
# ---------------------------------------------------------------------------


def create_thinking_budget_log_entry(
    session_id: str,
    operation_name: str,
    budget_before: int,
    budget_after: int,
    tokens_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetLogEntry:
    """Create a thinking budget log entry."""
    return ThinkingBudgetLogEntry(
        session_id=session_id,
        operation_name=operation_name,
        budget_before=budget_before,
        budget_after=budget_after,
        tokens_delta=tokens_delta,
        success=success,
        error_message=error_message,
        context=context or {},
    )


def create_thinking_early_exit_log_entry(
    session_id: str,
    operation_name: str,
    early_exits_before: int,
    early_exits_after: int,
    tokens_saved_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitLogEntry:
    """Create an early exit log entry."""
    return ThinkingEarlyExitLogEntry(
        session_id=session_id,
        operation_name=operation_name,
        early_exits_before=early_exits_before,
        early_exits_after=early_exits_after,
        tokens_saved_delta=tokens_saved_delta,
        success=success,
        error_message=error_message,
        context=context or {},
    )


def create_thinking_extension_log_entry(
    session_id: str,
    operation_name: str,
    extensions_before: int,
    extensions_after: int,
    extension_amount_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionLogEntry:
    """Create an extension log entry."""
    return ThinkingExtensionLogEntry(
        session_id=session_id,
        operation_name=operation_name,
        extensions_before=extensions_before,
        extensions_after=extensions_after,
        extension_amount_delta=extension_amount_delta,
        success=success,
        error_message=error_message,
        context=context or {},
    )


def create_thinking_length_log_entry(
    session_id: str,
    operation_name: str,
    length_before: int,
    length_after: int,
    tokens_adapted_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingLengthLogEntry:
    """Create a length log entry."""
    return ThinkingLengthLogEntry(
        session_id=session_id,
        operation_name=operation_name,
        length_before=length_before,
        length_after=length_after,
        tokens_adapted_delta=tokens_adapted_delta,
        success=success,
        error_message=error_message,
        context=context or {},
    )


def create_thinking_token_usage_log_entry(
    session_id: str,
    operation_name: str,
    tokens_before: int,
    tokens_after: int,
    tokens_used_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageLogEntry:
    """Create a token usage log entry."""
    return ThinkingTokenUsageLogEntry(
        session_id=session_id,
        operation_name=operation_name,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_used_delta=tokens_used_delta,
        success=success,
        error_message=error_message,
        context=context or {},
    )


def create_thinking_control_log_entry(
    session_id: str,
    operation_name: str,
    actions_before: int,
    actions_after: int,
    actions_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingControlLogEntry:
    """Create a control log entry."""
    return ThinkingControlLogEntry(
        session_id=session_id,
        operation_name=operation_name,
        actions_before=actions_before,
        actions_after=actions_after,
        actions_delta=actions_delta,
        success=success,
        error_message=error_message,
        context=context or {},
    )


def create_thinking_metrics_log_entry(
    session_id: str,
    operation_name: str,
    metrics_before: int,
    metrics_after: int,
    metrics_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsLogEntry:
    """Create a metrics log entry."""
    return ThinkingMetricsLogEntry(
        session_id=session_id,
        operation_name=operation_name,
        metrics_before=metrics_before,
        metrics_after=metrics_after,
        metrics_delta=metrics_delta,
        success=success,
        error_message=error_message,
        context=context or {},
    )


def log_entry_thinking_budget(
    session_id: str,
    operation_name: str,
    budget_before: int,
    budget_after: int,
    tokens_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetLogEntry:
    """Create a thinking budget log entry via controller."""
    controller = ThinkingBudgetLogEntryController()
    return controller.create_entry(
        session_id, operation_name, budget_before, budget_after, tokens_delta, success, error_message, context
    )


def log_entry_thinking_early_exit(
    session_id: str,
    operation_name: str,
    early_exits_before: int,
    early_exits_after: int,
    tokens_saved_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitLogEntry:
    """Create an early exit log entry via controller."""
    controller = ThinkingEarlyExitLogEntryController()
    return controller.create_entry(
        session_id, operation_name, early_exits_before, early_exits_after, tokens_saved_delta, success, error_message, context
    )


def log_entry_thinking_extension(
    session_id: str,
    operation_name: str,
    extensions_before: int,
    extensions_after: int,
    extension_amount_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionLogEntry:
    """Create an extension log entry via controller."""
    controller = ThinkingExtensionLogEntryController()
    return controller.create_entry(
        session_id, operation_name, extensions_before, extensions_after, extension_amount_delta, success, error_message, context
    )


def log_entry_thinking_length(
    session_id: str,
    operation_name: str,
    length_before: int,
    length_after: int,
    tokens_adapted_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingLengthLogEntry:
    """Create a length log entry via controller."""
    controller = ThinkingLengthLogEntryController()
    return controller.create_entry(
        session_id, operation_name, length_before, length_after, tokens_adapted_delta, success, error_message, context
    )


def log_entry_thinking_token_usage(
    session_id: str,
    operation_name: str,
    tokens_before: int,
    tokens_after: int,
    tokens_used_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageLogEntry:
    """Create a token usage log entry via controller."""
    controller = ThinkingTokenUsageLogEntryController()
    return controller.create_entry(
        session_id, operation_name, tokens_before, tokens_after, tokens_used_delta, success, error_message, context
    )


def log_entry_thinking_control(
    session_id: str,
    operation_name: str,
    actions_before: int,
    actions_after: int,
    actions_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingControlLogEntry:
    """Create a control log entry via controller."""
    controller = ThinkingControlLogEntryController()
    return controller.create_entry(
        session_id, operation_name, actions_before, actions_after, actions_delta, success, error_message, context
    )


def log_entry_thinking_metrics(
    session_id: str,
    operation_name: str,
    metrics_before: int,
    metrics_after: int,
    metrics_delta: int,
    success: bool = True,
    error_message: str = "",
    context: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsLogEntry:
    """Create a metrics log entry via controller."""
    controller = ThinkingMetricsLogEntryController()
    return controller.create_entry(
        session_id, operation_name, metrics_before, metrics_after, metrics_delta, success, error_message, context
    )


def validate_thinking_budget_log_entry(
    entry: ThinkingBudgetLogEntry,
) -> list[str]:
    """Validate a thinking budget log entry."""
    return ThinkingBudgetLogEntryValidator.validate(entry)


def validate_thinking_early_exit_log_entry(
    entry: ThinkingEarlyExitLogEntry,
) -> list[str]:
    """Validate an early exit log entry."""
    return ThinkingEarlyExitLogEntryValidator.validate(entry)


def validate_thinking_extension_log_entry(
    entry: ThinkingExtensionLogEntry,
) -> list[str]:
    """Validate an extension log entry."""
    return ThinkingExtensionLogEntryValidator.validate(entry)


def validate_thinking_length_log_entry(
    entry: ThinkingLengthLogEntry,
) -> list[str]:
    """Validate a length log entry."""
    return ThinkingLengthLogEntryValidator.validate(entry)


def validate_thinking_token_usage_log_entry(
    entry: ThinkingTokenUsageLogEntry,
) -> list[str]:
    """Validate a token usage log entry."""
    return ThinkingTokenUsageLogEntryValidator.validate(entry)


def validate_thinking_control_log_entry(
    entry: ThinkingControlLogEntry,
) -> list[str]:
    """Validate a control log entry."""
    return ThinkingControlLogEntryValidator.validate(entry)


def validate_thinking_metrics_log_entry(
    entry: ThinkingMetricsLogEntry,
) -> list[str]:
    """Validate a metrics log entry."""
    return ThinkingMetricsLogEntryValidator.validate(entry)


def compute_thinking_log_entry_summary(
    entries: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking log entries."""
    if not entries:
        return {"count": 0, "success_count": 0}
    success_count = sum(1 for e in entries if getattr(e, "success", False))
    return {"count": len(entries), "success_count": success_count}


def compute_thinking_total_tokens_delta(
    entries: list[Any],
) -> int:
    """Compute total tokens delta across all log entries."""
    if not entries:
        return 0
    return sum(
        getattr(e, "tokens_delta", 0)
        + getattr(e, "tokens_saved_delta", 0)
        + getattr(e, "extension_amount_delta", 0)
        + getattr(e, "tokens_adapted_delta", 0)
        + getattr(e, "tokens_used_delta", 0)
        + getattr(e, "actions_delta", 0)
        + getattr(e, "metrics_delta", 0)
        for e in entries
    )


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Expanded data structures (batch 13)
# ---------------------------------------------------------------------------


@dataclass
class ThinkingBudgetMetricRecord:
    """A metric record for thinking budget tracking."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "thinking_budget_metric_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    value: float = 0.0
    threshold: float = 0.0
    exceeded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "value": self.value,
            "threshold": self.threshold,
            "exceeded": self.exceeded,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingBudgetMetricRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "thinking_budget_metric_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            value=data.get("value", 0.0),
            threshold=data.get("threshold", 0.0),
            exceeded=data.get("exceeded", False),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingBudgetMetricRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingBudgetMetricRecord(name={self.metric_name}, value={self.value})"


@dataclass
class ThinkingEarlyExitMetricRecord:
    """A metric record for early exit tracking."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "early_exit_metric_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    value: float = 0.0
    threshold: float = 0.0
    exceeded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "value": self.value,
            "threshold": self.threshold,
            "exceeded": self.exceeded,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingEarlyExitMetricRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "early_exit_metric_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            value=data.get("value", 0.0),
            threshold=data.get("threshold", 0.0),
            exceeded=data.get("exceeded", False),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingEarlyExitMetricRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingEarlyExitMetricRecord(name={self.metric_name}, value={self.value})"


@dataclass
class ThinkingExtensionMetricRecord:
    """A metric record for extension tracking."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "extension_metric_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    value: float = 0.0
    threshold: float = 0.0
    exceeded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "value": self.value,
            "threshold": self.threshold,
            "exceeded": self.exceeded,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingExtensionMetricRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "extension_metric_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            value=data.get("value", 0.0),
            threshold=data.get("threshold", 0.0),
            exceeded=data.get("exceeded", False),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingExtensionMetricRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingExtensionMetricRecord(name={self.metric_name}, value={self.value})"


@dataclass
class ThinkingLengthMetricRecord:
    """A metric record for length adaptation tracking."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "length_metric_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    value: float = 0.0
    threshold: float = 0.0
    exceeded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "value": self.value,
            "threshold": self.threshold,
            "exceeded": self.exceeded,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingLengthMetricRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "length_metric_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            value=data.get("value", 0.0),
            threshold=data.get("threshold", 0.0),
            exceeded=data.get("exceeded", False),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingLengthMetricRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingLengthMetricRecord(name={self.metric_name}, value={self.value})"


@dataclass
class ThinkingTokenUsageMetricRecord:
    """A metric record for token usage tracking."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "token_usage_metric_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    value: float = 0.0
    threshold: float = 0.0
    exceeded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "value": self.value,
            "threshold": self.threshold,
            "exceeded": self.exceeded,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingTokenUsageMetricRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "token_usage_metric_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            value=data.get("value", 0.0),
            threshold=data.get("threshold", 0.0),
            exceeded=data.get("exceeded", False),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingTokenUsageMetricRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingTokenUsageMetricRecord(name={self.metric_name}, value={self.value})"


@dataclass
class ThinkingControlMetricRecord:
    """A metric record for control tracking."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "control_metric_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    value: float = 0.0
    threshold: float = 0.0
    exceeded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "value": self.value,
            "threshold": self.threshold,
            "exceeded": self.exceeded,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingControlMetricRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "control_metric_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            value=data.get("value", 0.0),
            threshold=data.get("threshold", 0.0),
            exceeded=data.get("exceeded", False),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingControlMetricRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingControlMetricRecord(name={self.metric_name}, value={self.value})"


@dataclass
class ThinkingMetricsMetricRecord:
    """A metric record for metrics tracking."""

    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    metric_type: str = "metrics_metric_record"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metric_name: str = ""
    value: float = 0.0
    threshold: float = 0.0
    exceeded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "metric_type": self.metric_type,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "value": self.value,
            "threshold": self.threshold,
            "exceeded": self.exceeded,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThinkingMetricsMetricRecord":
        return cls(
            record_id=data.get("record_id", uuid.uuid4().hex[:16]),
            session_id=data.get("session_id", ""),
            metric_type=data.get("metric_type", "metrics_metric_record"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            metric_name=data.get("metric_name", ""),
            value=data.get("value", 0.0),
            threshold=data.get("threshold", 0.0),
            exceeded=data.get("exceeded", False),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThinkingMetricsMetricRecord):
            return NotImplemented
        return self.record_id == other.record_id

    def __hash__(self) -> int:
        return hash(self.record_id)

    def __str__(self) -> str:
        return f"ThinkingMetricsMetricRecord(name={self.metric_name}, value={self.value})"


# ---------------------------------------------------------------------------
# Expanded strategies (batch 13)
# ---------------------------------------------------------------------------


class ThinkingBudgetMetricRecordStrategy:
    """Strategy for creating thinking budget metric records."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "thinking_budget_metric_record"

    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetMetricRecord:
        """Create a thinking budget metric record."""
        return ThinkingBudgetMetricRecord(
            session_id=session_id,
            metric_type="thinking_budget_metric_record",
            metric_name=metric_name,
            value=value,
            threshold=threshold,
            exceeded=exceeded,
            metadata=metadata or {},
        )


class ThinkingEarlyExitMetricRecordStrategy:
    """Strategy for creating early exit metric records."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "early_exit_metric_record"

    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitMetricRecord:
        """Create an early exit metric record."""
        return ThinkingEarlyExitMetricRecord(
            session_id=session_id,
            metric_type="early_exit_metric_record",
            metric_name=metric_name,
            value=value,
            threshold=threshold,
            exceeded=exceeded,
            metadata=metadata or {},
        )


class ThinkingExtensionMetricRecordStrategy:
    """Strategy for creating extension metric records."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "extension_metric_record"

    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionMetricRecord:
        """Create an extension metric record."""
        return ThinkingExtensionMetricRecord(
            session_id=session_id,
            metric_type="extension_metric_record",
            metric_name=metric_name,
            value=value,
            threshold=threshold,
            exceeded=exceeded,
            metadata=metadata or {},
        )


class ThinkingLengthMetricRecordStrategy:
    """Strategy for creating length metric records."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "length_metric_record"

    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthMetricRecord:
        """Create a length metric record."""
        return ThinkingLengthMetricRecord(
            session_id=session_id,
            metric_type="length_metric_record",
            metric_name=metric_name,
            value=value,
            threshold=threshold,
            exceeded=exceeded,
            metadata=metadata or {},
        )


class ThinkingTokenUsageMetricRecordStrategy:
    """Strategy for creating token usage metric records."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "token_usage_metric_record"

    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageMetricRecord:
        """Create a token usage metric record."""
        return ThinkingTokenUsageMetricRecord(
            session_id=session_id,
            metric_type="token_usage_metric_record",
            metric_name=metric_name,
            value=value,
            threshold=threshold,
            exceeded=exceeded,
            metadata=metadata or {},
        )


class ThinkingControlMetricRecordStrategy:
    """Strategy for creating control metric records."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "control_metric_record"

    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlMetricRecord:
        """Create a control metric record."""
        return ThinkingControlMetricRecord(
            session_id=session_id,
            metric_type="control_metric_record",
            metric_name=metric_name,
            value=value,
            threshold=threshold,
            exceeded=exceeded,
            metadata=metadata or {},
        )


class ThinkingMetricsMetricRecordStrategy:
    """Strategy for creating metrics metric records."""

    strategy_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    name: str = "metrics_metric_record"

    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsMetricRecord:
        """Create a metrics metric record."""
        return ThinkingMetricsMetricRecord(
            session_id=session_id,
            metric_type="metrics_metric_record",
            metric_name=metric_name,
            value=value,
            threshold=threshold,
            exceeded=exceeded,
            metadata=metadata or {},
        )


# ---------------------------------------------------------------------------
# Expanded controllers (batch 13)
# ---------------------------------------------------------------------------


    _instance: Optional["ThinkingBudgetMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingBudgetMetricRecordController:
    """Controls thinking budget metric record creation."""

    _instance: Optional["ThinkingBudgetMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingBudgetMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingBudgetMetricRecordStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingBudgetMetricRecordStrategy()
        self._record_count = 0

        self._initialized = True
    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingBudgetMetricRecord:
        """Create a thinking budget metric record."""
        self._record_count += 1
        return self.strategy.create_record(
            session_id, metric_name, value, threshold, exceeded, metadata
        )

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingEarlyExitMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingEarlyExitMetricRecordController:
    """Controls early exit metric record creation."""

    _instance: Optional["ThinkingEarlyExitMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingEarlyExitMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingEarlyExitMetricRecordStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingEarlyExitMetricRecordStrategy()
        self._record_count = 0

        self._initialized = True
    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingEarlyExitMetricRecord:
        """Create an early exit metric record."""
        self._record_count += 1
        return self.strategy.create_record(
            session_id, metric_name, value, threshold, exceeded, metadata
        )

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingExtensionMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingExtensionMetricRecordController:
    """Controls extension metric record creation."""

    _instance: Optional["ThinkingExtensionMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingExtensionMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingExtensionMetricRecordStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingExtensionMetricRecordStrategy()
        self._record_count = 0

        self._initialized = True
    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingExtensionMetricRecord:
        """Create an extension metric record."""
        self._record_count += 1
        return self.strategy.create_record(
            session_id, metric_name, value, threshold, exceeded, metadata
        )

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingLengthMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingLengthMetricRecordController:
    """Controls length metric record creation."""

    _instance: Optional["ThinkingLengthMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingLengthMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingLengthMetricRecordStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingLengthMetricRecordStrategy()
        self._record_count = 0

        self._initialized = True
    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingLengthMetricRecord:
        """Create a length metric record."""
        self._record_count += 1
        return self.strategy.create_record(
            session_id, metric_name, value, threshold, exceeded, metadata
        )

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingTokenUsageMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingTokenUsageMetricRecordController:
    """Controls token usage metric record creation."""

    _instance: Optional["ThinkingTokenUsageMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingTokenUsageMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingTokenUsageMetricRecordStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingTokenUsageMetricRecordStrategy()
        self._record_count = 0

        self._initialized = True
    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingTokenUsageMetricRecord:
        """Create a token usage metric record."""
        self._record_count += 1
        return self.strategy.create_record(
            session_id, metric_name, value, threshold, exceeded, metadata
        )

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingControlMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingControlMetricRecordController:
    """Controls control metric record creation."""

    _instance: Optional["ThinkingControlMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingControlMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingControlMetricRecordStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingControlMetricRecordStrategy()
        self._record_count = 0

        self._initialized = True
    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingControlMetricRecord:
        """Create a control metric record."""
        self._record_count += 1
        return self.strategy.create_record(
            session_id, metric_name, value, threshold, exceeded, metadata
        )

    def record_count(self) -> int:
        return self._record_count


    _instance: Optional["ThinkingMetricsMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

class ThinkingMetricsMetricRecordController:
    """Controls metrics metric record creation."""

    _instance: Optional["ThinkingMetricsMetricRecord"] = None

    def __new__(cls, *args, **kwargs) -> "ThinkingMetricsMetricRecord":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        strategy: Optional[ThinkingMetricsMetricRecordStrategy] = None,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.strategy = strategy or ThinkingMetricsMetricRecordStrategy()
        self._record_count = 0

        self._initialized = True
    def create_record(
        self,
        session_id: str,
        metric_name: str,
        value: float,
        threshold: float,
        exceeded: bool,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingMetricsMetricRecord:
        """Create a metrics metric record."""
        self._record_count += 1
        return self.strategy.create_record(
            session_id, metric_name, value, threshold, exceeded, metadata
        )

    def record_count(self) -> int:
        return self._record_count


# ---------------------------------------------------------------------------
# Expanded validators (batch 13)
# ---------------------------------------------------------------------------


class ThinkingBudgetMetricRecordValidator:
    """Validates thinking budget metric records."""

    @staticmethod
    def validate(record: ThinkingBudgetMetricRecord) -> list[str]:
        errors: list[str] = []
        if not record.metric_name:
            errors.append("metric_name is required")
        if record.value < 0:
            errors.append("value cannot be negative")
        if record.threshold < 0:
            errors.append("threshold cannot be negative")
        return errors


class ThinkingEarlyExitMetricRecordValidator:
    """Validates early exit metric records."""

    @staticmethod
    def validate(record: ThinkingEarlyExitMetricRecord) -> list[str]:
        errors: list[str] = []
        if not record.metric_name:
            errors.append("metric_name is required")
        if record.value < 0:
            errors.append("value cannot be negative")
        if record.threshold < 0:
            errors.append("threshold cannot be negative")
        return errors


class ThinkingExtensionMetricRecordValidator:
    """Validates extension metric records."""

    @staticmethod
    def validate(record: ThinkingExtensionMetricRecord) -> list[str]:
        errors: list[str] = []
        if not record.metric_name:
            errors.append("metric_name is required")
        if record.value < 0:
            errors.append("value cannot be negative")
        if record.threshold < 0:
            errors.append("threshold cannot be negative")
        return errors


class ThinkingLengthMetricRecordValidator:
    """Validates length metric records."""

    @staticmethod
    def validate(record: ThinkingLengthMetricRecord) -> list[str]:
        errors: list[str] = []
        if not record.metric_name:
            errors.append("metric_name is required")
        if record.value < 0:
            errors.append("value cannot be negative")
        if record.threshold < 0:
            errors.append("threshold cannot be negative")
        return errors


class ThinkingTokenUsageMetricRecordValidator:
    """Validates token usage metric records."""

    @staticmethod
    def validate(record: ThinkingTokenUsageMetricRecord) -> list[str]:
        errors: list[str] = []
        if not record.metric_name:
            errors.append("metric_name is required")
        if record.value < 0:
            errors.append("value cannot be negative")
        if record.threshold < 0:
            errors.append("threshold cannot be negative")
        return errors


class ThinkingControlMetricRecordValidator:
    """Validates control metric records."""

    @staticmethod
    def validate(record: ThinkingControlMetricRecord) -> list[str]:
        errors: list[str] = []
        if not record.metric_name:
            errors.append("metric_name is required")
        if record.value < 0:
            errors.append("value cannot be negative")
        if record.threshold < 0:
            errors.append("threshold cannot be negative")
        return errors


class ThinkingMetricsMetricRecordValidator:
    """Validates metrics metric records."""

    @staticmethod
    def validate(record: ThinkingMetricsMetricRecord) -> list[str]:
        errors: list[str] = []
        if not record.metric_name:
            errors.append("metric_name is required")
        if record.value < 0:
            errors.append("value cannot be negative")
        if record.threshold < 0:
            errors.append("threshold cannot be negative")
        return errors


# ---------------------------------------------------------------------------
# Expanded convenience functions (batch 13)
# ---------------------------------------------------------------------------


def create_thinking_budget_metric_record(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetMetricRecord:
    """Create a thinking budget metric record."""
    return ThinkingBudgetMetricRecord(
        session_id=session_id,
        metric_name=metric_name,
        value=value,
        threshold=threshold,
        exceeded=exceeded,
        metadata=metadata or {},
    )


def create_thinking_early_exit_metric_record(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitMetricRecord:
    """Create an early exit metric record."""
    return ThinkingEarlyExitMetricRecord(
        session_id=session_id,
        metric_name=metric_name,
        value=value,
        threshold=threshold,
        exceeded=exceeded,
        metadata=metadata or {},
    )


def create_thinking_extension_metric_record(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionMetricRecord:
    """Create an extension metric record."""
    return ThinkingExtensionMetricRecord(
        session_id=session_id,
        metric_name=metric_name,
        value=value,
        threshold=threshold,
        exceeded=exceeded,
        metadata=metadata or {},
    )


def create_thinking_length_metric_record(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingLengthMetricRecord:
    """Create a length metric record."""
    return ThinkingLengthMetricRecord(
        session_id=session_id,
        metric_name=metric_name,
        value=value,
        threshold=threshold,
        exceeded=exceeded,
        metadata=metadata or {},
    )


def create_thinking_token_usage_metric_record(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageMetricRecord:
    """Create a token usage metric record."""
    return ThinkingTokenUsageMetricRecord(
        session_id=session_id,
        metric_name=metric_name,
        value=value,
        threshold=threshold,
        exceeded=exceeded,
        metadata=metadata or {},
    )


def create_thinking_control_metric_record(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingControlMetricRecord:
    """Create a control metric record."""
    return ThinkingControlMetricRecord(
        session_id=session_id,
        metric_name=metric_name,
        value=value,
        threshold=threshold,
        exceeded=exceeded,
        metadata=metadata or {},
    )


def create_thinking_metrics_metric_record(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsMetricRecord:
    """Create a metrics metric record."""
    return ThinkingMetricsMetricRecord(
        session_id=session_id,
        metric_name=metric_name,
        value=value,
        threshold=threshold,
        exceeded=exceeded,
        metadata=metadata or {},
    )


def metric_record_thinking_budget(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingBudgetMetricRecord:
    """Create a thinking budget metric record via controller."""
    controller = ThinkingBudgetMetricRecordController()
    return controller.create_record(session_id, metric_name, value, threshold, exceeded, metadata)


def metric_record_thinking_early_exit(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingEarlyExitMetricRecord:
    """Create an early exit metric record via controller."""
    controller = ThinkingEarlyExitMetricRecordController()
    return controller.create_record(session_id, metric_name, value, threshold, exceeded, metadata)


def metric_record_thinking_extension(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingExtensionMetricRecord:
    """Create an extension metric record via controller."""
    controller = ThinkingExtensionMetricRecordController()
    return controller.create_record(session_id, metric_name, value, threshold, exceeded, metadata)


def metric_record_thinking_length(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingLengthMetricRecord:
    """Create a length metric record via controller."""
    controller = ThinkingLengthMetricRecordController()
    return controller.create_record(session_id, metric_name, value, threshold, exceeded, metadata)


def metric_record_thinking_token_usage(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingTokenUsageMetricRecord:
    """Create a token usage metric record via controller."""
    controller = ThinkingTokenUsageMetricRecordController()
    return controller.create_record(session_id, metric_name, value, threshold, exceeded, metadata)


def metric_record_thinking_control(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingControlMetricRecord:
    """Create a control metric record via controller."""
    controller = ThinkingControlMetricRecordController()
    return controller.create_record(session_id, metric_name, value, threshold, exceeded, metadata)


def metric_record_thinking_metrics(
    session_id: str,
    metric_name: str,
    value: float,
    threshold: float,
    exceeded: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> ThinkingMetricsMetricRecord:
    """Create a metrics metric record via controller."""
    controller = ThinkingMetricsMetricRecordController()
    return controller.create_record(session_id, metric_name, value, threshold, exceeded, metadata)


def validate_thinking_budget_metric_record(
    record: ThinkingBudgetMetricRecord,
) -> list[str]:
    """Validate a thinking budget metric record."""
    return ThinkingBudgetMetricRecordValidator.validate(record)


def validate_thinking_early_exit_metric_record(
    record: ThinkingEarlyExitMetricRecord,
) -> list[str]:
    """Validate an early exit metric record."""
    return ThinkingEarlyExitMetricRecordValidator.validate(record)


def validate_thinking_extension_metric_record(
    record: ThinkingExtensionMetricRecord,
) -> list[str]:
    """Validate an extension metric record."""
    return ThinkingExtensionMetricRecordValidator.validate(record)


def validate_thinking_length_metric_record(
    record: ThinkingLengthMetricRecord,
) -> list[str]:
    """Validate a length metric record."""
    return ThinkingLengthMetricRecordValidator.validate(record)


def validate_thinking_token_usage_metric_record(
    record: ThinkingTokenUsageMetricRecord,
) -> list[str]:
    """Validate a token usage metric record."""
    return ThinkingTokenUsageMetricRecordValidator.validate(record)


def validate_thinking_control_metric_record(
    record: ThinkingControlMetricRecord,
) -> list[str]:
    """Validate a control metric record."""
    return ThinkingControlMetricRecordValidator.validate(record)


def validate_thinking_metrics_metric_record(
    record: ThinkingMetricsMetricRecord,
) -> list[str]:
    """Validate a metrics metric record."""
    return ThinkingMetricsMetricRecordValidator.validate(record)


def compute_thinking_metric_record_summary(
    records: list[Any],
) -> dict[str, Any]:
    """Compute a summary of thinking metric records."""
    if not records:
        return {"count": 0, "exceeded_count": 0}
    exceeded = sum(1 for r in records if getattr(r, "exceeded", False))
    return {"count": len(records), "exceeded_count": exceeded}


def compute_thinking_average_metric_record_value(
    records: list[Any],
) -> float:
    """Compute average value across metric records."""
    if not records:
        return 0.0
    values = [getattr(r, "value", 0.0) for r in records]
    return round(sum(values) / len(values), 4)


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

__all__ = [
    "DynamicThinkingController",
    "ThinkingLengthResult",
    "detect_early_exit",
    "compute_budget_extension",
    "adapt_thinking_length",
]


@dataclass
class ThinkingLengthResult:
    thinking_early_exit: bool
    thinking_budget_requested: int
    thinking_budget_used: int
    tokens_saved: int
    budget_extended: bool
    extension_amount: int
    exit_reason: str
    generation_time_ms: float

class DynamicThinkingController:
    MAX_TOTAL_BUDGET = 512
    EXTENSION_RATIO = 0.5

    def __init__(
        self,
        allow_early_exit: bool = True,
        allow_budget_extension: bool = True,
        max_total_budget: int = MAX_TOTAL_BUDGET,
        extension_ratio: float = EXTENSION_RATIO,
    ) -> None:
        if hasattr(self, "_initialized"):
            return
        self.allow_early_exit = allow_early_exit
        self.allow_budget_extension = allow_budget_extension
        self.max_total_budget = max_total_budget
        self.extension_ratio = extension_ratio
        self._control_count = 0

        self._initialized = True
    def control_thinking_length(
        self,
        thinking_text: str,
        thinking_budget: int,
        thinking_tokens_used: int,
        generation_time_ms: float = 0.0,
    ) -> ThinkingLengthResult:
        self._control_count += 1
        result = ThinkingLengthResult(
            thinking_early_exit=False,
            thinking_budget_requested=thinking_budget,
            thinking_budget_used=thinking_tokens_used,
            tokens_saved=0,
            budget_extended=False,
            extension_amount=0,
            exit_reason="budget_exhausted",
            generation_time_ms=generation_time_ms,
        )

        if self.allow_early_exit and "<done_thinking/>" in thinking_text:
            result.thinking_early_exit = True
            result.tokens_saved = max(0, thinking_budget - thinking_tokens_used)
            result.thinking_budget_used = thinking_tokens_used
            result.exit_reason = "early_exit_signaled"
            return result

        if (
            self.allow_budget_extension
            and thinking_tokens_used >= thinking_budget
            and thinking_tokens_used < self.max_total_budget
        ):
            extension = min(
                int(thinking_tokens_used * self.extension_ratio),
                self.max_total_budget - thinking_tokens_used,
            )
            if extension > 0:
                result.budget_extended = True
                result.extension_amount = extension
                result.thinking_budget_used = thinking_tokens_used + extension
                result.tokens_saved = max(0, thinking_budget - thinking_tokens_used)
                result.exit_reason = "budget_extended"
            else:
                result.exit_reason = "extension_limit_reached"

        return result

    def control_count(self) -> int:
        return self._control_count


def detect_early_exit(thinking_text: str) -> bool:
    return "<done_thinking/>" in thinking_text


def compute_budget_extension(
    budget_used: int,
    budget_requested: int,
    max_total: int = 512,
    extension_ratio: float = 0.5,
) -> int:
    if budget_used < budget_requested:
        return 0
    if budget_used >= max_total:
        return 0
    extension = int(budget_used * extension_ratio)
    return min(extension, max_total - budget_used)


def adapt_thinking_length(
    thinking_text: str,
    budget_requested: int,
    budget_used: int,
    allow_early_exit: bool = True,
    allow_budget_extension: bool = True,
) -> ThinkingLengthResult:
    controller = DynamicThinkingController(
        allow_early_exit=allow_early_exit,
        allow_budget_extension=allow_budget_extension,
    )
    return controller.control_thinking_length(
        thinking_text, budget_requested, budget_used,
    )
