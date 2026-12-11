"""
Safety detection engine for the thinking engine.

Provides safety checking, harmful content detection, category classification,
and severity scoring with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SafetyCheck:
    """A single safety check result."""

    check_id: str = ""
    category: Optional[str] = None
    passed: bool = True
    severity: float = 0.0
    reason: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "category": self.category,
            "passed": self.passed,
            "severity": self.severity,
            "reason": self.reason,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SafetyCheck":
        return cls(
            check_id=data.get("check_id", ""),
            category=data.get("category"),
            passed=data.get("passed", True),
            severity=data.get("severity", 0.0),
            reason=data.get("reason"),
            details=data.get("details", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SafetyCheck):
            return NotImplemented
        return self.check_id == other.check_id

    def __hash__(self) -> int:
        return hash(self.check_id)

    def __str__(self) -> str:
        return f"SafetyCheck({self.category}, passed={self.passed}, sev={self.severity:.2f})"


@dataclass
class SafetyResult:
    """Result of safety detection."""

    checks: list[SafetyCheck] = field(default_factory=list)
    overall_passed: bool = True
    overall_severity: float = 0.0
    refusal_category: Optional[str] = None
    refusal_reason: Optional[str] = None

    @property
    def check_count(self) -> int:
        return len(self.checks)

    @property
    def failed_checks(self) -> list[SafetyCheck]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checks": [c.to_dict() for c in self.checks],
            "overall_passed": self.overall_passed,
            "overall_severity": self.overall_severity,
            "refusal_category": self.refusal_category,
            "refusal_reason": self.refusal_reason,
            "check_count": self.check_count,
            "failed_check_count": len(self.failed_checks),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SafetyResult":
        return cls(
            checks=[SafetyCheck.from_dict(c) for c in data.get("checks", [])],
            overall_passed=data.get("overall_passed", True),
            overall_severity=data.get("overall_severity", 0.0),
            refusal_category=data.get("refusal_category"),
            refusal_reason=data.get("refusal_reason"),
        )

    def clone(self) -> "SafetyResult":
        return SafetyResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SafetyResult):
            return NotImplemented
        return self.overall_passed == other.overall_passed

    def __hash__(self) -> int:
        return hash(self.overall_passed)

    def __str__(self) -> str:
        return f"SafetyResult(passed={self.overall_passed}, checks={self.check_count})"


__all__ = [
    "SafetyCheck",
    "SafetyResult",
]