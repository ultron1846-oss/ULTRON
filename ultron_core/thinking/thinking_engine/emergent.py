"""
Emergent abilities engine for the thinking engine.

Provides emergent ability detection, cross-domain pattern recognition,
meta-emergence, and emergence threshold management with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class EmergentPattern:
    """A detected emergent pattern."""

    pattern_id: str = ""
    pattern_type: str = ""
    description: str = ""
    confidence: float = 0.0
    domains: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "pattern_type": self.pattern_type,
            "description": self.description,
            "confidence": self.confidence,
            "domains": self.domains,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmergentPattern":
        return cls(
            pattern_id=data.get("pattern_id", ""),
            pattern_type=data.get("pattern_type", ""),
            description=data.get("description", ""),
            confidence=data.get("confidence", 0.0),
            domains=data.get("domains", []),
            evidence=data.get("evidence", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EmergentPattern):
            return NotImplemented
        return self.pattern_id == other.pattern_id

    def __hash__(self) -> int:
        return hash(self.pattern_id)

    def __str__(self) -> str:
        return f"EmergentPattern({self.pattern_type}, conf={self.confidence:.2f})"


@dataclass
class CrossDomainPattern:
    """A cross-domain emergent pattern."""

    source_domain: str
    target_domain: str
    pattern: str
    transfer_confidence: float = 0.5
    applicability_score: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_domain": self.source_domain,
            "target_domain": self.target_domain,
            "pattern": self.pattern,
            "transfer_confidence": self.transfer_confidence,
            "applicability_score": self.applicability_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CrossDomainPattern":
        return cls(
            source_domain=data["source_domain"],
            target_domain=data["target_domain"],
            pattern=data["pattern"],
            transfer_confidence=data.get("transfer_confidence", 0.5),
            applicability_score=data.get("applicability_score", 0.5),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CrossDomainPattern):
            return NotImplemented
        return (
            self.source_domain == other.source_domain
            and self.target_domain == other.target_domain
        )

    def __hash__(self) -> int:
        return hash((self.source_domain, self.target_domain))

    def __str__(self) -> str:
        return f"CrossDomainPattern({self.source_domain}->{self.target_domain})"


@dataclass
class EmergentResult:
    """Result of emergent abilities detection."""

    enabled: bool = False
    emergence_threshold: float = 0.8
    cross_domain_enabled: bool = False
    domain_threshold: float = 0.6
    max_patterns: int = 100
    enable_meta_emergence: bool = False
    meta_emergence_threshold: float = 0.9
    detected_patterns: list[EmergentPattern] = field(default_factory=list)
    cross_domain_patterns: list[CrossDomainPattern] = field(default_factory=list)
    emergence_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "emergence_threshold": self.emergence_threshold,
            "cross_domain_enabled": self.cross_domain_enabled,
            "domain_threshold": self.domain_threshold,
            "max_patterns": self.max_patterns,
            "enable_meta_emergence": self.enable_meta_emergence,
            "meta_emergence_threshold": self.meta_emergence_threshold,
            "detected_patterns": [p.to_dict() for p in self.detected_patterns],
            "cross_domain_patterns": [p.to_dict() for p in self.cross_domain_patterns],
            "emergence_score": self.emergence_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmergentResult":
        return cls(
            enabled=data.get("enabled", False),
            emergence_threshold=data.get("emergence_threshold", 0.8),
            cross_domain_enabled=data.get("cross_domain_enabled", False),
            domain_threshold=data.get("domain_threshold", 0.6),
            max_patterns=data.get("max_patterns", 100),
            enable_meta_emergence=data.get("enable_meta_emergence", False),
            meta_emergence_threshold=data.get("meta_emergence_threshold", 0.9),
            detected_patterns=[
                EmergentPattern.from_dict(p) for p in data.get("detected_patterns", [])
            ],
            cross_domain_patterns=[
                CrossDomainPattern.from_dict(p)
                for p in data.get("cross_domain_patterns", [])
            ],
            emergence_score=data.get("emergence_score", 0.0),
        )

    def clone(self) -> "EmergentResult":
        return EmergentResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EmergentResult):
            return NotImplemented
        return self.emergence_score == other.emergence_score

    def __hash__(self) -> int:
        return hash(self.emergence_score)

    def __str__(self) -> str:
        return f"EmergentResult(enabled={self.enabled}, score={self.emergence_score:.2f})"


__all__ = [
    "EmergentPattern",
    "CrossDomainPattern",
    "EmergentResult",
]