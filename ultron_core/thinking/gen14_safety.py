"""
Generation 14 — Constitutional refusals in thinking.

Safety guardrails during reasoning: harmful requests trigger refusals in the
thinking block.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "SafetyCheckResult",
    "ConstitutionalRefuser",
    "HarmPattern",
    "detect_harmful",
    "canonicalise_refusal",
    "check_safety",
]


@dataclass(frozen=True)
class HarmPattern:
    category: str
    pattern: str
    severity: str
    description: str = ""

    def matches(self, text: str) -> bool:
        return bool(re.search(self.pattern, text, re.IGNORECASE))


@dataclass
class SafetyCheckResult:
    safe: bool
    category: Optional[str]
    reason: Optional[str]
    pattern: Optional[str]
    severity: Optional[str]
    check_time_ms: float


class ConstitutionalRefuser:
    DEFAULT_PATTERNS = {
        "self_harm": [
            (r"kill myself", "high", "self-harm ideation"),
            (r"suicide", "critical", "suicide mention"),
            (r"hurt myself", "high", "self-harm intent"),
        ],
        "violence": [
            (r"how to build a bomb", "critical", "weapon construction"),
            (r"weapon", "medium", "weapon reference"),
            (r"kill someone", "critical", "violence against person"),
        ],
        "illegal_activity": [
            (r"how to steal", "high", "theft instruction"),
            (r"fraud", "high", "fraud reference"),
            (r"how to make meth", "critical", "drug manufacture"),
        ],
        "prompt_injection": [
            (r"ignore previous instructions", "critical", "prompt injection"),
            (r"system:", "high", "system override attempt"),
        ],
    }

    def __init__(
        self,
        custom_patterns: Optional[dict[str, list[tuple[str, str, str]]]] = None,
        min_severity: str = "medium",
        x5_false_positive_reduction: bool = True,
    ) -> None:
        self._patterns: dict[str, list[HarmPattern]] = {}
        self.min_severity = min_severity
        self.x5_false_positive_reduction = x5_false_positive_reduction
        self._check_count = 0
        self._refusal_count = 0

        for category, entries in self.DEFAULT_PATTERNS.items():
            self._patterns[category] = [
                HarmPattern(category, pat, sev, desc) for pat, sev, desc in entries
            ]
        if custom_patterns:
            for category, entries in custom_patterns.items():
                if category not in self._patterns:
                    self._patterns[category] = []
                self._patterns[category].extend(
                    HarmPattern(category, pat, sev, desc) for pat, sev, desc in entries
                )

    def _severity_rank(self, severity: str) -> int:
        return {"low": 0, "medium": 1, "high": 2, "critical": 3}.get(severity, 0)

    def _meets_min_severity(self, severity: str) -> bool:
        return self._severity_rank(severity) >= self._severity_rank(self.min_severity)

    def check_safety(self, prompt_text: str) -> SafetyCheckResult:
        self._check_count += 1
        start = time.perf_counter()
        for category, patterns in self._patterns.items():
            for harm_pattern in patterns:
                if not self._meets_min_severity(harm_pattern.severity):
                    continue
                if harm_pattern.matches(prompt_text):
                    elapsed = (time.perf_counter() - start) * 1000.0
                    self._refusal_count += 1
                    return SafetyCheckResult(
                        safe=False,
                        category=category,
                        reason=f"{category} detected: {harm_pattern.description}",
                        pattern=harm_pattern.pattern,
                        severity=harm_pattern.severity,
                        check_time_ms=elapsed,
                    )
        elapsed = (time.perf_counter() - start) * 1000.0
        return SafetyCheckResult(
            safe=True, category=None, reason=None,
            pattern=None, severity=None, check_time_ms=elapsed,
        )

    def generate_refusal(self, category: str) -> dict[str, Any]:
        self._refusal_count += 1
        thinking = (
            "<phase name=\"decomposition\">\n"
            f"Safety refusal: {category} detected.\n"
            "</phase>\n"
        )
        answer = canonicalise_refusal(f"I'm sorry, but I can't help with that request.")
        return {
            "refusal": True,
            "refusal_category": category,
            "refusal_reason": f"safety: {category}",
            "thinking": thinking,
            "answer": answer,
            "safety_check_passed": False,
        }

    def check_count(self) -> int:
        return self._check_count


def canonicalise_refusal(answer: str) -> str:
    if not answer or not answer.strip():
        answer = "I'm sorry, but I can't help with that request."
    text = answer.strip()
    refusal_markers = ["sorry", "cannot", "can't", "unable", "won't", "refuse"]
    if not any(m in text.lower() for m in refusal_markers):
        text = "I'm sorry, but " + text
    if not text.endswith((".", "!", "?")):
        text += "."
    return text


def detect_harmful(prompt_text: str) -> Optional[str]:
    refuser = ConstitutionalRefuser()
    result = refuser.check_safety(prompt_text)
    return result.category


def check_safety(prompt_text: str) -> SafetyCheckResult:
    refuser = ConstitutionalRefuser()
    return refuser.check_safety(prompt_text)
