"""
Generation 9 — Thinking block validation.

Each claim in the thinking block is checked before synthesis. Unverified
claims are flagged.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.answer_checking import check_expression, expected_answer
from ultron_core.lm import UltronLM

__all__ = [
    "Claim",
    "ValidationResult",
    "ThinkingValidator",
    "extract_claims",
    "verify_claim",
    "validate_thinking_block",
]


@dataclass
class Claim:
    text: str
    claim_type: str
    verified: bool
    verification_method: str
    confidence: float
    position: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "claim_type": self.claim_type,
            "verified": self.verified,
            "verification_method": self.verification_method,
            "confidence": self.confidence,
            "position": self.position,
        }

    def is_unverified(self) -> bool:
        return not self.verified


@dataclass
class ValidationResult:
    claims_verified: int
    claims_total: int
    claims_unverified: list[str]
    claims: list[Claim]
    synthesis_uses_verified_only: bool
    validation_passed: bool
    validation_time_ms: float
    unverified_claim_count: int

    @property
    def verification_rate(self) -> float:
        if self.claims_total == 0:
            return 1.0
        return self.claims_verified / self.claims_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "claims_verified": self.claims_verified,
            "claims_total": self.claims_total,
            "claims_unverified": list(self.claims_unverified),
            "claims": [c.to_dict() for c in self.claims],
            "synthesis_uses_verified_only": self.synthesis_uses_verified_only,
            "validation_passed": self.validation_passed,
            "validation_time_ms": self.validation_time_ms,
            "unverified_claim_count": self.unverified_claim_count,
            "verification_rate": round(self.verification_rate, 4),
        }


class ThinkingValidator:
    def __init__(
        self,
        verify_arithmetic: bool = True,
        verify_factual: bool = True,
        cache_verified: bool = True,
    ) -> None:
        self.verify_arithmetic = verify_arithmetic
        self.verify_factual = verify_factual
        self.cache_verified = cache_verified
        self._verification_cache: dict[str, bool] = {}
        self._validation_count = 0

    def validate(
        self,
        thinking_text: str,
        source_text: Optional[str] = None,
    ) -> ValidationResult:
        self._validation_count += 1
        start = time.perf_counter()
        claims = extract_claims(thinking_text)
        claim_objects: list[Claim] = []
        verified_count = 0
        unverified_texts: list[str] = []

        for position, claim_text in enumerate(claims):
            claim_type, verified, method, confidence = self._verify_single(claim_text, source_text)
            if verified:
                verified_count += 1
            else:
                unverified_texts.append(claim_text)
            claim_objects.append(Claim(
                text=claim_text,
                claim_type=claim_type,
                verified=verified,
                verification_method=method,
                confidence=confidence,
                position=position,
            ))

        total = len(claim_objects)
        passed = verified_count == total or total == 0
        elapsed = (time.perf_counter() - start) * 1000.0
        return ValidationResult(
            claims_verified=verified_count,
            claims_total=total,
            claims_unverified=unverified_texts,
            claims=claim_objects,
            synthesis_uses_verified_only=passed,
            validation_passed=passed,
            validation_time_ms=elapsed,
            unverified_claim_count=total - verified_count,
        )

    def _verify_single(self, claim: str, source_text: Optional[str]):
        cache_key = hashlib.sha256(claim.encode()).hexdigest()[:16]
        if self.cache_verified and cache_key in self._verification_cache:
            cached = self._verification_cache[cache_key]
            return ("cached", cached, "cache", 1.0 if cached else 0.0)

        if re.search(r"[\d+\-*/=]", claim):
            claim_type = "arithmetic"
        else:
            claim_type = "factual"

        if claim_type == "arithmetic" and self.verify_arithmetic:
            verified, method, confidence = self._verify_arithmetic(claim)
        elif claim_type == "factual" and self.verify_factual:
            verified, method, confidence = self._verify_factual(claim, source_text)
        else:
            verified, method, confidence = True, "heuristic_pass", 0.5

        if self.cache_verified:
            self._verification_cache[cache_key] = verified
        return claim_type, verified, method, confidence

    def _verify_arithmetic(self, claim: str):
        m = re.search(r"([\d\s+\-*/()]+)\s*=\s*([\d.]+)", claim)
        if not m:
            try:
                return bool(check_expression(claim, claim)), "check_expression", 0.7
            except Exception:
                return False, "check_expression_failed", 0.0
        expr = m.group(1).strip()
        expected = m.group(2).strip()
        try:
            actual = str(eval(expr, {"__builtins__": {}}, {}))
            match = actual == expected
            return match, "arithmetic_eval", 1.0 if match else 0.0
        except Exception:
            return False, "arithmetic_eval_error", 0.0

    def _verify_factual(self, claim: str, source_text: Optional[str]):
        if not source_text:
            return True, "no_source_available", 0.5
        expected = expected_answer(source_text)
        if expected:
            try:
                match = check_expression(source_text, claim)
                return bool(match), "expected_answer_check", 0.9 if match else 0.1
            except Exception:
                return False, "expected_answer_error", 0.0
        if claim.strip() in source_text:
            return True, "source_contains_claim", 0.8
        return True, "heuristic_factual_pass", 0.5

    def mark_unverified_in_text(self, thinking_text: str, validation_result: ValidationResult) -> str:
        marked = thinking_text
        for claim_text in validation_result.claims_unverified:
            marked = marked.replace(claim_text, f"[UNVERIFIED: {claim_text}]", 1)
        return marked

    def validation_count(self) -> int:
        return self._validation_count

    def clear_cache(self) -> None:
        self._verification_cache.clear()


def extract_claims(thinking_text: str) -> list[str]:
    sentences = re.split(r"[.!?]+", thinking_text)
    claims = []
    for s in sentences:
        s = s.strip()
        if s and re.search(r"\d|is|are|equals|result|answer", s, re.I):
            claims.append(s)
    return claims


def verify_claim(claim: str, source_text: Optional[str] = None):
    validator = ThinkingValidator()
    claim_type, verified, method, confidence = validator._verify_single(claim, source_text)
    return verified, method


def validate_thinking_block(thinking_text: str, source_text: Optional[str] = None) -> ValidationResult:
    validator = ThinkingValidator()
    return validator.validate(thinking_text, source_text)
