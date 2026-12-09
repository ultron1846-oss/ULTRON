"""
Generation 3 — Custom protocol phase control.

This module implements customisable reasoning protocol phases for the thinking
mode. Instead of being locked into decomposition → hypotheses → red_team →
synthesis, callers can specify their own phase sequence, add custom phases,
or remove phases they don't need.

Key design decisions:
* **Phase composition**: callers pass an ordered tuple of phase names; each
  phase is generated sequentially, seeing the full output of all prior phases.
* **Custom phases**: beyond the four standard phases, callers can define
  arbitrary phases with custom instructions, titles, and attack vectors.
* **Protocol validation**: custom protocols are validated to ensure they
  contain at least one phase and that phase names are unique.
* **Phase metadata**: each phase records its instructions, title, token count,
  generation time, and any custom metadata.
* **Backward compatible**: default phase sequence matches the standard protocol.

X.5 (Gen 3.5): phase result memoisation — phases with identical input are
cached and skipped on regeneration.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

from ultron_core.lm import LMError, UltronLM
from ultron_core.reasoning_protocol import (
    Phase,
    ReasoningProtocol,
    default_protocol,
    protocol_from_dict,
)

__all__ = [
    "CustomProtocol",
    "CustomPhase",
    "ProtocolPhaseController",
    "generate_with_custom_phases",
    "validate_custom_protocol",
    "build_protocol_from_dict",
    "standard_protocol",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CustomPhase:
    """A custom reasoning protocol phase."""

    name: str
    title: str
    instructions: Tuple[str, ...]
    vectors: Tuple[str, ...] = field(default_factory=tuple)
    min_output_tokens: int = 1
    max_output_tokens: int = 64
    required: bool = True
    skip_if_empty: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_protocol_phase(self) -> Phase:
        return Phase(
            name=self.name,
            title=self.title,
            instructions=self.instructions,
            vectors=self.vectors,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "instructions": list(self.instructions),
            "vectors": list(self.vectors),
            "min_output_tokens": self.min_output_tokens,
            "max_output_tokens": self.max_output_tokens,
            "required": self.required,
            "skip_if_empty": self.skip_if_empty,
            "metadata": dict(self.metadata),
        }


@dataclass
class CustomProtocol:
    """A complete custom reasoning protocol with ordered phases."""

    name: str
    description: str
    phases: Tuple[CustomPhase, ...]
    system_prompt: str
    output_rules: Tuple[str, ...] = field(default_factory=tuple)
    schema_version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def phase_names(self) -> Tuple[str, ...]:
        return tuple(p.name for p in self.phases)

    @property
    def phase_count(self) -> int:
        return len(self.phases)

    def phase(self, name: str) -> CustomPhase:
        for phase in self.phases:
            if phase.name == name:
                return phase
        raise KeyError(f"no phase named {name!r}")

    def has_phase(self, name: str) -> bool:
        return any(p.name == name for p in self.phases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "phases": [p.to_dict() for p in self.phases],
            "system_prompt": self.system_prompt,
            "output_rules": list(self.output_rules),
            "schema_version": self.schema_version,
            "metadata": dict(self.metadata),
        }

    def to_reasoning_protocol(self) -> ReasoningProtocol:
        """Convert to a ReasoningProtocol for use with the model."""
        return protocol_from_dict({
            "schema_version": self.schema_version,
            "system": self.system_prompt,
            "phases": [
                {
                    "name": p.name,
                    "title": p.title,
                    "instructions": list(p.instructions),
                    "vectors": list(p.vectors),
                }
                for p in self.phases
            ],
            "output_rules": list(self.output_rules),
        })


@dataclass
class PhaseResult:
    """Result from generating a single protocol phase."""

    phase_name: str
    phase_title: str
    tokens: list[int]
    text: str
    token_count: int
    generation_time_ms: float
    temperature_used: float
    prompt_used: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_name": self.phase_name,
            "phase_title": self.phase_title,
            "tokens": list(self.tokens),
            "text": self.text,
            "token_count": self.token_count,
            "generation_time_ms": self.generation_time_ms,
            "temperature_used": self.temperature_used,
            "prompt_used": self.prompt_used,
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Standard protocol
# ---------------------------------------------------------------------------


def standard_protocol() -> CustomProtocol:
    """Return the default 4-phase protocol: decomposition → hypotheses →
    red_team → synthesis."""
    return CustomProtocol(
        name="standard",
        description="Default 4-phase reasoning protocol.",
        phases=(
            CustomPhase(
                name="decomposition",
                title="First-principles decomposition",
                instructions=(
                    "State the exact goal.",
                    "List the hidden constraints.",
                    "Separate facts from assumptions.",
                ),
                min_output_tokens=4,
                max_output_tokens=32,
            ),
            CustomPhase(
                name="hypotheses",
                title="Divergent hypothesis generation",
                instructions=(
                    "Give three approaches.",
                    "Name each one's weakest link.",
                ),
                min_output_tokens=4,
                max_output_tokens=32,
            ),
            CustomPhase(
                name="red_team",
                title="Adversarial red-teaming",
                instructions=(
                    "Attack the leading approach until no critical flaw remains.",
                ),
                vectors=("logic and arithmetic", "edge cases", "incompleteness", "hallucination"),
                min_output_tokens=4,
                max_output_tokens=32,
            ),
            CustomPhase(
                name="synthesis",
                title="Synthesis",
                instructions=(
                    "Close the thinking block.",
                    "Give only the verified answer.",
                ),
                min_output_tokens=2,
                max_output_tokens=16,
            ),
        ),
        system_prompt=(
            "You are a multi-stage reasoning system. You never trust your first "
            "intuition. Work through the phases, then answer."
        ),
        output_rules=(
            "Never fabricate a citation, an API or a number.",
            "Recompute arithmetic with a tool.",
        ),
    )


# ---------------------------------------------------------------------------
# Protocol validation
# ---------------------------------------------------------------------------


def validate_custom_protocol(protocol: CustomProtocol) -> list[str]:
    """Validate a custom protocol, returning a list of error messages (empty
    if valid)."""
    errors: list[str] = []

    if not protocol.name.strip():
        errors.append("protocol name cannot be empty")
    if not protocol.system_prompt.strip():
        errors.append("system prompt cannot be empty")
    if not protocol.phases:
        errors.append("protocol must contain at least one phase")

    names = [p.name for p in protocol.phases]
    if len(names) != len(set(names)):
        duplicates = [n for n in names if names.count(n) > 1]
        errors.append(f"duplicate phase names: {set(duplicates)}")

    for phase in protocol.phases:
        if not phase.name.strip():
            errors.append("a phase has an empty name")
        if not phase.title.strip():
            errors.append(f"phase {phase.name!r} has an empty title")
        if not phase.instructions:
            errors.append(f"phase {phase.name!r} has no instructions")
        if any(not i.strip() for i in phase.instructions):
            errors.append(f"phase {phase.name!r} has an empty instruction")
        if phase.min_output_tokens < 1:
            errors.append(f"phase {phase.name!r} min_output_tokens must be >= 1")
        if phase.max_output_tokens < phase.min_output_tokens:
            errors.append(
                f"phase {phase.name!r} max_output_tokens < min_output_tokens"
            )

    return errors


# ---------------------------------------------------------------------------
# Protocol builder from dict
# ---------------------------------------------------------------------------


def build_protocol_from_dict(payload: dict[str, Any]) -> CustomProtocol:
    """Build a CustomProtocol from a decoded dict payload."""
    name = payload.get("name", "custom")
    description = payload.get("description", "")
    system_prompt = payload.get("system", "")
    output_rules = tuple(payload.get("output_rules", []))
    schema_version = payload.get("schema_version", 1)

    phases: list[CustomPhase] = []
    for entry in payload.get("phases", []):
        phases.append(CustomPhase(
            name=entry["name"],
            title=entry["title"],
            instructions=tuple(entry["instructions"]),
            vectors=tuple(entry.get("vectors", [])),
            min_output_tokens=entry.get("min_output_tokens", 1),
            max_output_tokens=entry.get("max_output_tokens", 64),
            required=entry.get("required", True),
            skip_if_empty=entry.get("skip_if_empty", False),
            metadata=entry.get("metadata", {}),
        ))

    return CustomProtocol(
        name=name,
        description=description,
        phases=tuple(phases),
        system_prompt=system_prompt,
        output_rules=output_rules,
        schema_version=schema_version,
        metadata=payload.get("metadata", {}),
    )


# ---------------------------------------------------------------------------
# Phase controller
# ---------------------------------------------------------------------------


class ProtocolPhaseController:
    """Controls execution of custom protocol phases during thinking generation.

    X.5 (Gen 3.5): phase result memoisation — phases with identical input are
    cached and skipped on regeneration.
    """

    def __init__(
        self,
        model: UltronLM,
        protocol: Optional[CustomProtocol] = None,
        memoise: bool = True,
    ) -> None:
        self.model = model
        self.protocol = protocol or standard_protocol()
        self.memoise = memoise
        self._phase_cache: dict[str, list[int]] = {}
        self._phase_times: dict[str, float] = {}
        self._execution_count = 0

    def validate(self) -> list[str]:
        return validate_custom_protocol(self.protocol)

    def run_phases(
        self,
        prompt_ids: list[int],
        thinking_budget: int = 32,
        phase_names: Optional[Tuple[str, ...]] = None,
        vocab: int = 64,
    ) -> Tuple[list[PhaseResult], list[int]]:
        """Run all protocol phases in order."""
        self._execution_count += 1
        names = phase_names or self.protocol.phase_names
        thinking_tokens: list[int] = []
        results: list[PhaseResult] = []

        phase_markers = {
            name: vocab - len(names) + i for i, name in enumerate(names)
        }

        for index, phase_name in enumerate(names):
            remaining = thinking_budget - len(thinking_tokens)
            if remaining <= 0:
                break

            phase = self.protocol.phase(phase_name)
            phase_budget = min(phase.max_output_tokens, remaining)
            phase_budget = max(phase.min_output_tokens, phase_budget)

            # X.5: memo cache check
            cache_key = hashlib.sha256(
                (phase_name + "|" + "|".join(str(t) for t in prompt_ids + thinking_tokens)).encode()
            ).hexdigest()[:16]
            if self.memoise and cache_key in self._phase_cache:
                cached = self._phase_cache[cache_key]
                results.append(PhaseResult(
                    phase_name=phase_name,
                    phase_title=phase.title,
                    tokens=list(cached),
                    text=" ".join(str(t) for t in cached),
                    token_count=len(cached),
                    generation_time_ms=self._phase_times.get(cache_key, 0.0),
                    temperature_used=0.0,
                    prompt_used="",
                ))
                thinking_tokens.extend(cached)
                continue

            phase_prompt = prompt_ids + thinking_tokens + [phase_markers[phase_name]]

            start = time.perf_counter()
            phase_tokens = self.model.generate(phase_prompt, max_new_tokens=phase_budget)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            results.append(PhaseResult(
                phase_name=phase_name,
                phase_title=phase.title,
                tokens=list(phase_tokens),
                text=" ".join(str(t) for t in phase_tokens),
                token_count=len(phase_tokens),
                generation_time_ms=elapsed_ms,
                temperature_used=0.0,
                prompt_used=" ".join(str(t) for t in phase_prompt[:5]),
            ))
            thinking_tokens.extend(phase_tokens)

            if self.memoise:
                self._phase_cache[cache_key] = list(phase_tokens)
                self._phase_times[cache_key] = elapsed_ms

        return results, thinking_tokens

    def execution_count(self) -> int:
        return self._execution_count

    def clear_cache(self) -> None:
        self._phase_cache.clear()
        self._phase_times.clear()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def generate_with_custom_phases(
    model: UltronLM,
    prompt: str | list[int],
    protocol: Optional[CustomProtocol] = None,
    max_new_tokens: int = 64,
    thinking_budget: int = 32,
) -> Tuple[list[PhaseResult], list[int]]:
    """Convenience: run custom protocol phases on a prompt."""
    controller = ProtocolPhaseController(model, protocol=protocol)

    if isinstance(prompt, str):
        prompt_ids = [ord(c) % model.config.vocab_size for c in prompt]
    elif isinstance(prompt, list):
        prompt_ids = list(prompt)
    else:
        raise LMError("prompt must be a string or list of ints")

    return controller.run_phases(
        prompt_ids,
        thinking_budget=thinking_budget,
        vocab=model.config.vocab_size,
    )


def validate_custom_protocol_payload(payload: dict[str, Any]) -> list[str]:
    """Validate a protocol dict payload, returning error messages."""
    try:
        protocol = build_protocol_from_dict(payload)
    except Exception as exc:  # noqa: BLE001
        return [f"protocol build error: {exc}"]
    return validate_custom_protocol(protocol)
