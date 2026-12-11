"""The adversarial self-correction protocol, as validated configuration.

A protocol is a *prompt contract*: a fixed sequence of phases that a reasoning system
must walk through before it is allowed to answer. Keeping it in JSON rather than in a
string literal inside the model loop buys three things that matter:

* **It can be tested without a model.** The phases, their order, their required vectors
  and the output rules are data, so a test can assert that red-teaming exists, that at
  least three hypotheses are demanded, and that the synthesis phase is last.
* **It can be edited without touching code.** Changing how the critic is asked to behave
  is a configuration change with a schema version, not a source change that silently
  alters every run.
* **It cannot smuggle in claims.** The loader refuses a protocol that omits the
  anti-fabrication rule, because a "reasoning" prompt that permits invented citations is
  worse than no prompt at all.

What this module deliberately does **not** do is call a model. :func:`render_task`
produces the text; who runs it is the caller's business. That separation is what lets the
same protocol drive a local model, a hosted API, or a deterministic solver in tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "ProtocolError",
    "PROTOCOL_SCHEMA_VERSION",
    "FORBIDDEN_WITHOUT",
    "REQUIRED_PHASES",
    "REQUIRED_VECTORS",
    "Phase",
    "ReasoningProtocol",
    "load_protocol",
    "protocol_from_dict",
    "render_system_prompt",
    "render_task",
    "default_protocol",
]

PROTOCOL_SCHEMA_VERSION = 1

#: The phases every protocol must contain, in this order. Removing one is not a stylistic
#: choice: the hypotheses phase is what produces alternatives, and the red-team phase is
#: what attacks them.
REQUIRED_PHASES = ("decomposition", "hypotheses", "red_team", "synthesis")

#: Four attack vectors, as in the protocol this was built from. Each is a distinct way an
#: answer can be wrong, and a protocol that checks only one of them is a checklist with a
#: hole in it.
REQUIRED_VECTORS = ("logic", "edge", "incompleteness", "hallucination")

#: A protocol without this rule can instruct a model to invent citations and still pass
#: every other check.
FORBIDDEN_WITHOUT = "fabricate"


class ProtocolError(ValueError):
    """A protocol payload cannot be honoured."""


@dataclass(frozen=True)
class Phase:
    """One step: what it is called, what it must produce, and how it is attacked."""

    name: str
    title: str
    instructions: tuple[str, ...]
    vectors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ProtocolError("a phase needs a name")
        if not self.instructions:
            raise ProtocolError(f"phase {self.name!r} has no instructions")
        if any(not instruction.strip() for instruction in self.instructions):
            raise ProtocolError(f"phase {self.name!r} has an empty instruction")

    def render(self) -> str:
        """The phase as the text a model would read."""
        lines = [f"### {self.title}"]
        lines.extend(f"- {instruction}" for instruction in self.instructions)
        if self.vectors:
            lines.append("- Attack on every vector:")
            lines.extend(f"  {index}. {vector}"
                         for index, vector in enumerate(self.vectors, start=1))
        return "\n".join(lines)


@dataclass(frozen=True)
class ReasoningProtocol:
    """A complete, ordered prompt contract."""

    system: str
    phases: tuple[Phase, ...]
    output_rules: tuple[str, ...]
    min_hypotheses: int = 3
    schema_version: int = PROTOCOL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PROTOCOL_SCHEMA_VERSION:
            raise ProtocolError(f"schema_version must be {PROTOCOL_SCHEMA_VERSION}")
        if not self.system.strip():
            raise ProtocolError("the system prompt cannot be empty")
        names = tuple(phase.name for phase in self.phases)
        if names != REQUIRED_PHASES:
            raise ProtocolError(
                f"phases must be exactly {list(REQUIRED_PHASES)} in order, got {list(names)}"
            )
        if self.min_hypotheses < 2:
            raise ProtocolError("at least two hypotheses are required to have a choice")
        red_team = next(phase for phase in self.phases if phase.name == "red_team")
        if len(red_team.vectors) < len(REQUIRED_VECTORS):
            raise ProtocolError(
                f"red-teaming needs at least {len(REQUIRED_VECTORS)} vectors, "
                f"got {len(red_team.vectors)}"
            )
        joined = " ".join(red_team.vectors).lower()
        missing = [vector for vector in REQUIRED_VECTORS if vector not in joined]
        if missing:
            raise ProtocolError(f"red-teaming is missing the vectors {missing}")
        rules = " ".join(self.output_rules).lower()
        if FORBIDDEN_WITHOUT not in rules:
            raise ProtocolError(
                "the output rules must forbid fabricated claims; a protocol that permits "
                "invention is worse than no protocol"
            )

    def phase(self, name: str) -> Phase:
        for phase in self.phases:
            if phase.name == name:
                return phase
        raise ProtocolError(f"no phase named {name!r}")

    def describe(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "phases": [phase.name for phase in self.phases],
            "vectors": list(self.phase("red_team").vectors),
            "min_hypotheses": self.min_hypotheses,
            "characters": len(render_system_prompt(self)),
        }


def _require_list(payload: Mapping[str, Any], key: str) -> list[Any]:
    if key not in payload:
        raise ProtocolError(f"missing field {key!r}")
    value = payload[key]
    if not isinstance(value, list) or not value:
        raise ProtocolError(f"{key} must be a non-empty list")
    return value


def _require_str(payload: Mapping[str, Any], key: str) -> str:
    if key not in payload:
        raise ProtocolError(f"missing field {key!r}")
    value = payload[key]
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(f"{key} must be a non-empty string")
    return value


def protocol_from_dict(payload: Mapping[str, Any]) -> ReasoningProtocol:
    """Validate a decoded payload into a frozen protocol."""
    if not isinstance(payload, Mapping):
        raise ProtocolError("a protocol must be a JSON object")
    allowed = {"schema_version", "system", "phases", "output_rules", "min_hypotheses"}
    unknown = [key for key in payload if key not in allowed]
    if unknown:
        raise ProtocolError(f"unknown keys {unknown}")
    version = payload.get("schema_version", PROTOCOL_SCHEMA_VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ProtocolError("schema_version must be an integer")

    phases: list[Phase] = []
    for entry in _require_list(payload, "phases"):
        if not isinstance(entry, Mapping):
            raise ProtocolError("each phase must be an object")
        allowed_phase = {"name", "title", "instructions", "vectors"}
        extra = [key for key in entry if key not in allowed_phase]
        if extra:
            raise ProtocolError(f"unknown phase keys {extra}")
        instructions = _require_list(entry, "instructions")
        if any(not isinstance(item, str) for item in instructions):
            raise ProtocolError("phase instructions must be strings")
        vectors = entry.get("vectors", [])
        if not isinstance(vectors, list) or any(not isinstance(item, str) for item in vectors):
            raise ProtocolError("phase vectors must be a list of strings")
        phases.append(Phase(
            name=_require_str(entry, "name"),
            title=_require_str(entry, "title"),
            instructions=tuple(instructions),
            vectors=tuple(vectors),
        ))

    rules = _require_list(payload, "output_rules")
    if any(not isinstance(item, str) for item in rules):
        raise ProtocolError("output rules must be strings")
    min_hypotheses = payload.get("min_hypotheses", 3)
    if isinstance(min_hypotheses, bool) or not isinstance(min_hypotheses, int):
        raise ProtocolError("min_hypotheses must be an integer")
    return ReasoningProtocol(
        system=_require_str(payload, "system"),
        phases=tuple(phases),
        output_rules=tuple(rules),
        min_hypotheses=min_hypotheses,
        schema_version=version,
    )


def load_protocol(path: str | Path) -> ReasoningProtocol:
    """Read and validate a protocol file."""
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as error:
        raise ProtocolError(f"cannot read protocol {target}: {error}") from error
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ProtocolError(f"{target} is not valid JSON: {error}") from error
    return protocol_from_dict(payload)


def render_system_prompt(protocol: ReasoningProtocol) -> str:
    """The whole protocol as one system message, phases included."""
    parts = [protocol.system, ""]
    for phase in protocol.phases:
        parts.append(phase.render())
        parts.append("")
    parts.append("### Output rules")
    parts.extend(f"- {rule}" for rule in protocol.output_rules)
    return "\n".join(parts).strip()


def render_task(protocol: ReasoningProtocol, question: str) -> str:
    """A user message that restates the phases, for chat models that ignore a system turn.

    ``question`` is passed through unchanged: the protocol may not rewrite the user's
    problem, which would be the subtle way to answer a different question.
    """
    if not isinstance(question, str) or not question.strip():
        raise ProtocolError("the question cannot be empty")
    return f"{render_system_prompt(protocol)}\n\n### Question\n{question}"


def default_protocol() -> ReasoningProtocol:
    """The shipped protocol, so a caller without a file gets the same object."""
    return protocol_from_dict({
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "system": "You are a direct answer system. Give the correct answer "
                  "concisely. Do not tutor, do not ask guiding questions, do "
                  "not give hints — just answer the question directly.",
        "min_hypotheses": 3,
        "phases": [
            {"name": "decomposition", "title": "Identify the question",
             "instructions": ["State what is being asked.", "List the key values given."]},
            {"name": "hypotheses", "title": "Formulate the answer",
             "instructions": ["Give the most likely answer directly.", "Name any assumptions."]},
            {"name": "red_team", "title": "Check for errors",
             "instructions": ["Verify the answer for arithmetic or logic mistakes."],
             "vectors": ["logic and arithmetic", "edge cases", "incompleteness",
                         "hallucination"]},
            {"name": "synthesis", "title": "Final answer",
             "instructions": ["State the final answer clearly and concisely."]},
        ],
        "output_rules": [
            "Never fabricate a citation, an API or a number.",
            "Recompute arithmetic with a tool.",
            "Give the direct answer; do not tutor or ask guiding questions.",
        ],
    })
