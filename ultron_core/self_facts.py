"""Facts Ultron can state about itself, and the provenance of each one.

A model that answers "how many parameters does the sixty-million preset have" from its own
weights is only worth asking if the number is *right*. So no fact here is typed in twice:
parameter counts and context lengths are computed from the presets in `config/`, and the
measured costs carry the revision and the machine they were measured on. A copy that drifts
from its source fails a test rather than teaching the model something false.

Answers are deliberately dull - bare digits, no thousands separators, no units - because the
context is 48 tokens and a question has to leave room for its answer.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .lm import LMConfig, estimate_parameters
from .sft import ChatFormat, InstructionExample

__all__ = [
    "FactError",
    "Fact",
    "FAMILIES",
    "LADDER",
    "LADDER_MACHINE",
    "LADDER_REVISION",
    "fact_table",
    "fits",
    "measured_facts",
    "preset_facts",
    "question",
    "split_facts",
    "split_wordings",
    "training_examples",
    "wordings",
    "wordings_for",
]


class FactError(ValueError):
    """A fact, a family or a split that cannot be served."""


#: Question wordings per family. A held-out wording is how the same stored fact is asked in
#: a way the model has not seen, which is the difference between knowing and matching.
FAMILIES: dict[str, tuple[str, ...]] = {
    "parameters": ("parameters of {name}?", "how many parameters for {name}?",
                   "how big is {name}?", "parameter count for {name}?"),
    "context": ("context of {name}?", "how much context fits in {name}?",
                "context length for {name}?"),
    "step": ("step seconds for {name}?", "how long is a step for {name}?",
             "seconds a step for {name}?"),
    "throughput": ("training tokens a second for {name}?",
                   "how fast does {name} train?", "train speed for {name}?"),
    "memory": ("state gib for {name}?", "how much memory for {name}?",
               "training memory for {name}?"),
}


@dataclass(frozen=True)
class Fact:
    """One question Ultron should be able to answer about itself."""

    key: str
    name: str
    family: str
    answer: str
    source: str
    provenance: str

    def __post_init__(self) -> None:
        if not self.key.strip() or "." not in self.key:
            raise FactError(f"{self.key!r}: a fact key is 'name.family'")
        if self.family not in FAMILIES:
            raise FactError(f"{self.key}: unknown family {self.family!r}")
        if self.source not in ("derived", "measured"):
            raise FactError(f"{self.key}: source must be derived or measured")
        if not self.answer.strip() or self.answer != self.answer.strip():
            raise FactError(f"{self.key}: answer cannot be empty or padded")


def question(fact: Fact, template: str) -> str:
    """Fill a wording template with the fact's name."""
    if "{name}" not in template:
        raise FactError(f"template {template!r} has no {{name}} placeholder")
    return template.replace("{name}", fact.name)


def wordings(family: str) -> tuple[str, ...]:
    if family not in FAMILIES:
        raise FactError(f"unknown family {family!r}; choose from {sorted(FAMILIES)}")
    return FAMILIES[family]


def _config_from_preset(path: Path) -> LMConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    model = payload.get("model", payload)
    try:
        return LMConfig(**model)
    except TypeError as error:
        raise FactError(f"{path.name}: not a preset this build understands") from error


def preset_facts(directory: str | Path) -> list[Fact]:
    """Parameter count and context length for every preset in ``directory``.

    Computed, never recorded: the presets are the source of truth and this is a view of
    them, so editing a preset edits the fact. Accepts the repository root or the preset
    directory itself, because a caller that says "the repository" means the same thing.
    """
    facts: list[Fact] = []
    resolved = Path(directory)
    if (resolved / "config").is_dir():
        resolved = resolved / "config"
    for path in sorted(resolved.glob("*.json")):
        try:
            config = _config_from_preset(path)
        except (FactError, json.JSONDecodeError):
            continue  # not every json in config/ is a model preset
        name = path.stem
        parameters = int(estimate_parameters(config)["unique"])
        facts.append(Fact(f"{name}.parameters", name, "parameters", str(parameters), "derived",
                          f"config/{path.name} via estimate_parameters"))
        facts.append(Fact(f"{name}.context", name, "context", str(config.context), "derived",
                          f"config/{path.name}"))
    return facts


#: Costs measured by `tools/size_ladder.py` on this machine. Recorded rather than derived,
#: because nothing in the repository computes them - and dated, because a machine is not a
#: specification.
LADDER_REVISION = "2d3f608"
LADDER_MACHINE = "2 vCPU (two cores), 2.7 GiB, torch 2.15.0 on CPU"

#: name -> (parameters, seconds a step, training tokens a second, training state in GiB)
LADDER: tuple[tuple[str, int, float, int, float], ...] = (
    ("rung 796k", 796_032, 0.027, 7_111, 0.01),
    ("rung 5.7m", 5_723_392, 0.134, 1_433, 0.09),
    ("rung 27.7m", 27_700_992, 0.514, 374, 0.41),
    ("rung 63.7m", 63_718_400, 2.345, 218, 0.95),
)


def measured_facts() -> list[Fact]:
    """What each ladder rung costs, with the revision and machine it was measured on."""
    facts: list[Fact] = []
    provenance = f"measured at {LADDER_REVISION} on {LADDER_MACHINE}"
    for name, parameters, seconds, throughput, memory in LADDER:
        facts.append(Fact(f"{name}.parameters", name, "parameters", str(parameters),
                          "measured", provenance))
        facts.append(Fact(f"{name}.step", name, "step", f"{seconds:g}", "measured", provenance))
        facts.append(Fact(f"{name}.throughput", name, "throughput", str(throughput),
                          "measured", provenance))
        facts.append(Fact(f"{name}.memory", name, "memory", f"{memory:g}", "measured", provenance))
    return facts


def fact_table(presets_directory: str | Path | None = None) -> list[Fact]:
    """Everything Ultron should know about itself: presets first, then measurements."""
    directory = Path(presets_directory) if presets_directory else \
        Path(__file__).resolve().parent.parent / "config"
    facts = preset_facts(directory) + measured_facts()
    keys = [fact.key for fact in facts]
    duplicates = {key for key in keys if keys.count(key) > 1}
    if duplicates:
        raise FactError(f"duplicate fact keys: {sorted(duplicates)}")
    return facts


def training_examples(facts: list[Fact], wordings_map: dict[str, tuple[str, ...]] | None = None
                      ) -> list[InstructionExample]:
    """Every fact asked in every wording it has."""
    examples: list[InstructionExample] = []
    for fact in facts:
        templates = (wordings_map or FAMILIES).get(fact.family, ())
        if not templates:
            raise FactError(f"{fact.key}: family {fact.family!r} has no wordings")
        examples.extend(InstructionExample(prompt=question(fact, template), answer=fact.answer)
                        for template in templates)
    return examples


def fits(example: InstructionExample, tokenizer, context: int,
         format: ChatFormat | None = None) -> bool:
    """Whether the prompt and its answer leave the model room to answer at all."""
    chat = format or ChatFormat()
    prompt = len(tokenizer.encode(chat.prompt_text(example)))
    answer = len(tokenizer.encode(chat.answer_text(example)))
    return prompt + answer <= context


def split_wordings(held_out_per_family: int = 1) -> tuple[list[tuple[str, str]],
                                                          list[tuple[str, str]]]:
    """Hold out whole question wordings, so a recall number cannot be string matching."""
    if held_out_per_family < 1:
        raise FactError("hold out at least one wording per family")
    train: list[tuple[str, str]] = []
    held_out: list[tuple[str, str]] = []
    for family, templates in FAMILIES.items():
        if len(templates) <= held_out_per_family:
            raise FactError(f"{family}: holding out {held_out_per_family} leaves nothing to train on")
        held_out.extend((family, template) for template in templates[-held_out_per_family:])
        train.extend((family, template) for template in templates[:-held_out_per_family])
    return train, held_out


def split_facts(facts: list[Fact], held_out_fraction: float = 0.25,
                seed: int = 0) -> tuple[list[Fact], list[Fact]]:
    """Hold out whole facts, so the model is asked about something it was never told."""
    if not 0.0 < held_out_fraction < 1.0:
        raise FactError("held out fraction must be between zero and one")
    ordered = sorted(facts, key=lambda fact: fact.key)
    rng = random.Random(seed)
    shuffled = ordered[:]
    rng.shuffle(shuffled)
    count = max(1, round(len(shuffled) * held_out_fraction))
    if count >= len(shuffled):
        raise FactError("holding out that much leaves nothing to train on")
    held_out = {fact.key for fact in shuffled[:count]}
    return ([fact for fact in ordered if fact.key not in held_out],
            [fact for fact in ordered if fact.key in held_out])


def wordings_for(template_pairs: list[tuple[str, str]]) -> dict[str, tuple[str, ...]]:
    """Turn a split's (family, template) pairs into the mapping ``training_examples`` wants."""
    grouped: dict[str, list[str]] = {}
    for family, template in template_pairs:
        grouped.setdefault(family, []).append(template)
    return {family: tuple(templates) for family, templates in grouped.items()}
