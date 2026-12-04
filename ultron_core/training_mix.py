"""Mix locally generated maths with imported maths at a *declared* ratio.

The owner authorised using open-source maths data. The risk that decision creates
is not licensing - it is that an imported row quietly starts behaving like a
locally generated one: counted in the same topic, verified by nothing, and
impossible to tell apart six months later.

So a mixed row always states where it came from:

===================================  =====================================  ===========================
kind                                 ``validation_status``                  verified by
===================================  =====================================  ===========================
``generated``                        ``locally_generated_replayed``         the generator, replayed from
                                                                            its recorded parameters
``trace``                            ``derived_axiom_trace_audited``        ``axioms.check_equation_step``
                                                                            on every step
``imported``                         ``imported_arithmetic_annotations_``   every ``<<expr=result>>``
                                     ``verified``                           recomputed exactly
===================================  =====================================  ===========================

Nothing here trusts the file it reads. ``read_mixed_dataset`` re-verifies each
row by kind, recomputes its ``row_id``, and refuses a row whose kind does not
match the check applied to it.

The ratio is declared up front and enforced: ``plan_mix`` refuses to reweight
silently when a source is short, because an undeclared 95/5 mix is exactly how
"we only added a little external data" becomes false.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import sys

from . import axioms
from .dataset_math_validation import validate_generated_math_sample
from .data_generation import example_identity_digest

MIX_SCHEMA_VERSION = 1

KINDS: dict[str, str] = {
    "generated": "locally_generated_replayed",
    "trace": "derived_axiom_trace_audited",
    "imported": "imported_arithmetic_annotations_verified",
    # Imported rows whose answer is re-derived from the question by
    # ultron_core.answer_checking: no worked steps to audit, but the answer is
    # recomputed here, on this machine, exactly.
    "recomputed": "imported_answer_recomputed",
}

# What tools/import_open_math_dataset.py writes on the rows it keeps. The mixed
# row carries the distinct status above, so "imported" is visible at a glance
# even to a reader who never opened the manifest.
IMPORTED_SOURCE_VALIDATION = "arithmetic_annotations_verified"
RECOMPUTED_SOURCE_VALIDATION = "independently_recomputed"

# Rows that came from someone else's corpus, in either verification flavour.
EXTERNAL_KINDS = ("imported", "recomputed")

# A mix may not be mostly external data unless the owner declares it and edits
# MAX_IMPORTED_SHARE. The default keeps "our data plus some borrowed maths" true.
MAX_IMPORTED_SHARE = Fraction(1, 2)

MAX_ROWS = 100_000
MAX_PROMPT_CHARS = 800
MAX_TARGET_CHARS = 2000
MAX_ANSWER_CHARS = 64


class MixError(ValueError):
    """A mix was refused: wrong share, short source, or a row that failed re-check."""


# --------------------------------------------------------------------------- #
# rows
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TrainingRow:
    """One training row that remembers what it is and who verified it."""

    kind: str
    topic: str
    prompt: str
    target: str
    answer: str
    provenance: str
    source_ref: str
    detail: dict

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise MixError(f"unknown row kind {self.kind!r}")
        for name, value, limit in (
            ("prompt", self.prompt, MAX_PROMPT_CHARS),
            ("target", self.target, MAX_TARGET_CHARS),
            ("answer", self.answer, MAX_ANSWER_CHARS),
        ):
            if not isinstance(value, str) or not value.strip():
                raise MixError(f"row {name} must be a non-empty string")
            if len(value) > limit:
                raise MixError(f"row {name} of {len(value)} chars exceeds {limit}")
        if not isinstance(self.topic, str) or not self.topic.strip():
            raise MixError("row topic must be a non-empty string")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise MixError("a row must keep its provenance")
        if not isinstance(self.source_ref, str) or not self.source_ref:
            raise MixError("a row must name its source")
        if not isinstance(self.detail, dict):
            raise MixError("row detail must be a mapping")
        # Deep-copy: a caller (or a reader) holding the list it passed in must not
        # be able to edit a verified row afterwards through that alias.
        object.__setattr__(self, "detail", copy.deepcopy(dict(self.detail)))
        verify_row(self)

    @property
    def validation_status(self) -> str:
        return KINDS[self.kind]

    @property
    def has_steps(self) -> bool:
        return bool(self.detail.get("steps"))

    @property
    def row_id(self) -> str:
        payload = {
            "mix_schema_version": MIX_SCHEMA_VERSION,
            "kind": self.kind,
            "topic": self.topic,
            "prompt": self.prompt,
            "target": self.target,
            "answer": self.answer,
            "provenance": self.provenance,
            "source_ref": self.source_ref,
            "detail": self.detail,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            "mix_schema_version": MIX_SCHEMA_VERSION,
            "row_id": self.row_id,
            "kind": self.kind,
            "validation_status": self.validation_status,
            "topic": self.topic,
            "prompt": self.prompt,
            "target": self.target,
            "answer": self.answer,
            "has_steps": self.has_steps,
            "provenance": self.provenance,
            "source_ref": self.source_ref,
            "detail": copy.deepcopy(self.detail),
        }


# --------------------------------------------------------------------------- #
# building rows from the three sources
# --------------------------------------------------------------------------- #


def _normalise(text: str) -> str:
    return " ".join(str(text).split())


def row_from_generated(example) -> TrainingRow:
    """A core/bridge ``MathExample``, re-derived from its generation parameters."""
    row = example.to_dict()
    if row.get("validation_status") != "semantically_checked":
        raise MixError(f"{example.example_id} was already rejected by the generator")
    payload = {
        "generator_version": row["generator_version"],
        "seed": row["seed"],
        "index": row["index"],
        "topic": row["topic"],
        "input_text": row["input_text"],
        "target_text": row["target_text"],
        "generation_parameters": row["generation_parameters"],
    }
    if example_identity_digest(payload) != example.example_id:
        raise MixError("generated row id does not match its canonical content")
    return TrainingRow(
        kind="generated",
        topic=example.topic,
        prompt=example.input_text,
        target=example.target_text,
        answer=example.exact_answer,
        provenance=example.provenance,
        source_ref=example.example_id,
        detail={
            "example_id": example.example_id,
            "seed": example.seed,
            "index": example.index,
            "generator_version": example.generator_version,
            "topic": example.topic,
            "input_text": example.input_text,
            "target_text": example.target_text,
            "exact_answer": example.exact_answer,
            "difficulty": example.difficulty,
            "generation_parameters": row["generation_parameters"],
        },
    )


def row_from_trace(trace) -> TrainingRow:
    """An ``AxiomTrace``: prompt, checked steps, answer - re-audited on the way in."""
    from .axiom_traces import TraceError, render_target, verify_trace

    try:
        verify_trace(trace)
    except TraceError as exc:
        raise MixError(f"trace failed re-audit: {exc}") from exc
    return TrainingRow(
        kind="trace",
        topic=trace.topic,
        prompt=trace.prompt,
        target=render_target(trace),
        answer=trace.answer,
        provenance=trace.provenance,
        source_ref=trace.trace_id,
        detail={
            "trace": trace.to_dict(),
            "steps": [step.equation for step in trace.steps],
            "axioms": list(trace.axiom_names),
        },
    )


def row_from_imported(record) -> TrainingRow:
    """An already-verified importer row; its arithmetic is recomputed here again."""
    if not isinstance(record, dict):
        raise MixError("imported record must be a mapping")
    if record.get("validation") == RECOMPUTED_SOURCE_VALIDATION:
        return _row_from_recomputed(record)
    question, answer = record.get("question"), record.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str):
        raise MixError("imported record needs a question and an answer")
    steps = record.get("steps") or []
    if not isinstance(steps, list) or any(not isinstance(step, str) for step in steps):
        raise MixError("imported steps must be strings")
    if record.get("validation") != IMPORTED_SOURCE_VALIDATION:
        raise MixError(
            f"imported record claims validation {record.get('validation')!r}, "
            f"not {IMPORTED_SOURCE_VALIDATION!r}; only the importer's verified rows "
            "may enter a mix"
        )
    for field in ("license", "attribution", "provenance"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise MixError(f"imported record must record {field}")
    target = "\n".join([*(f"step: {step}" for step in steps), f"answer: {answer}"]) \
        if steps else answer
    return TrainingRow(
        kind="imported",
        topic=f"imported_{record.get('source') or 'unknown'}",
        prompt=_normalise(question),
        target=target,
        answer=answer.strip(),
        provenance=record["provenance"],
        source_ref=str(record.get("id") or ""),
        detail={
            "steps": steps,
            "annotations_verified": record.get("annotations_verified"),
            "equation": record.get("equation"),
            "license": record["license"],
            "attribution": record["attribution"],
        },
    )


def _row_from_recomputed(record) -> TrainingRow:
    """A row whose answer is re-derivable from its question (no worked steps)."""
    question, answer = record.get("question"), record.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str):
        raise MixError("a recomputed row needs a question and an answer")
    for field in ("license", "attribution", "provenance", "checker", "module"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise MixError(f"a recomputed row must record {field}")
    source = record.get("source") or "external"
    if not isinstance(source, str) or not source.strip():
        raise MixError("a recomputed row must name its source")
    return TrainingRow(
        kind="recomputed",
        topic=f"imported_{source}",
        prompt=_normalise(question),
        target=answer.strip(),
        answer=answer.strip(),
        provenance=record["provenance"],
        source_ref=str(record.get("id") or ""),
        detail={
            "checker": record["checker"],
            "module": record["module"],
            "license": record["license"],
            "attribution": record["attribution"],
            "validation": RECOMPUTED_SOURCE_VALIDATION,
        },
    )


# --------------------------------------------------------------------------- #
# verification: runs at construction and again on read
# --------------------------------------------------------------------------- #


def _verify_generated_row(row: TrainingRow) -> None:
    detail = row.detail
    payload = {
        key: detail.get(key)
        for key in ("generator_version", "seed", "index", "topic", "input_text",
                    "target_text", "exact_answer", "difficulty", "generation_parameters")
    }
    if not validate_generated_math_sample(payload):
        raise MixError(
            "generated row does not reconstruct from its generation parameters; "
            "either the parameters or the answer was edited"
        )
    digest = {
        key: payload[key]
        for key in ("generator_version", "seed", "index", "topic", "input_text",
                    "target_text", "generation_parameters")
    }
    if example_identity_digest(digest) != detail.get("example_id"):
        raise MixError("generated row id does not match its canonical content")
    if (payload["input_text"] != row.prompt or payload["exact_answer"] != row.answer
            or payload["target_text"] != row.target):
        raise MixError("generated row text disagrees with its generation parameters")


def _verify_trace_row(row: TrainingRow) -> None:
    from .axiom_traces import TraceError, from_row, render_target

    stored = row.detail.get("trace")
    if not isinstance(stored, dict):
        raise MixError("trace row has no stored trace")
    try:
        trace = from_row(stored)  # re-audits every step
    except TraceError as exc:
        raise MixError(f"trace row failed re-audit: {exc}") from exc
    if render_target(trace) != row.target or trace.answer != row.answer:
        raise MixError("trace row text disagrees with its audited trace")
    if trace.prompt != row.prompt:
        raise MixError("trace row prompt disagrees with its audited trace")


def _verify_imported_row(row: TrainingRow) -> None:
    steps = row.detail.get("steps") or []
    checked = 0
    for step in steps:
        pairs = axioms.ANNOTATION.findall(step)
        if not pairs:
            continue
        audit = axioms.audit_prose_step(step)
        if audit["verdict"] != "valid":
            raise MixError(f"imported step failed recomputation: {step[:80]!r}")
        checked += len(pairs)
    equation = row.detail.get("equation")
    if equation:
        if not axioms.equivalent(equation, row.answer):
            raise MixError("imported equation does not equal the stated answer")
        checked += 1
    if not checked:
        raise MixError("imported row states no arithmetic that can be recomputed")
    try:
        axioms.canonical(row.answer)  # an answer that is not an exact number is refused
    except axioms.AxiomError as exc:
        raise MixError(f"imported answer is not an exact number: {exc}") from exc


def _verify_recomputed_row(row: TrainingRow) -> None:
    """Re-derive the answer from the question; the stored checker must agree."""
    from .answer_checking import identify_and_check

    verdict = identify_and_check(row.prompt, row.answer)
    if verdict["verified"] is not True:
        raise MixError(f"answer does not recompute: {verdict['reason']}")
    stored = row.detail.get("checker")
    if stored and stored != verdict["checker"]:
        raise MixError(
            f"row says {stored!r} verified it, but {verdict['checker']!r} does")


VERIFIERS = {
    "generated": _verify_generated_row,
    "trace": _verify_trace_row,
    "imported": _verify_imported_row,
    "recomputed": _verify_recomputed_row,
}


def verify_row(row: TrainingRow) -> dict:
    """Re-derive whatever the row claims, by kind. Never trusts the row."""
    if not isinstance(row, TrainingRow):
        raise MixError("verify_row needs a TrainingRow")
    VERIFIERS[row.kind](row)
    return {"verified": True, "kind": row.kind,
            "validation_status": KINDS[row.kind]}


# --------------------------------------------------------------------------- #
# the declared ratio
# --------------------------------------------------------------------------- #


def parse_ratio(text: str) -> Fraction:
    """``"70:30"`` -> ``Fraction(7, 10)`` — the *local* share."""
    if not isinstance(text, str) or ":" not in text:
        raise MixError("a ratio looks like '70:30' (local:imported)")
    left, right = text.split(":", 1)
    try:
        local, imported = Fraction(left.strip()), Fraction(right.strip())
    except (ValueError, ZeroDivisionError) as exc:
        raise MixError(f"ratio parts must be numbers: {text!r}") from exc
    if local <= 0 or imported <= 0:
        raise MixError("both parts of the ratio must be positive")
    total = local + imported
    return local / total


@dataclass(frozen=True)
class MixPolicy:
    """A declared local share, enforced on the way out."""

    local_share: Fraction
    imported_share_ceiling: Fraction = MAX_IMPORTED_SHARE

    def __post_init__(self) -> None:
        share = Fraction(self.local_share)
        if not 0 < share < 1:
            raise MixError("local share must be strictly between 0 and 1")
        object.__setattr__(self, "local_share", share)
        ceiling = Fraction(self.imported_share_ceiling)
        if not 0 < ceiling < 1:
            raise MixError("imported share ceiling must be strictly between 0 and 1")
        if 1 - share > ceiling:
            raise MixError(
                f"a {float(1 - share):.0%} imported share exceeds the "
                f"{float(ceiling):.0%} ceiling; raise it deliberately or lower the import share"
            )


@dataclass(frozen=True)
class MixPlan:
    """Exactly which rows go in, in which order, at which achieved ratio."""

    rows: tuple[TrainingRow, ...]
    declared_local_share: Fraction
    local_count: int
    imported_count: int
    binding: str = "local"

    @property
    def achieved_local_share(self) -> Fraction:
        total = self.local_count + self.imported_count
        return Fraction(self.local_count, total) if total else Fraction(0)

    @property
    def counts_by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in self.rows:
            counts[row.kind] = counts.get(row.kind, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> dict:
        return {
            "rows": len(self.rows),
            "counts_by_kind": self.counts_by_kind,
            "declared_local_share": float(self.declared_local_share),
            "achieved_local_share": float(self.achieved_local_share),
            "declared_ratio": _ratio_text(self.declared_local_share),
            "achieved_ratio": _ratio_text(self.achieved_local_share),
            "binding": self.binding,
        }


def _ratio_text(share: Fraction) -> str:
    """Percentages, so a declared 70:30 is reported as 70:30 and not as 7:3."""
    share = Fraction(share)
    local = round(share * 100)
    return f"{local}:{100 - local}"


def plan_mix(local_rows, imported_rows, policy: MixPolicy, *, seed: int = 7,
             target_rows: int | None = None) -> MixPlan:
    """Interleave local (generated + trace) and imported rows at the declared share.

    Deterministic for a given seed and inputs. With ``target_rows`` the plan is
    exact: if a source cannot fill its declared slot, it fails and says by how
    much, instead of quietly shrinking or reweighting. Without it the mix grows
    to the largest size the declared ratio allows and ``binding`` reports which
    source stopped it.
    """
    local = [row for row in local_rows if isinstance(row, TrainingRow)]
    imported = [row for row in imported_rows if isinstance(row, TrainingRow)]
    if len(local) != len(tuple(local_rows)):
        raise MixError("local rows must all be TrainingRow instances")
    if len(imported) != len(tuple(imported_rows)):
        raise MixError("imported rows must all be TrainingRow instances")
    if not local or not imported:
        raise MixError("a mix needs at least one row of each kind")
    for row in local:
        if row.kind in EXTERNAL_KINDS:
            raise MixError("a row built from an imported source cannot sit in the local list")
    for row in imported:
        if row.kind not in EXTERNAL_KINDS:
            raise MixError(
                f"the imported list may only hold external rows ({list(EXTERNAL_KINDS)}), "
                f"not {row.kind!r}")

    share = policy.local_share
    available_local = int(len(local) / share)
    available_imported = int(len(imported) / (1 - share))
    if target_rows is None:
        total_rows = min(available_local, available_imported)
        binding = "local" if available_local <= available_imported else "imported"
    else:
        if isinstance(target_rows, bool) or not isinstance(target_rows, int) or target_rows < 2:
            raise MixError("target_rows must be an integer of at least 2")
        total_rows = target_rows
        binding = "requested"
    if total_rows < 2:
        raise MixError("the declared ratio and the available rows cannot fill two rows")
    local_count = round(total_rows * share)
    imported_count = total_rows - local_count
    if local_count == 0 or imported_count == 0:
        raise MixError("the declared ratio rounds one source down to zero rows")
    if local_count > len(local):
        raise MixError(
            f"declared {_ratio_text(share)} needs {local_count} local rows, only {len(local)} available"
        )
    if imported_count > len(imported):
        raise MixError(
            f"declared {_ratio_text(share)} needs {imported_count} imported rows, "
            f"only {len(imported)} available"
        )

    if total_rows > MAX_ROWS:
        raise MixError(f"{total_rows} rows exceeds the {MAX_ROWS}-row cap")

    rng = random.Random(seed)
    chosen_local = list(local)
    chosen_imported = list(imported)
    rng.shuffle(chosen_local)
    rng.shuffle(chosen_imported)
    chosen_local = chosen_local[:local_count]
    chosen_imported = chosen_imported[:imported_count]

    # Interleave by a running deficit so the ratio holds in every prefix window,
    # not just in the total: a model trained on a concatenated file would
    # otherwise see all of one source first.
    interleaved: list[TrainingRow] = []
    seen_local = 0
    seen_imported = 0
    for position in range(1, local_count + imported_count + 1):
        want_local = round(position * share)
        if seen_local < want_local and seen_local < local_count:
            interleaved.append(chosen_local[seen_local])
            seen_local += 1
        elif seen_imported < imported_count:
            interleaved.append(chosen_imported[seen_imported])
            seen_imported += 1
        else:  # pragma: no cover - only reachable if the arithmetic above drifts
            raise MixError("interleave ran out of a source; refusing to emit a short mix")

    plan = MixPlan(rows=tuple(interleaved), declared_local_share=share,
                   local_count=local_count, imported_count=imported_count,
                   binding=binding)
    if abs(plan.achieved_local_share - share) > Fraction(1, total_rows + 1):
        raise MixError("achieved ratio drifted from the declared one")  # pragma: no cover
    return plan


# --------------------------------------------------------------------------- #
# dataset on disk
# --------------------------------------------------------------------------- #


def write_mixed_dataset(path, plan: MixPlan, *, seed: int = 7) -> dict:
    """Write the JSONL and its manifest; re-verify every row before writing."""
    if not isinstance(plan, MixPlan) or not plan.rows:
        raise MixError("write_mixed_dataset needs a non-empty MixPlan")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    lines: list[str] = []
    for row in plan.rows:
        verify_row(row)  # fail the write, not the training run
        line = json.dumps(row.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
        lines.append(line)
        digest.update(line.encode("utf-8"))
    payload = "".join(lines).encode("utf-8")
    temp = target.with_name("." + target.name + ".incoming")
    temp.write_bytes(payload)
    temp.replace(target)

    imported_sources = sorted({
        f"{row.detail.get('attribution', '?')} ({row.detail.get('license', '?')})"
        for row in plan.rows if row.kind in EXTERNAL_KINDS
    })
    manifest = {
        "mix_schema_version": MIX_SCHEMA_VERSION,
        "tool": "ultron_core.training_mix",
        "seed": seed,
        "rows": len(plan.rows),
        "bytes": len(payload),
        "dataset_sha256": digest.hexdigest(),
        **plan.summary(),
        "validation_status_by_kind": {kind: KINDS[kind] for kind in plan.counts_by_kind},
        "imported_sources": imported_sources,
        "note": (
            "imported rows are arithmetic-annotation-verified, not generator-verified; "
            "validation_status on each row says which check passed"
        ),
    }
    Path(str(target) + ".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def from_dict(payload) -> TrainingRow:
    """Rebuild and re-verify one stored row. The stored ``row_id`` is checked too."""
    if not isinstance(payload, dict):
        raise MixError("a mixed row must be a mapping")
    if payload.get("mix_schema_version") != MIX_SCHEMA_VERSION:
        raise MixError(
            f"unsupported mix schema {payload.get('mix_schema_version')!r}"
        )
    kind = payload.get("kind")
    if KINDS.get(kind) != payload.get("validation_status"):
        raise MixError(
            f"row claims kind {kind!r} with status {payload.get('validation_status')!r}; "
            "the two must agree, so a row cannot relabel itself"
        )
    row = TrainingRow(
        kind=kind,
        topic=payload.get("topic"),
        prompt=payload.get("prompt"),
        target=payload.get("target"),
        answer=payload.get("answer"),
        provenance=payload.get("provenance"),
        source_ref=payload.get("source_ref"),
        detail=payload.get("detail") if isinstance(payload.get("detail"), dict) else {},
    )
    if row.row_id != payload.get("row_id"):
        raise MixError("row_id does not match the row's content; it was edited after writing")
    return row


def read_mixed_dataset(path, *, limit: int | None = None) -> tuple[TrainingRow, ...]:
    """Load and re-verify a mixed dataset. Stored summaries are not trusted."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"mixed dataset not found: {source}")
    manifest_path = Path(str(source) + ".manifest.json")
    manifest = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset_sha256"):
            # Checked before parsing: a whole-file edit should be reported as an
            # edit, not as an arbitrary row that happens to fail first.
            actual = hashlib.sha256(source.read_bytes()).hexdigest()
            if actual != manifest["dataset_sha256"]:
                raise MixError(
                    "mixed dataset does not match its manifest digest; the file changed "
                    "after it was written"
                )
    rows = []
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MixError(f"line {number} is not JSON: {exc}") from exc
        try:
            rows.append(from_dict(payload))
        except MixError as exc:
            raise MixError(f"line {number}: {exc}") from exc
        if limit is not None and len(rows) >= limit:
            break
    if manifest is not None and limit is None:
        if manifest.get("rows") is not None and len(rows) != manifest["rows"]:
            raise MixError(
                f"manifest says {manifest['rows']} rows, file has {len(rows)}"
            )
    return tuple(rows)


def summarize(rows) -> dict:
    """What a reader needs: per-kind counts, statuses, and step coverage."""
    items = tuple(rows)
    counts: dict[str, int] = {}
    statuses: dict[str, int] = {}
    topics: dict[str, int] = {}
    with_steps = 0
    for row in items:
        counts[row.kind] = counts.get(row.kind, 0) + 1
        statuses[row.validation_status] = statuses.get(row.validation_status, 0) + 1
        topics[row.topic] = topics.get(row.topic, 0) + 1
        with_steps += 1 if row.has_steps else 0
    total = len(items)
    imported = counts.get("imported", 0)
    return {
        "rows": total,
        "counts_by_kind": dict(sorted(counts.items())),
        "validation_status": dict(sorted(statuses.items())),
        "topics": dict(sorted(topics.items(), key=lambda kv: -kv[1])),
        "rows_with_steps": with_steps,
        "rows_without_steps": total - with_steps,
        "imported_share": (imported / total) if total else None,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mix locally generated maths with imported maths at a declared ratio."
    )
    parser.add_argument("--generated", type=int, default=0,
                        help="how many locally generated rows to build")
    parser.add_argument("--traces", type=int, default=0,
                        help="how many axiom-traced rows to build")
    parser.add_argument("--imported", default="",
                        help="path to an importer JSONL (data/external/*.jsonl)")
    parser.add_argument("--ratio", default="70:30", help="local:imported (default 70:30)")
    parser.add_argument("--out", default="", help="write the mixed dataset here")
    parser.add_argument("--rows", type=int, default=0,
                        help="exact row count (0 = as many as the ratio allows)")
    parser.add_argument("--verify", default="", help="re-verify an existing mixed dataset")
    parser.add_argument("--seed", type=int, default=7, help="generation and mixing seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.verify:
            rows = read_mixed_dataset(args.verify)
            print(json.dumps(summarize(rows), indent=2))
            print(f"re-verified {len(rows)} rows by kind; nothing was taken on trust", file=sys.stderr)
            return 0

        if not args.imported or not args.out:
            build_parser().print_help()
            return 2

        imported_path = Path(args.imported)
        if not imported_path.is_file():
            print(f"error: imported source not found: {imported_path}", file=sys.stderr)
            return 2
        imported_rows = [
            row_from_imported(json.loads(line))
            for line in imported_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

        local_rows = []
        if args.generated:
            from .data_generation import generate_examples

            local_rows += [row_from_generated(example) for example in
                           generate_examples(seed=args.seed, count=args.generated)]
        if args.traces:
            from .axiom_traces import generate_traces

            local_rows += [row_from_trace(trace) for trace in
                           generate_traces(args.traces, seed=args.seed)]

        policy = MixPolicy(local_share=parse_ratio(args.ratio))
        plan = plan_mix(local_rows, imported_rows, policy, seed=args.seed,
                        target_rows=args.rows or None)
        manifest = write_mixed_dataset(args.out, plan, seed=args.seed)
        print(json.dumps(manifest, indent=2))
        return 0
    except (MixError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, MixError) else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
