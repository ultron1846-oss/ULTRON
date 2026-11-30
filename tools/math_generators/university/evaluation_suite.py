"""Evaluation-only suite for independently validated university generator topics.

This module creates bounded synthetic fixtures and exact canonical-answer score
reports. It never invokes a model, writes a corpus, or performs training.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import re
from typing import Iterable, Mapping

from ultron_core.answer_equivalence import compare_answer_equivalence

from .generators import TOPICS, generate, verify

ROOT = Path(__file__).resolve().parents[1]
_MAX_SEED = (2**31) - 1
_MAX_EXAMPLES_PER_TOPIC = 10
_REVISION_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def _json_default(value: object):
    if isinstance(value, Fraction):
        return {"$fraction": [value.numerator, value.denominator]}
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"evaluation registry is missing or malformed: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"evaluation registry must be an object: {path}")
    return value


def university_catalog_topics() -> tuple[str, ...]:
    """Return all catalog topic IDs, including not-yet-validated entries."""
    registry = _read_json(ROOT / "university" / "registry.json")
    rows = registry.get("topics")
    if not isinstance(rows, list):
        raise ValueError("university registry must contain a topic array")
    topics = [row.get("topic") for row in rows if isinstance(row, dict)]
    if any(not isinstance(topic, str) or not topic for topic in topics):
        raise ValueError("university registry contains an invalid topic ID")
    if len(topics) != len(set(topics)):
        raise ValueError("university registry contains duplicate topic IDs")
    return tuple(sorted(topics))


def _catalog_topic_evidence() -> dict[str, dict]:
    """Map catalog topic IDs to generator aliases and committed test evidence."""
    registry = _read_json(ROOT / "university" / "registry.json")
    validation_manifest = _read_json(ROOT / "validation_manifest.json")
    rows = registry.get("topics")
    evidence = validation_manifest.get("independent_validation")
    if not isinstance(rows, list) or not isinstance(evidence, dict):
        raise ValueError("university registry or validation evidence has an invalid schema")

    result: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("university registry contains a non-object row")
        if row.get("independent_validation_status") != "independently_validated":
            continue
        catalog_topic = row.get("topic")
        catalog_id = row.get("catalog_id")
        generator_topic = row.get("generator_topic", catalog_topic)
        if not isinstance(catalog_topic, str) or not catalog_topic:
            raise ValueError("independently validated catalog topic ID is invalid")
        if row.get("has_generator") is not True or generator_topic not in TOPICS:
            raise ValueError(
                f"independent validation is declared for unavailable generator {generator_topic!r}"
            )
        records = evidence.get(catalog_id)
        if not isinstance(records, list) or not records:
            raise ValueError(f"independent validation evidence is missing for {catalog_id!r}")
        if any(
            not isinstance(item, dict)
            or not all(
                isinstance(item.get(key), str) and item[key]
                for key in ("path", "test", "validator")
            )
            for item in records
        ):
            raise ValueError(f"independent validation evidence is malformed for {catalog_id!r}")
        result[catalog_topic] = {
            "catalog_id": catalog_id,
            "generator_topic": generator_topic,
            "evidence": sorted(
                records,
                key=lambda item: (item["path"], item["test"], item["validator"]),
            ),
        }

    if len(result) != len(set(result)):
        raise ValueError("university registry contains duplicate validated catalog topics")
    return dict(sorted(result.items()))


def independently_validated_university_topics() -> tuple[str, ...]:
    """Return catalog topics backed by committed independent-validation evidence."""
    return tuple(_catalog_topic_evidence())


def _validate_revision(benchmark_revision: str) -> None:
    if (
        not isinstance(benchmark_revision, str)
        or not _REVISION_PATTERN.fullmatch(benchmark_revision)
    ):
        raise ValueError("benchmark_revision must be an immutable 40- or 64-character lowercase hex SHA")


def _example_record(envelope: dict, evidence: list[dict[str, str]]) -> dict:
    problem = envelope["problem"]
    answer = problem.get("answer")
    if not isinstance(answer, str):
        raise ValueError("university generator answer must be a string")
    return {
        "example_id": envelope["id"],
        "catalog_id": envelope["catalog_id"],
        "catalog_topic": envelope["catalog_topic"],
        "generator_topic": envelope["generator_topic"],
        "generator_problem_id": problem["id"],
        "seed": envelope["seed"],
        "difficulty": envelope["difficulty"],
        "answer_sha256": _sha256_text(answer),
        "problem_sha256": _sha256_text(_canonical_json(problem)),
        "validation_evidence": evidence,
    }


def build_independently_validated_university_suite(
    *,
    seed: int,
    benchmark_revision: str,
    examples_per_topic: int = 1,
    difficulty: int = 1,
    topics: Iterable[str] | None = None,
) -> dict:
    """Build a bounded suite for catalog topics with independent test evidence.

    Catalog topic IDs may alias a generator topic. Each returned envelope has
    its own stable evaluation ID while retaining the canonical generator
    problem unchanged. Generated examples remain in memory.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"seed must be an integer in [0, {_MAX_SEED}]")
    if (
        isinstance(examples_per_topic, bool)
        or not isinstance(examples_per_topic, int)
        or not 1 <= examples_per_topic <= _MAX_EXAMPLES_PER_TOPIC
    ):
        raise ValueError(f"examples_per_topic must be in [1, {_MAX_EXAMPLES_PER_TOPIC}]")
    if seed + examples_per_topic - 1 > _MAX_SEED:
        raise ValueError("seed range exceeds the bounded university generator seed limit")
    if isinstance(difficulty, bool) or not isinstance(difficulty, int) or not 1 <= difficulty <= 5:
        raise ValueError("difficulty must be an integer from 1 through 5")
    _validate_revision(benchmark_revision)

    evidence_by_topic = _catalog_topic_evidence()
    validated_topics = tuple(evidence_by_topic)
    raw_topics = tuple(validated_topics if topics is None else topics)
    if any(not isinstance(topic, str) or not topic for topic in raw_topics):
        raise ValueError("topics must contain non-empty catalog topic strings")
    selected_topics = tuple(sorted(raw_topics))
    if not selected_topics or len(selected_topics) != len(set(selected_topics)):
        raise ValueError("topics must be a non-empty sequence of unique topics")
    invalid_topics = [topic for topic in selected_topics if topic not in evidence_by_topic]
    if invalid_topics:
        raise ValueError(
            "topics must have committed independent-validation evidence; invalid: "
            + ", ".join(invalid_topics)
        )

    examples: list[dict] = []
    records: list[dict] = []
    for catalog_topic in selected_topics:
        metadata = evidence_by_topic[catalog_topic]
        generator_topic = metadata["generator_topic"]
        for index in range(examples_per_topic):
            example_seed = seed + index
            problem = generate(example_seed, difficulty, generator_topic)
            if problem.get("topic") != generator_topic or not verify(problem):
                raise ArithmeticError(f"university generator verification failed for {catalog_topic!r}")
            envelope = {
                "id": f"evaluation-university-{catalog_topic}-{example_seed}-{difficulty}",
                "catalog_id": metadata["catalog_id"],
                "catalog_topic": catalog_topic,
                "generator_topic": generator_topic,
                "seed": example_seed,
                "difficulty": difficulty,
                "problem": problem,
            }
            examples.append(envelope)
            records.append(_example_record(envelope, metadata["evidence"]))

    example_ids = [item["id"] for item in examples]
    if len(set(example_ids)) != len(examples):
        raise ValueError("university evaluation suite contains duplicate evaluation IDs")

    registry = _read_json(ROOT / "university" / "registry.json")
    validation_manifest = _read_json(ROOT / "validation_manifest.json")
    payload = {
        "schema_version": 1,
        "suite_id": "ultron_university_independently_validated_v1",
        "seed": seed,
        "examples_per_topic": examples_per_topic,
        "difficulty": difficulty,
        "topics": list(selected_topics),
        "topic_counts": {topic: examples_per_topic for topic in selected_topics},
        "generator_topics": {
            topic: evidence_by_topic[topic]["generator_topic"] for topic in selected_topics
        },
        "example_count": len(examples),
        "example_ids": sorted(example_ids),
        "example_records": sorted(records, key=lambda item: item["example_id"]),
        "benchmark_revision": benchmark_revision,
        "university_registry_version": registry.get("version"),
        "validation_manifest_schema_version": validation_manifest.get("schema_version"),
        "university_registry_sha256": _sha256_text(_canonical_json(registry)),
        "validation_manifest_sha256": _sha256_text(_canonical_json(validation_manifest)),
        "independent_validation_evidence_bound": True,
    }
    digest = _sha256_text(_canonical_json(payload))
    return {
        "examples": tuple(examples),
        "manifest": {
            **payload,
            "manifest_sha256": digest,
            "evaluation_only": True,
            "generator_verification_passed": True,
            "predictions_scored": False,
            "model_evaluated": False,
            "training_performed": False,
            "corpus_written": False,
        },
    }


def verify_independently_validated_university_suite(
    suite: dict,
    *,
    benchmark_revision: str,
) -> dict:
    """Rebuild the deterministic suite and compare every problem and digest."""
    try:
        manifest = suite["manifest"]
        examples = tuple(suite["examples"])
        rebuilt = build_independently_validated_university_suite(
            seed=manifest["seed"],
            benchmark_revision=benchmark_revision,
            examples_per_topic=manifest["examples_per_topic"],
            difficulty=manifest["difficulty"],
            topics=manifest["topics"],
        )
        if examples != rebuilt["examples"]:
            return {"valid": False, "reason": "generated examples differ from deterministic replay"}
        if manifest != rebuilt["manifest"]:
            return {"valid": False, "reason": "suite manifest or SHA-256 fingerprint differs"}
        return {
            "valid": True,
            "example_count": manifest["example_count"],
            "manifest_sha256": manifest["manifest_sha256"],
            "model_evaluated": False,
            "training_performed": False,
        }
    except (KeyError, TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return {"valid": False, "reason": str(exc)}


def score_university_predictions(
    examples: Iterable[Mapping],
    predictions: Mapping[str, str | None],
    *,
    equivalence_mode: str = "exact",
) -> dict:
    """Score caller-supplied predictions without invoking a model.

    The exact mode matches canonical strings only. Bounded mode additionally
    accepts exact rational-value and polynomial-equivalence matches for
    supported answer types. Unsupported forms are reported as unverifiable.
    """
    if equivalence_mode not in {"exact", "bounded"}:
        raise ValueError("equivalence_mode must be 'exact' or 'bounded'")
    items = tuple(examples)
    ids = [item.get("id") for item in items]
    if not items or any(not isinstance(item_id, str) or not item_id for item_id in ids):
        raise ValueError("examples must be a non-empty sequence with string IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("examples contain duplicate IDs")
    if not isinstance(predictions, Mapping) or any(
        not isinstance(key, str) for key in predictions
    ):
        raise ValueError("predictions must be a mapping with string example IDs")
    known_ids = set(ids)
    unknown_ids = set(predictions) - known_ids
    if unknown_ids:
        raise ValueError("prediction IDs not present in evaluation set: " + ", ".join(sorted(unknown_ids)))

    summary = Counter()
    equivalence_methods = Counter()
    per_topic: dict[str, Counter] = {}
    for item in items:
        topic = item.get("catalog_topic")
        problem = item.get("problem")
        expected = problem.get("answer") if isinstance(problem, Mapping) else None
        answer_type = problem.get("answer_type", "") if isinstance(problem, Mapping) else ""
        if not isinstance(topic, str) or not topic or not isinstance(expected, str):
            raise ValueError("each suite example must contain a catalog topic and canonical string answer")
        counts = per_topic.setdefault(topic, Counter())
        counts["total"] += 1
        summary["total"] += 1
        prediction = predictions.get(item["id"])
        if prediction is None:
            summary["abstentions"] += 1
            counts["abstentions"] += 1
            continue
        summary["attempted"] += 1
        counts["attempted"] += 1
        if not isinstance(prediction, str) or not prediction.strip():
            summary["malformed_output"] += 1
            counts["malformed_output"] += 1
            continue
        summary["valid_answers"] += 1
        counts["valid_answers"] += 1

        if prediction.strip() == expected.strip():
            summary["exact_correct"] += 1
            summary["correct"] += 1
            counts["exact_correct"] += 1
            counts["correct"] += 1
            equivalence_methods["exact_string"] += 1
            continue

        if equivalence_mode == "exact":
            summary["incorrect_answer"] += 1
            counts["incorrect_answer"] += 1
            continue

        result = compare_answer_equivalence(expected, prediction, answer_type)
        if result.status == "equivalent":
            summary["equivalent_correct"] += 1
            summary["correct"] += 1
            counts["equivalent_correct"] += 1
            counts["correct"] += 1
            equivalence_methods[result.method] += 1
        elif result.status == "not_equivalent":
            summary["incorrect_answer"] += 1
            counts["incorrect_answer"] += 1
        else:
            summary["unverifiable_output"] += 1
            counts["unverifiable_output"] += 1
            reason_key = "unverifiable:" + (result.reason_code or "unknown")
            summary[reason_key] += 1

    total = summary["total"]
    valid = summary["valid_answers"]
    exact_correct = summary["exact_correct"]
    correct = summary["correct"]
    return {
        "schema_version": 1,
        "scoring_method": (
            "canonical_exact_string_match"
            if equivalence_mode == "exact"
            else "bounded_exact_rational_and_polynomial_equivalence"
        ),
        "equivalence_mode": equivalence_mode,
        "total": total,
        "attempted": summary["attempted"],
        "valid_answers": valid,
        "correct": correct,
        "exact_correct": exact_correct,
        "equivalent_correct": summary["equivalent_correct"],
        "incorrect_answer": summary["incorrect_answer"],
        "unverifiable_output": summary["unverifiable_output"],
        "unverifiable_reason_counts": {
            key.split(":", 1)[1]: value
            for key, value in sorted(summary.items())
            if key.startswith("unverifiable:")
        },
        "malformed_output": summary["malformed_output"],
        "abstentions": summary["abstentions"],
        "coverage": summary["attempted"] / total,
        "valid_answer_rate": valid / total,
        "exact_accuracy_all": exact_correct / total,
        "accuracy_all": correct / total,
        "exact_accuracy_valid": exact_correct / valid if valid else 0.0,
        "accuracy_valid": correct / valid if valid else 0.0,
        "equivalence_methods": dict(sorted(equivalence_methods.items())),
        "per_topic": {
            topic: {
                "total": counts["total"],
                "attempted": counts["attempted"],
                "valid_answers": counts["valid_answers"],
                "correct": counts["correct"],
                "exact_correct": counts["exact_correct"],
                "equivalent_correct": counts["equivalent_correct"],
                "incorrect_answer": counts["incorrect_answer"],
                "unverifiable_output": counts["unverifiable_output"],
                "malformed_output": counts["malformed_output"],
                "abstentions": counts["abstentions"],
                "exact_accuracy_all": counts["exact_correct"] / counts["total"],
                "accuracy_all": counts["correct"] / counts["total"],
            }
            for topic, counts in sorted(per_topic.items())
        },
        "predictions_are_caller_supplied": True,
        "model_invoked": False,
        "model_evaluated": False,
        "tools_invoked": False,
        "training_performed": False,
        "corpus_written": False,
    }
