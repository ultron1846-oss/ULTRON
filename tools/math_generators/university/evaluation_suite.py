"""Evaluation-only suite for independently validated university generator topics.

This module creates bounded synthetic fixtures and exact canonical-answer score
reports. It never invokes a model, writes a corpus, or performs training.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Mapping

from .generators import TOPICS, generate, verify

ROOT = Path(__file__).resolve().parents[1]
_MAX_SEED = (2**31) - 1
_MAX_EXAMPLES_PER_TOPIC = 10
_REVISION_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\\Z")


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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


def independently_validated_university_topics() -> tuple[str, ...]:
    """Return topics backed by the committed independent-validation evidence."""
    registry = _read_json(ROOT / "university" / "registry.json")
    evidence_manifest = _read_json(ROOT / "validation_manifest.json")
    rows = registry.get("topics")
    evidence = evidence_manifest.get("independent_validation")
    if not isinstance(rows, list) or not isinstance(evidence, dict):
        raise ValueError("university registry or validation evidence has an invalid schema")

    topics: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("university registry contains a non-object row")
        topic = row.get("topic")
        catalog_id = row.get("catalog_id")
        if row.get("independent_validation_status") != "independently_validated":
            continue
        if row.get("has_generator") is not True or topic not in TOPICS:
            raise ValueError(f"independent validation is declared for unavailable topic {topic!r}")
        records = evidence.get(catalog_id)
        if not isinstance(records, list) or not records:
            raise ValueError(f"independent validation evidence is missing for {catalog_id!r}")
        if any(
            not isinstance(item, dict)
            or not all(isinstance(item.get(key), str) and item[key] for key in ("path", "test", "validator"))
            for item in records
        ):
            raise ValueError(f"independent validation evidence is malformed for {catalog_id!r}")
        topics.append(topic)

    if len(topics) != len(set(topics)):
        raise ValueError("university registry contains duplicate independently validated topics")
    return tuple(sorted(topics))


def _validation_evidence_by_topic() -> dict[str, list[dict[str, str]]]:
    registry = _read_json(ROOT / "university" / "registry.json")
    evidence_manifest = _read_json(ROOT / "validation_manifest.json")
    evidence = evidence_manifest["independent_validation"]
    result: dict[str, list[dict[str, str]]] = {}
    for row in registry["topics"]:
        topic = row["topic"]
        if row.get("independent_validation_status") == "independently_validated":
            result[topic] = sorted(
                evidence[row["catalog_id"]],
                key=lambda item: (item["path"], item["test"], item["validator"]),
            )
    return result


def _validate_revision(benchmark_revision: str) -> None:
    if not isinstance(benchmark_revision, str) or not _REVISION_PATTERN.fullmatch(benchmark_revision):
        raise ValueError("benchmark_revision must be an immutable 40- or 64-character lowercase hex SHA")


def _example_record(problem: dict, evidence: list[dict[str, str]]) -> dict:
    answer = problem.get("answer")
    if not isinstance(answer, str):
        raise ValueError("university generator answer must be a string")
    return {
        "example_id": problem["id"],
        "topic": problem["topic"],
        "seed": problem["seed"],
        "difficulty": problem["difficulty"],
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
    """Build a bounded suite for topics with committed independent test evidence.

    Generated problems remain in memory. The manifest stores IDs and hashes,
    not raw prompts or answers. This is an evaluation-fixture builder, not a
    model benchmark or a production/training-corpus writer.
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

    evidence_by_topic = _validation_evidence_by_topic()
    validated_topics = tuple(sorted(evidence_by_topic))
    selected_topics = tuple(sorted(validated_topics if topics is None else topics))
    if not selected_topics or len(selected_topics) != len(set(selected_topics)):
        raise ValueError("topics must be a non-empty sequence of unique topics")
    invalid_topics = [topic for topic in selected_topics if topic not in evidence_by_topic]
    if invalid_topics:
        raise ValueError(
            "topics must have committed independent-validation evidence; invalid: "
            + ", ".join(map(str, invalid_topics))
        )

    examples: list[dict] = []
    records: list[dict] = []
    for topic in selected_topics:
        evidence = evidence_by_topic[topic]
        for index in range(examples_per_topic):
            example_seed = seed + index
            problem = generate(example_seed, difficulty, topic)
            if problem.get("topic") != topic or not verify(problem):
                raise ArithmeticError(f"university generator verification failed for {topic!r}")
            examples.append(problem)
            records.append(_example_record(problem, evidence))

    if len({item["id"] for item in examples}) != len(examples):
        raise ValueError("university evaluation suite contains duplicate example IDs")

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
        "example_count": len(examples),
        "example_ids": sorted(item["id"] for item in examples),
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
) -> dict:
    """Score caller-supplied canonical answer strings; never invoke a model.

    Matching is exact after trimming outer whitespace. It does not perform
    symbolic equivalence, proof checking, or natural-language interpretation.
    """
    items = tuple(examples)
    ids = [item.get("id") for item in items]
    if not items or any(not isinstance(item_id, str) or not item_id for item_id in ids):
        raise ValueError("examples must be a non-empty sequence with string IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("examples contain duplicate IDs")
    known_ids = set(ids)
    unknown_ids = set(predictions) - known_ids
    if unknown_ids:
        raise ValueError("prediction IDs not present in evaluation set: " + ", ".join(sorted(unknown_ids)))

    summary = Counter()
    per_topic: dict[str, Counter] = {}
    for item in items:
        topic = item.get("topic")
        expected = item.get("answer")
        if not isinstance(topic, str) or not topic or not isinstance(expected, str):
            raise ValueError("each example must contain a topic and canonical string answer")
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
        if prediction.strip() == expected:
            summary["exact_correct"] += 1
            counts["exact_correct"] += 1
        else:
            summary["incorrect_answer"] += 1
            counts["incorrect_answer"] += 1

    total = summary["total"]
    valid = summary["valid_answers"]
    correct = summary["exact_correct"]
    return {
        "schema_version": 1,
        "scoring_method": "canonical_exact_string_match",
        "total": total,
        "attempted": summary["attempted"],
        "valid_answers": valid,
        "exact_correct": correct,
        "incorrect_answer": summary["incorrect_answer"],
        "malformed_output": summary["malformed_output"],
        "abstentions": summary["abstentions"],
        "coverage": summary["attempted"] / total,
        "valid_answer_rate": valid / total,
        "exact_accuracy_all": correct / total,
        "exact_accuracy_valid": correct / valid if valid else 0.0,
        "per_topic": {
            topic: {
                "total": counts["total"],
                "attempted": counts["attempted"],
                "valid_answers": counts["valid_answers"],
                "exact_correct": counts["exact_correct"],
                "incorrect_answer": counts["incorrect_answer"],
                "malformed_output": counts["malformed_output"],
                "abstentions": counts["abstentions"],
                "exact_accuracy_all": counts["exact_correct"] / counts["total"],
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
