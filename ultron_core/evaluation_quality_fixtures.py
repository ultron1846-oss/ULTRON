"""Metrics for independently labeled reasoning-quality fixtures; no model is run."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping

from .evaluation import _wilson_interval

_DIMENSIONS = ("invalid_premise", "explanation_consistent")


def evaluate_quality_fixture_predictions(
    fixtures: Mapping[str, Mapping[str, bool]],
    predictions: Mapping[str, Mapping[str, bool | None]],
    *,
    benchmark_manifest_sha256: str,
    fixture_manifest_sha256: str,
    label_provenance: str,
) -> dict:
    """Score caller-supplied binary judgements against frozen fixture labels.

    invalid_premise means the problem contains a contradictory, impossible,
    or insufficient premise according to the fixture's annotation policy.
    explanation_consistent means the explanation supports the final answer
    under the fixture's independent annotation policy. These are metric
    contracts, not automatic semantic validators or proof checkers.
    """
    for name, digest in (
        ("benchmark_manifest_sha256", benchmark_manifest_sha256),
        ("fixture_manifest_sha256", fixture_manifest_sha256),
    ):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    if not isinstance(label_provenance, str) or not label_provenance.strip():
        raise ValueError("label_provenance must identify the independent label source")
    if not isinstance(fixtures, Mapping) or not fixtures:
        raise ValueError("fixtures must be a non-empty mapping")
    if not isinstance(predictions, Mapping):
        raise TypeError("predictions must map fixture IDs to judgement records")
    if set(predictions) != set(fixtures):
        raise ValueError("predictions must cover every fixture ID exactly once")

    canonical_labels = []
    for fixture_id, labels in fixtures.items():
        if not isinstance(fixture_id, str) or not fixture_id.strip():
            raise ValueError("fixture IDs must be non-empty strings")
        if not isinstance(labels, Mapping) or set(labels) != set(_DIMENSIONS):
            raise ValueError("each fixture must contain exactly the required binary labels")
        if any(type(labels[name]) is not bool for name in _DIMENSIONS):
            raise ValueError("fixture reference labels must be booleans")
        canonical_labels.append([fixture_id, [labels[name] for name in _DIMENSIONS]])

    computed_fixture_digest = hashlib.sha256(
        json.dumps(sorted(canonical_labels), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if computed_fixture_digest != fixture_manifest_sha256:
        raise ValueError("fixture labels do not match fixture_manifest_sha256")

    reports = {}
    for dimension in _DIMENSIONS:
        tp = fp = tn = fn = abstentions = 0
        for fixture_id, labels in fixtures.items():
            record = predictions[fixture_id]
            if not isinstance(record, Mapping) or set(record) != set(_DIMENSIONS):
                raise ValueError("each prediction must contain exactly the required judgement fields")
            predicted = record[dimension]
            if predicted is None:
                abstentions += 1
                continue
            if type(predicted) is not bool:
                raise ValueError("predicted quality judgements must be bool or None")
            expected = labels[dimension]
            if predicted and expected:
                tp += 1
            elif predicted and not expected:
                fp += 1
            elif not predicted and not expected:
                tn += 1
            else:
                fn += 1

        answered = tp + fp + tn + fn
        positives = tp + fn
        negatives = tn + fp
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / positives if positives else None
        specificity = tn / negatives if negatives else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else None)
        reports[dimension] = {
            "total": len(fixtures),
            "answered": answered,
            "abstentions": abstentions,
            "coverage": answered / len(fixtures),
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
            "accuracy_answered": (tp + tn) / answered if answered else None,
            "accuracy_confidence_interval_95": _wilson_interval(tp + tn, answered),
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
        }

    return {
        "schema_version": 1,
        "report_kind": "independently_labeled_reasoning_quality_fixture_metrics",
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "fixture_manifest_sha256": fixture_manifest_sha256,
        "label_provenance": label_provenance.strip(),
        "independent_label_review_required": True,
        "metrics": reports,
        "model_invoked": False,
        "training_performed": False,
        "proof_verified": False,
        "limitations": [
            "Fixture labels and predictions are caller-supplied; no model or semantic checker is invoked.",
            "Invalid-premise detection is scored against the fixture's annotation policy, not automatically determined.",
            "Explanation consistency is an externally judged binary label; it does not verify formal proof validity or full derivation correctness.",
            "Final evaluation fixtures must not be used to tune prompts, thresholds, or model selection.",
        ],
    }
