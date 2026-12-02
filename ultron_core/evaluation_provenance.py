"""Strict provenance envelope for future approved checkpoint evaluations."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping

_SHA256 = re.compile(r"[0-9a-f]{64}")


def _canonical_digest(value: object, field: str) -> str:
    try:
        payload = json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be canonical JSON data without NaN or infinity") from exc
    return hashlib.sha256(payload).hexdigest()


def bind_evaluation_report_provenance(
    evaluation_report: Mapping,
    provenance: Mapping[str, object],
) -> dict:
    """Create a reproducible metadata binding; does not inspect checkpoint bytes.

    This function is a report-contract validator for a future approved run.
    It neither loads a checkpoint nor invokes ULTRON. Artifact-byte integrity
    must be verified by the checkpoint loader and recorded separately.

    Note: :mod:`ultron_core.evaluation` defines a sibling
    ``bind_evaluation_report_provenance`` with a different signature and a
    different envelope schema (``provenance_kind`` with digest-valued
    ``inference_settings_sha256`` and string ``runtime``/``device``).
    Consumers must not mix the two envelope shapes.
    """
    if not isinstance(evaluation_report, Mapping):
        raise TypeError("evaluation_report must be a mapping")
    if not isinstance(provenance, Mapping):
        raise TypeError("provenance must be a mapping")
    if evaluation_report.get("schema_version") != 5:
        raise ValueError("evaluation_report schema_version must be 5")
    if evaluation_report.get("scoring_version") != "ultron_exact_answer_scoring_v5":
        raise ValueError("evaluation_report scoring version is unsupported")
    manifest_hash = evaluation_report.get("benchmark_manifest_sha256")
    if not isinstance(manifest_hash, str) or not _SHA256.fullmatch(manifest_hash):
        raise ValueError("evaluation_report must be bound to a frozen benchmark SHA-256")
    if evaluation_report.get("model_evaluated") is not True:
        raise ValueError("provenance binding requires a model-evaluated report")
    if evaluation_report.get("training_performed") is not False:
        raise ValueError("evaluation report must explicitly state training_performed=False")

    required = {
        "checkpoint_sha256", "model_config_sha256", "tokenizer_sha256",
        "task_serialization_sha256", "inference_settings", "runtime",
        "tools_enabled",
    }
    if set(provenance) != required:
        raise ValueError("provenance fields do not match the required schema")
    for field in (
        "checkpoint_sha256", "model_config_sha256", "tokenizer_sha256",
        "task_serialization_sha256",
    ):
        value = provenance[field]
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    if provenance["tools_enabled"] is not False:
        raise ValueError("model-only provenance requires tools_enabled=False")

    inference = provenance["inference_settings"]
    runtime = provenance["runtime"]
    if not isinstance(inference, Mapping) or not inference:
        raise ValueError("inference_settings must be a non-empty mapping")
    if not isinstance(runtime, Mapping) or not runtime:
        raise ValueError("runtime must be a non-empty mapping")
    if any(not isinstance(key, str) or not key for key in (*inference.keys(), *runtime.keys())):
        raise ValueError("inference and runtime metadata keys must be non-empty strings")
    if any(not isinstance(value, str) or not value.strip() for value in runtime.values()):
        raise ValueError("runtime metadata values must be non-empty strings")

    inference_digest = _canonical_digest(inference, "inference_settings")
    runtime_digest = _canonical_digest(runtime, "runtime")
    report_digest = _canonical_digest(evaluation_report, "evaluation_report")

    return {
        "schema_version": 1,
        "binding_kind": "approved_model_only_evaluation_provenance",
        "benchmark_manifest_sha256": manifest_hash,
        "evaluation_report_sha256": report_digest,
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "model_config_sha256": provenance["model_config_sha256"],
        "tokenizer_sha256": provenance["tokenizer_sha256"],
        "task_serialization_sha256": provenance["task_serialization_sha256"],
        "inference_settings_sha256": inference_digest,
        "runtime_sha256": runtime_digest,
        "runtime": dict(runtime),
        "tools_enabled": False,
        "model_evaluated": True,
        "training_performed": False,
        "checkpoint_artifact_bytes_verified": False,
        "limitations": [
            "This binding hashes supplied report and metadata; it does not inspect checkpoint bytes.",
            "The checkpoint loader must verify artifact integrity and compatibility before a real evaluation.",
            "This function does not invoke a model or authorize training/evaluation.",
        ],
    }
