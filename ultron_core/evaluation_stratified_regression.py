"""Paired regression comparisons for frozen stratified evaluation reports."""
from __future__ import annotations

from collections.abc import Mapping
import re

from .evaluation import compare_evaluation_reports

_REPORT_KIND = "frozen_manifest_stratified_exact_answer_evaluation"


def compare_stratified_evaluation_reports(reference: Mapping, candidate: Mapping) -> dict:
    """Compare two stratified reports only when benchmark and label contracts match."""
    if not isinstance(reference, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("reference and candidate reports must be mappings")
    for name, report in (("reference", reference), ("candidate", candidate)):
        if report.get("schema_version") != 1 or report.get("report_kind") != _REPORT_KIND:
            raise ValueError(f"{name} report is not a supported stratified evaluation report")
        for field in ("benchmark_manifest_sha256", "transfer_label_sha256"):
            value = report.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"{name} report must contain {field}")
    if reference["benchmark_manifest_sha256"] != candidate["benchmark_manifest_sha256"]:
        raise ValueError("cannot compare reports from different benchmark manifests")
    if reference["transfer_label_sha256"] != candidate["transfer_label_sha256"]:
        raise ValueError("cannot compare reports with different transfer-label mappings")
    if reference.get("sequence_length_definition") != candidate.get("sequence_length_definition"):
        raise ValueError("reports use incompatible sequence-length definitions")
    if reference.get("sequence_length_buckets") != candidate.get("sequence_length_buckets"):
        raise ValueError("reports use incompatible sequence-length buckets")

    overall = compare_evaluation_reports(reference.get("overall"), candidate.get("overall"))
    regression_rows = [
        {"scope": "overall", "regression_detected": overall["regression_detected"],
         "regressions": overall["regressions"]}
    ]

    def compare_groups(field: str) -> dict:
        before, after = reference.get(field), candidate.get(field)
        if not isinstance(before, Mapping) or not isinstance(after, Mapping):
            raise ValueError(f"reports must contain {field} mappings")
        if set(before) != set(after):
            raise ValueError(f"reports have incompatible {field} labels")
        result = {}
        for label in sorted(before):
            comparison = compare_evaluation_reports(before[label], after[label])
            result[label] = comparison
            regression_rows.append({
                "scope": field,
                "label": label,
                "regression_detected": comparison["regression_detected"],
                "regressions": comparison["regressions"],
            })
        return result

    categories = compare_groups("per_transfer_category")
    lengths = compare_groups("per_sequence_length_bucket")
    detected = any(row["regression_detected"] for row in regression_rows)
    return {
        "schema_version": 1,
        "comparison_kind": "paired_frozen_manifest_stratified_regression",
        "benchmark_manifest_sha256": reference["benchmark_manifest_sha256"],
        "transfer_label_sha256": reference["transfer_label_sha256"],
        "overall": overall,
        "per_transfer_category": categories,
        "per_sequence_length_bucket": lengths,
        "regression_scopes": regression_rows,
        "regression_detected": detected,
        "model_evaluated": bool(overall.get("model_evaluated")),
        "training_performed": False,
        "limitations": [
            "Reports are compared on aggregate metrics; this does not establish statistical significance.",
            "The same frozen benchmark and exact transfer-label mapping are required.",
            "A final evaluation split must not be used for checkpoint selection or tuning.",
        ],
    }
