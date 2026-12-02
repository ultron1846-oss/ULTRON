"""Frozen-manifest stratified evaluation reports; caller supplies transfer labels."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Mapping

from .data_generation import MathExample
from .evaluation import evaluate_predictions

_WORD_BUCKETS = ((0, 32, "short_0_32_words"), (33, 128, "medium_33_128_words"), (129, None, "long_129_plus_words"))


def _word_bucket(example: MathExample) -> str:
    count = len(example.input_text.split())
    for lower, upper, name in _WORD_BUCKETS:
        if count >= lower and (upper is None or count <= upper):
            return name
    raise AssertionError("word count was not assigned to a bucket")


def evaluate_stratified_predictions(
    examples: tuple[MathExample, ...] | list[MathExample],
    predictions: Mapping[str, str | None],
    *,
    benchmark_manifest_sha256: str,
    transfer_categories: Mapping[str, str],
    label_provenance: str,
) -> dict:
    """Score caller predictions by reviewed transfer label and prompt word count.

    Transfer categories are external curator labels, not inferred from answers.
    The prompt-length buckets use whitespace-delimited words, not tokenizer
    tokens; this definition is stable and deliberately tokenizer-independent.
    """
    if not isinstance(benchmark_manifest_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", benchmark_manifest_sha256
    ):
        raise ValueError("benchmark_manifest_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(label_provenance, str) or not label_provenance.strip():
        raise ValueError("label_provenance must identify the transfer-label source")
    items = tuple(examples)
    if not items or any(not isinstance(item, MathExample) for item in items):
        raise ValueError("examples must contain at least one MathExample")
    if not isinstance(predictions, Mapping):
        raise TypeError("predictions must map example IDs to final answers")
    if not isinstance(transfer_categories, Mapping):
        raise TypeError("transfer_categories must map example IDs to category labels")
    ids = [item.example_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("stratified evaluation examples contain duplicate IDs")
    expected = set(ids)
    if set(predictions) - expected:
        raise ValueError("predictions contain IDs not present in the frozen examples")
    if set(transfer_categories) != expected:
        raise ValueError("transfer categories must label every frozen example exactly once")

    category_groups: dict[str, list[MathExample]] = defaultdict(list)
    length_groups: dict[str, list[MathExample]] = defaultdict(list)
    label_payload = []
    for item in items:
        label = transfer_categories[item.example_id]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("transfer category labels must be non-empty strings")
        label = label.strip()
        category_groups[label].append(item)
        length_groups[_word_bucket(item)].append(item)
        label_payload.append([item.example_id, label])

    label_digest = hashlib.sha256(
        json.dumps(sorted(label_payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    def score_groups(groups: Mapping[str, list[MathExample]]) -> dict:
        result = {}
        for label in sorted(groups):
            subset = groups[label]
            subset_predictions = {item.example_id: predictions.get(item.example_id) for item in subset}
            result[label] = evaluate_predictions(
                subset,
                subset_predictions,
                benchmark_manifest_sha256=benchmark_manifest_sha256,
            )
        return result

    overall = evaluate_predictions(
        items, predictions, benchmark_manifest_sha256=benchmark_manifest_sha256
    )
    return {
        "schema_version": 1,
        "report_kind": "frozen_manifest_stratified_exact_answer_evaluation",
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "transfer_label_sha256": label_digest,
        "transfer_label_provenance": label_provenance.strip(),
        "transfer_label_independent_review_required": True,
        "sequence_length_definition": "whitespace-delimited words in input_text; tokenizer-independent",
        "sequence_length_buckets": {
            "short_0_32_words": {"min_words": 0, "max_words": 32},
            "medium_33_128_words": {"min_words": 33, "max_words": 128},
            "long_129_plus_words": {"min_words": 129, "max_words": None},
        },
        "overall": overall,
        "per_transfer_category": score_groups(category_groups),
        "per_sequence_length_bucket": score_groups(length_groups),
        "model_invoked": False,
        "training_performed": False,
        "limitations": [
            "Predictions and transfer labels are caller-supplied; no model is invoked.",
            "Transfer labels require independent curator review and are not inferred by this report.",
            "Word-count buckets are not tokenizer sequence lengths and do not measure token truncation.",
            "Exact-answer metrics do not assess proofs, derivations, explanation quality, or semantic equivalence beyond the reference verifier.",
            "This report is a stratified diagnostic, not permission to tune on a final evaluation split.",
        ],
    }
