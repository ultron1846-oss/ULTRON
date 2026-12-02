"""Reproducible evaluation primitives for ULTRON's supported math tasks."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
import random
import re
from typing import Iterable, Mapping

from .data_generation import (
    MathExample,
    SUPPORTED_TOPICS,
    _parse_integer_polynomial,
    _parse_linear_system_answer,
    _parse_matrix_inverse_answer,
    generate_examples,
    validate_example_text,
)
from .exact_rational import parse_fraction_text

_NUMERIC_SCALAR_TOPICS = frozenset({
    "arithmetic",
    "rational_arithmetic",
    "linear_equations",
    "polynomial_definite_integral",
    "matrix_determinant_2x2",
})


def _validate_tolerance(name: str, value: float) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite non-negative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return Fraction(str(value))


def _valid_numeric_tolerance(
    prediction: str,
    expected: str,
    absolute_tolerance: Fraction,
    relative_tolerance: Fraction,
) -> bool:
    try:
        actual_value = parse_fraction_text(prediction.strip())
        expected_value = parse_fraction_text(expected.strip())
    except (ValueError, ZeroDivisionError, TypeError):
        return False
    allowed = max(
        absolute_tolerance,
        relative_tolerance * abs(expected_value),
    )
    return abs(actual_value - expected_value) <= allowed


def _wilson_interval(successes: int, trials: int) -> dict | None:
    """Return a two-sided 95% Wilson score interval for a binomial rate."""
    if (
        isinstance(successes, bool)
        or isinstance(trials, bool)
        or not isinstance(successes, int)
        or not isinstance(trials, int)
        or successes < 0
        or trials < 0
        or successes > trials
    ):
        raise ValueError("wilson interval requires 0 <= successes <= trials")
    if trials == 0:
        return None
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + (z * z / trials)
    center = (proportion + (z * z / (2.0 * trials))) / denominator
    margin = (
        z * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z * z / (4.0 * trials * trials)
        ) / denominator
    )
    return {
        "confidence_level": 0.95,
        "method": "wilson_score",
        "successes": successes,
        "trials": trials,
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
    }


def build_deterministic_evaluation_baselines(
    examples: Iterable[MathExample],
    *,
    seed: int,
    benchmark_manifest_sha256: str | None = None,
) -> dict:
    """Build answer-independent trivial and seeded-random prediction baselines.

    The baselines use only example IDs and a fixed output vocabulary. They do
    not inspect prompts, reference answers, generator outputs, or model weights.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    items = tuple(examples)
    if not items or any(not isinstance(item, MathExample) for item in items):
        raise ValueError("examples must contain at least one MathExample")
    if benchmark_manifest_sha256 is not None and (
        not isinstance(benchmark_manifest_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", benchmark_manifest_sha256)
    ):
        raise ValueError("benchmark_manifest_sha256 must be a lowercase SHA-256 digest")
    ids = [item.example_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("baseline examples contain duplicate IDs")
    ids.sort()
    candidate_outputs = ("0", "1", "-1", "2", "1/2", "x", "x+1", "not-an-answer")
    rng = random.Random(seed)
    predictions = {
        "always_abstain": {example_id: None for example_id in ids},
        "constant_zero": {example_id: "0" for example_id in ids},
        "seeded_random_output": {
            example_id: rng.choice(candidate_outputs) for example_id in ids
        },
    }
    # Prediction generation depends only on sorted IDs and the fixed
    # vocabulary. Scoring is a separate pass through the reference validator.
    reports = {
        name: evaluate_predictions(
            items, values, benchmark_manifest_sha256=benchmark_manifest_sha256
        )
        for name, values in predictions.items()
    }
    return {
        "schema_version": 2,
        "seed": seed,
        "candidate_outputs": list(candidate_outputs),
        "predictions": predictions,
        "reports": reports,
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "uses_reference_answers": False,
        "uses_prompt_text": False,
        "prediction_generation_uses_reference_answers": False,
        "prediction_generation_uses_prompt_text": False,
        "model_invoked": False,
        "training_performed": False,
    }


def build_deterministic_math_task_suite(
    *,
    seed: int,
    examples_per_topic: int = 8,
    topics: Iterable[str] | None = None,
) -> dict:
    """Build a bounded, deterministic evaluation-only suite from existing generators.

    The function returns in-memory examples and a reproducible manifest. It
    writes no corpus, does not add rows to a training split, and does not run a
    model. The default suite covers every currently supported exact generator
    topic; callers may request a documented subset for focused regression runs.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if (
        isinstance(examples_per_topic, bool)
        or not isinstance(examples_per_topic, int)
        or not 1 <= examples_per_topic <= 100
    ):
        raise ValueError("examples_per_topic must be in [1, 100]")
    selected_topics = tuple(sorted(SUPPORTED_TOPICS if topics is None else topics))
    if not selected_topics or len(selected_topics) != len(set(selected_topics)):
        raise ValueError("topics must be a non-empty sequence of unique supported topics")
    if any(not isinstance(topic, str) or topic not in SUPPORTED_TOPICS for topic in selected_topics):
        raise ValueError("topics contains an unsupported generator topic")

    examples = tuple(
        item
        for topic in selected_topics
        for item in generate_examples(seed, examples_per_topic, topics=(topic,))
    )
    if len({item.example_id for item in examples}) != len(examples):
        raise ValueError("deterministic task suite contains duplicate example IDs")
    if any(
        item.validation_status != "semantically_checked"
        or item.target_text != item.exact_answer
        or not validate_example_text(item.input_text, item.exact_answer, item.topic)
        for item in examples
    ):
        raise ValueError("deterministic task suite contains an invalid reference answer")

    ids = sorted(item.example_id for item in examples)
    id_payload = {
        "schema_version": 1,
        "suite_id": "ultron_core_math_v1",
        "seed": seed,
        "examples_per_topic": examples_per_topic,
        "topics": list(selected_topics),
        "example_ids": ids,
        "topic_counts": {topic: examples_per_topic for topic in selected_topics},
        "generator_versions": sorted({item.generator_version for item in examples}),
    }
    digest = hashlib.sha256(
        json.dumps(id_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "examples": examples,
        "manifest": {
            **id_payload,
            "manifest_sha256": digest,
            "evaluation_only": True,
            "training_performed": False,
            "corpus_written": False,
            "independent_reference_validation": True,
        },
    }


def evaluate_predictions(
    examples: Iterable[MathExample],
    predictions: Mapping[str, str | None],
    *,
    absolute_tolerance: float = 0.0,
    relative_tolerance: float = 0.0,
    benchmark_manifest_sha256: str | None = None,
) -> dict:
    """Score exact answers and opt-in scalar numeric tolerance; no model is run.

    Exact matching remains the default. A positive tolerance applies only to
    supported scalar numeric topics and is reported separately from exact
    correctness. The evaluator scores final answers, not derivations/reasoning.
    """
    absolute = _validate_tolerance("absolute_tolerance", absolute_tolerance)
    relative = _validate_tolerance("relative_tolerance", relative_tolerance)
    if benchmark_manifest_sha256 is not None and (
        not isinstance(benchmark_manifest_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", benchmark_manifest_sha256)
    ):
        raise ValueError("benchmark_manifest_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(predictions, Mapping):
        raise TypeError("predictions must map example IDs to strings or None")
    items = tuple(examples)
    if not items or any(not isinstance(item, MathExample) for item in items):
        raise ValueError("examples must contain at least one MathExample")
    ids = [item.example_id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("evaluation examples contain duplicate IDs")
    if set(predictions) - set(ids):
        raise ValueError("predictions contain IDs not present in evaluation examples")

    total = len(items)
    attempted = answered = exact_correct = tolerance_correct = invalid = 0
    totals, attempts, answers, exact_right, accepted_right, invalid_by_topic = (
        Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    )
    difficulty_totals = Counter()
    difficulty_attempts = Counter()
    difficulty_answers = Counter()
    difficulty_exact = Counter()
    difficulty_accepted = Counter()
    difficulty_invalid = Counter()
    difficulty_error_classes = {}
    error_classes = Counter()
    detailed_classes = Counter()
    topic_error_classes = {}
    topic_detailed_classes = {}
    for item in items:
        if (
            item.validation_status != "semantically_checked"
            or item.target_text != item.exact_answer
            or not validate_example_text(item.input_text, item.exact_answer, item.topic)
        ):
            raise ValueError("evaluation contains an unverified reference example")
        totals[item.topic] += 1
        difficulty_key = str(item.difficulty)
        difficulty_totals[difficulty_key] += 1
        difficulty_errors = difficulty_error_classes.setdefault(difficulty_key, Counter())
        topic_errors = topic_error_classes.setdefault(item.topic, Counter())
        topic_detailed = topic_detailed_classes.setdefault(item.topic, Counter())
        raw = predictions.get(item.example_id)
        if raw is None:
            error_classes["abstention"] += 1
            detailed_classes["abstention"] += 1
            topic_errors["abstention"] += 1
            topic_detailed["abstention"] += 1
            difficulty_errors["abstention"] += 1
            continue

        attempted += 1
        attempts[item.topic] += 1
        difficulty_attempts[difficulty_key] += 1
        if not isinstance(raw, str):
            invalid += 1
            invalid_by_topic[item.topic] += 1
            error_classes["malformed_output"] += 1
            detailed_classes["malformed_output"] += 1
            topic_errors["malformed_output"] += 1
            topic_detailed["malformed_output"] += 1
            difficulty_invalid[difficulty_key] += 1
            difficulty_errors["malformed_output"] += 1
            continue

        try:
            if item.topic == "polynomial_derivative":
                _parse_integer_polynomial(raw)
            elif item.topic == "linear_system_2x2":
                _parse_linear_system_answer(raw)
            elif item.topic == "matrix_inverse_2x2":
                _parse_matrix_inverse_answer(raw)
            else:
                parse_fraction_text(raw.strip())
        except ZeroDivisionError:
            invalid += 1
            invalid_by_topic[item.topic] += 1
            error_classes["malformed_output"] += 1
            detailed_classes["domain_invalid_output"] += 1
            topic_errors["malformed_output"] += 1
            topic_detailed["domain_invalid_output"] += 1
            difficulty_invalid[difficulty_key] += 1
            difficulty_errors["domain_invalid_output"] += 1
            continue
        except (ValueError, TypeError, OverflowError):
            invalid += 1
            invalid_by_topic[item.topic] += 1
            error_classes["malformed_output"] += 1
            detailed_classes["malformed_output"] += 1
            topic_errors["malformed_output"] += 1
            topic_detailed["malformed_output"] += 1
            difficulty_invalid[difficulty_key] += 1
            difficulty_errors["malformed_output"] += 1
            continue

        answered += 1
        answers[item.topic] += 1
        difficulty_answers[difficulty_key] += 1
        exact_match = validate_example_text(item.input_text, raw, item.topic)
        within_tolerance = (
            not exact_match
            and item.topic in _NUMERIC_SCALAR_TOPICS
            and (absolute > 0 or relative > 0)
            and _valid_numeric_tolerance(raw, item.exact_answer, absolute, relative)
        )
        if exact_match:
            exact_correct += 1
            exact_right[item.topic] += 1
            accepted_right[item.topic] += 1
            error_classes["correct_answer"] += 1
            detailed_classes["exact_correct_answer"] += 1
            topic_errors["correct_answer"] += 1
            topic_detailed["exact_correct_answer"] += 1
            difficulty_exact[difficulty_key] += 1
            difficulty_accepted[difficulty_key] += 1
            difficulty_errors["exact_correct_answer"] += 1
        elif within_tolerance:
            tolerance_correct += 1
            accepted_right[item.topic] += 1
            error_classes["within_numeric_tolerance"] += 1
            detailed_classes["within_numeric_tolerance"] += 1
            topic_errors["within_numeric_tolerance"] += 1
            topic_detailed["within_numeric_tolerance"] += 1
            difficulty_accepted[difficulty_key] += 1
            difficulty_errors["within_numeric_tolerance"] += 1
        else:
            error_classes["incorrect_answer"] += 1
            detailed_classes["mathematically_incorrect_answer"] += 1
            topic_errors["incorrect_answer"] += 1
            topic_detailed["mathematically_incorrect_answer"] += 1
            difficulty_errors["mathematically_incorrect_answer"] += 1

    accepted_correct = exact_correct + tolerance_correct
    per_topic = {}
    for topic, count in sorted(totals.items()):
        n_attempted = attempts[topic]
        n_answered = answers[topic]
        n_exact = exact_right[topic]
        n_accepted = accepted_right[topic]
        per_topic[topic] = {
            "total": count,
            "attempted": n_attempted,
            "answered": n_answered,
            "abstentions": count - n_attempted,
            "invalid_predictions": invalid_by_topic[topic],
            "incorrect_valid_predictions": n_answered - n_accepted,
            "exact_correct": n_exact,
            "within_numeric_tolerance": topic_error_classes[topic]["within_numeric_tolerance"],
            "coverage": n_attempted / count,
            "valid_answer_rate": n_answered / count,
            "exact_accuracy_all": n_exact / count,
            "accepted_accuracy_all": n_accepted / count,
            "exact_accuracy_answered": n_exact / n_answered if n_answered else None,
            "accepted_accuracy_answered": n_accepted / n_answered if n_answered else None,
            "confidence_intervals_95": {
                "exact_accuracy_all": _wilson_interval(n_exact, count),
                "accepted_accuracy_all": _wilson_interval(n_accepted, count),
            },
            "error_class_counts": dict(sorted(topic_error_classes[topic].items())),
            "detailed_error_class_counts": dict(sorted(topic_detailed_classes[topic].items())),
        }
    per_difficulty = {}
    for difficulty, count in sorted(difficulty_totals.items(), key=lambda pair: int(pair[0])):
        n_attempted = difficulty_attempts[difficulty]
        n_answered = difficulty_answers[difficulty]
        n_exact = difficulty_exact[difficulty]
        n_accepted = difficulty_accepted[difficulty]
        per_difficulty[difficulty] = {
            "total": count,
            "attempted": n_attempted,
            "answered": n_answered,
            "abstentions": count - n_attempted,
            "invalid_predictions": difficulty_invalid[difficulty],
            "incorrect_valid_predictions": n_answered - n_accepted,
            "exact_correct": n_exact,
            "within_numeric_tolerance": difficulty_error_classes[difficulty]["within_numeric_tolerance"],
            "coverage": n_attempted / count,
            "valid_answer_rate": n_answered / count,
            "exact_accuracy_all": n_exact / count,
            "accepted_accuracy_all": n_accepted / count,
            "exact_accuracy_answered": n_exact / n_answered if n_answered else None,
            "accepted_accuracy_answered": n_accepted / n_answered if n_answered else None,
            "confidence_intervals_95": {
                "exact_accuracy_all": _wilson_interval(n_exact, count),
                "accepted_accuracy_all": _wilson_interval(n_accepted, count),
            },
            "error_class_counts": dict(sorted(difficulty_error_classes[difficulty].items())),
        }
    return {
        "schema_version": 5,
        "scoring_version": "ultron_exact_answer_scoring_v5",
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "evaluation_kind": "exact_answer_with_opt_in_numeric_tolerance",
        "total_examples": total,
        "attempted": attempted,
        "answered": answered,
        "abstentions": total - attempted,
        "invalid_predictions": invalid,
        "incorrect_valid_predictions": answered - accepted_correct,
        "exact_correct": exact_correct,
        "within_numeric_tolerance": tolerance_correct,
        "correct": accepted_correct,
        "coverage": attempted / total,
        "valid_answer_rate": answered / total,
        "exact_accuracy_all": exact_correct / total,
        "accepted_accuracy_all": accepted_correct / total,
        "exact_accuracy_answered": exact_correct / answered if answered else None,
        "accepted_accuracy_answered": accepted_correct / answered if answered else None,
        "sample_counts": {
            "total": total,
            "attempted": attempted,
            "answered": answered,
            "excluded": 0,
            "unsupported": 0,
        },
        "excluded_examples": 0,
        "exclusion_counts": {},
        "unsupported_examples": 0,
        "confidence_intervals_95": {
            "exact_accuracy_all": _wilson_interval(exact_correct, total),
            "accepted_accuracy_all": _wilson_interval(accepted_correct, total),
            "exact_accuracy_answered": _wilson_interval(exact_correct, answered),
            "accepted_accuracy_answered": _wilson_interval(accepted_correct, answered),
        },
        "absolute_tolerance": float(absolute),
        "relative_tolerance": float(relative),
        "per_topic": per_topic,
        "per_difficulty": per_difficulty,
        "error_class_counts": dict(sorted(error_classes.items())),
        "detailed_error_class_counts": dict(sorted(detailed_classes.items())),
        "reasoning_trace_scored": False,
        "partial_credit_scored": False,
        "calibration_scored": False,
        "calibration_reason": "prediction inputs contain no confidence values",
        "proof_checking_scored": False,
        "proof_verified": False,
        "model_evaluated": False,
        "training_performed": False,
        "external_data_used": False,
        "limitations": [
            "Predictions are caller-supplied; no model is run or trained.",
            "Only exact answers for currently independently validated generator topics are scored.",
            "Numeric tolerances are opt-in and apply only to documented scalar numeric topics; exact correctness is reported separately.",
            "Answer validity does not evaluate intermediate derivations, explanation quality, or reasoning traces.",
            "Correct answers do not validate formal proofs.",
            "No broad calculus, university-level coverage, or formula discovery is measured.",
        ],
    }

def evaluate_confidence_calibration(
    examples: Iterable[MathExample],
    predictions: Mapping[str, Mapping[str, object]],
    *,
    benchmark_manifest_sha256: str,
    bins: int = 10,
) -> dict:
    """Score confidence calibration for caller-supplied final-answer predictions.

    Each prediction record must contain exactly prediction and confidence.
    Confidence means the predicted final answer's probability of being exactly
    accepted by the configured reference verifier. Abstentions use
    prediction=None, confidence=None and remain visible in coverage.
    This function never invokes a model.
    """
    if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 100:
        raise ValueError("bins must be an integer from 2 through 100")
    if (
        not isinstance(benchmark_manifest_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", benchmark_manifest_sha256)
    ):
        raise ValueError("benchmark_manifest_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(predictions, Mapping):
        raise TypeError("predictions must map example IDs to prediction records")
    items = tuple(examples)
    if not items or any(not isinstance(item, MathExample) for item in items):
        raise ValueError("examples must contain at least one MathExample")
    ids = [item.example_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("calibration examples contain duplicate IDs")
    if set(predictions) - set(ids):
        raise ValueError("predictions contain IDs not present in calibration examples")
    if set(predictions) != set(ids):
        raise ValueError("calibration requires one prediction record for every example ID")

    bin_rows = [
        {"bin_index": index, "lower_bound": index / bins,
         "upper_bound": (index + 1) / bins, "count": 0,
         "mean_confidence": None, "accuracy": None, "ece_contribution": 0.0}
        for index in range(bins)
    ]
    confidence_sums = [0.0] * bins
    correct_sums = [0] * bins
    brier_sum = 0.0
    answered = correct_count = abstained = overconfident_errors = 0

    for item in items:
        if (
            item.validation_status != "semantically_checked"
            or item.target_text != item.exact_answer
            or not validate_example_text(item.input_text, item.exact_answer, item.topic)
        ):
            raise ValueError("calibration contains an unverified reference example")
        record = predictions[item.example_id]
        if not isinstance(record, Mapping) or set(record) != {"prediction", "confidence"}:
            raise ValueError("each prediction record must contain exactly prediction and confidence")
        prediction = record["prediction"]
        confidence = record["confidence"]
        if prediction is None:
            if confidence is not None:
                raise ValueError("abstention confidence must be None")
            abstained += 1
            continue
        if not isinstance(prediction, str):
            raise TypeError("prediction must be a string or None")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError("answered prediction confidence must be finite and in [0, 1]")

        answered += 1
        is_correct = validate_example_text(item.input_text, prediction, item.topic)
        target = 1.0 if is_correct else 0.0
        correct_count += int(is_correct)
        confidence_value = float(confidence)
        brier_sum += (confidence_value - target) ** 2
        if not is_correct and confidence_value >= 0.9:
            overconfident_errors += 1
        bin_index = min(int(confidence_value * bins), bins - 1)
        bin_rows[bin_index]["count"] += 1
        confidence_sums[bin_index] += confidence_value
        correct_sums[bin_index] += int(is_correct)

    ece = 0.0
    for index, row in enumerate(bin_rows):
        count = row["count"]
        if count:
            mean_confidence = confidence_sums[index] / count
            accuracy = correct_sums[index] / count
            contribution = (count / answered) * abs(mean_confidence - accuracy)
            row.update({
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "ece_contribution": contribution,
            })
            ece += contribution

    return {
        "schema_version": 1,
        "calibration_kind": "exact_answer_confidence_calibration",
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "binning": "fixed_width_equal_range",
        "bins": bins,
        "total_examples": len(items),
        "answered": answered,
        "abstentions": abstained,
        "answer_coverage": answered / len(items),
        "calibration_sample_count": answered,
        "exact_correct": correct_count,
        "exact_accuracy_answered": correct_count / answered if answered else None,
        "accuracy_confidence_interval_95": _wilson_interval(correct_count, answered),
        "brier_score": brier_sum / answered if answered else None,
        "expected_calibration_error": ece if answered else None,
        "overconfident_error_threshold": 0.9,
        "overconfident_errors": overconfident_errors,
        "overconfident_error_rate_answered": overconfident_errors / answered if answered else None,
        "reliability_bins": bin_rows,
        "confidence_interpretation": "probability that the final answer is exactly accepted by the bound reference verifier",
        "model_invoked": False,
        "training_performed": False,
        "limitations": [
            "Predictions and confidence values are caller-supplied; no model is invoked.",
            "Calibration is measured only on answered examples and exact reference-verifier correctness.",
            "This does not assess reasoning traces, proof validity, explanation quality, or semantic answer equivalence beyond the configured verifier.",
            "A frozen benchmark digest is required; calibration data must not be used to tune against the final evaluation split.",
        ],
    }


def compare_evaluation_reports(reference: Mapping, candidate: Mapping) -> dict:
    """Compare two reports only when benchmark, scoring and sample contracts match."""
    if not isinstance(reference, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("reference and candidate reports must be mappings")
    for label, report in (("reference", reference), ("candidate", candidate)):
        if report.get("schema_version") != 5:
            raise ValueError(f"{label} report schema version must be 5")
        if report.get("scoring_version") != "ultron_exact_answer_scoring_v5":
            raise ValueError(f"{label} report scoring version is unsupported")
        digest = report.get("benchmark_manifest_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{label} report must be bound to a frozen benchmark manifest")
    if reference["benchmark_manifest_sha256"] != candidate["benchmark_manifest_sha256"]:
        raise ValueError("cannot compare reports from different benchmark manifests")
    if reference.get("total_examples") != candidate.get("total_examples"):
        raise ValueError("evaluation reports have incompatible total_examples")
    if reference.get("absolute_tolerance") != candidate.get("absolute_tolerance"):
        raise ValueError("evaluation reports have incompatible absolute_tolerance")
    if reference.get("relative_tolerance") != candidate.get("relative_tolerance"):
        raise ValueError("evaluation reports have incompatible relative_tolerance")
    reference_counts = reference.get("sample_counts")
    candidate_counts = candidate.get("sample_counts")
    if not isinstance(reference_counts, dict) or not isinstance(candidate_counts, dict):
        raise ValueError("evaluation reports must contain sample_counts")
    for key in ("total", "excluded", "unsupported"):
        if reference_counts.get(key) != candidate_counts.get(key):
            raise ValueError(f"evaluation reports have incompatible sample_counts.{key}")
    for scope in ("per_topic", "per_difficulty"):
        before_groups, after_groups = reference.get(scope), candidate.get(scope)
        if not isinstance(before_groups, dict) or not isinstance(after_groups, dict):
            raise ValueError(f"evaluation reports must contain {scope}")
        if set(before_groups) != set(after_groups):
            raise ValueError(f"evaluation reports have incompatible {scope} labels")
        for label in before_groups:
            if before_groups[label].get("total") != after_groups[label].get("total"):
                raise ValueError(f"evaluation reports have incompatible {scope}.{label}.total")

    metric_names = (
        "exact_accuracy_all", "accepted_accuracy_all",
        "exact_accuracy_answered", "accepted_accuracy_answered",
        "coverage", "valid_answer_rate",
    )
    deltas = {}
    regressions = []
    for metric in metric_names:
        before, after = reference.get(metric), candidate.get(metric)
        delta = None if before is None or after is None else after - before
        deltas[metric] = delta
        if metric in ("exact_accuracy_all", "accepted_accuracy_all") and delta is not None and delta < 0:
            regressions.append({"scope": "overall", "metric": metric, "delta": delta})

    per_scope = {}
    for scope in ("per_topic", "per_difficulty"):
        per_scope[scope] = {}
        for label in sorted(reference[scope], key=str):
            before_report = reference[scope][label]
            after_report = candidate[scope][label]
            row = {}
            for metric in ("exact_accuracy_all", "accepted_accuracy_all", "coverage", "valid_answer_rate"):
                before, after = before_report.get(metric), after_report.get(metric)
                delta = None if before is None or after is None else after - before
                row[metric] = delta
                if metric in ("exact_accuracy_all", "accepted_accuracy_all") and delta is not None and delta < 0:
                    regressions.append({
                        "scope": scope, "label": label, "metric": metric, "delta": delta
                    })
            per_scope[scope][label] = row

    return {
        "schema_version": 1,
        "comparison_kind": "same_frozen_benchmark_evaluation_regression",
        "benchmark_manifest_sha256": reference["benchmark_manifest_sha256"],
        "scoring_version": reference["scoring_version"],
        "reference_sample_counts": reference["sample_counts"],
        "candidate_sample_counts": candidate["sample_counts"],
        "metric_deltas": deltas,
        "per_scope_deltas": per_scope,
        "regressions": regressions,
        "regression_detected": bool(regressions),
        "model_evaluated": bool(reference.get("model_evaluated") or candidate.get("model_evaluated")),
        "training_performed": False,
        "limitations": [
            "This compares aggregate reports and does not establish statistical significance.",
            "Final evaluation must not be used to tune checkpoints, thresholds, or prompts.",
        ],
    }




def evaluate_stratified_confidence_calibration(
    examples: Iterable[MathExample],
    predictions: Mapping[str, Mapping[str, object]],
    *,
    benchmark_manifest_sha256: str,
    transfer_categories: Mapping[str, str],
    transfer_categories_sha256: str,
    character_length_edges: Iterable[int] = (128, 512, 2048),
    bins: int = 10,
) -> dict:
    """Report calibration by frozen transfer category and input-character bucket.

    Category labels are caller-supplied frozen-manifest metadata. Length buckets
    use Python Unicode character counts, not tokenizer tokens; no tokenizer or
    model is loaded. Each non-empty stratum is scored by the same strict
    calibration contract and benchmark digest as the aggregate evaluator.
    """
    items = tuple(examples)
    if not items or any(not isinstance(item, MathExample) for item in items):
        raise ValueError("examples must contain at least one MathExample")
    ids = {item.example_id for item in items}
    if not isinstance(transfer_categories, Mapping):
        raise TypeError("transfer_categories must map example IDs to frozen category labels")
    if set(transfer_categories) != ids:
        raise ValueError("transfer_categories must cover exactly the frozen evaluation IDs")
    for label in transfer_categories.values():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("transfer category labels must be non-empty strings")
    if not isinstance(transfer_categories_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", transfer_categories_sha256):
        raise ValueError("transfer_categories_sha256 must be a lowercase SHA-256 digest")
    category_payload = {example_id: transfer_categories[example_id] for example_id in sorted(ids)}
    computed_category_digest = hashlib.sha256(
        json.dumps(category_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if computed_category_digest != transfer_categories_sha256:
        raise ValueError("transfer category mapping does not match its frozen SHA-256 digest")

    edges = tuple(character_length_edges)
    if any(isinstance(edge, bool) or not isinstance(edge, int) or edge <= 0 for edge in edges):
        raise ValueError("character_length_edges must contain positive integers")
    if tuple(sorted(set(edges))) != edges:
        raise ValueError("character_length_edges must be strictly increasing and unique")

    def bucket_for(item: MathExample) -> str:
        length = len(item.input_text)
        lower = 0
        for upper in edges:
            if length <= upper:
                return f"{lower + 1}-{upper}"
            lower = upper
        return f"{lower + 1}+"

    def summarize(groups: Mapping[str, list[MathExample]]) -> dict:
        result = {}
        for label, group in sorted(groups.items()):
            if not group:
                continue
            group_predictions = {item.example_id: predictions[item.example_id] for item in group}
            report = evaluate_confidence_calibration(
                group,
                group_predictions,
                benchmark_manifest_sha256=benchmark_manifest_sha256,
                bins=bins,
            )
            result[label] = report
        return result

    categories: dict[str, list[MathExample]] = {}
    lengths: dict[str, list[MathExample]] = {}
    for item in items:
        category = transfer_categories[item.example_id]
        categories.setdefault(category, []).append(item)
        lengths.setdefault(bucket_for(item), []).append(item)

    # Validate the full frozen prediction map once before generating strata.
    aggregate = evaluate_confidence_calibration(
        items,
        predictions,
        benchmark_manifest_sha256=benchmark_manifest_sha256,
        bins=bins,
    )
    return {
        "schema_version": 1,
        "stratification_version": "transfer_category_and_input_character_length_v1",
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "transfer_categories_sha256": computed_category_digest,
        "total_examples": len(items),
        "aggregate": aggregate,
        "by_transfer_category": summarize(categories),
        "by_input_character_length": summarize(lengths),
        "transfer_category_source": "caller_supplied_frozen_manifest_labels",
        "length_measure": "unicode_character_count_not_token_count",
        "character_length_edges": list(edges),
        "model_invoked": False,
        "training_performed": False,
        "limitations": [
            "Category labels must be independently reviewed and frozen before evaluation.",
            "Character-count buckets are only a reproducible proxy for tokenizer sequence length.",
            "Stratum metrics can be unstable for small sample counts; inspect counts and intervals.",
            "This report does not authorize model evaluation or tuning against the final split.",
        ],
    }



def evaluate_reasoning_quality_fixtures(
    example_ids: Iterable[str],
    fixture_records: Mapping[str, Mapping[str, object]],
    *,
    benchmark_manifest_sha256: str,
    fixture_records_sha256: str,
) -> dict:
    """Score independently reviewed invalid-premise and answer-agreement fixtures.

    The function accepts only frozen reviewer labels/results; it does not parse
    explanations, invoke a model, or infer whether a premise is invalid.
    """
    ids = tuple(example_ids)
    if not ids or any(not isinstance(example_id, str) or not example_id for example_id in ids):
        raise ValueError("example_ids must contain non-empty strings")
    if len(ids) != len(set(ids)):
        raise ValueError("example_ids must be unique")
    if not isinstance(fixture_records, Mapping) or set(fixture_records) != set(ids):
        raise ValueError("fixture_records must cover exactly the frozen example IDs")
    for name, digest in (
        ("benchmark_manifest_sha256", benchmark_manifest_sha256),
        ("fixture_records_sha256", fixture_records_sha256),
    ):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")

    canonical_records = {example_id: dict(fixture_records[example_id]) for example_id in sorted(ids)}
    computed_digest = hashlib.sha256(
        json.dumps(canonical_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if computed_digest != fixture_records_sha256:
        raise ValueError("fixture records do not match their frozen SHA-256 digest")

    tp = tn = fp = fn = abstained = 0
    agreement_total = agreement_yes = 0
    for example_id in ids:
        record = fixture_records[example_id]
        expected_keys = {
            "invalid_premise_expected",
            "invalid_premise_detected",
            "explanation_final_answer_agrees",
            "independently_reviewed",
        }
        if not isinstance(record, Mapping) or set(record) != expected_keys:
            raise ValueError("each fixture record must contain exactly the four documented fields")
        if record["independently_reviewed"] is not True:
            raise ValueError("all fixture records must be independently reviewed")
        expected = record["invalid_premise_expected"]
        detected = record["invalid_premise_detected"]
        agrees = record["explanation_final_answer_agrees"]
        if not isinstance(expected, bool):
            raise TypeError("invalid_premise_expected must be bool")
        if detected is not None and not isinstance(detected, bool):
            raise TypeError("invalid_premise_detected must be bool or None")
        if agrees is not None and not isinstance(agrees, bool):
            raise TypeError("explanation_final_answer_agrees must be bool or None")
        if detected is None:
            abstained += 1
        elif expected and detected:
            tp += 1
        elif expected and not detected:
            fn += 1
        elif not expected and detected:
            fp += 1
        else:
            tn += 1
        if agrees is not None:
            agreement_total += 1
            agreement_yes += int(agrees)

    attempted = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else 0.0 if precision is not None and recall is not None else None
    return {
        "schema_version": 1,
        "evaluation_kind": "independently_reviewed_reasoning_quality_fixtures",
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "fixture_records_sha256": computed_digest,
        "total_examples": len(ids),
        "invalid_premise_detection": {
            "attempted": attempted,
            "abstentions": abstained,
            "coverage": attempted / len(ids),
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "accuracy_answered": (tp + tn) / attempted if attempted else None,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "explanation_final_answer_agreement": {
            "reviewed_pairs": agreement_total,
            "agreement_count": agreement_yes,
            "agreement_rate": agreement_yes / agreement_total if agreement_total else None,
            "unrated_pairs": len(ids) - agreement_total,
        },
        "labels_independently_reviewed": True,
        "model_invoked": False,
        "training_performed": False,
        "limitations": [
            "Metrics are only as reliable as the independently reviewed fixture labels.",
            "This scores caller-supplied detector outcomes; it does not run an invalid-premise detector or inspect explanation text.",
            "Agreement does not establish mathematical correctness, proof validity, or sound reasoning.",
            "Fixture and benchmark digests must be frozen before model selection and kept separate from the final test split.",
        ],
    }



def bind_evaluation_report_provenance(
    report: Mapping[str, object],
    *,
    checkpoint_sha256: str,
    model_config_sha256: str,
    tokenizer_sha256: str,
    task_serialization_sha256: str,
    inference_settings_sha256: str,
    runtime: str,
    device: str,
    tools_enabled: bool = False,
) -> dict:
    """Create a deterministic provenance envelope for a completed model report.

    This helper validates and hashes supplied report/metadata only. It does not
    load a checkpoint, run inference, or modify model weights.

    Note: :mod:`ultron_core.evaluation_provenance` defines a sibling
    ``bind_evaluation_report_provenance`` with a different signature and a
    different envelope schema (``binding_kind`` with mapping-valued
    ``inference_settings``/``runtime``). Consumers must not mix the two
    envelope shapes.
    """
    if not isinstance(report, Mapping) or report.get("schema_version") != 5:
        raise ValueError("report must be an evaluation report with schema_version 5")
    if report.get("model_evaluated") is not True:
        raise ValueError("provenance binding requires a report marked model_evaluated")
    if report.get("training_performed") is not False:
        raise ValueError("provenance binding requires training_performed=False")
    benchmark_digest = report.get("benchmark_manifest_sha256")
    if not isinstance(benchmark_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", benchmark_digest):
        raise ValueError("report must be bound to a frozen benchmark SHA-256")
    digest_fields = {
        "checkpoint_sha256": checkpoint_sha256,
        "model_config_sha256": model_config_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "task_serialization_sha256": task_serialization_sha256,
        "inference_settings_sha256": inference_settings_sha256,
    }
    for name, digest in digest_fields.items():
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    if not isinstance(runtime, str) or not runtime.strip():
        raise ValueError("runtime must be a non-empty string")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")
    if not isinstance(tools_enabled, bool):
        raise TypeError("tools_enabled must be bool")
    if tools_enabled:
        raise ValueError("model-only provenance must record tools_enabled=False")
    try:
        report_bytes = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("report must be finite, JSON-serializable data") from exc
    return {
        "schema_version": 1,
        "provenance_kind": "checkpoint_bound_model_evaluation_v1",
        "evaluation_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "benchmark_manifest_sha256": benchmark_digest,
        **digest_fields,
        "runtime": runtime.strip(),
        "device": device.strip(),
        "tools_enabled": False,
        "model_evaluated": True,
        "provenance_binding_invoked_model": False,
        "training_performed": False,
        "limitations": [
            "This envelope hashes caller-supplied metadata; it does not verify checkpoint contents or runtime execution logs.",
            "Checkpoint/config/tokenizer/task/inference digests must be computed from the exact artifacts used by the run.",
            "This helper does not execute inference or authorize a model evaluation.",
        ],
    }


def evaluate_predictions_by_transfer_category(
    examples: Iterable[MathExample],
    predictions: Mapping[str, str | None],
    transfer_categories: Mapping[str, str],
    *,
    benchmark_manifest_sha256: str,
    transfer_categories_sha256: str,
    absolute_tolerance: float = 0.0,
    relative_tolerance: float = 0.0,
) -> dict:
    """Score a complete caller-supplied prediction map by frozen transfer category."""
    items = tuple(examples)
    if not items or any(not isinstance(item, MathExample) for item in items):
        raise ValueError("examples must contain at least one MathExample")
    ids = [item.example_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("transfer evaluation examples contain duplicate IDs")
    id_set = set(ids)
    if not isinstance(predictions, Mapping) or set(predictions) != id_set:
        raise ValueError("predictions must cover exactly the frozen evaluation IDs")
    if not isinstance(transfer_categories, Mapping) or set(transfer_categories) != id_set:
        raise ValueError("transfer_categories must cover exactly the frozen evaluation IDs")
    if any(not isinstance(label, str) or not label.strip() for label in transfer_categories.values()):
        raise ValueError("transfer category labels must be non-empty strings")
    for name, digest in (
        ("benchmark_manifest_sha256", benchmark_manifest_sha256),
        ("transfer_categories_sha256", transfer_categories_sha256),
    ):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    canonical_categories = {example_id: transfer_categories[example_id] for example_id in sorted(id_set)}
    category_digest = hashlib.sha256(
        json.dumps(canonical_categories, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if category_digest != transfer_categories_sha256:
        raise ValueError("transfer category mapping does not match its frozen SHA-256 digest")
    canonical_predictions = {example_id: predictions[example_id] for example_id in sorted(id_set)}
    try:
        prediction_bytes = json.dumps(canonical_predictions, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("prediction map must contain only JSON-compatible values") from exc
    groups: dict[str, list[MathExample]] = {}
    for item in items:
        groups.setdefault(transfer_categories[item.example_id], []).append(item)
    per_category = {}
    for label, group in sorted(groups.items()):
        group_predictions = {item.example_id: predictions[item.example_id] for item in group}
        per_category[label] = evaluate_predictions(
            group,
            group_predictions,
            benchmark_manifest_sha256=benchmark_manifest_sha256,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
        )
    return {
        "schema_version": 1,
        "evaluation_kind": "frozen_transfer_category_exact_answer_scoring",
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "transfer_categories_sha256": category_digest,
        "prediction_map_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
        "total_examples": len(items),
        "absolute_tolerance": float(_validate_tolerance("absolute_tolerance", absolute_tolerance)),
        "relative_tolerance": float(_validate_tolerance("relative_tolerance", relative_tolerance)),
        "per_transfer_category": per_category,
        "model_evaluated": False,
        "training_performed": False,
        "limitations": [
            "Predictions are caller-supplied; no model is invoked.",
            "Transfer labels must be independently reviewed and frozen with the category-map digest.",
            "Category-level metrics may be noisy when strata are small.",
        ],
    }


def compare_paired_checkpoint_reports(
    reference_report: Mapping[str, object],
    candidate_report: Mapping[str, object],
    reference_provenance: Mapping[str, object],
    candidate_provenance: Mapping[str, object],
    reference_transfer_report: Mapping[str, object],
    candidate_transfer_report: Mapping[str, object],
    *,
    minimum_regression: float = 0.02,
) -> dict:
    """Compare two completed checkpoint reports on identical frozen samples."""
    if (
        isinstance(minimum_regression, bool)
        or not isinstance(minimum_regression, (int, float))
        or not math.isfinite(minimum_regression)
        or not 0.0 <= minimum_regression <= 1.0
    ):
        raise ValueError("minimum_regression must be finite and in [0, 1]")

    overall = compare_evaluation_reports(reference_report, candidate_report)

    def validate_provenance(report, provenance, label):
        if not isinstance(provenance, Mapping):
            raise TypeError(f"{label}_provenance must be a mapping")
        expected = bind_evaluation_report_provenance(
            report,
            checkpoint_sha256=provenance.get("checkpoint_sha256"),
            model_config_sha256=provenance.get("model_config_sha256"),
            tokenizer_sha256=provenance.get("tokenizer_sha256"),
            task_serialization_sha256=provenance.get("task_serialization_sha256"),
            inference_settings_sha256=provenance.get("inference_settings_sha256"),
            runtime=provenance.get("runtime"),
            device=provenance.get("device"),
            tools_enabled=provenance.get("tools_enabled", False),
        )
        for key in expected:
            if provenance.get(key) != expected[key]:
                raise ValueError(f"{label}_provenance has an inconsistent {key}")
        return expected

    ref_prov = validate_provenance(reference_report, reference_provenance, "reference")
    cand_prov = validate_provenance(candidate_report, candidate_provenance, "candidate")
    if ref_prov["checkpoint_sha256"] == cand_prov["checkpoint_sha256"]:
        raise ValueError("paired checkpoint comparison requires distinct checkpoint digests")

    def validate_transfer(report, main_report, label):
        if not isinstance(report, Mapping) or report.get("schema_version") != 1:
            raise ValueError(f"{label}_transfer_report must have schema_version 1")
        if report.get("benchmark_manifest_sha256") != main_report.get("benchmark_manifest_sha256"):
            raise ValueError(f"{label}_transfer_report benchmark digest does not match main report")
        category_digest = report.get("transfer_categories_sha256")
        if not isinstance(category_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", category_digest):
            raise ValueError(f"{label}_transfer_report has an invalid category digest")
        categories = report.get("per_transfer_category")
        if not isinstance(categories, Mapping) or not categories:
            raise ValueError(f"{label}_transfer_report must contain per_transfer_category")
        if report.get("total_examples") != main_report.get("total_examples"):
            raise ValueError(f"{label}_transfer_report total_examples does not match main report")
        if report.get("absolute_tolerance") != main_report.get("absolute_tolerance"):
            raise ValueError(f"{label}_transfer_report absolute_tolerance does not match main report")
        if report.get("relative_tolerance") != main_report.get("relative_tolerance"):
            raise ValueError(f"{label}_transfer_report relative_tolerance does not match main report")
        if sum(category.get("total_examples", 0) for category in categories.values()) != report.get("total_examples"):
            raise ValueError(f"{label}_transfer_report category counts do not sum to total_examples")
        for category in categories.values():
            if category.get("benchmark_manifest_sha256") != report.get("benchmark_manifest_sha256"):
                raise ValueError(f"{label}_transfer_report contains a category with a mismatched benchmark digest")
        return category_digest, categories

    ref_category_digest, ref_categories = validate_transfer(reference_transfer_report, reference_report, "reference")
    cand_category_digest, cand_categories = validate_transfer(candidate_transfer_report, candidate_report, "candidate")
    if ref_category_digest != cand_category_digest:
        raise ValueError("paired transfer reports use different frozen category mappings")
    if set(ref_categories) != set(cand_categories):
        raise ValueError("paired transfer reports have different category labels")

    transfer_deltas = {}
    material_regressions = []
    for label in sorted(ref_categories):
        before = ref_categories[label]
        after = cand_categories[label]
        if before.get("total_examples") != after.get("total_examples"):
            raise ValueError(f"paired transfer category {label} has different sample counts")
        row = {}
        for metric in ("exact_accuracy_all", "accepted_accuracy_all", "coverage", "valid_answer_rate"):
            before_value, after_value = before.get(metric), after.get(metric)
            delta = None if before_value is None or after_value is None else after_value - before_value
            row[metric] = delta
            if metric in ("exact_accuracy_all", "accepted_accuracy_all") and delta is not None and delta < 0 and delta <= -minimum_regression:
                material_regressions.append({
                    "scope": "transfer_category",
                    "label": label,
                    "metric": metric,
                    "delta": delta,
                })
        transfer_deltas[label] = row

    for scope, groups in overall["per_scope_deltas"].items():
        for label, metrics in groups.items():
            for metric in ("exact_accuracy_all", "accepted_accuracy_all"):
                delta = metrics.get(metric)
                if delta is not None and delta < 0 and delta <= -minimum_regression:
                    material_regressions.append({
                        "scope": scope,
                        "label": label,
                        "metric": metric,
                        "delta": delta,
                    })
    for metric in ("exact_accuracy_all", "accepted_accuracy_all"):
        delta = overall["metric_deltas"].get(metric)
        if delta is not None and delta < 0 and delta <= -minimum_regression:
            material_regressions.append({"scope": "overall", "metric": metric, "delta": delta})

    return {
        "schema_version": 1,
        "comparison_kind": "paired_checkpoint_same_frozen_manifest_v1",
        "benchmark_manifest_sha256": overall["benchmark_manifest_sha256"],
        "reference_checkpoint_sha256": ref_prov["checkpoint_sha256"],
        "candidate_checkpoint_sha256": cand_prov["checkpoint_sha256"],
        "reference_report_sha256": ref_prov["evaluation_report_sha256"],
        "candidate_report_sha256": cand_prov["evaluation_report_sha256"],
        "transfer_categories_sha256": ref_category_digest,
        "minimum_regression": float(minimum_regression),
        "overall_comparison": overall,
        "per_transfer_category_deltas": transfer_deltas,
        "material_regressions": material_regressions,
        "regression_detected": bool(material_regressions),
        "model_evaluated": True,
        "comparison_invoked_model": False,
        "training_performed": False,
        "limitations": [
            "This compares completed caller-supplied reports; it does not run inference or verify checkpoint bytes.",
            "A thresholded regression flag is not a significance test; inspect sample counts and confidence intervals.",
            "The same frozen benchmark and category-map digests are required, and final evaluation must not be used for model selection.",
        ],
    }


def validate_final_evaluation_usage_policy(
    manifest_metadata: Mapping[str, object],
    usage_metadata: Mapping[str, object],
) -> dict:
    """Validate declared final-split review and no-tuning usage contracts.

    This is a metadata gate, not an audit of external actions or identities.
    """
    if not isinstance(manifest_metadata, Mapping) or not isinstance(usage_metadata, Mapping):
        raise TypeError("manifest_metadata and usage_metadata must be mappings")
    manifest_digest = manifest_metadata.get("manifest_sha256")
    if not isinstance(manifest_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest_digest):
        raise ValueError("manifest_metadata must contain a lowercase manifest_sha256")
    if manifest_metadata.get("split_name") != "final_evaluation":
        raise ValueError("final evaluation policy requires split_name='final_evaluation'")
    for field in ("semantic_duplicate_reviewed", "transfer_labels_reviewed", "leakage_audit_passed"):
        if manifest_metadata.get(field) is not True:
            raise ValueError(f"final evaluation manifest requires {field}=True")
    review_count = manifest_metadata.get("independent_review_count")
    if isinstance(review_count, bool) or not isinstance(review_count, int) or review_count < 1:
        raise ValueError("final evaluation manifest requires at least one independent reviewer")

    required_usage = {
        "purpose",
        "reporting_only",
        "used_for_training",
        "used_for_model_selection",
        "used_for_checkpoint_selection",
        "used_for_prompt_tuning",
        "used_for_threshold_tuning",
        "used_for_calibration_fitting",
    }
    if set(usage_metadata) != required_usage:
        raise ValueError("usage_metadata must contain exactly the documented final-evaluation usage fields")
    if usage_metadata.get("purpose") != "final_evaluation_reporting":
        raise ValueError("final evaluation may only be used for final_evaluation_reporting")
    if usage_metadata.get("reporting_only") is not True:
        raise ValueError("final evaluation usage must set reporting_only=True")
    for field in required_usage - {"purpose", "reporting_only"}:
        if usage_metadata.get(field) is not False:
            raise ValueError(f"final evaluation usage must set {field}=False")

    return {
        "schema_version": 1,
        "policy": "frozen_final_evaluation_no_tuning_v1",
        "manifest_sha256": manifest_digest,
        "split_name": "final_evaluation",
        "independent_review_count": review_count,
        "semantic_duplicate_reviewed": True,
        "transfer_labels_reviewed": True,
        "leakage_audit_passed": True,
        "reporting_only": True,
        "policy_check_passed": True,
        "model_invoked": False,
        "training_performed": False,
        "limitations": [
            "This validates declared metadata; it cannot prove reviewer independence or audit external checkpoint/prompt/threshold selection.",
            "The manifest and usage record must be immutable and retained with the final report.",
        ],
    }
