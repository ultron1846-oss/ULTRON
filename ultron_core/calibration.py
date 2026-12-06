"""Is the model's confidence worth anything?

Every guard in this repository is external: an exact checker, a test suite, a held-out set.
A model that knows when it is probably wrong would not need them, and the measurable form of
"knows when it is wrong" is calibration - when it says 80%, is it right 80% of the time?

The obstacle is that a model trained to a fine-tuning loss of about a hundredth of a nat
states almost everything at a probability near one, including its mistakes. Raw confidence
would then look catastrophically overconfident while saying nothing about the model's
epistemic state. The response is to *fit one number* - a temperature - and to fit it on data
held apart from the data the fit is judged on.

Nothing here imports a model. The arithmetic is separable from the measurement so it can be
checked against cases whose answer is known by hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "CalibrationError",
    "Bin",
    "confidence",
    "reliability",
    "expected_calibration_error",
    "brier_score",
    "auroc",
    "negative_log_likelihood",
    "fit_temperature",
    "populated_bins",
    "TEMPERATURES",
]

# The grid is deliberately coarse and fixed: a fit that lands between grid points costs
# nothing measurable, and a search that wanders would make the reported temperature depend
# on the optimiser rather than on the data.
TEMPERATURES: tuple[float, ...] = tuple(round(0.05 * step, 4) for step in range(1, 161))


class CalibrationError(ValueError):
    """A confidence or a temperature was outside what the arithmetic is defined on."""


@dataclass(frozen=True)
class Bin:
    """One equal-width confidence bin and what actually happened inside it."""

    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        """Signed overconfidence: positive means the model claimed more than it delivered."""
        return self.mean_confidence - self.accuracy


def _check_probability(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CalibrationError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if math.isnan(number) or not 0.0 <= number <= 1.0:
        raise CalibrationError(f"{name} must be a probability in [0, 1], got {value!r}")
    return number


def confidence(mean_logprob: float, temperature: float = 1.0) -> float:
    """The model's stated probability for a whole answer, at a given temperature.

    ``mean_logprob`` is the mean log-probability of the answer tokens: the geometric mean of
    the per-token probabilities, which is the answer's probability per token rather than its
    probability (that would multiply, and underflow). Dividing the log-probability by a
    temperature is the one-parameter family fitted below, ``p ** (1 / temperature)``: a
    monotone recalibration of the model's own score, not a second model. A temperature above
    one raises the stated probability toward 1; below one lowers it. That is the opposite
    direction to the logit temperature of a multi-class softmax, and it has to be, because a
    single probability cannot be renormalised against the classes it already beat.
    """
    if temperature <= 0 or math.isnan(temperature) or math.isinf(temperature):
        raise CalibrationError(f"temperature must be positive and finite, got {temperature!r}")
    if mean_logprob > 0:
        raise CalibrationError(f"a log-probability cannot be positive, got {mean_logprob!r}")
    return _check_probability(math.exp(mean_logprob / temperature), "confidence")


def _validate(confidences: Sequence[float], outcomes: Sequence[int]) -> tuple[list[float], list[int]]:
    confidences = list(confidences)
    outcomes = list(outcomes)
    if len(confidences) != len(outcomes):
        raise CalibrationError(
            f"{len(confidences)} confidences against {len(outcomes)} outcomes")
    if not confidences:
        raise CalibrationError("nothing to measure")
    checked = [_check_probability(value, "confidence") for value in confidences]
    labels = []
    for outcome in outcomes:
        if isinstance(outcome, bool) or outcome not in (0, 1):
            raise CalibrationError(f"outcomes must be 0 or 1, got {outcome!r}")
        labels.append(int(outcome))
    return checked, labels


def reliability(confidences: Sequence[float], outcomes: Sequence[int],
                bins: int = 10) -> list[Bin]:
    """The reliability table: one row per confidence bin, empty rows included.

    Confidence 1.0 belongs to the last bin rather than to one past it; the ordinary
    ``int(confidence * bins)`` indexing silently drops it, which loses the most confident
    answers - the ones that decide whether the model is overconfident at all.
    """
    if bins < 1:
        raise CalibrationError(f"bins must be at least 1, got {bins!r}")
    checked, labels = _validate(confidences, outcomes)
    width = 1.0 / bins
    total = [0] * bins
    hits = [0] * bins
    stated = [0.0] * bins
    for value, label in zip(checked, labels):
        index = min(int(value * bins), bins - 1)
        total[index] += 1
        hits[index] += label
        stated[index] += value
    table = []
    for index in range(bins):
        count = total[index]
        lower = round(index * width, 10)
        upper = round((index + 1) * width, 10)
        table.append(Bin(lower, upper, count,
                         stated[index] / count if count else 0.0,
                         hits[index] / count if count else 0.0))
    return table


def expected_calibration_error(confidences: Sequence[float], outcomes: Sequence[int],
                               bins: int = 10) -> float:
    """Population-weighted mean gap between stated confidence and observed accuracy."""
    table = reliability(confidences, outcomes, bins)
    size = sum(row.count for row in table)
    return sum(row.count / size * abs(row.gap) for row in table)


def brier_score(confidences: Sequence[float], outcomes: Sequence[int]) -> float:
    """Mean squared error of the stated probabilities. Lower is better; 0.25 is a coin."""
    checked, labels = _validate(confidences, outcomes)
    return sum((value - label) ** 2 for value, label in zip(checked, labels)) / len(labels)


def populated_bins(table: Sequence[Bin]) -> int:
    """How many bins carry any questions.

    A calibration number computed from one bin is one number about one point, not a curve;
    callers report this so a degenerate table is visible rather than flattering.
    """
    return sum(1 for row in table if row.count)


def auroc(confidences: Sequence[float], outcomes: Sequence[int]) -> float:
    """Probability that a right answer is stated more confidently than a wrong one.

    Discrimination, not calibration: a model can be badly calibrated - every number too high -
    and still rank its own answers perfectly. Under saturation that is the only signal left
    to measure, because the calibration error is dominated by the size of the offset rather
    than by anything that varies. Ties get half credit, which is what a coin flip is worth.
    """
    checked, labels = _validate(confidences, outcomes)
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise CalibrationError("AUROC needs both right and wrong answers")
    wins = 0.0
    for value, label in zip(checked, labels):
        if not label:
            continue
        for other, other_label in zip(checked, labels):
            if other_label:
                continue
            wins += 1.0 if value > other else 0.5 if value == other else 0.0
    return wins / (positives * negatives)


def negative_log_likelihood(mean_logprobs: Sequence[float], outcomes: Sequence[int],
                            temperature: float) -> float:
    """Mean binary cross-entropy of correctness at a temperature: what the fit minimises."""
    if len(mean_logprobs) != len(outcomes):
        raise CalibrationError(
            f"{len(mean_logprobs)} log-probabilities against {len(outcomes)} outcomes")
    if not mean_logprobs:
        raise CalibrationError("nothing to fit")
    total = 0.0
    for logprob, outcome in zip(mean_logprobs, outcomes):
        probability = confidence(float(logprob), temperature)
        # Clamp only to keep log(0) finite on a saturated model; the clamp is far below any
        # probability this stack produces, and it is stated rather than hidden.
        probability = min(max(probability, 1e-12), 1 - 1e-12)
        total -= math.log(probability) if outcome else math.log(1 - probability)
    return total / len(outcomes)


def fit_temperature(mean_logprobs: Sequence[float], outcomes: Sequence[int],
                    temperatures: Sequence[float] = TEMPERATURES) -> tuple[float, float]:
    """The temperature minimising NLL of correctness, and that NLL.

    Fitted on one set of questions and judged on another: a scale fitted on the questions it
    is scored on is a fitted test, not a measurement. Both outcomes must be present, because
    a pile that is all-right or all-wrong has no calibration to fit - the loss is minimised
    at a boundary and the "fit" would describe the pile, not the model.
    """
    outcomes = list(outcomes)
    if len(mean_logprobs) != len(outcomes):
        raise CalibrationError(
            f"{len(mean_logprobs)} log-probabilities against {len(outcomes)} outcomes")
    if not mean_logprobs:
        raise CalibrationError("nothing to fit")
    if set(outcomes) != {0, 1}:
        raise CalibrationError(
            "fitting needs both right and wrong answers; this pile has "
            f"{'only right' if set(outcomes) == {1} else 'only wrong'} ones")
    scored = [(float(temperature), negative_log_likelihood(mean_logprobs, outcomes, temperature))
              for temperature in temperatures]
    return min(scored, key=lambda pair: pair[1])
