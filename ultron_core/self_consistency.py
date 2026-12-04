"""Ask several times, keep the answer the model agrees with itself about.

A single greedy completion is one sample from a distribution. When the model is
unsure it still has to emit *something*, and that something can be wrong for
reasons nothing in the output hints at. Frontier systems lean on the opposite
move: draw several independent completions and treat agreement as evidence, a
technique that predates and outlives any particular model.

This module implements the version that stays honest on a small model:

* every sample is kept in the result, including the ones that were thrown away,
  so a caller can see how agreement was reached;
* completions that loop are excluded from the vote and counted, because a
  repetition is not an independent opinion;
* a tie is never resolved by guessing - the result is marked undecided and no
  answer is returned;
* nothing here claims a verified capability: ``verified`` stays ``False`` unless
  an external checker is passed in and it actually recomputes the answer.

The vote is a pure function on strings, so it is testable without a model.
"""

from __future__ import annotations

from fractions import Fraction
import re

from .axiom_traces import extract_trace
from .decoding import find_loop, find_line_loop, looks_truncated
from .sampling import SamplingParams

DEFAULT_SAMPLES = 5
MAX_SAMPLES = 32
# Trailing punctuation a model likes to decorate an answer with.
_TRIM = " \t\r\n.,;:!?\"'`()[]{}"
_ANSWER_PREFIX = "answer:"
_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def normalise_answer(value: str | None) -> str | None:
    """Canonical key for a candidate answer, or ``None`` when unusable.

    Numbers are compared as exact fractions, so ``1,200``, ``1200`` and
    ``1200.0`` are one answer. A leading ``x =`` is dropped because the model
    commonly writes the variable name. Non-numeric answers are compared as
    whitespace-collapsed lowercase text.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("answer must be a string or None")
    text = " ".join(value.strip().strip(_TRIM).split())
    if not text:
        return None
    lowered = text.lower()
    if lowered.startswith("x ="):
        return normalise_answer(text[3:])
    try:
        number = Fraction(text.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return lowered
    return f"number:{number}"


def extract_answer(text: str | None) -> str | None:
    """Pull the answer out of a completion, preferring an explicit answer line.

    A completion with an ``answer:`` line is taken at its word. Otherwise the
    last number of the last non-empty line is used, because that is where a
    "step ... = result" trace puts its conclusion. No answer is invented: a
    completion with no number and no answer line yields ``None``.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    steps, answer = extract_trace(text)
    if answer:
        return answer.strip().strip(_TRIM)
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    matches = _NUMBER.findall(lines[-1])
    if not matches:
        return None
    return matches[-1].strip(_TRIM)


def vote(answers, *, min_agreement: float = 0.5) -> dict:
    """Majority vote over candidate answers.

    ``agreement`` is the winner's share of the *usable* answers; a tie is never
    broken, it is reported as ``undecided``. ``coverage`` reports the share of
    all samples that produced any answer at all, so abstentions cannot be
    mistaken for consensus.
    """
    if isinstance(answers, (str, bytes)):
        raise TypeError("answers must be a sequence of str or None")
    if not isinstance(min_agreement, (int, float)) or isinstance(min_agreement, bool):
        raise TypeError("min_agreement must be a number")
    if not 0.0 < float(min_agreement) <= 1.0:
        raise ValueError("min_agreement must be in (0, 1]")
    items = list(answers)
    usable = [(item, normalise_answer(item)) for item in items]
    usable = [(value, key) for value, key in usable if key is not None]

    counts: dict[str, int] = {}
    display: dict[str, str] = {}
    order: list[str] = []
    for value, key in usable:
        if key not in counts:
            counts[key] = 0
            display[key] = value
            order.append(key)
        counts[key] += 1

    total = len(items)
    result = {
        "answers": total,
        "usable": len(usable),
        "coverage": (len(usable) / total) if total else 0.0,
        "counts": {display[key]: counts[key] for key in order},
        "winner": None,
        "agreement": None,
        "decided": False,
        "reason": None,
    }
    if not usable:
        result["reason"] = "no usable answer in any sample"
        return result

    best = max(counts.values())
    leaders = [key for key in order if counts[key] == best]
    if len(leaders) > 1:
        result["reason"] = (
            "tie between " + ", ".join(sorted(display[key] for key in leaders))
        )
        result["agreement"] = best / len(usable)
        return result
    winner_key = leaders[0]
    agreement = best / len(usable)
    result["winner"] = display[winner_key]
    result["agreement"] = agreement
    if agreement < float(min_agreement):
        result["reason"] = "no answer reached the agreement threshold"
        return result
    result["decided"] = True
    result["reason"] = "majority"
    return result


def self_consistency(
    engine,
    prompt: str,
    *,
    samples: int = DEFAULT_SAMPLES,
    sampling: SamplingParams | None = None,
    max_new_tokens: int = 64,
    min_agreement: float = 0.5,
    cancel_event=None,
) -> dict:
    """Draw ``samples`` completions and return the agreement record.

    The policy must actually sample. Repeating a greedy policy produces identical
    completions, so agreement would be exactly 1.0 by construction - a confidence
    signal that carries no information - and that case is refused rather than
    reported. An unseeded policy is allowed but its result is marked
    ``reproducible: false`` by the policy description.
    """
    if not hasattr(engine, "generate"):
        raise TypeError("engine must provide a generate() method")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if isinstance(samples, bool) or not isinstance(samples, int):
        raise TypeError("samples must be an integer")
    if not 1 <= samples <= MAX_SAMPLES:
        raise ValueError(f"samples must be in [1, {MAX_SAMPLES}]")
    if sampling is None:
        sampling = SamplingParams(temperature=0.7, top_p=0.95)
    if not isinstance(sampling, SamplingParams):
        raise TypeError("sampling must be a SamplingParams instance")
    if sampling.greedy and samples > 1:
        # Identical draws: refusable rather than silently meaningless.
        raise ValueError(
            "sampling must not be greedy when drawing several samples: "
            "identical completions would produce an agreement of 1.0 by construction"
        )

    records: list[dict] = []
    cancelled = False
    for index in range(samples):
        policy = sampling
        if sampling.seed is not None:
            # Distinct, reproducible seed per sample: the whole run replays.
            policy = SamplingParams(
                temperature=sampling.temperature,
                top_k=sampling.top_k,
                top_p=sampling.top_p,
                seed=sampling.seed + index,
            )
        completion = engine.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            cancel_event=cancel_event,
            sampling=policy,
        )
        finish_reason = completion.get("finish_reason")
        if finish_reason == "cancelled":
            cancelled = True
        text = completion.get("text", "")
        answer = extract_answer(text)
        looped = bool(find_loop(text)["looped"] or find_line_loop(text)["looped"])
        records.append({
            "index": index,
            "text": text,
            "answer": answer,
            "normalised": normalise_answer(answer),
            "looped": looped,
            "truncated": looks_truncated(text),
            "finish_reason": finish_reason,
            "token_ids": completion.get("token_ids", []),
        })
        if cancelled:
            break

    counted = [record["answer"] for record in records if not record["looped"]]
    outcome = vote(counted, min_agreement=min_agreement)
    return {
        "schema_version": 1,
        "prompt": prompt,
        "policy": sampling.describe(),
        "samples_requested": samples,
        "samples_generated": len(records),
        "cancelled": cancelled,
        "excluded_looped": sum(1 for record in records if record["looped"]),
        "truncated_samples": sum(1 for record in records if record["truncated"]),
        "samples": records,
        "vote": outcome,
        "answer": outcome["winner"] if outcome["decided"] else None,
        "decided": outcome["decided"],
        # Agreement is evidence, not proof: no external checker recomputed it.
        "verified": False,
        "verification": "none: agreement is self-consistency, not an external check",
        "training_performed": False,
        "trained_model_capability_verified": False,
    }
