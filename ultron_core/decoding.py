"""Detect and describe degenerate repetition ("stuck in its own logic").

A small model trained from scratch falls into loops for structural reasons:
greedy decoding always picks the most likely token, and a model that has seen
``step: 2 + 2 = 4`` once will happily emit it forever. The fix is not a smarter
decoder - it is knowing how often it happens, so data and training changes can
be judged by a number instead of an impression.

This module is pure string analysis: no torch, no model, no sampling policy.
It *reports* loops; it never silently rewrites a prediction, because rewriting
would make an evaluation look better than the model is.
"""

from __future__ import annotations

# A loop is a unit repeated back-to-back. Short units need more repeats before
# they count: "1000000" is a number, "step: 2 step: 2 step: 2 step: 2" is not.
MIN_UNIT_CHARS = 2
MIN_REPEATS = 4
SINGLE_CHAR_MIN_REPEATS = 12
MAX_UNIT_CHARS = 40
# Digits are special: "1000000000" is a number, not degeneration. A repeated
# digit run only counts as a loop once it is long enough that no plausible
# answer could contain it.
DIGIT_RUN_CHARS = 16


def find_loop(text: str) -> dict:
    """Return the first back-to-back repetition found, or a no-loop record."""
    if not isinstance(text, str) or not text:
        return {"looped": False, "unit": None, "repeats": 0, "offset": None}

    for unit_chars in range(1, MAX_UNIT_CHARS + 1):
        repeats_needed = (
            MIN_REPEATS if unit_chars >= MIN_UNIT_CHARS else SINGLE_CHAR_MIN_REPEATS
        )
        span = unit_chars * repeats_needed
        for offset in range(0, len(text) - span + 1):
            unit = text[offset:offset + unit_chars]
            if not unit.strip():
                continue
            if text[offset:offset + span] != unit * repeats_needed:
                continue
            if unit.isdigit():
                run = unit * repeats_needed
                while text[offset:offset + len(run) + len(unit)] == run + unit:
                    run += unit
                if len(run) < DIGIT_RUN_CHARS:
                    continue
            repeats = repeats_needed
            while text[offset:offset + (repeats + 1) * unit_chars] == unit * (repeats + 1):
                repeats += 1
            return {"looped": True, "unit": unit, "repeats": repeats, "offset": offset}
    return {"looped": False, "unit": None, "repeats": 0, "offset": None}


def find_line_loop(text: str, min_repeats: int = 3) -> dict:
    """Detect the same non-empty line repeated in a row (the usual trace failure)."""
    if not isinstance(text, str) or not text:
        return {"looped": False, "line": None, "repeats": 0}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    run_line, run = None, 0
    for line in lines:
        if line == run_line:
            run += 1
            if run >= min_repeats:
                return {"looped": True, "line": run_line[:80], "repeats": run}
        else:
            run_line, run = line, 1
    return {"looped": False, "line": None, "repeats": 0}


def loop_report(predictions) -> dict:
    """Summarise looping across a batch of predictions."""
    items = list(predictions)
    if not items:
        return {"predictions": 0, "looped": 0, "loop_rate": None, "examples": []}
    looped = []
    for item in items:
        if not isinstance(item, str):
            continue
        found = find_loop(item)
        line_found = find_line_loop(item)
        if found["looped"] or line_found["looped"]:
            looped.append({
                "prediction": item[:120],
                "kind": "char" if found["looped"] else "line",
                "unit": (found["unit"] or line_found["line"]),
                "repeats": found["repeats"] or line_found["repeats"],
            })
    return {
        "predictions": len(items),
        "looped": len(looped),
        "loop_rate": len(looped) / len(items),
        "examples": looped[:3],
    }


def looks_truncated(text: str) -> bool:
    """True when a trace stops without a final answer line (ran out of budget)."""
    if not isinstance(text, str):
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return True
    return not lines[-1].lower().startswith("answer:")
