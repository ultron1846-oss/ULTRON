"""Does the model's confidence tell you anything about whether it is right?

The measurement this generation makes: take the greedy answer to every question, note the
mean log-probability the model assigned to it, and ask whether that number predicts
correctness. Then fit one temperature on the questions the model *trained* on and judge the
fit on the questions it never saw.

Two details decide whether the result means anything:

* the scale is fitted on training questions and evaluated on held-out ones, so the reported
  improvement is not a fit to the test;
* the training pile and the held-out pile are computed from the same arithmetic tasks, so a
  difference between them is about memorisation, not about the task.

    python3 tools/calibration_eval.py --checkpoint /tmp/ultron-mixed
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from ultron_core.arithmetic_tasks import examples  # noqa: E402
from ultron_core.calibration import (  # noqa: E402
    TEMPERATURES,
    CalibrationError,
    auroc,
    brier_score,
    confidence,
    expected_calibration_error,
    fit_temperature,
    populated_bins,
    reliability,
)
from ultron_core.rlvr import completion_logprobs  # noqa: E402
from ultron_core.sft import exact_match  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402


def score_question(model, tokenizer, question: str) -> tuple[str, float]:
    """The greedy answer and the mean log-probability the model gave it."""
    answer, produced = harness.greedy_with_ids(model, tokenizer, question)
    text = tokenizer.decode(produced, skip_special_tokens=True)
    if not produced:
        return text, 0.0
    prompt_ids = harness.encode_prompt(tokenizer, question)
    with torch.no_grad():
        chosen, mask = completion_logprobs(model, [prompt_ids], [produced])
    count = float(mask.sum())
    return text, float(chosen.sum()) / count if count else 0.0


def training_questions(held_out: dict[str, list[tuple[str, str]]], limit: int,
                       seed: int) -> list[tuple[str, str, str]]:
    """Questions the model did train on: every task example the run did not withhold."""
    withheld = {prompt for items in held_out.values() for prompt, _ in items}
    pool: list[tuple[str, str, str]] = []
    for task in sorted(held_out):
        for item in examples(task):
            if item.prompt not in withheld:
                pool.append((task, item.prompt, item.answer))
    if len(pool) > limit:
        pool = random.Random(seed).sample(pool, limit)
    return pool


def measure(model, tokenizer, questions: list[tuple[str, str, str]]) -> dict[str, list]:
    rows = {"task": [], "logprob": [], "outcome": [], "confidence": []}
    for task, question, reference in questions:
        text, mean_logprob = score_question(model, tokenizer, question)
        rows["task"].append(task)
        rows["logprob"].append(mean_logprob)
        rows["outcome"].append(1 if exact_match(text, reference) else 0)
        rows["confidence"].append(confidence(mean_logprob, 1.0))
    return rows


def summarise(rows: dict[str, list], temperature: float) -> dict[str, object]:
    scaled = [confidence(logprob, temperature) for logprob in rows["logprob"]]
    raw = rows["confidence"]
    table = reliability(scaled, rows["outcome"])
    outcomes = rows["outcome"]
    return {
        "questions": len(raw),
        "accuracy": sum(outcomes) / len(raw),
        "mean_confidence": sum(raw) / len(raw),
        "ece_raw": expected_calibration_error(raw, outcomes),
        "ece_scaled": expected_calibration_error(scaled, outcomes),
        "auroc_raw": auroc(raw, outcomes) if 0 < sum(outcomes) < len(outcomes) else None,
        "brier_raw": brier_score(raw, outcomes),
        "brier_scaled": brier_score(scaled, outcomes),
        "populated_bins": populated_bins(table),
        "bins": [{"lower": bin.lower, "upper": bin.upper, "count": bin.count,
                  "mean_confidence": bin.mean_confidence, "accuracy": bin.accuracy}
                 for bin in table],
        "by_task": {},
        "scaled": scaled,
    }


def per_task(rows: dict[str, list], temperature: float) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for task in sorted(set(rows["task"])):
        picked = [index for index, name in enumerate(rows["task"]) if name == task]
        outcomes = [rows["outcome"][i] for i in picked]
        raw = [rows["confidence"][i] for i in picked]
        scaled = [confidence(rows["logprob"][i], temperature) for i in picked]
        out[task] = {"questions": len(picked), "accuracy": sum(outcomes) / len(picked),
                     "ece_raw": expected_calibration_error(raw, outcomes),
                     "ece_scaled": expected_calibration_error(scaled, outcomes)}
    return out


def cross_fit(rows: dict[str, list], seed: int = 0) -> dict[str, object]:
    """Fit the scale on one half of the withheld questions and judge it on the other.

    Weaker than fitting on training questions - both halves are held-out-like - but it is
    the only place a fit is possible at all when the training split is saturated, and it
    answers the question the saturated split cannot: does one temperature transfer between
    sets of unseen questions, or is it fitted noise?
    """
    order = list(range(len(rows["logprob"])))
    random.Random(seed).shuffle(order)
    half = len(order) // 2
    fit_rows = {key: [values[i] for i in order[:half]] for key, values in rows.items()}
    test_rows = {key: [values[i] for i in order[half:]] for key, values in rows.items()}
    try:
        temperature, _ = fit_temperature(fit_rows["logprob"], fit_rows["outcome"])
    except CalibrationError as error:
        return {"possible": False, "reason": str(error)}
    result = summarise(test_rows, temperature)
    at_floor = temperature <= min(TEMPERATURES)
    return {"possible": True, "temperature": temperature, "fit_questions": half,
            "at_grid_floor": at_floor,
            "test": {key: result[key] for key in
                     ("questions", "accuracy", "ece_raw", "ece_scaled", "auroc_raw")}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--train-questions", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="/tmp/ultron-calibration")
    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    held_rows_questions = [(task, question, reference)
                           for task, items in held.items() for question, reference in items]
    train_questions = training_questions(held, args.train_questions, args.seed)

    started = time.monotonic()
    train = measure(model, tokenizer, train_questions)
    held_rows = measure(model, tokenizer, held_rows_questions)
    elapsed = time.monotonic() - started

    fit_note = "fitted on training questions"
    try:
        temperature, nll = fit_temperature(train["logprob"], train["outcome"])
    except CalibrationError as error:
        # A saturated pile has nothing to fit: every answer on it was right, so the loss is
        # minimised at a boundary and the "fit" would describe the pile, not the model.
        temperature, nll = 1.0, float("nan")
        fit_note = f"no fit possible on the training split ({error}); temperature left at 1"

    train_report = summarise(train, temperature)
    held_report = summarise(held_rows, temperature)
    train_report.pop("scaled")
    held_report.pop("scaled")
    held_report["by_task"] = per_task(held_rows, temperature)
    train_report["by_task"] = per_task(train, temperature)

    report = {
        "checkpoint": str(directory),
        "cross_fit": cross_fit(held_rows, args.seed),
        "temperature": temperature,
        "train_nll": None if nll != nll else nll,
        "fit": fit_note,
        "seconds": round(elapsed, 2),
        "train": train_report,
        "held_out": held_report,
    }

    print(f"{'split':<10}{'n':>6}{'acc':>8}{'conf':>8}{'ECE':>8}{'ECE*':>8}{'bins':>6}{'AUROC':>8}")
    for name in ("train", "held_out"):
        row = report[name]
        print(f"{name:<10}{row['questions']:>6}{row['accuracy']:>8.3f}"
              f"{row['mean_confidence']:>8.3f}{row['ece_raw']:>8.3f}"
              f"{row['ece_scaled']:>8.3f}{row['populated_bins']:>6}"
              f"{('%.3f' % row['auroc_raw']) if row['auroc_raw'] is not None else '  n/a':>8}")
    print(f"{fit_note}; scoring took {elapsed:.2f}s")
    cross = report["cross_fit"]
    if cross["possible"]:
        test = cross["test"]
        floor = " (at the grid floor: the optimum is below it and the scale is only bounded)" \
            if cross["at_grid_floor"] else ""
        print(f"cross-fit: temperature {cross['temperature']:.2f} from {cross['fit_questions']} "
              f"questions, {test['questions']} judged: ECE {test['ece_raw']:.3f} -> "
              f"{test['ece_scaled']:.3f}, AUROC {test['auroc_raw']:.3f}{floor}")
    else:
        print(f"cross-fit impossible: {cross['reason']}")
    for task, row in held_report["by_task"].items():
        print(f"  {task:<10}acc {row['accuracy']:.3f}  ECE {row['ece_raw']:.3f} -> "
              f"{row['ece_scaled']:.3f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
