#!/usr/bin/env python3
"""Measure exact-match accuracy of a trained ULTRON checkpoint.

This is the missing link between a saved brain and a number. Everything it uses
already exists and is unit-tested:

  * ``ultron_core.checkpoint.load_checkpoint``   - verified, integrity-checked load
  * ``ultron_core.model_only_evaluation``        - greedy decode, no tools, no oracle
  * ``ultron_core.evaluation.evaluate_predictions`` - exact scoring + Wilson intervals

What it adds is the wiring, one honest guard, and a report a human can read.

The guard matters. A harness that evaluates on the same prompts the model trained
on reports fiction. ``--seed`` must therefore differ from both the notebook's
data seed and the seed recorded in the checkpoint; the tool refuses otherwise
and prints both seeds so a reader can check the claim.

Usage
-----
    python3 tools/evaluate_checkpoint.py checkpoints/latest.pt --samples 50
    python3 tools/evaluate_checkpoint.py --dry-run --samples 5      # wiring check
    python3 tools/evaluate_checkpoint.py ckpt.pt --suite all --json-out eval.json

A ``--dry-run`` evaluates a randomly initialised model. It proves the wiring
works; it is NOT a quality measurement and says so in its output.

This tool never trains, never writes weights, never generates a production
corpus, and never calls a remote service.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # pragma: no cover - import shim for script use
    sys.path.insert(0, str(ROOT))

DEFAULT_EVAL_SEED = 1013
NOTEBOOK_DATA_SEED = 7
MAX_SAMPLES = 500
MAX_NEW_TOKENS = 256  # library ceiling; reasoning traces need room


def _torch():
    """Import torch lazily so --help and error paths work without it."""
    import torch

    return torch


def read_checkpoint_config(path: Path):
    """Read the architecture recorded inside a checkpoint, without loading weights.

    ``load_checkpoint`` requires a model whose config already matches the file,
    so the config has to be read first. This does not allocate the model.
    """
    from dataclasses import fields

    from ultron_core.checkpoint import _normalize_saved_config  # noqa: PLC2701
    from ultron_core.config import NeuroSparseConfig

    torch = _torch()
    if not Path(path).is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping")
    saved = payload.get("config")
    if not isinstance(saved, dict):
        raise ValueError("checkpoint does not record a config")
    saved = _normalize_saved_config(saved)
    allowed = {field.name for field in fields(NeuroSparseConfig)}
    unexpected = set(saved) - allowed
    if unexpected:
        raise ValueError(f"checkpoint config has unknown fields: {sorted(unexpected)}")
    return NeuroSparseConfig(**saved)


def guard_seeds(eval_seed: int, training_data_seed: int, checkpoint_seed: int | None) -> None:
    """Refuse an evaluation that could be scoring prompts the model trained on."""
    if eval_seed == training_data_seed:
        raise ValueError(
            f"evaluation seed {eval_seed} equals the training data seed "
            f"{training_data_seed}; the score would be contaminated - pass a different --seed"
        )
    if checkpoint_seed is not None and eval_seed == checkpoint_seed:
        raise ValueError(
            f"evaluation seed {eval_seed} equals the seed recorded in the checkpoint; "
            "pass a different --seed"
        )


def build_model(config):
    from ultron_core.model import NeuroSparseModel

    return NeuroSparseModel(config)


def load_trained_model(path: Path):
    """Return ``(model, config, metadata)`` for a checkpoint on disk."""
    from ultron_core.checkpoint import load_checkpoint

    config = read_checkpoint_config(path)
    model = build_model(config)
    metadata = load_checkpoint(path, model, map_location="cpu", restore_rng=False)
    return model, config, metadata


def topics_for(suite: str) -> tuple[str, ...]:
    from ultron_core.data_generation import SUPPORTED_TOPICS

    if suite == "all":
        return tuple(SUPPORTED_TOPICS)
    if suite in SUPPORTED_TOPICS:
        return (suite,)
    raise ValueError(f"unknown suite {suite!r}; choose 'all' or one of {list(SUPPORTED_TOPICS)}")


def build_examples(topics: tuple[str, ...], samples: int, seed: int):
    from ultron_core.data_generation import generate_examples

    return tuple(generate_examples(count=samples, topics=topics, seed=seed))


def _rate_interval(entry: dict, correct: int, total: int) -> dict:
    from ultron_core.evaluation import _wilson_interval

    return {
        "correct": correct,
        "total": total,
        "accuracy": (correct / total) if total else None,
        "ci95": _wilson_interval(correct, total) if total else None,
    }


def summarize(report: dict, *, suite: str, seed: int, training_data_seed: int,
              topics: tuple[str, ...], checkpoint: Path | None, step: int | None,
              dry_run: bool, max_new_tokens: int, style: str = "answer") -> dict:
    """Reduce a model-only evaluation report to a small, citable summary."""
    overall = _rate_interval(
        report, report.get("correct", 0), report.get("sample_counts", {}).get("total", 0)
    )
    per_topic = {}
    for topic, entry in sorted((report.get("per_topic") or {}).items()):
        total = entry.get("total", entry.get("sample_counts", {}).get("total", 0))
        correct = entry.get("exact_correct", entry.get("correct", 0))
        per_topic[topic] = _rate_interval(entry, correct, total)
    return {
        "tool": "evaluate_checkpoint",
        "tool_version": 1,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "step": step,
        "dry_run": dry_run,
        "dry_run_means": (
            "random initialisation - wiring check only, NOT a quality measurement"
            if dry_run
            else None
        ),
        "suite": suite,
        "topics": list(topics),
        "samples_per_topic": None,
        "eval_seed": seed,
        "training_data_seed": training_data_seed,
        "seeds_are_disjoint": seed != training_data_seed,
        "max_new_tokens": max_new_tokens,
        "overall": overall,
        "per_topic": per_topic,
        "style": style,
        "loop_report": report.get("loop_report"),
        "step_validity": report.get("step_validity"),
        "evaluation_mode": report.get("evaluation_mode"),
        "model_invoked": report.get("model_invoked"),
        "tools_available_to_model": report.get("tools_available_to_model"),
        "training_performed": report.get("training_performed", False),
        "coverage": report.get("coverage"),
        "valid_answer_rate": report.get("valid_answer_rate"),
    }


def evaluate(model, topics: tuple[str, ...], samples: int, seed: int,
             max_new_tokens: int, style: str = "answer") -> dict:
    """Run the model-only evaluation and return a report shaped by ``style``.

    In ``reasoning`` style the model emits worked steps then ``answer: X``; the
    final answer line is what gets scored, using the same exact-match evaluator.
    A trace that never reaches an answer line scores as unanswered - never as
    "close". Reasoning style also scores **step validity**: every equation the
    model wrote is re-audited against the previous line (and the prompt) by
    ``ultron_core.axioms``, so "right answer, unjustified derivation" and
    "right answer, justified derivation" stop being the same number.
    """
    from ultron_core.decoding import loop_report
    from ultron_core.evaluation import evaluate_predictions
    from ultron_core.math_tokenizer import MathTokenizer
    from ultron_core.model_only_evaluation import run_model_only_evaluation

    examples = build_examples(topics, samples, seed)
    tokenizer = MathTokenizer()
    report = run_model_only_evaluation(
        model, tokenizer, examples, max_new_tokens=max_new_tokens
    )
    if style == "reasoning":
        from tools.curriculum_bridge import parse_final_answer

        raw = report.get("predictions") or {}
        parsed = {key: parse_final_answer(value) if isinstance(value, str) else None
                  for key, value in raw.items()}
        rescored = evaluate_predictions(examples, parsed)
        rescored["step_validity"] = score_prediction_traces(examples, raw)
        rescored.update({
            "evaluation_mode": "model_only_reasoning",
            "model_invoked": True,
            "tools_available_to_model": False,
            "training_performed": False,
            "predictions": raw,
            "parsed_answers": parsed,
            "max_new_tokens": max_new_tokens,
        })
        report = rescored
    report["loop_report"] = loop_report(list((report.get("predictions") or {}).values()))
    return report


def score_prediction_traces(examples, predictions) -> dict:
    """Audit the steps in every prediction; return an aggregate block.

    Separate from :func:`evaluate` so the scoring path can be tested without a
    model. ``predictions`` maps example IDs to raw model text; anything that is
    not a string (a model that emitted nothing) contributes no steps and is not
    counted as justified.
    """
    from ultron_core.axiom_traces import score_trace_text, summarize_scores

    by_id = {example.example_id: example for example in examples}
    scores = [
        score_trace_text(
            text,
            expected_answer=by_id[example_id].target_text,
            prompt=by_id[example_id].input_text,
        )
        for example_id, text in (predictions or {}).items()
        if isinstance(text, str) and example_id in by_id
    ]
    return summarize_scores(scores)


def _format(summary: dict) -> str:
    lines = []
    if summary["dry_run"]:
        lines.append("DRY RUN - random initialisation, this is a wiring check, not a measurement")
    lines.append(
        f"seeds: eval={summary['eval_seed']} training-data={summary['training_data_seed']} "
        f"disjoint={summary['seeds_are_disjoint']}"
    )
    overall = summary["overall"]
    if overall["accuracy"] is not None:
        ci = overall["ci95"] or {}
        lines.append(
            "overall exact-match: {}/{} = {:.1%} (95% CI {:.1%}-{:.1%})".format(
                overall["correct"], overall["total"], overall["accuracy"],
                ci.get("lower", 0.0), ci.get("upper", 0.0),
            )
        )
    for topic, entry in summary["per_topic"].items():
        if entry["accuracy"] is None:
            lines.append(f"  {topic:32s} no samples")
            continue
        ci = entry["ci95"] or {}
        lines.append(
            "  {:32s} {:3d}/{:3d} = {:5.1%}  (95% CI {:5.1%}-{:5.1%})".format(
                topic, entry["correct"], entry["total"], entry["accuracy"],
                ci.get("lower", 0.0), ci.get("upper", 0.0),
            )
        )
    steps = summary.get("step_validity") or {}
    if steps.get("predictions"):
        rate = steps.get("step_validity_rate")
        lines.append(
            "step validity: {}/{} steps justified{}{}".format(
                steps.get("valid_steps", 0), steps.get("steps", 0),
                "" if rate is None else f" ({rate:.0%})",
                "" if not steps.get("invalid_steps") else
                f", {steps['invalid_steps']} change the solution set",
            )
        )
        justified = steps.get("fully_justified_rate")
        if justified is not None:
            lines.append(
                "fully justified traces: {}/{} ({:.0%}) - right answer AND every step checkable".format(
                    steps.get("fully_justified", 0), steps.get("predictions", 0), justified,
                )
            )
    loop = summary.get("loop_report") or {}
    if loop.get("predictions"):
        lines.append("repetition loops: {}/{} predictions ({:.0%})".format(
            loop["looped"], loop["predictions"], loop.get("loop_rate") or 0.0))
    lines.append("no training was performed; this only measured an existing model")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure exact-match accuracy of a ULTRON checkpoint (no training)."
    )
    parser.add_argument("checkpoint", nargs="?", help="path to latest.pt")
    parser.add_argument("--suite", default="arithmetic",
                        help="'all' or one allowlisted topic (default: arithmetic)")
    parser.add_argument("--samples", type=int, default=50,
                        help=f"prompts per topic, 1-{MAX_SAMPLES} (default: 50)")
    parser.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED,
                        help=f"evaluation seed, must differ from training (default: {DEFAULT_EVAL_SEED})")
    parser.add_argument("--training-data-seed", type=int, default=NOTEBOOK_DATA_SEED,
                        help=f"data seed your training used (default: notebook default {NOTEBOOK_DATA_SEED})")
    parser.add_argument("--max-new-tokens", type=int, default=32,
                        help=f"greedy decode budget, 1-{MAX_NEW_TOKENS} (default: 32)")
    parser.add_argument("--dry-run", action="store_true",
                        help="evaluate a randomly initialised model (wiring check, no checkpoint needed)")
    parser.add_argument("--style", default="answer", choices=("answer", "reasoning"),
                        help="'reasoning' scores the final line of a step-by-step trace")
    parser.add_argument("--json-out", default="", help="write the summary as JSON here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not 1 <= args.samples <= MAX_SAMPLES:
        print(f"error: --samples must be in 1..{MAX_SAMPLES}", file=sys.stderr)
        return 2
    if not 1 <= args.max_new_tokens <= MAX_NEW_TOKENS:
        print(f"error: --max-new-tokens must be in 1..{MAX_NEW_TOKENS}", file=sys.stderr)
        return 2
    if not args.dry_run and not args.checkpoint:
        print("error: pass a checkpoint path, or --dry-run", file=sys.stderr)
        return 2

    try:
        topics = topics_for(args.suite)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        checkpoint = Path(args.checkpoint) if args.checkpoint else None
        if args.dry_run:
            from ultron_core.config import NeuroSparseConfig

            config = NeuroSparseConfig.foundation()
            model = build_model(config)
            step = None
            checkpoint_seed = None
        else:
            if checkpoint is not None and not checkpoint.is_file():
                print(f"error: checkpoint not found: {checkpoint}", file=sys.stderr)
                return 2
            model, config, metadata = load_trained_model(checkpoint)
            step = metadata.get("step") if isinstance(metadata, dict) else None
            settings = (metadata or {}).get("training_settings") or {}
            checkpoint_seed = settings.get("seed") if isinstance(settings, dict) else None
        guard_seeds(args.seed, args.training_data_seed, checkpoint_seed)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = evaluate(model, topics, args.samples, args.seed, args.max_new_tokens,
                      style=args.style)
    summary = summarize(
        report, suite=args.suite, seed=args.seed, training_data_seed=args.training_data_seed,
        topics=topics, checkpoint=checkpoint, step=step, dry_run=args.dry_run,
        max_new_tokens=args.max_new_tokens, style=args.style,
    )
    print(_format(summary))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
