"""Train, verify, cache, or evaluate ULTRON's own 16-topic Math neural weights.

    # Fast smoke check (~2s)
    python3 tools/train_math16_weights.py --config smoke --steps 16 --out /tmp/ultron-math16-smoke

    # Full CPU from-scratch training (~1.8M params, ~3.5 MB bf16 safetensors)
    python3 tools/train_math16_weights.py --config base --steps 1000 --out /tmp/ultron-math16-native --install-cache

    # Re-evaluate an existing or downloaded checkpoint
    python3 tools/train_math16_weights.py --eval-only ~/.cache/ultron/models/ultron-math16-native --out /tmp/ultron-eval
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.math16_weights import (  # noqa: E402
    WEIGHT_CONFIGS,
    evaluate_math16_weights,
    train_math16_weights,
)
from ultron_core.pretrained import DEFAULT_NATIVE_PRESET, default_cache_dir  # noqa: E402


def _print_summary(report: dict, out_dir: Path) -> None:
    hn = report["held_out_numbers"]
    hp = report["held_out_phrasings"]
    if "param_count" in report:
        eff_p = report.get("effective_param_count", report["param_count"])
        p_note = (
            f"{report['param_count']:,} unique ({eff_p:,} eff)"
            if eff_p != report["param_count"]
            else f"{report['param_count']:,}"
        )
        opt_note = report.get("optimizer", "adamw")
        print(
            f"TRAINED {report['preset']} ({report['config_name']}/{opt_note}: "
            f"{p_note} params, {report['weight_bytes'] / 1e6:.2f} MB {report['export_dtype']}, "
            f"loss {report['initial_loss']:.4f} -> {report['final_loss']:.4f} in {report['train_seconds']:.1f}s)"
        )
    if "efficiency" in report:
        eff = report["efficiency"]
        print(
            f"  efficiency: {eff['bits_per_effective_param']:.2f} bits/eff-param "
            f"({eff['compression_vs_unshared_fp32']:.2f}x vs fp32) | "
            f"rank_ratio={eff['mean_effective_rank_ratio']:.3f} r90_ratio={eff['mean_r90_ratio']:.3f}"
        )
    print(
        f"  held_out_numbers  ({hn['total']:>3}): "
        f"topic={hn['topic_accuracy']:.4f} ({hn['topic_correct']}/{hn['total']}) | "
        f"tir={hn['tir_accuracy']:.4f} ({hn['tir_correct']}/{hn['total']}) | "
        f"raw_boxed={hn['raw_neural_accuracy']:.4f} ({hn['raw_neural_correct']}/{hn['total']})"
    )
    print(
        f"  held_out_phrasings({hp['total']:>3}): "
        f"topic={hp['topic_accuracy']:.4f} ({hp['topic_correct']}/{hp['total']}) | "
        f"tir={hp['tir_accuracy']:.4f} ({hp['tir_correct']}/{hp['total']}) | "
        f"raw_boxed={hp['raw_neural_accuracy']:.4f} ({hp['raw_neural_correct']}/{hp['total']}) | "
        f"regex_missed={hp.get('regex_unmatched_count', 0)}/{hp['total']} "
        f"(tir_rescued={hp.get('tir_solved_on_regex_misses', 0)})"
    )
    print(
        f"  parity UltronLM vs NativePretrainedLM max_diff={report['parity']['max_ultron_vs_native_diff']:.2e} | "
        f"checksum_problems={report['checksum_problems']} -> {out_dir / 'metrics.json'}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", choices=tuple(WEIGHT_CONFIGS), default="base")
    parser.add_argument("--mode", choices=("slot", "raw"), default="slot")
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default=None)
    parser.add_argument("--prompt-version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--prompt-dropout", type=float, default=0.18)
    parser.add_argument("--delete-prob", type=float, default=0.0)
    parser.add_argument("--bpe-split-prob", type=float, default=0.0)
    parser.add_argument("--swap-prob", type=float, default=0.0)
    parser.add_argument("--insert-max", type=int, default=0)
    parser.add_argument("--clean-view-prob", type=float, default=0.25)
    parser.add_argument("--aux-family-weight", type=float, default=0.0)
    parser.add_argument("--aux-arity-weight", type=float, default=0.0)
    parser.add_argument("--consistency-weight", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--z-loss", type=float, default=0.0)
    parser.add_argument("--sign-slot-weight", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--distill-from", type=Path, default=None)
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--train-per-family", type=int, default=120)
    parser.add_argument("--eval-per-family", type=int, default=4)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16", "int8"), default="bf16")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("/tmp/ultron-math16-native"))
    parser.add_argument("--eval-only", type=Path, default=None, metavar="MODEL_DIR")
    parser.add_argument(
        "--install-cache",
        action="store_true",
        help=f"copy exported checkpoint into local cache as {DEFAULT_NATIVE_PRESET}",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)

    if args.eval_only is not None:
        report = evaluate_math16_weights(
            args.eval_only,
            train_per_family=args.train_per_family,
            eval_numbers_per_family=args.eval_per_family,
            eval_phrasings_per_family=args.eval_per_family,
            eval_limit=args.eval_limit,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            dtype="fp32",
        )
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _print_summary(report, args.out)
        return 0 if report["checksum_problems"] == 0 else 1

    report = train_math16_weights(
        config_name=args.config,
        out_dir=args.out,
        mode=args.mode,
        optimizer_name=args.optimizer,
        prompt_style_version=args.prompt_version,
        prompt_token_dropout=args.prompt_dropout,
        delete_prob=args.delete_prob,
        bpe_split_prob=args.bpe_split_prob,
        swap_prob=args.swap_prob,
        insert_max=args.insert_max,
        clean_view_prob=args.clean_view_prob,
        aux_family_weight=args.aux_family_weight,
        aux_arity_weight=args.aux_arity_weight,
        consistency_weight=args.consistency_weight,
        label_smoothing=args.label_smoothing,
        z_loss_coef=args.z_loss,
        sign_slot_weight=args.sign_slot_weight,
        ema_decay=args.ema_decay,
        distill_from=args.distill_from,
        distill_weight=args.distill_weight,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        train_per_family=args.train_per_family,
        eval_numbers_per_family=args.eval_per_family,
        eval_phrasings_per_family=args.eval_per_family,
        eval_limit=args.eval_limit,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        dtype=args.dtype,
        num_threads=args.threads,
        log_every=args.log_every,
    )
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report, args.out)

    if args.install_cache:
        cache_root = args.cache_dir or default_cache_dir()
        dst = cache_root / DEFAULT_NATIVE_PRESET
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        for fname in (
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "training_card.json",
            "CHECKSUMS.sha256",
        ):
            src = args.out / fname
            if src.is_file():
                shutil.copy2(src, dst / fname)
        print(f"  installed local cache -> {dst}")

    return 0 if report["checksum_problems"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
