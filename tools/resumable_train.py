"""Auto-resumable ULTRON training and SHA-256-verified checkpoint sync CLI.

Designed for legitimate single-account sessions across interruptible GPU
runtimes (Google Colab, Kaggle, Lightning AI, or rented cloud GPUs):

    # 1. Start or auto-resume v4 Math-16 training synced to Drive and/or HF Hub
    python3 tools/resumable_train.py --v4-recipe --device auto \\
        --checkpoint-dir /tmp/ultron-ckpt \\
        --sync-dir /content/drive/MyDrive/ULTRON/resumable \\
        --hf-repo owner/ultron-checkpoints \\
        --save-every-steps 100 --save-every-seconds 900 \\
        --max-session-seconds 10800 --out /tmp/ultron-math16-native

    # 2. Standalone checkpoint sync (pull / push / status / verify)
    python3 tools/resumable_train.py --sync-only pull \\
        --checkpoint-dir /tmp/ultron-ckpt --hf-repo owner/ultron-checkpoints

    # 3. Verify bit-for-bit interrupt -> push -> wipe -> pull -> resume equivalence
    python3 tools/resumable_train.py --verify-equivalence \\
        --config loop --optimizer muon --steps 6 --split-step 3 \\
        --batch-size 4 --train-per-family 2 --out /tmp/ultron-resume-eq

Tokens are read strictly from environment variables (HF_TOKEN,
HUGGINGFACE_TOKEN, or HUGGINGFACE_HUB_TOKEN) or the active notebook's secret
store and are never printed, written to disk, or accepted via CLI flags.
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

from ultron_core.checkpoint_sync import (  # noqa: E402
    CheckpointSyncBackend,
    CheckpointSyncManager,
    HuggingFaceSyncBackend,
    LocalDirSyncBackend,
    check_resume_equivalence,
    detect_runtime_environment,
    read_latest_pointer,
    verify_snapshot_dir,
)
from ultron_core.math16_weights import WEIGHT_CONFIGS, train_math16_weights  # noqa: E402
from ultron_core.pretrained import DEFAULT_NATIVE_PRESET, default_cache_dir  # noqa: E402

_V4_RECIPE_DEFAULTS = {
    "config": "loop",
    "mode": "slot",
    "optimizer": "muon",
    "prompt_version": 2,
    "steps": 1200,
    "max_new_tokens": 48,
    "train_per_family": 140,
    "prompt_dropout": 0.20,
    "delete_prob": 0.12,
    "bpe_split_prob": 0.16,
    "swap_prob": 0.04,
    "insert_max": 1,
    "clean_view_prob": 0.30,
    "aux_family_weight": 0.22,
    "aux_arity_weight": 0.08,
    "consistency_weight": 0.12,
    "z_loss": 1e-4,
    "sign_slot_weight": 2.0,
    "ema_decay": 0.0,
    "dtype": "int8",
}

_EXPORT_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "training_card.json",
    "CHECKSUMS.sha256",
)


def _build_backends(args: argparse.Namespace) -> tuple[list[CheckpointSyncBackend], HuggingFaceSyncBackend | None]:
    backends: list[CheckpointSyncBackend] = []
    hf_backend: HuggingFaceSyncBackend | None = None
    if args.sync_dir is not None:
        backends.append(LocalDirSyncBackend(args.sync_dir, keep_last=args.keep_checkpoints))
    if args.hf_repo:
        hf_backend = HuggingFaceSyncBackend(
            repo_id=args.hf_repo,
            prefix=args.hf_prefix,
            revision=args.hf_revision,
            private=not args.hf_public,
            log=print,
        )
        backends.append(hf_backend)
    return backends, hf_backend


def _install_local_cache(out_dir: Path, cache_dir: Path | None) -> Path:
    cache_root = cache_dir or default_cache_dir()
    dst = cache_root / DEFAULT_NATIVE_PRESET
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for fname in _EXPORT_FILES:
        src = out_dir / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)
    return dst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])

    # Mode switches
    parser.add_argument(
        "--sync-only",
        choices=("pull", "push", "status", "verify"),
        default=None,
        help="run standalone checkpoint sync or integrity verification without training",
    )
    parser.add_argument(
        "--verify-equivalence",
        action="store_true",
        help="run uninterrupted vs interrupt->push->wipe->pull->resume exact-match proof",
    )
    parser.add_argument("--split-step", type=int, default=3, help="interrupt step for --verify-equivalence")
    parser.add_argument(
        "--v4-recipe",
        action="store_true",
        help="apply the sharp v4 loop/Muon/int8 defaults unless overridden explicitly",
    )

    # Checkpoint & sync locations (single-account)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/tmp/ultron-resumable-ckpt"))
    parser.add_argument("--sync-dir", type=Path, default=None, help="persistent folder (e.g. mounted Google Drive)")
    parser.add_argument("--hf-repo", type=str, default=None, help="Hugging Face Hub repo '<owner>/<name>'")
    parser.add_argument("--hf-prefix", type=str, default="checkpoints/math16", help="subfolder inside HF repo")
    parser.add_argument("--hf-revision", type=str, default="main")
    parser.add_argument("--hf-public", action="store_true", help="create public HF repo (default: private)")
    parser.add_argument("--publish-final-hf", action="store_true", help="upload final exported safetensors to HF repo root")
    parser.add_argument("--force-sync", action="store_true", help="override monotonic step guard on --sync-only push/pull")
    parser.add_argument("--no-resume", action="store_true", help="ignore prior checkpoints and start at step 1")
    parser.add_argument("--run-id", type=str, default="math16-v4")
    parser.add_argument("--keep-checkpoints", type=int, default=2)

    # Periodic save & session time budget
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--save-every-seconds", type=float, default=900.0)
    parser.add_argument("--max-session-steps", type=int, default=None)
    parser.add_argument("--max-session-seconds", type=float, default=None)

    # Training arguments
    parser.add_argument("--config", choices=tuple(WEIGHT_CONFIGS), default=None)
    parser.add_argument("--mode", choices=("slot", "raw"), default=None)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default=None)
    parser.add_argument("--prompt-version", type=int, choices=(1, 2), default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16", "int8"), default=None)
    parser.add_argument("--device", type=str, default="auto", help="'auto' (CUDA if available), 'cpu', or 'cuda'")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-family", type=int, default=None)
    parser.add_argument("--eval-per-family", type=int, default=4)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--prompt-dropout", type=float, default=None)
    parser.add_argument("--delete-prob", type=float, default=None)
    parser.add_argument("--bpe-split-prob", type=float, default=None)
    parser.add_argument("--swap-prob", type=float, default=None)
    parser.add_argument("--insert-max", type=int, default=None)
    parser.add_argument("--clean-view-prob", type=float, default=None)
    parser.add_argument("--aux-family-weight", type=float, default=None)
    parser.add_argument("--aux-arity-weight", type=float, default=None)
    parser.add_argument("--consistency-weight", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--z-loss", type=float, default=None)
    parser.add_argument("--sign-slot-weight", type=float, default=None)
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("/tmp/ultron-math16-native"))
    parser.add_argument("--install-cache", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None)

    args = parser.parse_args(argv)

    def _pick(field: str, plain_default):  # noqa: ANN001, ANN202
        val = getattr(args, field)
        if val is not None:
            return val
        if args.v4_recipe and field in _V4_RECIPE_DEFAULTS:
            return _V4_RECIPE_DEFAULTS[field]
        return plain_default

    backends, hf_backend = _build_backends(args)
    manager = CheckpointSyncManager(
        args.checkpoint_dir,
        backends=backends,
        save_every_steps=args.save_every_steps,
        save_every_seconds=args.save_every_seconds,
        log=print,
    )

    if args.sync_only is not None:
        if args.sync_only == "verify":
            ptr = read_latest_pointer(args.checkpoint_dir)
            if ptr is None:
                print(f"ERROR: no valid latest.json in {args.checkpoint_dir}")
                return 1
            problems = verify_snapshot_dir(args.checkpoint_dir / ptr["snapshot"])
            if problems:
                print("VERIFY FAILED:", "; ".join(problems))
                return 1
            print(f"VERIFY OK: {ptr['snapshot']} (step {ptr['step']}) in {args.checkpoint_dir}")
            return 0
        if args.sync_only == "status":
            print(json.dumps(manager.status(), indent=2))
            return 0
        if args.sync_only == "pull":
            res = manager.pull_latest(force=args.force_sync)
            print(json.dumps(res.to_dict(), indent=2))
            return 0 if res.action in ("pulled", "up_to_date") else 1
        if args.sync_only == "push":
            results = manager.push_latest(force=args.force_sync)
            print(json.dumps([r.to_dict() for r in results], indent=2))
            return 0 if results and all(r.action in ("pushed", "up_to_date") for r in results) else 1

    args.out.mkdir(parents=True, exist_ok=True)

    if args.verify_equivalence:
        report = check_resume_equivalence(
            work_dir=args.out / "_equiv_work",
            config_name=_pick("config", "loop"),
            optimizer_name=_pick("optimizer", "muon"),
            prompt_style_version=_pick("prompt_version", 2),
            total_steps=_pick("steps", 6),
            split_step=args.split_step,
            batch_size=args.batch_size or 4,
            train_per_family=_pick("train_per_family", 2),
            seed=args.seed,
            dtype=_pick("dtype", "int8"),
            aux_family_weight=_pick("aux_family_weight", 0.22),
            aux_arity_weight=_pick("aux_arity_weight", 0.08),
            consistency_weight=_pick("consistency_weight", 0.12),
            z_loss_coef=_pick("z_loss", 1e-4),
            sign_slot_weight=_pick("sign_slot_weight", 2.0),
            delete_prob=_pick("delete_prob", 0.12),
            bpe_split_prob=_pick("bpe_split_prob", 0.16),
            swap_prob=_pick("swap_prob", 0.04),
            insert_max=_pick("insert_max", 1),
            ema_decay=_pick("ema_decay", 0.0),
            num_threads=args.threads,
        )
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"RESUME EQUIVALENCE ({report['config_name']}/{report['optimizer']} "
            f"0->{report['split_step']}->{report['total_steps']}): "
            f"pulled_step={report['pulled_step']} max_weight_diff={report['max_weight_diff']:.2e} "
            f"max_loss_diff={report['max_loss_diff']:.2e} checksum_problems={report['checksum_problems']} "
            f"exact_match={report['exact_match']}"
        )
        return 0 if report["exact_match"] else 1

    env_info = detect_runtime_environment()
    print(
        f"ULTRON resumable session: platform={env_info['platform']} "
        f"cuda={env_info['cuda_available']} device={args.device} "
        f"backends={[b.name for b in backends] or ['local_only']}"
    )
    manager.install_stop_signal_handlers()

    report = train_math16_weights(
        config_name=_pick("config", "loop"),
        out_dir=args.out,
        mode=_pick("mode", "slot"),
        optimizer_name=_pick("optimizer", None),
        prompt_style_version=_pick("prompt_version", 2),
        steps=_pick("steps", None),
        batch_size=args.batch_size,
        lr=args.lr,
        prompt_token_dropout=_pick("prompt_dropout", 0.18),
        delete_prob=_pick("delete_prob", 0.0),
        bpe_split_prob=_pick("bpe_split_prob", 0.0),
        swap_prob=_pick("swap_prob", 0.0),
        insert_max=_pick("insert_max", 0),
        clean_view_prob=_pick("clean_view_prob", 0.25),
        aux_family_weight=_pick("aux_family_weight", 0.0),
        aux_arity_weight=_pick("aux_arity_weight", 0.0),
        consistency_weight=_pick("consistency_weight", 0.0),
        label_smoothing=args.label_smoothing,
        z_loss_coef=_pick("z_loss", 0.0),
        sign_slot_weight=_pick("sign_slot_weight", 1.0),
        ema_decay=_pick("ema_decay", 0.0),
        train_per_family=_pick("train_per_family", 120),
        eval_numbers_per_family=args.eval_per_family,
        eval_phrasings_per_family=args.eval_per_family,
        eval_limit=args.eval_limit,
        max_new_tokens=_pick("max_new_tokens", 48),
        seed=args.seed,
        dtype=_pick("dtype", "int8"),
        device=args.device,
        num_threads=args.threads,
        log_every=args.log_every,
        checkpoint_dir=args.checkpoint_dir,
        resume=not args.no_resume,
        save_every_steps=args.save_every_steps,
        save_every_seconds=args.save_every_seconds,
        max_session_steps=args.max_session_steps,
        max_session_seconds=args.max_session_seconds,
        keep_checkpoints=args.keep_checkpoints,
        sync_manager=manager,
        run_id=args.run_id,
        skip_eval=args.skip_eval,
    )
    report["sync_events"] = list(manager.events)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if report.get("paused"):
        print(
            f"PAUSED cleanly at step {report['completed_step']}/{report['steps']} "
            f"(resumed from {report['resumed_from_step']}, loss={report['final_loss']:.4f}). "
            "Re-run the exact same command in your next session to continue."
        )
        return 0

    print(
        f"COMPLETED step {report['completed_step']}/{report['steps']} "
        f"(resumed from {report['resumed_from_step']}, {report['weight_bytes'] / 1e6:.2f} MB "
        f"{report['export_dtype']}, loss={report['final_loss']:.4f}, "
        f"checksum_problems={report['checksum_problems']})"
    )

    if args.install_cache:
        dst = _install_local_cache(args.out, args.cache_dir)
        print(f"  installed local cache -> {dst}")

    if args.publish_final_hf and hf_backend is not None:
        pub = hf_backend.push_export_dir(
            args.out,
            remote_subdir="",
            commit_message=f"Publish ULTRON {report['config_name']} weights (step {report['completed_step']})",
        )
        print(f"  HF final export: {pub.action} ({pub.files_transferred} files, {pub.bytes_transferred:,} B)")

    return 0 if report.get("checksum_problems", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
