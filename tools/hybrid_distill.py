"""ULTRON Hybrid Verified-Distillation & Dual-GPU Auto-Resumable Studio CLI.

Combines pretrained open-weight math/STEM reasoning (Qwen2.5-Math / Qwen3) with
100% from-scratch looped-Muon ULTRON student weights (3M / 15M / 33M / 62M):

    # Inspect scaled looped student presets (zero RAM meta-device counts)
    python3 tools/hybrid_distill.py --list-configs

    # Stage 1: Harvest SymPy/AST-verified TIR traces (built-in + optional GSM8K/HF + teacher best-of-N)
    python3 tools/hybrid_distill.py --stage harvest \\
        --math16-per-family 400 --hf-dataset openai/gsm8k --hf-dataset-config main \\
        --max-external 1000 --teacher-model Qwen/Qwen2.5-Math-1.5B-Instruct \\
        --best-of-n 4 --traces /tmp/ultron-traces.jsonl

    # Stage 1b (optional): QLoRA fine-tune the teacher on verified TIR traces
    python3 tools/hybrid_distill.py --stage finetune-teacher \\
        --teacher-model Qwen/Qwen2.5-Math-1.5B-Instruct \\
        --traces /tmp/ultron-traces.jsonl --max-steps 250 --out /tmp/ultron-teacher-lora

    # Stage 2: Train ULTRON's own looped-Muon student on 1 or 2 GPUs (dual-T4 DDP!) with auto-resume sync
    torchrun --nproc_per_node=2 tools/hybrid_distill.py --stage train-student \\
        --config student-15m --traces /tmp/ultron-traces.jsonl --steps 5000 \\
        --dtype int8 --checkpoint-dir /tmp/ckpt --hf-repo owner/ultron-checkpoints \\
        --save-every-steps 100 --save-every-seconds 900 --out /tmp/ultron-student-15m

    # Stage 3: Ask via the 3-tier HybridMathCascade (exact SymPy -> student TIR -> teacher best-of-N)
    python3 tools/hybrid_distill.py --stage ask \\
        --student-dir /tmp/ultron-student-15m --question "A train goes 270 km in 3 hours. Speed?"

    # Fast deterministic end-to-end verification benchmark
    python3 tools/hybrid_distill.py --stage bench --out /tmp/ultron-hybrid-bench
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.checkpoint_sync import (  # noqa: E402
    CheckpointSyncBackend,
    CheckpointSyncManager,
    HuggingFaceSyncBackend,
    LocalDirSyncBackend,
)
from ultron_core.hybrid_distill import (  # noqa: E402
    SCALED_STUDENT_CONFIGS,
    HybridMathCascade,
    count_scaled_student_params,
    finetune_teacher_lora,
    harvest_verified_traces,
    run_hybrid_pipeline_benchmark,
    train_student_from_traces,
)


class _TransformersSamplingBackend:
    """Lazy wrapper around Hugging Face ``transformers`` for GPU teacher sampling."""

    def __init__(self, model_id: str, *, adapter_dir: str | None = None, temperature: float = 0.6) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self.name = f"{model_id}+lora" if adapter_dir else model_id
        self.temperature = float(temperature)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dt if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if adapter_dir:
            from peft import PeftModel  # type: ignore

            model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        self.model = model
        self.device = next(model.parameters()).device

    def generate_text(self, prompt: str, *, max_new_tokens: int = 192) -> str:
        import torch

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = prompt
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        with torch.no_grad():
            do_sample = self.temperature > 0.0
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "pad_token_id": self.tokenizer.pad_token_id,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = self.temperature
                gen_kwargs["top_p"] = 0.92
            out = self.model.generate(**enc, **gen_kwargs)
        new_tokens = out[0][enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _load_external_problems(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for jp in args.external_jsonl or []:
        path = Path(jp)
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                s = line.strip()
                if s:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        obj.setdefault("source", path.stem)
                        rows.append(obj)
    if args.hf_dataset:
        from datasets import load_dataset  # type: ignore

        ds_args = [args.hf_dataset]
        if args.hf_dataset_config:
            ds_args.append(args.hf_dataset_config)
        ds = load_dataset(*ds_args, split=args.hf_dataset_split)
        for i, item in enumerate(ds):
            if args.max_external and i >= args.max_external:
                break
            d = dict(item)
            d.setdefault("source", args.hf_dataset.split("/")[-1].lower())
            rows.append(d)
    if args.max_external and len(rows) > args.max_external:
        rows = rows[: args.max_external]
    return rows


def _build_sync(args: argparse.Namespace) -> tuple[CheckpointSyncManager, HuggingFaceSyncBackend | None]:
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
    mgr = CheckpointSyncManager(
        args.checkpoint_dir,
        backends=backends,
        save_every_steps=args.save_every_steps,
        save_every_seconds=args.save_every_seconds,
        log=print,
    )
    return mgr, hf_backend


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list-configs", action="store_true", help="print exact parameter counts for scaled student presets")
    parser.add_argument(
        "--stage",
        choices=("harvest", "finetune-teacher", "train-student", "ask", "bench"),
        default="bench",
    )

    # Trace harvest options
    parser.add_argument("--traces", type=Path, action="append", default=None, help="JSONL trace path (repeatable)")
    parser.add_argument("--no-math16", action="store_true")
    parser.add_argument("--math16-per-family", type=int, default=300)
    parser.add_argument("--external-jsonl", type=Path, action="append", default=None)
    parser.add_argument("--hf-dataset", type=str, default=None, help="e.g. openai/gsm8k or AI-MO/NuminaMath-CoT")
    parser.add_argument("--hf-dataset-config", type=str, default=None, help="e.g. main (for openai/gsm8k)")
    parser.add_argument("--hf-dataset-split", type=str, default="train")
    parser.add_argument("--max-external", type=int, default=500)
    parser.add_argument("--teacher-model", type=str, default=None, help="e.g. Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--teacher-adapter", type=str, default=None, help="optional LoRA adapter directory")
    parser.add_argument("--best-of-n", type=int, default=4)
    parser.add_argument("--teacher-temp", type=float, default=0.6)

    # Teacher QLoRA options
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-4bit", action="store_true")

    # Scaled student training + auto-resumable sync options
    parser.add_argument("--config", choices=tuple(SCALED_STUDENT_CONFIGS), default="student-15m")
    parser.add_argument("--optimizer", choices=("muon", "adamw"), default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dtype", choices=("int8", "bf16", "fp16", "fp32"), default="int8")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", choices=("auto", "off", "fp16", "bf16"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--threads", type=int, default=None)

    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/tmp/ultron-hybrid-ckpt"))
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--hf-prefix", type=str, default="checkpoints/hybrid-student")
    parser.add_argument("--hf-revision", type=str, default="main")
    parser.add_argument("--hf-public", action="store_true")
    parser.add_argument("--publish-final-hf", action="store_true")
    parser.add_argument("--publish-subdir", type=str, default="")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--run-id", type=str, default="hybrid-student")
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--save-every-seconds", type=float, default=900.0)
    parser.add_argument("--max-session-steps", type=int, default=None)
    parser.add_argument("--max-session-seconds", type=float, default=None)
    parser.add_argument("--keep-checkpoints", type=int, default=2)

    # Stage 3 ask options
    parser.add_argument("--student-dir", type=Path, default=None)
    parser.add_argument("--question", type=str, default=None)

    parser.add_argument("--out", type=Path, default=Path("/tmp/ultron-hybrid-out"))
    args = parser.parse_args(argv)

    if args.list_configs:
        print(f"{'NAME':<15} {'UNIQUE':>11} {'EFFECTIVE':>12} {'~INT8 MB':>9} {'B/EFF':>6}  NOTES")
        for name, cfg in SCALED_STUDENT_CONFIGS.items():
            c = count_scaled_student_params(cfg)
            print(
                f"{name:<15} {c['unique_params']:>11,} {c['effective_params']:>12,} "
                f"{c['estimated_int8_mb']:>9.2f} {c['estimated_bits_per_eff_param']:>6.2f}  {cfg.description}"
            )
        return 0

    is_main = int(os.environ.get("RANK", "0")) == 0
    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)

    if args.stage == "bench":
        metrics = run_hybrid_pipeline_benchmark(args.out / "_work")
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(
            f"HYBRID BENCH OK: traces={metrics['traces_total_kept']} "
            f"(verified_rate={metrics['verified_trace_rate']:.4f}) | "
            f"resume_w_diff={metrics['resume_max_weight_diff']:.2e} | "
            f"cascade={metrics['cascade_checks_passed']}/{metrics['cascade_checks_total']} | "
            f"62m_unique={metrics['student_62m_unique_params']:,} | "
            f"checksum_problems={metrics['checksum_problems']}"
        )
        return 0 if (
            metrics["verified_trace_rate"] == 1.0
            and metrics["resume_max_weight_diff"] == 0.0
            and metrics["cascade_routing_accuracy"] == 1.0
            and metrics["checksum_problems"] == 0
        ) else 1

    if args.stage == "harvest":
        out_jsonl = (args.traces[0] if args.traces else args.out / "verified_traces.jsonl")
        ext_rows = _load_external_problems(args)
        teacher = (
            _TransformersSamplingBackend(
                args.teacher_model, adapter_dir=args.teacher_adapter, temperature=args.teacher_temp
            )
            if (args.teacher_model and ext_rows)
            else None
        )
        summary = harvest_verified_traces(
            out_jsonl,
            include_math16=not args.no_math16,
            math16_per_family=args.math16_per_family,
            external_problems=ext_rows,
            teacher_backend=teacher,
            best_of_n=args.best_of_n,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.stage == "finetune-teacher":
        if not args.teacher_model:
            print("ERROR: --teacher-model is required for --stage finetune-teacher", file=sys.stderr)
            return 2
        trace_list = args.traces or [args.out / "verified_traces.jsonl"]
        summary = finetune_teacher_lora(
            base_model_id=args.teacher_model,
            trace_paths=trace_list,
            out_dir=args.out,
            max_steps=args.max_steps,
            batch_size=args.batch_size or 2,
            grad_accum=args.grad_accum or 8,
            lr=args.lr or 2e-4,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            load_in_4bit=not args.no_4bit,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
        if args.publish_final_hf and args.hf_repo:
            hf = HuggingFaceSyncBackend(
                args.hf_repo,
                prefix=args.hf_prefix,
                revision=args.hf_revision,
                private=not args.hf_public,
                log=print,
            )
            res = hf.push_export_dir(
                args.out,
                remote_subdir=args.publish_subdir or "teacher-lora",
                commit_message=f"Publish ULTRON teacher LoRA ({args.teacher_model})",
            )
            print("HF adapter publish:", res.to_dict())
        return 0

    if args.stage == "train-student":
        trace_list = args.traces or [args.out / "verified_traces.jsonl"]
        mgr, hf_backend = _build_sync(args)
        if is_main:
            mgr.install_stop_signal_handlers()
        report = train_student_from_traces(
            trace_paths=trace_list,
            out_dir=args.out,
            config_name=args.config,
            optimizer_name=args.optimizer,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            seed=args.seed,
            dtype=args.dtype,
            device=args.device,
            amp=args.amp,
            checkpoint_dir=args.checkpoint_dir,
            resume=not args.no_resume,
            save_every_steps=args.save_every_steps,
            save_every_seconds=args.save_every_seconds,
            max_session_steps=args.max_session_steps,
            max_session_seconds=args.max_session_seconds,
            keep_checkpoints=args.keep_checkpoints,
            sync_manager=mgr if is_main else None,
            run_id=args.run_id,
            log_every=args.log_every,
            num_threads=args.threads,
        )
        if is_main:
            (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            if report.get("paused"):
                print(
                    f"PAUSED {report['config_name']} at step {report['completed_step']}/{report['steps']} "
                    f"(loss={report['final_loss']:.4f}). Re-run in next session to resume seamlessly."
                )
                return 0
            print(
                f"COMPLETED {report['config_name']}: {report['param_count']:,} unique "
                f"({report['effective_param_count']:,} eff), {report['weight_bytes'] / 1e6:.2f} MB "
                f"{report['export_dtype']}, loss {report['initial_loss']:.4f} -> {report['final_loss']:.4f}, "
                f"gpus={report['world_size']}, checksum_problems={report['checksum_problems']}"
            )
            if args.publish_final_hf and hf_backend is not None:
                pub = hf_backend.push_export_dir(
                    args.out,
                    remote_subdir=args.publish_subdir or f"models/{args.config}",
                    commit_message=f"Publish ULTRON {args.config} int8 weights (step {report['completed_step']})",
                )
                print("HF student publish:", pub.to_dict())
        return 0 if report.get("checksum_problems", 0) == 0 else 1

    if args.stage == "ask":
        if not args.question:
            print("ERROR: --question is required for --stage ask", file=sys.stderr)
            return 2
        student_be = None
        if args.student_dir is not None and args.student_dir.is_dir():
            import torch
            from ultron_core.pretrained import NativePretrainedBackend, load_hf_tokenizer, load_native_pretrained

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            s_model = load_native_pretrained(args.student_dir, dtype=torch.float32, device=dev)
            s_tok = load_hf_tokenizer(args.student_dir)
            student_be = NativePretrainedBackend(args.student_dir.name, s_model, s_tok)
        teacher_be = (
            _TransformersSamplingBackend(
                args.teacher_model, adapter_dir=args.teacher_adapter, temperature=args.teacher_temp
            )
            if args.teacher_model
            else None
        )
        cascade = HybridMathCascade(
            student_backend=student_be,
            teacher_backend=teacher_be,
            teacher_best_of_n=args.best_of_n,
        )
        res = cascade.answer(args.question)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.solved else 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
