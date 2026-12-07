"""Single-command CLI for ULTRON's pretrained multi-mirror loader & 16-topic Math solver.

    python3 tools/ask_ultron.py --list-models
    python3 tools/ask_ultron.py --download qwen2.5-math-1.5b
    python3 tools/ask_ultron.py --ask "A train travels 270 km in 3 hours. What is its average speed?"
    python3 tools/ask_ultron.py --ask "Prove ..." --model qwen2.5-math-1.5b --auto-download
    python3 tools/ask_ultron.py --ask "Explain TCP" --ollama qwen3:1.7b
    python3 tools/ask_ultron.py --mirror-pack /path/to/hf-model --out /path/to/release-assets
    python3 tools/ask_ultron.py --eval --out /tmp/ultron-reg-math16
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.math_word_problems import (  # noqa: E402
    MATH_TOPICS,
    SCIENCE_TOPICS,
    TECH_TOPICS,
    MathWordProblemEngine,
    evaluate_math16_suite,
)
from ultron_core.pretrained import (  # noqa: E402
    DEFAULT_GITHUB_REPO,
    DEFAULT_MIRROR_ORDER,
    DEFAULT_PRESET,
    DEFAULT_SPLIT_BYTES,
    NativePretrainedBackend,
    OllamaClient,
    PretrainedError,
    default_cache_dir,
    ensure_weights,
    list_presets,
    load_hf_tokenizer,
    load_into_ultron_lm,
    load_native_pretrained,
    pack_for_mirror,
    read_prompt_style,
    reassemble_split_files,
    verify_checksums,
)

_DTYPE_MAP = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def _run_loader_roundtrip_check() -> dict[str, Any]:
    """Verify exact KV-cached forward parity & split/checksum mirror round-trip on qwen2/qwen3/llama."""
    results: dict[str, dict[str, Any]] = {}
    for model_type, tied, sharded in (
        ("qwen2", True, False),
        ("qwen3", False, True),
        ("llama", True, False),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "src"
            pack_dir = Path(tmp) / "pack"
            mdir.mkdir()
            gen = torch.Generator().manual_seed(42)
            vocab, hidden, layers, heads, kv_heads, inter = 64, 32, 2, 4, 2, 64
            head_dim = 12 if model_type == "qwen3" else hidden // heads
            cfg = {
                "model_type": model_type,
                "vocab_size": vocab,
                "hidden_size": hidden,
                "num_hidden_layers": layers,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "intermediate_size": inter,
                "max_position_embeddings": 32,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1_000_000.0 if model_type != "llama" else 10_000.0,
                "tie_word_embeddings": tied,
                "eos_token_id": [0],
            }
            (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            tensors: dict[str, torch.Tensor] = {
                "model.embed_tokens.weight": torch.randn((vocab, hidden), generator=gen) * 0.05,
                "model.norm.weight": torch.ones(hidden),
            }
            if not tied:
                tensors["lm_head.weight"] = torch.randn((vocab, hidden), generator=gen) * 0.05
            for i in range(layers):
                p = f"model.layers.{i}"
                tensors[f"{p}.input_layernorm.weight"] = torch.ones(hidden)
                tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(hidden)
                tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn((heads * head_dim, hidden), generator=gen) * 0.05
                tensors[f"{p}.self_attn.k_proj.weight"] = torch.randn((kv_heads * head_dim, hidden), generator=gen) * 0.05
                tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn((kv_heads * head_dim, hidden), generator=gen) * 0.05
                tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn((hidden, heads * head_dim), generator=gen) * 0.05
                if model_type == "qwen2":
                    tensors[f"{p}.self_attn.q_proj.bias"] = torch.randn(heads * head_dim, generator=gen) * 0.05
                    tensors[f"{p}.self_attn.k_proj.bias"] = torch.randn(kv_heads * head_dim, generator=gen) * 0.05
                    tensors[f"{p}.self_attn.v_proj.bias"] = torch.randn(kv_heads * head_dim, generator=gen) * 0.05
                if model_type == "qwen3":
                    tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones(head_dim)
                    tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones(head_dim)
                tensors[f"{p}.mlp.gate_proj.weight"] = torch.randn((inter, hidden), generator=gen) * 0.05
                tensors[f"{p}.mlp.up_proj.weight"] = torch.randn((inter, hidden), generator=gen) * 0.05
                tensors[f"{p}.mlp.down_proj.weight"] = torch.randn((hidden, inter), generator=gen) * 0.05

            if sharded:
                keys = sorted(tensors)
                mid = len(keys) // 2
                s1 = {k: tensors[k] for k in keys[:mid]}
                s2 = {k: tensors[k] for k in keys[mid:]}
                save_file(s1, str(mdir / "model-00001-of-00002.safetensors"))
                save_file(s2, str(mdir / "model-00002-of-00002.safetensors"))
                wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
                wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
                (mdir / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": wmap}), encoding="utf-8",
                )
            else:
                save_file(tensors, str(mdir / "model.safetensors"))

            # Test mirror packing (split under tiny cap) -> checksum verify -> reassemble
            pack_for_mirror(mdir, pack_dir, max_asset_bytes=16384)
            checksum_problems = verify_checksums(pack_dir)
            reassemble_split_files(pack_dir, remove_parts=True)

            model = load_native_pretrained(pack_dir, dtype=torch.float32)
            ids = torch.tensor([[1, 4, 9, 16, 25]], dtype=torch.long)
            with torch.no_grad():
                full = model(ids)
                caches = model.allocate_caches(batch_size=1, max_length=16)
                t0 = model(ids[:, :3], caches=caches)[:, -1:, :]
                t1 = model(ids[:, 3:4], caches=caches)
                t2 = model(ids[:, 4:5], caches=caches)
                cached = torch.cat([t0, t1, t2], dim=1)
            cache_diff = float((full[:, 2:, :] - cached).abs().max().item())

            ultron_diff: float | None = None
            if model_type == "llama":
                ultron = load_into_ultron_lm(pack_dir)
                with torch.no_grad():
                    u_out = ultron(ids)
                    if isinstance(u_out, tuple):
                        u_out = u_out[0]
                    ultron_diff = float((full - u_out).abs().max().item())

            passed = (
                not checksum_problems
                and cache_diff < 1e-5
                and (ultron_diff is None or ultron_diff < 1e-5)
            )
            results[model_type] = {
                "passed": passed,
                "sharded": sharded,
                "tied": tied,
                "max_kv_cache_diff": cache_diff,
                "max_ultron_lm_diff": ultron_diff,
                "checksum_problems": len(checksum_problems),
            }

    all_passed = all(r["passed"] for r in results.values())
    return {
        "architectures_verified": sum(1 for r in results.values() if r["passed"]),
        "architectures_total": len(results),
        "all_passed": 1 if all_passed else 0,
        "details": results,
    }


def _print_models() -> None:
    cache = default_cache_dir()
    print(f"ULTRON Pretrained Model Catalog (default: {DEFAULT_PRESET}, cache: {cache})")
    print(f"Domains indexed: {len(MATH_TOPICS)} Mathematics (exact offline verifier), "
          f"{len(SCIENCE_TOPICS)} Science, {len(TECH_TOPICS)} Technology\n")
    for p in list_presets():
        cached = (cache / p.name / "config.json").is_file()
        tag = " [CACHED]" if cached else ""
        size_label = f"{p.params_billions * 1000:.1f}M" if p.params_billions < 0.05 else f"{p.params_billions:.2f}B"
        bf16_label = f"~{p.approx_bf16_gb * 1000:.1f} MB" if p.approx_bf16_gb < 0.05 else f"~{p.approx_bf16_gb} GB"
        q4_label = f"~{p.approx_q4_gb * 1000:.1f} MB" if p.approx_q4_gb < 0.05 else f"~{p.approx_q4_gb} GB"
        print(f"  {p.name:<20} {p.display_name} ({size_label}, {p.license}){tag}")
        print(f"    domains : {p.domains} | bf16 {bf16_label} | Q4 {q4_label} | ctx {p.context_length}")
        print(f"    scores  : {p.math_benchmark_note}")
        print(f"    ollama  : {p.ollama_tag if p.ollama_tag.startswith('(') else 'ollama run ' + p.ollama_tag}")
        for m in p.mirrors:
            print(f"    mirror  : [{m.kind:<14}] {m.url}")
        print()


def _load_backend(args: argparse.Namespace) -> Any:
    if args.ollama:
        return OllamaClient(args.ollama, base_url=args.ollama_url)
    if args.model:
        mirrors = tuple(x.strip() for x in args.mirrors.split(",") if x.strip())
        cache = args.cache_dir or default_cache_dir()
        candidate = Path(args.model).expanduser()
        if not candidate.is_dir() and not args.auto_download and not (cache / args.model / "config.json").is_file():
            raise PretrainedError(
                f"model {args.model!r} is not cached at {cache / args.model}. "
                f"Pass --auto-download or run: python3 tools/ask_ultron.py --download {args.model}"
            )
        resolved = ensure_weights(
            args.model,
            cache_dir=cache,
            mirrors=mirrors,
            github_repo=args.github_repo,
        )
        dtype = _DTYPE_MAP[args.dtype]
        model = load_native_pretrained(resolved.path, dtype=dtype, max_context=args.max_context)
        tokenizer = load_hf_tokenizer(resolved.path)
        prompt_style = read_prompt_style(resolved.path)
        return NativePretrainedBackend(
            f"{resolved.preset} ({resolved.source_mirror})",
            model,
            tokenizer,
            prompt_style=prompt_style,
        )
    return None


def _print_solution(sol: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(sol.to_dict(), indent=2))
        return
    badge = "VERIFIED EXACT" if sol.verified else (f"MODEL ({sol.model_used})" if sol.solved else "NEEDS WEIGHTS")
    print(f"[{sol.domain}/{sol.topic}] ({badge})")
    if sol.answer is not None:
        print(f"Answer: {sol.answer}")
    for step in sol.steps:
        print(f"  - {step}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list-models", action="store_true", help="list presets and download mirrors")
    parser.add_argument("--download", default=None, metavar="PRESET", help="download & cache weights with mirror failover")
    parser.add_argument("--mirrors", default=",".join(DEFAULT_MIRROR_ORDER))
    parser.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--mirror-pack", type=Path, default=None, help="pack & split a local HF dir for GitHub Releases")
    parser.add_argument("--split-bytes", type=int, default=DEFAULT_SPLIT_BYTES)
    parser.add_argument("--ask", default=None, help="solve one Math/Science/Tech word problem")
    parser.add_argument("--interactive", action="store_true", help="interactive REPL")
    parser.add_argument("--model", default=None, help="cached preset name or local safetensors dir")
    parser.add_argument("--model-only", action="store_true", help="bypass deterministic solver and query neural weights directly")
    parser.add_argument("--auto-download", action="store_true", help="download --model via mirrors if not cached")
    parser.add_argument("--ollama", default=None, help="local Ollama model tag (e.g. qwen3:1.7b)")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--max-context", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--eval", action="store_true", help="run 48-problem 16-topic Math suite + loader checks")
    parser.add_argument("--out", type=Path, default=Path("/tmp/ultron-reg-math16"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.list_models:
        _print_models()
        return 0

    if args.mirror_pack is not None:
        try:
            files = pack_for_mirror(args.mirror_pack, args.out, max_asset_bytes=args.split_bytes)
        except PretrainedError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"packed {len(files)} file(s) into {args.out}:")
        for f in files:
            print(f"  {f.name} ({f.stat().st_size} bytes)")
        return 0

    if args.download is not None:
        mirrors = tuple(x.strip() for x in args.mirrors.split(",") if x.strip())
        try:
            resolved = ensure_weights(
                args.download,
                cache_dir=args.cache_dir,
                mirrors=mirrors,
                github_repo=args.github_repo,
            )
        except PretrainedError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"READY: {resolved.preset} -> {resolved.path} (source={resolved.source_mirror}, "
              f"files={len(resolved.files)}, verified={resolved.checksums_verified})")
        return 0

    if args.eval:
        engine = MathWordProblemEngine(backend=None)
        math16 = evaluate_math16_suite(engine)
        loader = _run_loader_roundtrip_check()
        metrics = {
            "presets_count": len(list_presets()),
            "mirrors_per_preset": len(DEFAULT_MIRROR_ORDER),
            "math_topics": len(MATH_TOPICS),
            "science_topics": len(SCIENCE_TOPICS),
            "tech_topics": len(TECH_TOPICS),
            "math16": math16,
            "loader_roundtrip": loader,
        }
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(
            f"math16: {math16['correct']}/{math16['total']} ({math16['accuracy']:.4f}, "
            f"{math16['topics_covered']}/{math16['topics_total']} topics exact) | "
            f"loader round-trip: {loader['architectures_verified']}/{loader['architectures_total']} "
            f"(qwen2/qwen3/llama) -> {args.out / 'metrics.json'}"
        )
        return 0 if (math16["accuracy"] == 1.0 and loader["all_passed"] == 1) else 1

    try:
        backend = _load_backend(args)
    except PretrainedError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    engine = MathWordProblemEngine(backend=backend, use_deterministic=not args.model_only)
    if args.ask is not None:
        sol = engine.answer(args.ask, max_new_tokens=args.max_tokens)
        _print_solution(sol, as_json=args.json)
        return 0 if sol.solved else 2

    if args.interactive:
        print("ULTRON Math/STEM Solver (type 'quit' to exit)")
        while True:
            try:
                line = input("ultron> ").strip()
            except EOFError:
                break
            if not line or line.lower() in ("quit", "exit"):
                break
            _print_solution(engine.answer(line, max_new_tokens=args.max_tokens), as_json=args.json)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
