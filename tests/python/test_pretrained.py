"""Tests for multi-mirror pretrained weight loading and native UltronLM HF import."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.pretrained import (  # noqa: E402
    DEFAULT_MIRROR_ORDER,
    DEFAULT_PRESET,
    MODEL_CATALOG,
    PretrainedError,
    ensure_weights,
    format_chat_prompt,
    get_preset,
    inspect_hf_config,
    list_presets,
    load_hf_tokenizer,
    load_into_ultron_lm,
    load_native_pretrained,
    reassemble_split_files,
    split_large_file,
    validate_safe_relpath,
    verify_checksums,
    write_checksums,
)


def _write_minimal_tokenizer(model_dir: Path, vocab_size: int = 256) -> None:
    vocab = {chr(i) if 33 <= i <= 126 else f"<tok_{i}>": i for i in range(vocab_size - 3)}
    vocab["<|endoftext|>"] = vocab_size - 3
    vocab["<|im_start|>"] = vocab_size - 2
    vocab["<|im_end|>"] = vocab_size - 1
    # Ensure space symbol maps cleanly in GPT-2 byte-level encoding (Ġ = U+0120).
    vocab["\u0120"] = 32
    payload = {
        "version": "1.0",
        "added_tokens": [
            {"id": vocab_size - 3, "content": "<|endoftext|>", "special": True},
            {"id": vocab_size - 2, "content": "<|im_start|>", "special": True},
            {"id": vocab_size - 1, "content": "<|im_end|>", "special": True},
        ],
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        },
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(payload), encoding="utf-8")


def _make_synthetic_hf_checkpoint(
    model_dir: Path,
    *,
    model_type: str,
    tied: bool = True,
    sharded: bool = False,
    seed: int = 7,
) -> tuple[dict, dict[str, torch.Tensor]]:
    model_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    vocab_size = 256
    hidden = 32
    num_layers = 2
    num_heads = 4
    num_kv_heads = 2
    head_dim = 12 if model_type == "qwen3" else hidden // num_heads
    inter = 64
    eps = 1e-5 if model_type == "llama" else 1e-6
    rope_theta = 1_000_000.0 if model_type in ("qwen2", "qwen3") else 10_000.0

    config = {
        "architectures": [
            {"qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM", "llama": "LlamaForCausalLM"}[model_type]
        ],
        "model_type": model_type,
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": inter,
        "max_position_embeddings": 64,
        "rms_norm_eps": eps,
        "rope_theta": rope_theta,
        "tie_word_embeddings": tied,
        "eos_token_id": [vocab_size - 3, vocab_size - 1],
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    _write_minimal_tokenizer(model_dir, vocab_size=vocab_size)

    def _randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _randn(vocab_size, hidden),
        "model.norm.weight": torch.ones(hidden, dtype=torch.float32) + _randn(hidden),
    }
    if not tied:
        tensors["lm_head.weight"] = _randn(vocab_size, hidden)

    for layer in range(num_layers):
        p = f"model.layers.{layer}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(hidden) + _randn(hidden)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(hidden) + _randn(hidden)
        tensors[f"{p}.self_attn.q_proj.weight"] = _randn(num_heads * head_dim, hidden)
        tensors[f"{p}.self_attn.k_proj.weight"] = _randn(num_kv_heads * head_dim, hidden)
        tensors[f"{p}.self_attn.v_proj.weight"] = _randn(num_kv_heads * head_dim, hidden)
        tensors[f"{p}.self_attn.o_proj.weight"] = _randn(hidden, num_heads * head_dim)
        if model_type == "qwen2":
            tensors[f"{p}.self_attn.q_proj.bias"] = _randn(num_heads * head_dim)
            tensors[f"{p}.self_attn.k_proj.bias"] = _randn(num_kv_heads * head_dim)
            tensors[f"{p}.self_attn.v_proj.bias"] = _randn(num_kv_heads * head_dim)
        if model_type == "qwen3":
            tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones(head_dim) + _randn(head_dim)
            tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones(head_dim) + _randn(head_dim)
        tensors[f"{p}.mlp.gate_proj.weight"] = _randn(inter, hidden)
        tensors[f"{p}.mlp.up_proj.weight"] = _randn(inter, hidden)
        tensors[f"{p}.mlp.down_proj.weight"] = _randn(hidden, inter)

    if sharded:
        keys = sorted(tensors)
        mid = len(keys) // 2
        part1 = {k: tensors[k] for k in keys[:mid]}
        part2 = {k: tensors[k] for k in keys[mid:]}
        save_file(part1, str(model_dir / "model-00001-of-00002.safetensors"))
        save_file(part2, str(model_dir / "model-00002-of-00002.safetensors"))
        weight_map = {k: "model-00001-of-00002.safetensors" for k in part1}
        weight_map.update({k: "model-00002-of-00002.safetensors" for k in part2})
        index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    else:
        save_file(tensors, str(model_dir / "model.safetensors"))

    return config, tensors


class CatalogAndMirrorTests(unittest.TestCase):
    def test_catalog_contains_math_default_and_multi_mirrors(self) -> None:
        self.assertIn(DEFAULT_PRESET, MODEL_CATALOG)
        preset = get_preset(DEFAULT_PRESET)
        self.assertEqual(preset.license, "Apache-2.0")
        kinds = {m.kind for m in preset.mirrors}
        self.assertTrue({"github_release", "huggingface", "modelscope", "kaggle"}.issubset(kinds))
        self.assertGreaterEqual(len(list_presets()), 5)
        self.assertEqual(DEFAULT_MIRROR_ORDER[0], "github_release")

    def test_split_reassemble_and_checksum_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "model.safetensors"
            payload = bytes(range(256)) * 50  # 12,800 bytes
            src.write_bytes(payload)
            parts = split_large_file(src, max_bytes=5000, remove_source=True)
            self.assertEqual(len(parts), 3)
            self.assertFalse(src.exists())

            write_checksums(root)
            self.assertEqual(verify_checksums(root), [])

            rebuilt = reassemble_split_files(root, remove_parts=True)
            self.assertEqual(rebuilt, [src])
            self.assertEqual(src.read_bytes(), payload)

            # Corrupting a file breaks checksum verification
            write_checksums(root)
            src.write_bytes(b"corrupted")
            problems = verify_checksums(root)
            self.assertTrue(any("mismatch" in p for p in problems))

    def test_validate_safe_relpath_blocks_traversal_and_pickles(self) -> None:
        with self.assertRaises(PretrainedError):
            validate_safe_relpath("../escape.safetensors")
        with self.assertRaises(PretrainedError):
            validate_safe_relpath("/etc/passwd")
        with self.assertRaises(PretrainedError):
            validate_safe_relpath("pytorch_model.bin", reject_pickle=True)
        self.assertEqual(validate_safe_relpath("model.safetensors", reject_pickle=True), "model.safetensors")

    def test_ensure_weights_fails_over_across_mirrors_and_caches_locally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            tried: list[str] = []

            def fake_downloader(mirror, target_dir: Path) -> None:
                tried.append(mirror.kind)
                if mirror.kind in ("github_release", "huggingface"):
                    raise PretrainedError(f"{mirror.kind} blocked by firewall")
                # ModelScope succeeds!
                _make_synthetic_hf_checkpoint(target_dir, model_type="qwen2")
                write_checksums(target_dir)

            resolved = ensure_weights(
                DEFAULT_PRESET,
                cache_dir=cache,
                downloader=fake_downloader,
            )
            self.assertEqual(tried, ["github_release", "huggingface", "modelscope"])
            self.assertEqual(resolved.source_mirror, "modelscope")
            self.assertTrue(resolved.cached_manifest.is_file())

            # Second call hits local_cache with zero network calls!
            tried.clear()
            again = ensure_weights(DEFAULT_PRESET, cache_dir=cache, downloader=fake_downloader)
            self.assertEqual(tried, [])
            self.assertEqual(again.source_mirror, "local_cache")


class NativeSafetensorsLoaderTests(unittest.TestCase):
    def test_qwen2_qwen3_llama_load_and_kv_cache_matches_full_forward(self) -> None:
        for model_type, tied, sharded in (
            ("qwen2", True, False),
            ("qwen3", False, True),
            ("llama", True, False),
        ):
            with self.subTest(model_type=model_type, tied=tied, sharded=sharded):
                with tempfile.TemporaryDirectory() as tmp:
                    mdir = Path(tmp)
                    cfg, _ = _make_synthetic_hf_checkpoint(
                        mdir, model_type=model_type, tied=tied, sharded=sharded,
                    )
                    spec = inspect_hf_config(cfg)
                    self.assertEqual(spec.model_type, model_type)

                    model = load_native_pretrained(mdir, dtype=torch.float32)
                    tokens = torch.tensor([[1, 5, 12, 7, 9, 3]], dtype=torch.long)
                    with torch.no_grad():
                        full_logits = model(tokens)
                        caches = model.allocate_caches(batch_size=1, max_length=32)
                        step_logits = [model(tokens[:, :4], caches=caches)[:, -1:, :]]
                        step_logits.append(model(tokens[:, 4:5], caches=caches))
                        step_logits.append(model(tokens[:, 5:6], caches=caches))
                        cached_tail = torch.cat(step_logits, dim=1)

                    max_diff = (full_logits[:, 3:, :] - cached_tail).abs().max().item()
                    self.assertLess(max_diff, 1e-5, f"{model_type} cache drift {max_diff}")

                    generated = model.generate(tokens[:, :4], max_new_tokens=5, temperature=0.0)
                    self.assertEqual(generated.shape[0], 1)
                    self.assertGreaterEqual(generated.shape[1], 4)
                    self.assertLessEqual(generated.shape[1], 9)

    def test_direct_load_into_ultron_lm_matches_native_logits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            cfg, tensors = _make_synthetic_hf_checkpoint(mdir, model_type="llama", tied=True)
            cfg["rms_norm_eps"] = 1e-6
            (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            native = load_native_pretrained(mdir, dtype=torch.float32)
            ultron = load_into_ultron_lm(mdir)
            ids = torch.tensor([[4, 8, 15, 16, 23]], dtype=torch.long)
            with torch.no_grad():
                ultron_logits = ultron(ids)
                if isinstance(ultron_logits, tuple):
                    ultron_logits = ultron_logits[0]
                diff = (native(ids) - ultron_logits).abs().max().item()
            self.assertLess(diff, 1e-5)

    def test_pure_python_hf_tokenizer_round_trip_and_chat_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            _write_minimal_tokenizer(mdir)
            tok = load_hf_tokenizer(mdir)
            ids = tok.encode("2+3=5")
            self.assertEqual(tok.decode(ids), "2+3=5")
            prompt = format_chat_prompt("What is 2 + 2?", domain="mathematics")
            self.assertIn("<|im_start|>user", prompt)
            self.assertIn("What is 2 + 2?", prompt)


if __name__ == "__main__":
    unittest.main()
