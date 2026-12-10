"""Tests for ULTRON's own from-scratch 16-topic Mathematics neural weights pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.math16_weights import (  # noqa: E402
    MATH16_FAMILIES,
    WEIGHT_CONFIGS,
    bind_number_slots,
    build_math16_splits,
    evaluate_math16_weights,
    evaluate_tir_expr,
    export_ultron_lm_to_hf,
    format_compact_prompt,
    parse_model_response,
    resolve_tir_slots,
    train_math16_hf_tokenizer,
    train_math16_weights,
    verify_disjoint_splits,
)
from ultron_core.math_word_problems import MATH_TOPICS, MathWordProblemEngine  # noqa: E402
from ultron_core.pretrained import (  # noqa: E402
    DEFAULT_NATIVE_PRESET,
    MODEL_CATALOG,
    NativePretrainedBackend,
    load_hf_tokenizer,
    load_into_ultron_lm,
    load_native_pretrained,
    verify_checksums,
)


class Math16CorpusAndTirTests(unittest.TestCase):
    def test_all_16_math_topics_have_at_least_3_families_and_4_templates(self) -> None:
        by_topic: dict[str, list] = {t: [] for t in MATH_TOPICS}
        for fam in MATH16_FAMILIES:
            self.assertIn(fam.topic, by_topic)
            self.assertGreaterEqual(len(fam.train_templates), 3, fam.family_id)
            self.assertGreaterEqual(len(fam.held_out_templates), 1, fam.family_id)
            by_topic[fam.topic].append(fam)
        for topic, fams in by_topic.items():
            self.assertGreaterEqual(len(fams), 3, f"topic {topic} needs >= 3 families")

    def test_splits_are_disjoint_and_100_percent_tir_self_verified(self) -> None:
        splits = build_math16_splits(
            train_per_family=6,
            eval_numbers_per_family=2,
            eval_phrasings_per_family=2,
            seed=11,
        )
        self.assertEqual(len(splits.train), len(MATH16_FAMILIES) * 6)
        self.assertEqual(len(splits.held_out_numbers), len(MATH16_FAMILIES) * 2)
        self.assertEqual(len(splits.held_out_phrasings), len(MATH16_FAMILIES) * 2)
        self.assertEqual(verify_disjoint_splits(splits), [])

        for split_name, rows in (
            ("train", splits.train),
            ("held_out_numbers", splits.held_out_numbers),
            ("held_out_phrasings", splits.held_out_phrasings),
        ):
            for row in rows:
                computed = evaluate_tir_expr(row.tir_expr)
                self.assertEqual(
                    computed,
                    row.answer,
                    f"{split_name}/{row.family_id}: expr={row.tir_expr!r} -> {computed!r} != {row.answer!r}",
                )
                _, slots = bind_number_slots(row.question)
                if row.tir_expr != "-(0) / (2 * 1)":
                    self.assertRegex(
                        row.slot_expr,
                        r"\bv\d+\b",
                        f"{split_name}/{row.family_id} fell back to unslotted expr: {row.slot_expr!r}",
                    )
                resolved = resolve_tir_slots(row.slot_expr, slots)
                self.assertEqual(
                    resolved,
                    row.tir_expr,
                    f"{split_name}/{row.family_id}: slot_expr={row.slot_expr!r} -> {resolved!r} != {row.tir_expr!r}",
                )

    def test_number_slot_binding_preserves_signs_dims_and_subscripts(self) -> None:
        q = "Find det of 2x2 matrix [[3, -12], [0, 9876543]] with x_0 = 2 and K_10."
        slotted, slots = bind_number_slots(q)
        self.assertIn("2x2", slotted)
        self.assertIn("x_0 = v4", slotted)
        self.assertIn("K_v5", slotted)
        self.assertIn("-v1", slotted)
        self.assertEqual(slots["v3"], "9876543")
        self.assertEqual(resolve_tir_slots("det2(v0, -v1, v2, v3)", slots), "det2(3, -12, 0, 9876543)")

    def test_tir_evaluator_handles_exact_math_and_blocks_unsafe_inputs(self) -> None:
        self.assertEqual(evaluate_tir_expr("270 / 3"), "90")
        self.assertEqual(evaluate_tir_expr("mod_inverse(7, (3 - 1) * (11 - 1))"), "3")
        self.assertEqual(evaluate_tir_expr("(2 - (-2)) / 2"), "2")
        self.assertEqual(evaluate_tir_expr("det2(3, 2, 1, 4)"), "10")
        self.assertEqual(evaluate_tir_expr("binomial(8, 3)"), "56")
        self.assertEqual(evaluate_tir_expr("solve_quad(1, -5, 6)"), "2, 3")
        self.assertEqual(evaluate_tir_expr("diff_poly(1, 0, 2, 0, 3)"), "29")
        self.assertEqual(evaluate_tir_expr("int_pow(3, 2, 0, 4)"), "64")
        # Fail-closed safety checks
        for bad in (
            "",
            "__import__('os').system('echo pwn')",
            "open('/etc/passwd').read()",
            "1 / 0",
            "2 ** 50000",
            "().__class__",
            "1 + " * 100 + "1",
            "mod_inverse(2, 4)",
        ):
            self.assertIsNone(evaluate_tir_expr(bad), f"should reject {bad!r}")

    def test_parse_model_response_extracts_topic_expr_and_boxed(self) -> None:
        raw = "topic: topology\nexpr: (2 - (-4)) / 2\n\\boxed{3}"
        parsed = parse_model_response(raw)
        self.assertEqual(parsed["topic"], "topology")
        self.assertEqual(parsed["expr"], "(2 - (-4)) / 2")
        self.assertEqual(parsed["boxed"], "3")
        self.assertEqual(parsed["tir_answer"], "3")


class TokenizerAndTrainingRoundtripTests(unittest.TestCase):
    def test_digit_isolated_hf_tokenizer_lossless_and_keeps_digits_separate(self) -> None:
        corpus = [
            "A train travels 270 km in 3 hours. Find its average speed.",
            "In RSA with p = 13, q = 17, e = 5, find d = 77.",
            "topic: cryptography\nexpr: mod_inverse(5, (13-1)*(17-1))\n\\boxed{77}",
            "Compute 1234 + 5678 = 6912 and 9001 - 1024 = 7977.",
        ] * 8
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            tok_info = train_math16_hf_tokenizer(corpus, vocab_size=360, out_dir=tdir)
            self.assertLessEqual(tok_info["vocab_size"], 360)
            tok = load_hf_tokenizer(tdir)
            samples = [
                format_compact_prompt("A train goes 9876 km in 12 hours."),
                "topic: algebra\nexpr: solve_lin(4, -8, 12)\n\\boxed{5}<|im_end|>",
                "Unicode check: \u03c0 \u2248 3.14159",
            ]
            for s in samples:
                ids = tok.encode(s)
                self.assertEqual(tok.decode(ids, skip_special_tokens=False), s)
            # Single-digit isolation: 4 digits must encode to 4 tokens
            self.assertEqual(len(tok.encode("1234")), 4)
            self.assertEqual(len(tok.encode("90875")), 5)

    def test_smoke_train_export_reload_parity_and_engine_integration(self) -> None:
        self.assertIn("smoke", WEIGHT_CONFIGS)
        self.assertIn(DEFAULT_NATIVE_PRESET, MODEL_CATALOG)
        preset = MODEL_CATALOG[DEFAULT_NATIVE_PRESET]
        self.assertEqual(preset.architecture, "qwen3")
        self.assertIsNotNone(preset.mirror_by_kind("github_release"))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ultron-smoke"
            report = train_math16_weights(
                config_name="smoke",
                out_dir=out_dir,
                steps=8,
                batch_size=8,
                train_per_family=2,
                eval_numbers_per_family=1,
                eval_phrasings_per_family=1,
                eval_limit=8,
                seed=7,
                dtype="fp32",
            )
            self.assertTrue((out_dir / "model.safetensors").is_file())
            self.assertTrue((out_dir / "config.json").is_file())
            self.assertTrue((out_dir / "tokenizer.json").is_file())
            self.assertTrue((out_dir / "CHECKSUMS.sha256").is_file())
            self.assertTrue((out_dir / "training_card.json").is_file())
            self.assertEqual(verify_checksums(out_dir), [])
            self.assertEqual(report["checksum_problems"], 0)
            self.assertLess(report["final_loss"], report["initial_loss"] + 1.0)
            self.assertLess(report["parity"]["max_ultron_vs_native_diff"], 1e-5)

            native = load_native_pretrained(out_dir, dtype=torch.float32)
            ultron = load_into_ultron_lm(out_dir)
            tok = load_hf_tokenizer(out_dir)
            ids = torch.tensor([tok.encode(format_compact_prompt("What is 2 + 2?"))], dtype=torch.long)
            with torch.no_grad():
                u_logits, _ = ultron(ids)
                n_logits = native(ids)
                self.assertLess((u_logits - n_logits).abs().max().item(), 1e-5)

            # Re-export direct helper sanity check
            re_dir = Path(tmp) / "reexport"
            export_ultron_lm_to_hf(ultron, re_dir, eos_token_ids=[1, 3])
            self.assertTrue((re_dir / "model.safetensors").is_file())

            # Engine integration with deterministic bypass (use_deterministic=False)
            backend = NativePretrainedBackend(
                DEFAULT_NATIVE_PRESET,
                native,
                tok,
                prompt_style="compact_chatml",
            )
            engine = MathWordProblemEngine(backend=backend, use_deterministic=False)
            sol = engine.answer("A train travels 100 km in 2 hours.", max_new_tokens=16)
            self.assertEqual(sol.model_used, DEFAULT_NATIVE_PRESET)
            self.assertFalse(sol.verified)

            # Standalone evaluation check
            eval_report = evaluate_math16_weights(
                out_dir,
                eval_numbers_per_family=1,
                eval_phrasings_per_family=1,
                eval_limit=4,
                seed=7,
                max_new_tokens=16,
            )
            self.assertEqual(eval_report["held_out_numbers"]["total"], 4)
            self.assertEqual(eval_report["held_out_phrasings"]["total"], 4)

    def test_engine_evaluates_tir_expr_from_backend_honestly(self) -> None:
        class FakeTirBackend:
            name = "ultron-math16-native"

            def generate_text(self, prompt: str, *, max_new_tokens: int = 128) -> str:
                return "topic: topology\nexpr: (2 - (-6)) / 2\n\\boxed{999}"

        engine = MathWordProblemEngine(backend=FakeTirBackend(), use_deterministic=False)
        sol = engine.answer("Find the genus of a closed orientable manifold with Euler number -6.")
        self.assertTrue(sol.solved)
        self.assertEqual(sol.answer, "4")
        self.assertEqual(sol.method, "pretrained_tir")
        self.assertFalse(sol.verified)  # neural English-to-formula translation stays honestly unverified
        self.assertEqual(sol.topic, "topology")

    def test_engine_fails_closed_on_malformed_slot_tir_expr(self) -> None:
        class BrokenTirBackend:
            name = "ultron-math16-native"

            def generate_text(self, prompt: str, *, max_new_tokens: int = 128) -> str:
                return "topic: geometry\nexpr: v1 * v2) * v2 / 2"

        engine = MathWordProblemEngine(backend=BrokenTirBackend(), use_deterministic=False)
        sol = engine.answer("Find area with bases 10 and 20 and height 5.")
        self.assertFalse(sol.solved)
        self.assertIsNone(sol.answer)
        self.assertEqual(sol.status, "invalid_model_expr")
        self.assertEqual(sol.method, "pretrained_tir_invalid")
        self.assertFalse(sol.verified)


class WeightOptimizationTests(unittest.TestCase):
    def test_int8_per_channel_quantize_roundtrip_and_size_reduction(self) -> None:
        from ultron_core.pretrained import dequantize_state_dict_int8, quantize_state_dict_int8

        torch.manual_seed(0)
        w = torch.randn(64, 128, dtype=torch.float32) * torch.linspace(0.05, 3.0, 64).unsqueeze(1)
        w[7].zero_()  # exact zero row edge case
        norm = torch.ones(128, dtype=torch.float32) * 1.25
        src = {"model.layers.0.mlp.down_proj.weight": w, "model.norm.weight": norm}

        q_state, stats = quantize_state_dict_int8(src)
        self.assertEqual(q_state["model.layers.0.mlp.down_proj.weight"].dtype, torch.int8)
        self.assertIn("model.layers.0.mlp.down_proj.weight.scale", q_state)
        self.assertEqual(q_state["model.norm.weight"].dtype, torch.float32)
        self.assertLess(stats["relative_frobenius_error"], 0.01)
        self.assertGreater(stats["compression_vs_fp32"], 3.5)

        restored = dequantize_state_dict_int8(q_state)
        self.assertNotIn("model.layers.0.mlp.down_proj.weight.scale", restored)
        self.assertTrue(torch.equal(restored["model.layers.0.mlp.down_proj.weight"][7], torch.zeros(128)))
        self.assertTrue(torch.allclose(restored["model.norm.weight"], norm, atol=1e-6))
        rel = (restored["model.layers.0.mlp.down_proj.weight"] - w).norm() / w.norm()
        self.assertLess(float(rel.item()), 0.01)

    def test_apply_layer_sharing_ties_projections_keeps_unique_norms_and_validates(self) -> None:
        from ultron_core.lm import LMConfig, UltronLM
        from ultron_core.math16_weights import apply_layer_sharing
        from ultron_core.muon import split_parameters

        cfg = LMConfig(
            vocab_size=128, hidden_size=32, num_layers=4, num_heads=4, num_kv_heads=2,
            intermediate_size=64, context=64, qk_norm=True, tied_embeddings=True,
        )
        model = UltronLM(cfg)
        info = apply_layer_sharing(model, (0, 1, 0, 1))
        self.assertEqual(info["unique_blocks"], 2)
        self.assertEqual(info["virtual_layers"], 4)
        self.assertLess(info["unique_params"], info["effective_params"])
        self.assertGreater(info["param_reduction_ratio"], 1.5)

        b0, b2 = model.stack.blocks[0], model.stack.blocks[2]
        self.assertEqual(b0.attention.q_proj.weight.data_ptr(), b2.attention.q_proj.weight.data_ptr())
        self.assertEqual(b0.feed_forward.gate_proj.weight.data_ptr(), b2.feed_forward.gate_proj.weight.data_ptr())
        # Per-layer norms remain distinct so each loop pass adapts its residual scale.
        self.assertNotEqual(b0.attention_norm.weight.data_ptr(), b2.attention_norm.weight.data_ptr())
        self.assertNotEqual(b0.attention.q_norm.weight.data_ptr(), b2.attention.q_norm.weight.data_ptr())

        mats, others = split_parameters(model)
        self.assertEqual(len(mats), len({id(p) for p in mats}))
        self.assertEqual(len(mats), 2 * 7)  # 2 unique blocks * (q,k,v,o,gate,up,down)

        with self.assertRaises(ValueError):
            apply_layer_sharing(model, (0, 1, 0))  # wrong length
        with self.assertRaises(ValueError):
            apply_layer_sharing(model, (0, 2, 0, 1))  # forward reference

    def test_structural_and_bpe_augmentation_preserves_slots_and_framing(self) -> None:
        import random
        from ultron_core.math16_weights import augment_slot_prompt_ids, format_slot_prompt_v2

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            q = "A runner travels 180 meters in 4 seconds. Compute average speed."
            p = format_slot_prompt_v2(q)
            self.assertIn("[slots=2]", p)
            tok_info = train_math16_hf_tokenizer([p] * 20, vocab_size=320, out_dir=td)
            tok = load_hf_tokenizer(td)
            p_ids = tok.encode(p)
            protected = set(tok_info["special_ids"].values())
            for sym in ("v0", "v1", "[", "]", "=", "2"):
                protected.update(tok.encode(sym))
            v0_id = tok.encode("v0")[0]
            v1_id = tok.encode("v1")[0]
            rng = random.Random(123)
            for _ in range(15):
                aug = augment_slot_prompt_ids(
                    p_ids,
                    tokenizer=tok,
                    pad_id=tok_info["special_ids"]["<|pad|>"],
                    protected_ids=protected,
                    rng=rng,
                    drop_prob=0.25,
                    delete_prob=0.2,
                    bpe_split_prob=0.35,
                    swap_prob=0.2,
                    insert_max=2,
                )
                self.assertEqual(aug[:3], p_ids[:3])
                self.assertEqual(aug[-3:], p_ids[-3:])
                self.assertIn(v0_id, aug)
                self.assertIn(v1_id, aug)
                self.assertLess(aug.index(v0_id), aug.index(v1_id))

            # Signed slot adjacency (`-v0`) must never be split or gain spurious '-' tokens.
            sq = format_slot_prompt_v2("Find dot product of (-5, 3) and (2, -4).")
            s_ids = tok.encode(sq)
            s_prot = set(protected)
            for sym in ("-", "(", ")", ",", "v2", "v3", "4"):
                s_prot.update(tok.encode(sym))
            minus_id = tok.encode("-")[0]
            base_minus_count = s_ids.count(minus_id)
            for _ in range(30):
                s_aug = augment_slot_prompt_ids(
                    s_ids,
                    tokenizer=tok,
                    pad_id=tok_info["special_ids"]["<|pad|>"],
                    protected_ids=s_prot,
                    rng=rng,
                    drop_prob=0.3,
                    delete_prob=0.25,
                    bpe_split_prob=0.3,
                    swap_prob=0.2,
                    insert_max=3,
                )
                self.assertEqual(s_aug.count(minus_id), base_minus_count)
                self.assertIn("-v0", tok.decode(s_aug, skip_special_tokens=True))
                self.assertIn("-v3", tok.decode(s_aug, skip_special_tokens=True))

    def test_looped_qwen3_muon_int8_export_reload_parity_and_efficiency_metrics(self) -> None:
        from safetensors.torch import load_file
        from ultron_core.math16_weights import compute_weight_efficiency_metrics

        for name in ("nano", "loop", "compact", "lean"):
            self.assertIn(name, WEIGHT_CONFIGS)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "loop-int8"
            report = train_math16_weights(
                config_name="nano",
                out_dir=out_dir,
                mode="slot",
                optimizer_name="muon",
                prompt_style_version=2,
                steps=4,
                batch_size=4,
                train_per_family=2,
                eval_numbers_per_family=1,
                eval_phrasings_per_family=1,
                eval_limit=4,
                max_new_tokens=12,
                aux_family_weight=0.3,
                aux_arity_weight=0.1,
                consistency_weight=0.15,
                ema_decay=0.95,
                seed=5,
                dtype="int8",
            )
            self.assertEqual(report["checksum_problems"], 0)
            self.assertEqual(verify_checksums(out_dir), [])
            self.assertEqual(report["optimizer"], "muon")
            self.assertEqual(report["prompt_style"], "slot_chatml_v2")
            self.assertLess(report["parity"]["max_ultron_vs_native_diff"], 1e-5)

            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["model_type"], "qwen3")
            self.assertEqual(cfg["ultron_metadata"]["quantization"], "int8_per_channel")
            self.assertEqual(cfg["ultron_metadata"]["layer_sharing"], [0, 1, 2, 0, 1, 2])

            raw_on_disk = load_file(str(out_dir / "model.safetensors"))
            # Shared layers 3..5 must NOT duplicate 2D projections on disk.
            self.assertIn("model.layers.0.self_attn.q_proj.weight", raw_on_disk)
            self.assertNotIn("model.layers.3.self_attn.q_proj.weight", raw_on_disk)
            self.assertIn("model.layers.3.input_layernorm.weight", raw_on_disk)

            eff = compute_weight_efficiency_metrics(out_dir)
            self.assertLess(eff["unique_params"], eff["effective_params"])
            self.assertLess(eff["bits_per_effective_param"], 5.5)
            self.assertGreater(eff["mean_effective_rank_ratio"], 0.0)
            self.assertLessEqual(eff["mean_effective_rank_ratio"], 1.0)
            self.assertEqual(eff["weight_bytes"], (out_dir / "model.safetensors").stat().st_size)

            # Backend adapter must prepend [slots=N] for slot_chatml_v2
            native = load_native_pretrained(out_dir, dtype=torch.float32)
            tok = load_hf_tokenizer(out_dir)
            backend = NativePretrainedBackend(
                DEFAULT_NATIVE_PRESET, native, tok, prompt_style="slot_chatml_v2",
            )
            adapted = backend._adapt_prompt(
                "<|im_start|>system\nhi<|im_end|>\n<|im_start|>user\nAdd 12 and 34.<|im_end|>\n<|im_start|>assistant\n"
            )
            self.assertIn("[slots=2] Add v0 and v1.", adapted)

    def test_load_safetensors_dir_rejects_bad_int8_scale_and_layer_sharing(self) -> None:
        from safetensors.torch import save_file
        from ultron_core.pretrained import PretrainedError, load_safetensors_dir

        with tempfile.TemporaryDirectory() as tmp:
            bad_scale = Path(tmp) / "bad_scale"
            bad_scale.mkdir()
            save_file(
                {
                    "w": torch.zeros((4, 8), dtype=torch.int8),
                    "w.scale": torch.ones((5,), dtype=torch.float32),  # wrong row count
                },
                str(bad_scale / "model.safetensors"),
            )
            with self.assertRaises(PretrainedError):
                load_safetensors_dir(bad_scale)

            bad_share = Path(tmp) / "bad_share"
            bad_share.mkdir()
            (bad_share / "config.json").write_text(
                json.dumps({"num_hidden_layers": 2, "ultron_metadata": {"layer_sharing": [0, 9]}}),
                encoding="utf-8",
            )
            save_file({"model.norm.weight": torch.ones(4)}, str(bad_share / "model.safetensors"))
            with self.assertRaises(PretrainedError):
                load_safetensors_dir(bad_share)

    def test_teacher_student_distillation_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp) / "teacher"
            s_dir = Path(tmp) / "student"
            train_math16_weights(
                config_name="smoke",
                out_dir=t_dir,
                prompt_style_version=2,
                steps=3,
                batch_size=4,
                train_per_family=2,
                eval_numbers_per_family=1,
                eval_phrasings_per_family=1,
                eval_limit=2,
                max_new_tokens=8,
                seed=9,
                dtype="fp32",
            )
            rep = train_math16_weights(
                config_name="nano",
                out_dir=s_dir,
                optimizer_name="muon",
                prompt_style_version=2,
                distill_from=t_dir,
                distill_weight=0.25,
                steps=3,
                batch_size=4,
                train_per_family=2,
                eval_numbers_per_family=1,
                eval_phrasings_per_family=1,
                eval_limit=2,
                max_new_tokens=8,
                seed=9,
                dtype="int8",
            )
            self.assertEqual(rep["checksum_problems"], 0)
            self.assertLess(rep["parity"]["max_ultron_vs_native_diff"], 1e-5)
            # Student reuses teacher tokenizer vocab verbatim when distilling.
            self.assertEqual(
                (t_dir / "tokenizer.json").read_text(encoding="utf-8"),
                (s_dir / "tokenizer.json").read_text(encoding="utf-8"),
            )


class TrainCliTests(unittest.TestCase):
    def test_cli_train_smoke_and_eval_only(self) -> None:
        import tools.train_math16_weights as cli

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "model"
            out = Path(tmp) / "eval"
            rc = cli.main([
                "--config", "smoke",
                "--steps", "4",
                "--batch-size", "4",
                "--train-per-family", "2",
                "--eval-per-family", "1",
                "--eval-limit", "4",
                "--max-new-tokens", "12",
                "--out", str(mdir),
            ])
            self.assertEqual(rc, 0)
            metrics = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["topics_covered_in_corpus"], 16)
            self.assertEqual(metrics["families_count"], len(MATH16_FAMILIES))
            self.assertEqual(metrics["disjoint_violations"], 0)
            self.assertEqual(metrics["tir_self_check_rate"], 1.0)

            rc2 = cli.main([
                "--eval-only", str(mdir),
                "--eval-per-family", "1",
                "--eval-limit", "4",
                "--max-new-tokens", "12",
                "--out", str(out),
            ])
            self.assertEqual(rc2, 0)
            self.assertTrue((out / "metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
