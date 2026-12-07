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
        self.assertEqual(preset.architecture, "llama")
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
