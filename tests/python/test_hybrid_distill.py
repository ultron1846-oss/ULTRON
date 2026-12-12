"""Tests for ULTRON's hybrid verified-distillation, scaled dual-T4 student & 3-tier cascade."""

from __future__ import annotations

import ast
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ultron_core.checkpoint_sync import CheckpointSyncManager, LocalDirSyncBackend
from ultron_core.config import MIN_FOUNDATION_TRAINABLE_PARAMETERS
from ultron_core.hybrid_distill import (
    SCALED_STUDENT_CONFIGS,
    HybridMathCascade,
    ScaledStudentConfig,
    count_scaled_student_params,
    harvest_verified_traces,
    load_trace_jsonl,
    normalize_external_problem_rows,
    run_hybrid_pipeline_benchmark,
    train_student_from_traces,
    verify_and_select_candidate,
)
from ultron_core.pretrained import load_into_ultron_lm, load_native_pretrained, verify_checksums

ROOT = Path(__file__).resolve().parent.parent.parent


class _ScriptedBackend:
    """Deterministic fake text-generation backend for unit tests (zero network)."""

    def __init__(self, name: str, responses_by_substr: list[tuple[str, list[str]]]) -> None:
        self.name = name
        self._table = responses_by_substr
        self._counts: dict[str, int] = {}
        self.calls: list[str] = []

    def generate_text(self, prompt: str, *, max_new_tokens: int = 256) -> str:  # noqa: ARG002
        self.calls.append(prompt)
        for substr, replies in self._table:
            if substr in prompt:
                idx = self._counts.get(substr, 0)
                self._counts[substr] = idx + 1
                return replies[idx % len(replies)]
        return ""


class HybridDistillTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ultron_hybrid_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_scaled_student_configs_meta_parameter_counts(self) -> None:
        expected = {
            "student-smoke": (94_656, 94_656),
            "student-3m": (2_920_448, 5_574_656),
            "student-15m": (15_216_384, 28_323_584),
            "student-33m": (33_277_056, 61_293_696),
            "student-62m": (61_369_088, 116_419_328),
        }
        for name, (exp_u, exp_e) in expected.items():
            cfg = SCALED_STUDENT_CONFIGS[name]
            self.assertIsInstance(cfg, ScaledStudentConfig)
            counts = count_scaled_student_params(cfg)
            self.assertEqual(counts["unique_params"], exp_u, name)
            self.assertEqual(counts["effective_params"], exp_e, name)
        # student-33m clears 60M effective; student-62m clears 60M unique floor
        self.assertGreaterEqual(
            count_scaled_student_params(SCALED_STUDENT_CONFIGS["student-33m"])["effective_params"],
            MIN_FOUNDATION_TRAINABLE_PARAMETERS,
        )
        self.assertGreaterEqual(
            count_scaled_student_params(SCALED_STUDENT_CONFIGS["student-62m"])["unique_params"],
            MIN_FOUNDATION_TRAINABLE_PARAMETERS,
        )

    def test_verify_and_select_candidate_filters_wrong_and_unsafe(self) -> None:
        q = "A baker has 12 boxes with 9 muffins each. How many muffins total?"
        candidates = [
            "topic: arithmetic\nexpr: __import__('os').system('echo pwn')\n\\boxed{108}",
            "topic: arithmetic\nexpr: v0 + v1\n\\boxed{21}",
            "topic: arithmetic\nexpr: v0 * v1\n\\boxed{108}",
        ]
        # Gold-verified mode selects ONLY the exact safe TIR candidate
        picked = verify_and_select_candidate(q, candidates, gold_answer="108")
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertTrue(picked["verified"])
        self.assertEqual(picked["answer"], "108")
        self.assertEqual(picked["slot_expr"], "v0 * v1")
        self.assertEqual(picked["tir_expr"], "12 * 9")
        self.assertEqual(picked["rejected_unsafe_or_invalid"], 1)

        # Unlabeled best-of-N consensus is strictly verified=False
        no_gold = verify_and_select_candidate(
            q,
            [
                "topic: arithmetic\nexpr: v0 + v1\n",
                "topic: arithmetic\nexpr: v0 * v1\n",
                "topic: arithmetic\nexpr: v0 * v1\n",
            ],
            gold_answer=None,
        )
        self.assertIsNotNone(no_gold)
        assert no_gold is not None
        self.assertFalse(no_gold["verified"])
        self.assertEqual(no_gold["answer"], "108")
        self.assertEqual(no_gold["votes"], 2)

        # All-wrong candidates return None (fail closed)
        self.assertIsNone(
            verify_and_select_candidate(q, ["expr: v0 - v1", "expr: eval('108')"], gold_answer="108")
        )

    def test_harvest_verified_traces_builtin_and_teacher_rejection_sampling(self) -> None:
        out_jsonl = self.tmp / "traces.jsonl"
        teacher = _ScriptedBackend(
            "mock-qwen-teacher",
            [
                ("widget", [
                    "topic: arithmetic\nexpr: v0 + v1\n\\boxed{22}",
                    "topic: arithmetic\nexpr: v0 * v1\n\\boxed{96}",
                ]),
                ("unsolvable", [
                    "topic: arithmetic\nexpr: v0 - v1\n\\boxed{1}",
                    "topic: arithmetic\nexpr: __import__('sys').exit(1)\n",
                ]),
            ],
        )
        extra_problems = [
            {"question": "A factory packs 16 crates with 6 widget sets each. Total sets?", "answer": "96", "source": "ext"},
            {"question": "An unsolvable test puzzle with 9 and 4.", "answer": "999", "source": "ext"},
        ]
        summary = harvest_verified_traces(
            out_jsonl,
            include_math16=True,
            math16_per_family=2,
            external_problems=extra_problems,
            teacher_backend=teacher,
            best_of_n=2,
            seed=42,
        )
        rows = load_trace_jsonl(out_jsonl)
        # 48 families * 2 = 96 built-in exact traces + 1 verified teacher trace (2nd rejected!)
        self.assertEqual(summary["builtin_kept"], 96)
        self.assertEqual(summary["teacher_kept"], 1)
        self.assertEqual(summary["teacher_rejected"], 1)
        self.assertEqual(summary["total_kept"], 97)
        self.assertEqual(len(rows), 97)
        self.assertEqual(summary["verified_rate"], 1.0)
        self.assertTrue(all(r["verified"] is True for r in rows))
        self.assertEqual(len({r["trace_id"] for r in rows}), 97)
        self.assertTrue((self.tmp / "traces.manifest.json").is_file())

    def test_normalize_external_problem_rows_gsm8k_and_boxed(self) -> None:
        raw = [
            {"question": "Sam buys 3 pens at 4 dollars each.", "answer": "3 * 4 = 12\n#### 12"},
            {"problem": "Compute 5 + 7.", "solution": "Adding gives \\boxed{12}."},
            {"question": "Bad TIR check 5 and 2.", "tir_expr": "5 + 2", "answer": "99"},
            {"question": "Good TIR check 5 and 2.", "tir_expr": "5 + 2", "answer": "7"},
        ]
        cleaned, rejected = normalize_external_problem_rows(raw, default_source="gsm8k")
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(rejected, 1)
        self.assertEqual(cleaned[0]["answer"], "12")
        self.assertEqual(cleaned[1]["answer"], "12")
        self.assertEqual(cleaned[2]["tir_expr"], "5 + 2")

    def test_train_student_from_traces_grad_accum_and_exact_resume(self) -> None:
        trace_path = self.tmp / "math_traces.jsonl"
        harvest_verified_traces(trace_path, include_math16=True, math16_per_family=2, seed=42)

        ref_out = self.tmp / "ref"
        res_out = self.tmp / "res"
        ckpt_a = self.tmp / "ckpt_a"
        ckpt_b = self.tmp / "ckpt_b"
        remote = self.tmp / "remote"

        common = dict(
            trace_paths=[trace_path],
            config_name="student-smoke",
            optimizer_name="muon",
            steps=4,
            batch_size=4,
            grad_accum=2,
            lr=0.015,
            seed=42,
            dtype="int8",
            device="cpu",
            amp="off",
        )
        ref = train_student_from_traces(out_dir=ref_out, **common)
        self.assertEqual(ref["checksum_problems"], 0)
        self.assertEqual(ref["param_count"], 94_656)
        self.assertEqual(verify_checksums(ref_out), [])

        backend = LocalDirSyncBackend(remote, keep_last=2)
        mgr_a = CheckpointSyncManager(ckpt_a, backends=[backend], save_every_steps=2)
        part_a = train_student_from_traces(
            out_dir=res_out,
            checkpoint_dir=ckpt_a,
            resume=True,
            max_session_steps=2,
            sync_manager=mgr_a,
            **common,
        )
        self.assertTrue(part_a["paused"])
        self.assertEqual(part_a["completed_step"], 2)
        shutil.rmtree(ckpt_a)

        mgr_b = CheckpointSyncManager(ckpt_b, backends=[backend], save_every_steps=4)
        part_b = train_student_from_traces(
            out_dir=res_out,
            checkpoint_dir=ckpt_b,
            resume=True,
            sync_manager=mgr_b,
            **common,
        )
        self.assertFalse(part_b["paused"])
        self.assertEqual(part_b["resumed_from_step"], 2)
        self.assertEqual(part_b["completed_step"], 4)
        self.assertEqual(part_b["checksum_problems"], 0)
        self.assertEqual(abs(ref["final_loss"] - part_b["final_loss"]), 0.0)

        from safetensors.torch import load_file
        t_ref = load_file(str(ref_out / "model.safetensors"), device="cpu")
        t_res = load_file(str(res_out / "model.safetensors"), device="cpu")
        self.assertEqual(set(t_ref), set(t_res))
        for k in t_ref:
            self.assertEqual(float((t_ref[k].float() - t_res[k].float()).abs().max().item()), 0.0)

        # Reloads cleanly into BOTH UltronLM and NativePretrainedLM with 0 parity diff
        import torch
        m_u = load_into_ultron_lm(res_out)
        m_n = load_native_pretrained(res_out, dtype=torch.float32)
        probe = torch.tensor([[1, 2, 10, 11]], dtype=torch.long)
        with torch.no_grad():
            lu, _ = m_u(probe)
            ln = m_n(probe)
        self.assertLess(float((lu - ln).abs().max().item()), 1e-5)

    def test_hybrid_math_cascade_three_tier_routing_and_provenance(self) -> None:
        student = _ScriptedBackend(
            "ultron-student-15m",
            [
                ("trapezoid", ["topic: geometry\nexpr: (v0 + v1) * v2 / 2\n"]),
                ("discounted jacket", ["topic: arithmetic\nexpr: __import__('os').system('x')\n"]),
            ],
        )
        teacher = _ScriptedBackend(
            "qwen2.5-math-1.5b-lora",
            [
                ("discounted jacket", [
                    "topic: arithmetic\nexpr: v0 * (100 - v1) / 100\n\\boxed{300}",
                    "topic: arithmetic\nexpr: v0 - v1\n\\boxed{375}",
                    "topic: arithmetic\nexpr: v0 * (100 - v1) / 100\n\\boxed{300}",
                ]),
            ],
        )
        cascade = HybridMathCascade(student_backend=student, teacher_backend=teacher, teacher_best_of_n=3)

        # Tier 1: exact deterministic SymPy solver (verified=True; zero neural calls!)
        r1 = cascade.answer("A train travels 270 km in 3 hours. What is its average speed?")
        self.assertTrue(r1.solved)
        self.assertTrue(r1.verified)
        self.assertEqual(r1.tier, "deterministic")
        self.assertEqual(len(student.calls), 0)
        self.assertEqual(len(teacher.calls), 0)

        # Tier 2: fast native student solves unseen trapezoid wording (verified=False; no teacher call!)
        r2 = cascade.answer("Weird trapezoid with parallel sides 12 and 28 and altitude 9, area?")
        self.assertTrue(r2.solved)
        self.assertFalse(r2.verified)
        self.assertEqual(r2.tier, "student_tir")
        self.assertEqual(r2.answer, "180")
        self.assertEqual(len(teacher.calls), 0)

        # Tier 2 emits unsafe code -> fails closed & escalates to Tier 3 best-of-3 consensus!
        r3 = cascade.answer("A discounted jacket priced at 400 dollars is 25 percent off. Final cost?")
        self.assertTrue(r3.solved)
        self.assertFalse(r3.verified)
        self.assertEqual(r3.tier, "teacher_best_of_n")
        self.assertEqual(r3.answer, "300")
        self.assertEqual(r3.teacher_votes, 2)
        self.assertEqual(r3.teacher_samples, 3)

        # No backend handles unknown question -> fails closed
        r4 = HybridMathCascade().answer("Completely open-ended novel riddle about 7 dragons and 3 moons.")
        self.assertFalse(r4.solved)
        self.assertFalse(r4.verified)
        self.assertEqual(r4.tier, "none")

    def test_hybrid_benchmark_and_cli(self) -> None:
        from tools.hybrid_distill import main as cli_main

        self.assertEqual(cli_main(["--list-configs"]), 0)
        out = self.tmp / "bench"
        self.assertEqual(cli_main(["--stage", "bench", "--out", str(out)]), 0)
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["verified_trace_rate"], 1.0)
        self.assertEqual(metrics["resume_max_weight_diff"], 0.0)
        self.assertEqual(metrics["cascade_routing_accuracy"], 1.0)
        self.assertEqual(metrics["student_62m_unique_params"], 61_369_088)
        self.assertEqual(metrics["checksum_problems"], 0)
        # Direct helper smoke
        self.assertIsNotNone(run_hybrid_pipeline_benchmark)

    def test_hybrid_gpu_studio_notebook_contract(self) -> None:
        nb_path = ROOT / "notebooks" / "ULTRON_HYBRID_GPU_STUDIO.ipynb"
        self.assertTrue(nb_path.is_file())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("nbformat"), 4)
        code_cells = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for i, cell in enumerate(code_cells):
            ast.parse("".join(cell.get("source", [])), filename=f"hybrid_cell_{i}.py")
        joined = "\n".join("".join(c.get("source", [])) for c in data.get("cells", []))
        self.assertIn("tools/hybrid_distill.py", joined)
        self.assertIn("torchrun", joined)
        self.assertIn("HF_TOKEN", joined)
        self.assertIn("single", joined.lower())
        for pat in ("ghp_", "github_pat_", "sk-proj-", "hf_live_"):
            self.assertNotIn(pat, joined)


if __name__ == "__main__":
    unittest.main()
