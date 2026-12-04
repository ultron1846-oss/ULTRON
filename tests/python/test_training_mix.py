"""Tests for the declared-ratio mix of local and imported maths data.

Two failure modes drive these tests:

1. **A row that relabels itself.** Imported maths must never be able to claim it
   was generated locally, or to pass a generated-row check by saying so.
2. **An undeclared ratio.** "We only added a little external data" has to be a
   number that the plan enforces and the manifest reports, not a vibe.
"""

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core import training_mix as mix  # noqa: E402
from ultron_core.axiom_traces import generate_traces  # noqa: E402
from ultron_core.data_generation import generate_examples  # noqa: E402

IMPORTED_ROW = {
    "id": "a" * 64,
    "source": "gsm8k",
    "question": "Natalia sold 48 clips in April and half as many in May. How many in total?",
    "steps": ["Natalia sold 48/2 = <<48/2=24>>24 clips in May.",
              "Natalia sold 48+24 = <<48+24=72>>72 clips altogether."],
    "answer": "72",
    "annotations_verified": 2,
    "has_steps": True,
    "validation": "arithmetic_annotations_verified",
    "license": "MIT",
    "attribution": "GSM8K (Cobbe et al., 2021, OpenAI)",
    "provenance": "openai/grade-school-math@3101c7d5:grade_school_math/data/train.jsonl",
}


RECOMPUTED_ROW = {
    "id": "b" * 64,
    "source": "deepmind_mathematics",
    "module": "algebra__linear_1d",
    "question": "Solve 3578*j - 176670 = -348*j for j.",
    "steps": [],
    "answer": "45",
    "checker": "linear_equation",
    "has_steps": False,
    "validation": "independently_recomputed",
    "license": "Apache-2.0",
    "attribution": "DeepMind mathematics_dataset (Saxton, Grefenstette, Hill, Kohli, 2018)",
    "provenance": "deepmind/mathematics_dataset@427f4507:algebra__linear_1d",
}


def _recomputed(count: int = 6) -> list:
    rows = []
    for index in range(count):
        record = dict(RECOMPUTED_ROW)
        record["question"] = f"Solve {index + 2}*j - {3 * index} = 0 for j."
        record["answer"] = f"{3 * index}/{index + 2}"
        rows.append(mix.row_from_imported(record))
    return rows


def _imported(count: int = 12) -> list:
    rows = []
    for index in range(count):
        record = dict(IMPORTED_ROW)
        record["id"] = f"{index:064d}"
        record["question"] = f"{IMPORTED_ROW['question']} (variant {index})"
        rows.append(mix.row_from_imported(record))
    return rows


def _local(generated: int = 6, traces: int = 6) -> list:
    rows = [mix.row_from_generated(example)
            for example in generate_examples(seed=7, count=generated)]
    rows += [mix.row_from_trace(trace) for trace in generate_traces(traces, seed=7)]
    return rows


class RowConstructionTests(unittest.TestCase):
    def test_generated_row_keeps_its_generation_parameters(self) -> None:
        example = generate_examples(seed=7, count=1)[0]
        row = mix.row_from_generated(example)
        self.assertEqual(row.kind, "generated")
        self.assertEqual(row.validation_status, "locally_generated_replayed")
        self.assertEqual(row.detail["example_id"], example.example_id)
        self.assertEqual(row.answer, example.exact_answer)

    def test_trace_row_carries_steps_and_audited_axioms(self) -> None:
        row = mix.row_from_trace(generate_traces(1, seed=7)[0])
        self.assertEqual(row.kind, "trace")
        self.assertTrue(row.has_steps)
        self.assertIn("answer:", row.target)
        self.assertIn(row.detail["axioms"][0], mix.KINDS["trace"] + "".join(row.detail["axioms"]))

    def test_imported_row_is_marked_imported_in_the_same_file(self) -> None:
        row = mix.row_from_imported(IMPORTED_ROW)
        self.assertEqual(row.validation_status, "imported_arithmetic_annotations_verified")
        self.assertEqual(row.topic, "imported_gsm8k")
        self.assertIn("GSM8K", row.detail["attribution"])

    def test_imported_row_without_licence_is_refused(self) -> None:
        record = dict(IMPORTED_ROW)
        record.pop("license")
        with self.assertRaises(mix.MixError) as caught:
            mix.row_from_imported(record)
        self.assertIn("license", str(caught.exception))

    def test_a_row_claiming_unverified_validation_is_refused(self) -> None:
        record = dict(IMPORTED_ROW, validation="trust_me")
        with self.assertRaises(mix.MixError):
            mix.row_from_imported(record)

    def test_imported_row_without_recomputable_arithmetic_is_refused(self) -> None:
        record = dict(IMPORTED_ROW, steps=["Natalia just knew it."], annotations_verified=0)
        with self.assertRaises(mix.MixError) as caught:
            mix.row_from_imported(record)
        self.assertIn("no arithmetic", str(caught.exception))

    def test_an_unknown_kind_is_not_a_row(self) -> None:
        with self.assertRaises(mix.MixError):
            mix.TrainingRow(kind="guessed", topic="t", prompt="p", target="t",
                            answer="1", provenance="x", source_ref="y", detail={})


class RecomputedRowTests(unittest.TestCase):
    """Imported rows whose answer is re-derived from the question, not annotated."""

    def test_a_recomputed_row_is_labelled_as_such(self) -> None:
        row = mix.row_from_imported(RECOMPUTED_ROW)
        self.assertEqual(row.kind, "recomputed")
        self.assertEqual(row.validation_status, "imported_answer_recomputed")
        self.assertEqual(row.topic, "imported_deepmind_mathematics")
        self.assertFalse(row.has_steps)

    def test_a_changed_answer_is_refused(self) -> None:
        record = dict(RECOMPUTED_ROW, answer="46")
        with self.assertRaises(mix.MixError) as caught:
            mix.row_from_imported(record)
        self.assertIn("does not recompute", str(caught.exception))

    def test_a_row_claiming_the_wrong_checker_is_refused(self) -> None:
        record = dict(RECOMPUTED_ROW, checker="expression_evaluation")
        with self.assertRaises(mix.MixError) as caught:
            mix.row_from_imported(record)
        self.assertIn("verified it", str(caught.exception))

    def test_a_recomputed_row_missing_its_licence_is_refused(self) -> None:
        record = dict(RECOMPUTED_ROW)
        record.pop("license")
        with self.assertRaises(mix.MixError) as caught:
            mix.row_from_imported(record)
        self.assertIn("license", str(caught.exception))

    def test_a_recomputed_row_cannot_be_relabelled_as_local(self) -> None:
        payload = mix.row_from_imported(RECOMPUTED_ROW).to_dict()
        payload["kind"] = "generated"
        with self.assertRaises(mix.MixError):
            mix.from_dict(payload)

    def test_both_external_kinds_mix_together_at_the_declared_ratio(self) -> None:
        local = _local(generated=8, traces=8)
        external = _imported(6) + _recomputed(6)
        plan = mix.plan_mix(local, external, mix.MixPolicy(local_share=Fraction(7, 10)), seed=1)
        self.assertEqual(set(plan.counts_by_kind) - {"generated", "trace"},
                         {"imported", "recomputed"})
        self.assertEqual(plan.summary()["achieved_ratio"],
                         mix._ratio_text(plan.achieved_local_share))

    def test_a_recomputed_row_may_not_hide_in_the_local_list(self) -> None:
        with self.assertRaises(mix.MixError):
            mix.plan_mix([*_local(generated=4, traces=4), _recomputed(1)[0]],
                         _imported(6), mix.MixPolicy(local_share=Fraction(7, 10)), seed=1)


class VerificationTests(unittest.TestCase):
    def test_a_tampered_generated_answer_is_caught(self) -> None:
        row = mix.row_from_generated(generate_examples(seed=7, count=1)[0])
        payload = row.to_dict()
        payload["detail"]["exact_answer"] = "999"
        with self.assertRaises(mix.MixError):
            mix.from_dict(payload)

    def test_a_tampered_trace_step_is_caught(self) -> None:
        row = mix.row_from_trace(generate_traces(1, seed=7)[0])
        payload = row.to_dict()
        payload["detail"]["trace"]["steps"][-1]["equation"] = "x = 999"
        with self.assertRaises(mix.MixError):
            mix.from_dict(payload)

    def test_a_tampered_imported_annotation_is_caught(self) -> None:
        row = mix.row_from_imported(IMPORTED_ROW)
        payload = row.to_dict()
        payload["detail"]["steps"][1] = "Natalia sold 48+24 = <<48+24=71>>71 clips altogether."
        with self.assertRaises(mix.MixError) as caught:
            mix.from_dict(payload)
        self.assertIn("recomputation", str(caught.exception))

    def test_an_imported_row_cannot_relabel_itself_as_generated(self) -> None:
        row = mix.row_from_imported(IMPORTED_ROW)
        payload = row.to_dict()
        payload["kind"] = "generated"
        with self.assertRaises(mix.MixError) as caught:
            mix.from_dict(payload)
        self.assertIn("must agree", str(caught.exception))

    def test_an_imported_row_cannot_swap_its_status_to_local(self) -> None:
        row = mix.row_from_imported(IMPORTED_ROW)
        payload = row.to_dict()
        payload["validation_status"] = "locally_generated_replayed"
        with self.assertRaises(mix.MixError):
            mix.from_dict(payload)

    def test_an_edited_row_id_is_caught(self) -> None:
        row = mix.row_from_imported(IMPORTED_ROW)
        payload = row.to_dict()
        payload["prompt"] = payload["prompt"] + " extra"
        with self.assertRaises(mix.MixError) as caught:
            mix.from_dict(payload)
        self.assertIn("row_id", str(caught.exception))

    def test_an_unknown_schema_version_is_refused(self) -> None:
        payload = mix.row_from_imported(IMPORTED_ROW).to_dict()
        payload["mix_schema_version"] = 99
        with self.assertRaises(mix.MixError):
            mix.from_dict(payload)


class RatioTests(unittest.TestCase):
    def test_ratio_text_parses_to_the_local_share(self) -> None:
        self.assertEqual(mix.parse_ratio("70:30"), Fraction(7, 10))
        self.assertEqual(mix.parse_ratio("1:1"), Fraction(1, 2))
        self.assertEqual(mix.parse_ratio(" 90 : 10 "), Fraction(9, 10))

    def test_a_ratio_without_both_parts_is_refused(self) -> None:
        for text in ("70", "70:0", "0:30", "a:b", "-1:2"):
            with self.subTest(text=text), self.assertRaises(mix.MixError):
                mix.parse_ratio(text)

    def test_a_mostly_imported_mix_needs_the_ceiling_raised(self) -> None:
        with self.assertRaises(mix.MixError) as caught:
            mix.MixPolicy(local_share=Fraction(1, 10))
        self.assertIn("ceiling", str(caught.exception))
        # Declared explicitly, it is allowed - it is the silence that is refused.
        policy = mix.MixPolicy(local_share=Fraction(1, 10),
                               imported_share_ceiling=Fraction(9, 10))
        self.assertEqual(policy.local_share, Fraction(1, 10))

    def test_a_share_of_one_or_zero_is_refused(self) -> None:
        for share in (Fraction(0), Fraction(1)):
            with self.subTest(share=share), self.assertRaises(mix.MixError):
                mix.MixPolicy(local_share=share)


class PlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.local = _local(generated=8, traces=8)
        self.imported = _imported(12)
        self.policy = mix.MixPolicy(local_share=Fraction(7, 10))

    def test_the_plan_hits_the_declared_counts(self) -> None:
        plan = mix.plan_mix(self.local, self.imported, self.policy, seed=1)
        self.assertEqual(plan.local_count + plan.imported_count, len(plan.rows))
        self.assertEqual(plan.counts_by_kind["imported"], plan.imported_count)
        self.assertLessEqual(abs(plan.achieved_local_share - Fraction(7, 10)), Fraction(1, 20))

    def test_the_plan_is_deterministic_for_a_seed(self) -> None:
        first = mix.plan_mix(self.local, self.imported, self.policy, seed=3)
        second = mix.plan_mix(self.local, self.imported, self.policy, seed=3)
        self.assertEqual([r.row_id for r in first.rows], [r.row_id for r in second.rows])

    def test_a_different_seed_reorders_without_changing_counts(self) -> None:
        first = mix.plan_mix(self.local, self.imported, self.policy, seed=3)
        second = mix.plan_mix(self.local, self.imported, self.policy, seed=4)
        self.assertNotEqual([r.row_id for r in first.rows], [r.row_id for r in second.rows])
        self.assertEqual(first.counts_by_kind, second.counts_by_kind)

    def test_the_ratio_holds_in_every_prefix_not_only_at_the_end(self) -> None:
        plan = mix.plan_mix(self.local, self.imported, self.policy, seed=5)
        seen_imported = 0
        for position, row in enumerate(plan.rows, start=1):
            seen_imported += row.kind == "imported"
            # never more than one row ahead of the declared rhythm
            self.assertLessEqual(abs(seen_imported - position * 0.3), 1.0,
                                 f"prefix of {position} rows drifts from 70:30")

    def test_a_short_import_source_is_refused_not_silently_reweighted(self) -> None:
        with self.assertRaises(mix.MixError) as caught:
            mix.plan_mix(self.local, _imported(2), self.policy, seed=1, target_rows=20)
        message = str(caught.exception)
        self.assertIn("imported rows", message)
        self.assertIn("available", message)

    def test_a_short_local_source_is_refused(self) -> None:
        with self.assertRaises(mix.MixError) as caught:
            mix.plan_mix(_local(generated=1, traces=1), self.imported,
                         mix.MixPolicy(local_share=Fraction(9, 10)), seed=1, target_rows=20)
        self.assertIn("local rows", str(caught.exception))

    def test_without_a_target_the_mix_shrinks_and_says_what_bound_it(self) -> None:
        plan = mix.plan_mix(self.local, _imported(2), self.policy, seed=1)
        self.assertEqual(plan.counts_by_kind["imported"], 2)
        self.assertEqual(plan.summary()["binding"], "imported")
        self.assertEqual(plan.summary()["achieved_ratio"], "67:33")

    def test_a_target_row_count_is_honoured_exactly(self) -> None:
        plan = mix.plan_mix(self.local, self.imported, self.policy, seed=1, target_rows=10)
        self.assertEqual(len(plan.rows), 10)
        self.assertEqual(plan.summary()["binding"], "requested")

    def test_an_imported_row_may_not_hide_in_the_local_list(self) -> None:
        smuggled = self.imported[0]
        with self.assertRaises(mix.MixError):
            mix.plan_mix([*self.local, smuggled], self.imported, self.policy, seed=1)

    def test_a_local_row_may_not_hide_in_the_imported_list(self) -> None:
        with self.assertRaises(mix.MixError):
            mix.plan_mix(self.local, [*self.imported, self.local[0]], self.policy, seed=1)

    def test_an_empty_side_is_refused(self) -> None:
        with self.assertRaises(mix.MixError):
            mix.plan_mix([], self.imported, self.policy, seed=1)
        with self.assertRaises(mix.MixError):
            mix.plan_mix(self.local, [], self.policy, seed=1)


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "mix" / "train.jsonl"
        local = _local(generated=8, traces=8)
        self.plan = mix.plan_mix(local, _imported(12),
                                 mix.MixPolicy(local_share=Fraction(7, 10)), seed=2)

    def test_write_then_read_round_trips(self) -> None:
        manifest = mix.write_mixed_dataset(self.path, self.plan, seed=2)
        self.assertEqual(manifest["rows"], len(self.plan.rows))
        self.assertEqual(manifest["declared_ratio"], "70:30")
        self.assertIn("imported rows are arithmetic-annotation-verified", manifest["note"])
        rows = mix.read_mixed_dataset(self.path)
        self.assertEqual([row.row_id for row in rows], [row.row_id for row in self.plan.rows])

    def test_the_manifest_states_every_status_that_appears(self) -> None:
        manifest = mix.write_mixed_dataset(self.path, self.plan, seed=2)
        self.assertEqual(set(manifest["validation_status_by_kind"]),
                         set(manifest["counts_by_kind"]))
        self.assertTrue(manifest["imported_sources"])
        self.assertIn("MIT", manifest["imported_sources"][0])

    def test_a_file_edited_after_writing_is_caught_by_the_digest(self) -> None:
        mix.write_mixed_dataset(self.path, self.plan, seed=2)
        self.path.write_text(self.path.read_text().replace("Natalia", "Natalie", 1))
        with self.assertRaises(mix.MixError) as caught:
            mix.read_mixed_dataset(self.path)
        self.assertIn("manifest digest", str(caught.exception))

    def test_a_rewritten_row_fails_its_own_check(self) -> None:
        mix.write_mixed_dataset(self.path, self.plan, seed=2)
        lines = self.path.read_text().splitlines()
        row = json.loads(lines[0])
        row["detail"]["answer"] = "0"
        lines[0] = json.dumps(row, sort_keys=True)
        self.path.write_text("\n".join(lines) + "\n")
        with self.assertRaises(mix.MixError):
            mix.read_mixed_dataset(self.path)

    def test_summary_reports_the_imported_share(self) -> None:
        rows = mix.read_mixed_dataset(self.path) if self.path.exists() else self.plan.rows
        summary = mix.summarize(rows)
        self.assertEqual(summary["rows"], len(rows))
        self.assertAlmostEqual(summary["imported_share"],
                               summary["counts_by_kind"]["imported"] / summary["rows"])
        self.assertGreater(summary["rows_with_steps"], 0)

    def test_missing_file_is_an_error_not_an_empty_dataset(self) -> None:
        with self.assertRaises(FileNotFoundError):
            mix.read_mixed_dataset(Path(self.directory.name) / "absent.jsonl")


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.dir = Path(self.directory.name)
        self.imported_path = self.dir / "imported.jsonl"
        self.imported_path.write_text(
            "".join(json.dumps({**IMPORTED_ROW, "id": f"{i:064d}",
                                "question": f"question {i} 48/2 = <<48/2=24>>24"}) + "\n"
                    for i in range(10))
        )

    def test_cli_builds_a_mix_and_verifies_it(self) -> None:
        out = self.dir / "mix" / "train.jsonl"
        code = mix.main(["--generated", "6", "--traces", "4", "--imported",
                         str(self.imported_path), "--ratio", "70:30", "--out", str(out)])
        self.assertEqual(code, 0)
        self.assertTrue(out.is_file())
        self.assertEqual(mix.main(["--verify", str(out)]), 0)

    def test_cli_refuses_an_impossible_ratio(self) -> None:
        self.assertEqual(mix.main(["--generated", "2", "--imported", str(self.imported_path),
                                   "--ratio", "50:50", "--rows", "20",
                                   "--out", str(self.dir / "x.jsonl")]), 1)

    def test_cli_refuses_a_mostly_imported_ratio_by_default(self) -> None:
        self.assertEqual(mix.main(["--generated", "6", "--imported", str(self.imported_path),
                                   "--ratio", "10:90", "--out", str(self.dir / "y.jsonl")]), 1)

    def test_cli_with_no_arguments_prints_help(self) -> None:
        self.assertEqual(mix.main([]), 2)

    def test_cli_missing_import_file_is_a_usage_error(self) -> None:
        self.assertEqual(mix.main(["--generated", "2", "--imported",
                                   str(self.dir / "absent.jsonl"),
                                   "--out", str(self.dir / "z.jsonl")]), 2)


if __name__ == "__main__":
    unittest.main()
