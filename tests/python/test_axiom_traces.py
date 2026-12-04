"""Tests for axiom-labelled traces and step-validity scoring.

The dangerous failure here is a trace that *looks* checked: a stored row that
claims "verified": true, a scorer that counts a padded trace as work, or a
generator that emits a plausible line nobody re-derived. So the tests are
weighted towards refusal - tampered answers, tampered steps, unsupported topics -
and towards the one distinction the feature exists for: right answer with a wrong
step must not score the same as right answer with a right step.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core import axiom_traces as traces  # noqa: E402
from ultron_core.data_generation import generate_examples  # noqa: E402
from tools import evaluate_checkpoint  # noqa: E402

GOOD_TRACE = """step: 2*x + 3 = 7
step: 2*x = 4
step: x = 2
answer: 2"""

BAD_STEP_TRACE = """step: 2*x + 3 = 7
step: 2*x = 5
step: x = 2
answer: 2"""


class TraceConstructionTests(unittest.TestCase):
    def test_linear_trace_names_the_congruence_that_licenses_each_step(self) -> None:
        example = generate_examples(seed=7, count=1, topics=("linear_equations",))[0]
        trace = traces.build_trace(example)
        self.assertEqual(trace.answer, example.target_text)
        self.assertEqual(trace.axiom_names[0], "equality_congruence_additive")
        self.assertEqual(trace.axiom_names[-1], "equality_congruence_multiplicative")

    def test_arithmetic_trace_is_labelled_arithmetic_evaluation(self) -> None:
        example = generate_examples(seed=7, count=1, topics=("arithmetic",))[0]
        trace = traces.build_trace(example)
        self.assertEqual(len(trace.steps), 1)
        self.assertEqual(trace.axiom_names, ("arithmetic_evaluation",))

    def test_unsupported_topic_raises_instead_of_inventing_a_trace(self) -> None:
        example = generate_examples(seed=7, count=1, topics=("matrix_determinant_2x2",))[0]
        with self.assertRaises(traces.TraceError) as caught:
            traces.build_trace(example)
        self.assertIn("no trace template", str(caught.exception))

    def test_a_wrong_answer_cannot_be_attached_to_a_real_trace(self) -> None:
        example = generate_examples(seed=7, count=1, topics=("linear_equations",))[0]
        good = traces.build_trace(example)
        with self.assertRaises(traces.TraceError) as caught:
            traces.AxiomTrace(
                trace_id=good.trace_id, prompt=good.prompt, steps=good.steps,
                answer="999", topic=good.topic, seed=good.seed, index=good.index,
            )
        self.assertIn("re-derived", str(caught.exception))

    def test_a_step_that_changes_the_solution_set_is_refused_at_construction(self) -> None:
        with self.assertRaises(traces.TraceError) as caught:
            traces.audit_chain("2*x + 3 = 7", ("2*x = 5",))
        self.assertIn("changes the solution set", str(caught.exception))

    def test_the_prompt_link_is_checked_too(self) -> None:
        # A first step that does not follow from the prompt is still a bad step.
        with self.assertRaises(traces.TraceError):
            traces.audit_chain("2*x + 3 = 7", ("3*x = 12",))

    def test_an_unknown_axiom_name_is_not_a_label(self) -> None:
        with self.assertRaises(traces.TraceError) as caught:
            traces.TraceStep(equation="x = 2", axiom="because_i_said_so")
        self.assertIn("not a declared axiom", str(caught.exception))

    def test_more_than_one_equals_sign_is_not_a_step(self) -> None:
        with self.assertRaises(traces.TraceError):
            traces.TraceStep(equation="x = 2 = 2", axiom="equality_congruence_additive")


class RenderingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.trace = traces.generate_traces(1, seed=7)[0]

    def test_target_text_has_no_axiom_names(self) -> None:
        rendered = traces.render_target(self.trace)
        self.assertNotIn("equality_congruence", rendered)
        self.assertTrue(rendered.startswith("step: "))
        self.assertTrue(rendered.endswith(f"answer: {self.trace.answer}"))

    def test_labelled_rendering_carries_the_axiom(self) -> None:
        rendered = traces.render_labelled(self.trace)
        for name in self.trace.axiom_names:
            self.assertIn(f"[{name}]", rendered)

    def test_rendered_target_parses_back_to_the_same_answer(self) -> None:
        from tools.curriculum_bridge import parse_final_answer

        self.assertEqual(parse_final_answer(traces.render_target(self.trace)), self.trace.answer)


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.traces = traces.generate_traces(5, seed=11)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "traces.jsonl"

    def test_write_then_read_round_trips_and_writes_a_manifest(self) -> None:
        manifest = traces.write_trace_dataset(self.path, self.traces)
        self.assertEqual(manifest["trace_count"], 5)
        self.assertTrue(manifest["all_steps_verified"])
        self.assertTrue(Path(str(self.path) + traces.MANIFEST_SUFFIX).is_file())
        self.assertEqual(traces.read_trace_dataset(self.path), self.traces)

    def test_a_tampered_step_is_rejected_on_read(self) -> None:
        traces.write_trace_dataset(self.path, self.traces)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        rows[0]["steps"][-1]["equation"] = "x = 999"
        self.path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        with self.assertRaises(traces.TraceError):
            traces.read_trace_dataset(self.path)

    def test_a_tampered_answer_is_rejected_on_read(self) -> None:
        traces.write_trace_dataset(self.path, self.traces)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        rows[0]["answer"] = "999"
        self.path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        with self.assertRaises(traces.TraceError):
            traces.read_trace_dataset(self.path)

    def test_a_flipped_axiom_label_is_rejected_on_read(self) -> None:
        traces.write_trace_dataset(self.path, self.traces)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        rows[0]["steps"][0]["axiom"] = "distributivity"
        self.path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        with self.assertRaises(traces.TraceError) as caught:
            traces.read_trace_dataset(self.path)
        self.assertIn("disagree with a fresh audit", str(caught.exception))

    def test_a_reordered_file_fails_the_manifest_digest(self) -> None:
        traces.write_trace_dataset(self.path, self.traces)
        lines = self.path.read_text().splitlines()
        self.path.write_text("\n".join([lines[1], lines[0], *lines[2:]]) + "\n")
        with self.assertRaises(traces.TraceError) as caught:
            traces.read_trace_dataset(self.path)
        self.assertIn("manifest", str(caught.exception))

    def test_stored_verified_flag_is_ignored(self) -> None:
        # The lie "verified": true cannot rescue a row whose steps are wrong.
        traces.write_trace_dataset(self.path, self.traces)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        rows[0]["verified"] = True
        rows[0]["steps"][0]["axiom"] = "additive_identity"
        with self.assertRaises(traces.TraceError):
            traces.from_row(rows[0])

    def test_an_unknown_format_version_is_refused(self) -> None:
        traces.write_trace_dataset(self.path, self.traces)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        rows[0]["trace_format_version"] = 99
        with self.assertRaises(traces.TraceError) as caught:
            traces.from_row(rows[0])
        self.assertIn("unsupported trace format", str(caught.exception))

    def test_empty_dataset_is_not_written(self) -> None:
        with self.assertRaises(ValueError):
            traces.write_trace_dataset(self.path, ())


class GeneratedCorpusTests(unittest.TestCase):
    def test_two_hundred_generated_traces_are_all_verified(self) -> None:
        generated = traces.generate_traces(200, seed=23)
        self.assertEqual(len(generated), 200)
        self.assertTrue(all(traces.verify_trace(trace)["verified"] for trace in generated))
        used = {}
        for trace in generated:
            for name in trace.axiom_names:
                used[name] = used.get(name, 0) + 1
        # Every label must be a declared axiom or the honest "no single law" name.
        for name in used:
            self.assertTrue(name in traces.axioms.AXIOMS or name == traces.UNATTRIBUTED)
        self.assertIn("equality_congruence_multiplicative", used)

    def test_both_topics_can_be_generated_together(self) -> None:
        mixed = traces.generate_traces(20, seed=5, topics=("linear_equations", "arithmetic"))
        self.assertEqual({trace.topic for trace in mixed},
                         {"linear_equations", "arithmetic"})


class ScoringTests(unittest.TestCase):
    def test_a_justified_trace_is_fully_justified(self) -> None:
        score = traces.score_trace_text(GOOD_TRACE, expected_answer="2", prompt="2*x + 3 = 7")
        self.assertEqual((score["valid"], score["invalid"], score["unparsed"]), (2, 0, 0))
        self.assertEqual(score["restatements"], 1)
        self.assertIs(score["answer_correct"], True)
        self.assertIs(score["fully_justified"], True)

    def test_right_answer_with_a_bad_step_is_not_fully_justified(self) -> None:
        score = traces.score_trace_text(BAD_STEP_TRACE, expected_answer="2", prompt="2*x + 3 = 7")
        self.assertIs(score["answer_correct"], True)
        self.assertGreaterEqual(score["invalid"], 1)
        self.assertIs(score["fully_justified"], False)

    def test_an_answered_but_unexplained_prediction_is_not_justified(self) -> None:
        score = traces.score_trace_text("answer: 2", expected_answer="2", prompt="2*x + 3 = 7")
        self.assertEqual(score["steps"], 0)
        self.assertIs(score["fully_justified"], False)

    def test_padding_with_the_prompt_does_not_count_as_work(self) -> None:
        score = traces.score_trace_text("step: 2*x + 3 = 7\nanswer: 2",
                                        expected_answer="2", prompt="2*x + 3 = 7")
        self.assertEqual(score["valid"], 0)
        self.assertEqual(score["restatements"], 1)
        self.assertIs(score["fully_justified"], False)

    def test_jumping_straight_to_the_answer_is_valid_but_not_justified(self) -> None:
        # "2*x + 3 = 7" -> "x = 2" preserves the solution set, so it is not
        # *wrong* - but it isolates no law, so it must not earn full credit.
        score = traces.score_trace_text("step: 2*x + 3 = 7\nstep: x = 2\nanswer: 2",
                                        expected_answer="2", prompt="2*x + 3 = 7")
        self.assertEqual(score["invalid"], 0)
        self.assertEqual(score["unattributed"], 1)
        self.assertIs(score["answer_correct"], True)
        self.assertIs(score["fully_justified"], False)

    def test_a_wrong_answer_blocks_full_justification(self) -> None:
        score = traces.score_trace_text(GOOD_TRACE, expected_answer="3", prompt="2*x + 3 = 7")
        self.assertIs(score["answer_correct"], False)
        self.assertIs(score["fully_justified"], False)

    def test_standalone_mode_checks_each_line_without_a_prompt(self) -> None:
        score = traces.score_trace_text("step: 6 * 7 = 42\nanswer: 42", expected_answer="42")
        self.assertEqual(score["mode"], "standalone")
        self.assertEqual(score["axioms_used"], {"arithmetic_evaluation": 1})
        self.assertIs(score["fully_justified"], True)

    def test_a_6_times_7_claimed_to_be_41_is_invalid_not_unparsed(self) -> None:
        score = traces.score_trace_text("step: 6 * 7 = 41\nanswer: 41", expected_answer="41")
        self.assertEqual(score["invalid"], 1)
        self.assertIs(score["answer_correct"], True)
        self.assertIs(score["fully_justified"], False)

    def test_fraction_answers_compare_exactly(self) -> None:
        score = traces.score_trace_text("step: 2*x = 3\nstep: x = 3/2\nanswer: 3/2",
                                        expected_answer="1.5", prompt="2*x = 3")
        self.assertIs(score["answer_correct"], True)
        self.assertIs(score["fully_justified"], True)

    def test_an_answer_written_as_x_equals_is_accepted(self) -> None:
        score = traces.score_trace_text(GOOD_TRACE.replace("answer: 2", "answer: x = 2"),
                                        expected_answer="2", prompt="2*x + 3 = 7")
        self.assertIs(score["answer_correct"], True)

    def test_prose_lines_are_unparsed_rather_than_valid(self) -> None:
        score = traces.score_trace_text("step: she sold half as many clips\nanswer: 24",
                                        expected_answer="24")
        self.assertEqual(score["unparsed"], 1)
        self.assertIs(score["fully_justified"], False)

    def test_missing_answer_line_scores_as_wrong_when_expected(self) -> None:
        score = traces.score_trace_text("step: 2*x = 4", expected_answer="2", prompt="2*x+3=7")
        self.assertIsNone(score["answer"])
        self.assertIs(score["answer_correct"], False)


class AggregationTests(unittest.TestCase):
    def test_summary_reports_rates_and_axioms(self) -> None:
        good = traces.score_trace_text(GOOD_TRACE, expected_answer="2", prompt="2*x + 3 = 7")
        bad = traces.score_trace_text(BAD_STEP_TRACE, expected_answer="2", prompt="2*x + 3 = 7")
        summary = traces.summarize_scores([good, bad])
        self.assertEqual(summary["predictions"], 2)
        self.assertEqual(summary["fully_justified"], 1)
        self.assertEqual(summary["fully_justified_rate"], 0.5)
        self.assertGreaterEqual(summary["invalid_steps"], 1)
        self.assertIn("equality_congruence_additive", summary["axioms_used"])

    def test_empty_summary_is_not_a_zero_score_pretending_to_be_measured(self) -> None:
        summary = traces.summarize_scores([])
        self.assertIsNone(summary["fully_justified_rate"])
        self.assertIsNone(summary["step_validity_rate"])


class EvaluatorWiringTests(unittest.TestCase):
    def test_evaluate_checkpoint_scores_prediction_traces(self) -> None:
        examples = generate_examples(seed=7, count=3, topics=("linear_equations",))
        # The model "answered" every prompt: one correctly and fully, one with a
        # wrong step, one with nothing at all.
        predictions = {
            examples[0].example_id: traces.render_target(traces.build_trace(examples[0])),
            examples[1].example_id: "step: nonsense\nanswer: 0",
            examples[2].example_id: None,
        }
        block = evaluate_checkpoint.score_prediction_traces(examples, predictions)
        self.assertEqual(block["predictions"], 2)
        self.assertEqual(block["fully_justified"], 1)
        self.assertEqual(block["predictions_with_steps"], 2)
        self.assertIsNotNone(block["fully_justified_rate"])

    def test_format_prints_step_validity_when_present(self) -> None:
        summary = {
            "dry_run": True, "eval_seed": 1, "training_data_seed": 2,
            "seeds_are_disjoint": True, "overall": {"accuracy": None}, "per_topic": {},
            "loop_report": {}, "step_validity": {
                "predictions": 4, "steps": 8, "valid_steps": 6, "invalid_steps": 1,
                "fully_justified": 3, "fully_justified_rate": 0.75,
                "step_validity_rate": 0.75,
            },
        }
        text = evaluate_checkpoint._format(summary)
        self.assertIn("step validity: 6/8 steps justified", text)
        self.assertIn("1 change the solution set", text)
        self.assertIn("fully justified traces: 3/4", text)


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.dir = Path(self.directory.name)

    def test_generate_writes_a_dataset_and_audits_cleanly(self) -> None:
        out = self.dir / "nested" / "traces.jsonl"
        self.assertEqual(traces.main(["--generate", "4", "--out", str(out)]), 0)
        self.assertTrue(out.is_file())
        self.assertEqual(traces.main(["--audit", str(out)]), 0)

    def test_score_exits_zero_for_a_sound_trace_and_one_for_a_bad_step(self) -> None:
        good = self.dir / "good.txt"
        bad = self.dir / "bad.txt"
        good.write_text(GOOD_TRACE)
        bad.write_text(BAD_STEP_TRACE)
        self.assertEqual(traces.main(["--score", str(good), "--prompt", "2*x + 3 = 7",
                                      "--expected", "2"]), 0)
        self.assertEqual(traces.main(["--score", str(bad), "--prompt", "2*x + 3 = 7",
                                      "--expected", "2"]), 1)

    def test_missing_dataset_is_an_error_not_an_empty_success(self) -> None:
        self.assertEqual(traces.main(["--audit", str(self.dir / "absent.jsonl")]), 2)

    def test_no_arguments_prints_help(self) -> None:
        self.assertEqual(traces.main([]), 2)

    def test_audit_refuses_a_tampered_file(self) -> None:
        out = self.dir / "traces.jsonl"
        traces.main(["--generate", "2", "--out", str(out)])
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        rows[0]["steps"][-1]["equation"] = "x = 12345"
        out.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        self.assertEqual(traces.main(["--audit", str(out)]), 1)


if __name__ == "__main__":
    unittest.main()
