"""Tests for the registry-driven curriculum bridge.

The bridge is what turns "111 topics are blocked by a literal allowlist" into
"those topics can become training data". Because it widens what may enter
training, the adversarial tests matter more than the happy path: a tampered
answer, a tampered prompt and a topic without a verifier must all be refused.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ultron_core.data_generation as data_generation  # noqa: E402
from tools import curriculum_bridge as bridge  # noqa: E402

TOPIC = "fraction_operations"


def _factory_and_verifier(topic: str = TOPIC):
    factories, verifiers, failures = bridge._load_modules()
    assert not failures, failures
    return factories[topic], verifiers[topic]


class RegistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        data_generation.register_bridged_topics(set())

    def tearDown(self) -> None:
        data_generation.register_bridged_topics(set())

    def test_default_state_is_empty(self) -> None:
        self.assertEqual(data_generation.BRIDGED_TOPICS, frozenset())
        self.assertFalse(data_generation.example_topic_accepted(TOPIC))

    def test_core_topics_cannot_be_registered_as_bridged(self) -> None:
        with self.assertRaises(ValueError):
            data_generation.register_bridged_topics({"arithmetic"})

    def test_empty_names_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            data_generation.register_bridged_topics({""})

    def test_registration_is_additive_in_the_bridge(self) -> None:
        bridge.build_examples(("fraction_operations",), count=1, seed=1)
        bridge.build_examples(("exponents",), count=1, seed=1)
        self.assertIn("fraction_operations", data_generation.BRIDGED_TOPICS)
        self.assertIn("exponents", data_generation.BRIDGED_TOPICS)


class TopicSelectionTests(unittest.TestCase):
    def test_core_topics_are_not_bridge_candidates(self) -> None:
        topics = bridge.bridgeable_topics()
        for core in data_generation.SUPPORTED_TOPICS:
            self.assertNotIn(core, topics)
        self.assertGreater(len(topics), 100, "the bridge should reach most of the registry")


class GenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        data_generation.register_bridged_topics(set())

    def tearDown(self) -> None:
        data_generation.register_bridged_topics(set())

    def test_examples_satisfy_the_stored_example_contract(self) -> None:
        examples = bridge.build_examples((TOPIC,), count=2, seed=1)
        self.assertEqual(len(examples), 2)
        for index, example in enumerate(examples):
            self.assertIsInstance(example, data_generation.MathExample)
            self.assertEqual(example.topic, TOPIC)
            self.assertEqual(example.index, index)
            self.assertEqual(example.exact_answer, example.target_text)
            self.assertEqual(example.validation_status, "semantically_checked")
            self.assertIn("tools.math_generators:", example.provenance)
            self.assertIn("verifier", dict(example.generation_parameters))
            self.assertTrue(len(example.example_id) == 64)

    def test_generation_is_deterministic(self) -> None:
        first = bridge.build_examples((TOPIC,), count=2, seed=5)
        second = bridge.build_examples((TOPIC,), count=2, seed=5)
        self.assertEqual([e.to_dict() for e in first], [e.to_dict() for e in second])

    def test_unknown_topic_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            bridge.build_examples(("astrology",), count=1, seed=1)

    def test_empty_topic_list_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            bridge.build_examples((), count=1, seed=1)

    def test_zero_count_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            bridge.build_examples((TOPIC,), count=0, seed=1)

    def test_prompt_and_answer_are_recorded_as_generated(self) -> None:
        factory, verifier = _factory_and_verifier()
        sample = factory(seed=7)
        example = bridge.build_examples((TOPIC,), count=1, seed=7)[0]
        self.assertEqual(example.input_text, sample["problem"].strip())
        self.assertEqual(example.exact_answer, sample["answer"].strip())


class AdversarialTests(unittest.TestCase):
    """A widened gate is only safe if corruption is actually caught."""

    def setUp(self) -> None:
        self.factory, self.verifier = _factory_and_verifier()
        self.sample = self.factory(seed=3)

    def _errors(self, sample) -> list[str]:
        return bridge.validate_sample(TOPIC, sample, self.verifier)

    def test_genuine_sample_is_accepted(self) -> None:
        self.assertEqual(self._errors(self.sample), [])

    def test_tampered_answer_is_caught_by_the_generator_verifier(self) -> None:
        tampered = dict(self.sample, answer="999/1000")
        errors = self._errors(tampered)
        self.assertTrue(any("verifier rejected" in error for error in errors), errors)

    def test_tampered_prompt_is_caught(self) -> None:
        tampered = dict(self.sample, problem="Calculate 1/1 + 1/1 and simplify.")
        errors = self._errors(tampered)
        self.assertTrue(any("verifier rejected" in error for error in errors), errors)

    def test_wrong_topic_label_is_refused(self) -> None:
        errors = self._errors(dict(self.sample, topic="exponents"))
        self.assertTrue(any("!= " in error for error in errors), errors)

    def test_answer_echoing_the_prompt_is_refused(self) -> None:
        errors = self._errors(dict(self.sample, answer=self.sample["problem"]))
        self.assertTrue(any("answer is the prompt" in error for error in errors), errors)

    def test_missing_verifier_name_is_refused(self) -> None:
        errors = self._errors(dict(self.sample, verifier=""))
        self.assertTrue(any("does not name a verifier" in error for error in errors), errors)

    def test_missing_steps_are_refused(self) -> None:
        errors = self._errors(dict(self.sample, steps=[]))
        self.assertTrue(any("no worked steps" in error for error in errors), errors)

    def test_oversized_prompt_is_refused(self) -> None:
        errors = self._errors(dict(self.sample, problem="x" * (bridge.MAX_PROMPT_CHARS + 1)))
        self.assertTrue(any("prompt length" in error for error in errors), errors)

    def test_oversized_answer_is_refused(self) -> None:
        errors = self._errors(dict(self.sample, answer="9" * (bridge.MAX_ANSWER_CHARS + 1)))
        self.assertTrue(any("answer length" in error for error in errors), errors)

    def test_non_mapping_is_refused(self) -> None:
        self.assertEqual(bridge.validate_sample(TOPIC, "not a sample", self.verifier),
                         ["sample is not a mapping"])


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        data_generation.register_bridged_topics(set())

    def tearDown(self) -> None:
        data_generation.register_bridged_topics(set())

    def test_report_accepts_almost_everything_it_lists(self) -> None:
        payload = bridge.report(samples=1, seed=1)
        self.assertEqual(payload["bridgeable_topics"], len(payload["accepted"]))
        self.assertEqual(payload["rejected_topics"], 0, payload["rejected_detail"])
        self.assertGreater(payload["accepted_topics"], 100)

    def test_cli_report_runs(self) -> None:
        self.assertEqual(bridge.main(["--report", "--samples", "1"]), 0)

    def test_cli_topic_prints_a_verified_row(self) -> None:
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = bridge.main(["--topic", TOPIC, "--samples", "1", "--seed", "2"])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue().splitlines()[0])
        self.assertEqual(payload["topic"], TOPIC)
        self.assertTrue(payload["answer"])


class NoGlobalStateLeakTests(unittest.TestCase):
    def test_readiness_probing_restores_the_default_registry(self) -> None:
        from tools.curriculum_readiness import build_report

        data_generation.register_bridged_topics(set())
        build_report(samples=1, base_seed=1, probe_validation=True)
        self.assertEqual(data_generation.BRIDGED_TOPICS, frozenset(),
                         "a measurement tool must not leave topics registered")


class ReasoningStyleTests(unittest.TestCase):
    """Step-by-step targets: the model learns the generator's worked steps.

    This is the from-scratch version of "thinking": no hidden reasoning channel,
    no external model - just supervised traces whose final line is scored.
    """

    def setUp(self) -> None:
        data_generation.register_bridged_topics(set())

    def tearDown(self) -> None:
        data_generation.register_bridged_topics(set())

    def test_reasoning_target_has_steps_then_the_verified_answer(self) -> None:
        example = bridge.build_examples((TOPIC,), count=1, seed=4, style="reasoning")[0]
        lines = example.target_text.splitlines()
        self.assertTrue(lines[0].startswith("step: "))
        self.assertTrue(lines[-1].startswith("answer:"))
        self.assertEqual(bridge.parse_final_answer(example.target_text), example.exact_answer)

    def test_exact_answer_stays_the_raw_answer(self) -> None:
        example = bridge.build_examples((TOPIC,), count=1, seed=4, style="reasoning")[0]
        self.assertNotIn("step:", example.exact_answer)
        self.assertEqual(example.exact_answer, example.exact_answer.strip())

    def test_style_is_recorded_in_generation_parameters(self) -> None:
        example = bridge.build_examples((TOPIC,), count=1, seed=4, style="reasoning")[0]
        self.assertEqual(dict(example.generation_parameters)["style"], "reasoning")

    def test_styles_produce_different_targets(self) -> None:
        answer = bridge.build_examples((TOPIC,), count=1, seed=4, style="answer")[0]
        reasoning = bridge.build_examples((TOPIC,), count=1, seed=4, style="reasoning")[0]
        self.assertNotEqual(answer.target_text, reasoning.target_text)
        self.assertEqual(answer.exact_answer, reasoning.exact_answer)

    def test_unknown_style_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            bridge.build_examples((TOPIC,), count=1, seed=1, style="chain-of-thought")

    def test_parse_is_strict_about_the_answer_line(self) -> None:
        self.assertIsNone(bridge.parse_final_answer("5/24"))
        self.assertIsNone(bridge.parse_final_answer("step: x\nno answer here"))
        self.assertIsNone(bridge.parse_final_answer("answer:"))
        self.assertIsNone(bridge.parse_final_answer(""))
        self.assertEqual(bridge.parse_final_answer("step: x\nanswer: 5/24\n"), "5/24")

    def test_step_budget_is_enforced(self) -> None:
        sample = _factory_and_verifier()[0](seed=2)
        too_many = dict(sample, steps=[f"step {i}" for i in range(bridge.MAX_REASONING_STEPS + 1)])
        with self.assertRaises(ValueError):
            bridge.reasoning_target(too_many)

    def test_oversized_step_is_refused(self) -> None:
        sample = _factory_and_verifier()[0](seed=2)
        with self.assertRaises(ValueError):
            bridge.reasoning_target(dict(sample, steps=["x" * (bridge.MAX_STEP_CHARS + 1)]))

    def test_missing_steps_are_refused(self) -> None:
        sample = _factory_and_verifier()[0](seed=2)
        with self.assertRaises(ValueError):
            bridge.reasoning_target(dict(sample, steps=[]))


if __name__ == "__main__":
    unittest.main()
