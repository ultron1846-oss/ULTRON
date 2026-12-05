"""Tests for the adversarial reasoning protocol: schema, ordering and rendering."""

import json
import tempfile
import unittest
from pathlib import Path

from ultron_core.reasoning_protocol import (
    REQUIRED_PHASES,
    REQUIRED_VECTORS,
    ProtocolError,
    default_protocol,
    protocol_from_dict,
    load_protocol,
    render_system_prompt,
    render_task,
)

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ROOT / "config" / "reasoning_prompts.json"


def payload():
    return json.loads(SHIPPED.read_text(encoding="utf-8"))


class ShippedProtocolTest(unittest.TestCase):
    def test_the_committed_protocol_loads_and_has_the_required_phases(self):
        protocol = load_protocol(SHIPPED)
        self.assertEqual(tuple(phase.name for phase in protocol.phases), REQUIRED_PHASES)
        self.assertGreaterEqual(protocol.min_hypotheses, 3)

    def test_every_attack_vector_is_present(self):
        vectors = " ".join(load_protocol(SHIPPED).phase("red_team").vectors).lower()
        for vector in REQUIRED_VECTORS:
            self.assertIn(vector, vectors)

    def test_the_built_in_default_is_valid(self):
        protocol = default_protocol()
        self.assertEqual(tuple(phase.name for phase in protocol.phases), REQUIRED_PHASES)
        self.assertEqual(protocol.describe()["phases"], list(REQUIRED_PHASES))

    def test_the_default_and_the_shipped_file_agree_on_shape(self):
        shipped = load_protocol(SHIPPED)
        self.assertEqual(shipped.describe()["phases"], default_protocol().describe()["phases"])


class ValidationTest(unittest.TestCase):
    def test_a_missing_phase_is_refused(self):
        bad = payload()
        bad["phases"] = [phase for phase in bad["phases"] if phase["name"] != "red_team"]
        with self.assertRaises(ProtocolError) as raised:
            protocol_from_dict(bad)
        self.assertIn("exactly", str(raised.exception))

    def test_phase_order_matters(self):
        bad = payload()
        bad["phases"] = list(reversed(bad["phases"]))
        with self.assertRaises(ProtocolError):
            protocol_from_dict(bad)

    def test_an_extra_phase_is_refused(self):
        bad = payload()
        bad["phases"].append({"name": "bonus", "title": "Extra", "instructions": ["x"]})
        with self.assertRaises(ProtocolError):
            protocol_from_dict(bad)

    def test_unknown_keys_are_refused(self):
        bad = payload()
        bad["temperature"] = 0.7
        with self.assertRaises(ProtocolError):
            protocol_from_dict(bad)
        bad = payload()
        bad["phases"][0]["model"] = "some-model"
        with self.assertRaises(ProtocolError):
            protocol_from_dict(bad)

    def test_too_few_attack_vectors_are_refused(self):
        bad = payload()
        bad["phases"][2]["vectors"] = ["logic"]
        with self.assertRaises(ProtocolError):
            protocol_from_dict(bad)

    def test_vectors_must_cover_the_required_ground(self):
        bad = payload()
        bad["phases"][2]["vectors"] = ["one", "two", "three", "four"]
        with self.assertRaises(ProtocolError) as raised:
            protocol_from_dict(bad)
        self.assertIn("vectors", str(raised.exception))

    def test_a_protocol_that_permits_fabrication_is_refused(self):
        bad = payload()
        bad["output_rules"] = ["Be helpful.", "Answer concisely."]
        with self.assertRaises(ProtocolError) as raised:
            protocol_from_dict(bad)
        message = str(raised.exception).lower()
        self.assertIn("forbid", message)
        self.assertIn("fabricat", message)
        # The refusal must name the missing rule, not just fail somewhere.
        self.assertNotIn("phases", message)
        self.assertNotIn("vectors", message)

    def test_empty_parts_are_refused(self):
        bad = payload()
        bad["system"] = "   "
        with self.assertRaises(ProtocolError):
            protocol_from_dict(bad)
        bad = payload()
        bad["phases"][0]["instructions"] = []
        with self.assertRaises(ProtocolError):
            protocol_from_dict(bad)
        bad = payload()
        bad["min_hypotheses"] = 1
        with self.assertRaises(ProtocolError):
            protocol_from_dict(bad)

    def test_wrong_schema_version_and_types(self):
        for version in (2, True, "1"):
            with self.subTest(version=version):
                bad = payload()
                bad["schema_version"] = version
                with self.assertRaises(ProtocolError):
                    protocol_from_dict(bad)
        with self.assertRaises(ProtocolError):
            protocol_from_dict([])  # type: ignore[arg-type]

    def test_unreadable_files_are_loud(self):
        with self.assertRaises(ProtocolError):
            load_protocol(ROOT / "config" / "absent.json")
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / "broken.json"
            broken.write_text("{oops", encoding="utf-8")
            with self.assertRaises(ProtocolError):
                load_protocol(broken)


class RenderingTest(unittest.TestCase):
    def setUp(self):
        self.protocol = load_protocol(SHIPPED)

    def test_the_system_prompt_contains_every_phase_in_order(self):
        text = render_system_prompt(self.protocol)
        positions = [text.index(phase.title) for phase in self.protocol.phases]
        self.assertEqual(positions, sorted(positions))
        for rule in self.protocol.output_rules:
            self.assertIn(rule, text)

    def test_the_task_carries_the_question_verbatim(self):
        question = "What is  17 + 26?  (Show the working)"
        rendered = render_task(self.protocol, question)
        self.assertIn(question, rendered)
        self.assertTrue(rendered.startswith(self.protocol.system))

    def test_an_empty_question_is_refused(self):
        for question in ("", "   ", None):
            with self.subTest(question=question):
                with self.assertRaises(ProtocolError):
                    render_task(self.protocol, question)  # type: ignore[arg-type]

    def test_phase_lookup(self):
        self.assertEqual(self.protocol.phase("synthesis").name, "synthesis")
        with self.assertRaises(ProtocolError):
            self.protocol.phase("vibes")

    def test_red_team_renders_its_vectors_numbered(self):
        rendered = self.protocol.phase("red_team").render()
        self.assertIn("1.", rendered)
        self.assertIn("4.", rendered)


if __name__ == "__main__":
    unittest.main()
