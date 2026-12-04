"""The public site must only claim what the repository can verify.

Two failure modes are guarded here:

1. A count that drifts from the code it describes. The site said "seven narrow
   exact-synthetic topics" while ``SUPPORTED_TOPICS`` held eight, because the
   string was hand-written and nothing tied it to the allowlist.
2. A global claim the static site cannot know. "The neural model is not
   trained" is a statement about the owner's private Google Drive, not about
   anything this repository contains. The site now states what is checkable:
   no trained checkpoint is published *here*.

AUDIT reference: docs/AUDIT_2026-12-03_BINDING_CONSTRAINT.md, findings M31/M32.
"""

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app.js"
INDEX = ROOT / "index.html"

NUMBER_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
    13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen",
    18: "eighteen", 19: "nineteen", 20: "twenty",
}

WEIGHT_SUFFIXES = (".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".onnx", ".h5")


def _allowlist() -> tuple[str, ...]:
    from ultron_core.data_generation import SUPPORTED_TOPICS

    return SUPPORTED_TOPICS


class TopicCountClaimTests(unittest.TestCase):
    def test_site_states_the_real_allowlist_size(self) -> None:
        """The spelled-out count in the site must equal len(SUPPORTED_TOPICS)."""
        count = len(_allowlist())
        self.assertIn(count, NUMBER_WORDS, f"extend NUMBER_WORDS to cover {count}")
        app = APP.read_text(encoding="utf-8")
        match = re.search(r"(\w+) narrow exact-synthetic topics", app)
        self.assertIsNotNone(match, "the site should still describe the training topics")
        self.assertEqual(
            match.group(1),
            NUMBER_WORDS[count],
            f"site says '{match.group(1)}' but the training allowlist has {count} topics",
        )

    def test_site_no_longer_hedges_with_a_hand_written_count_sentence(self) -> None:
        app = APP.read_text(encoding="utf-8")
        self.assertNotIn("seven narrow exact-synthetic topics", app)


class VerifiableClaimTests(unittest.TestCase):
    """Negative claims must be about the repository, not about the owner's machine."""

    def setUp(self) -> None:
        self.app = APP.read_text(encoding="utf-8")
        self.index = INDEX.read_text(encoding="utf-8")

    def test_site_does_not_assert_the_model_is_untrained_globally(self) -> None:
        for phrase in (
            "The neural model is not trained",
            "No weights have been trained",
            "no trained weights or optimizer state exist",
        ):
            self.assertNotIn(phrase, self.app, f"unverifiable global claim: {phrase}")

    def test_site_claims_are_scoped_to_this_repository(self) -> None:
        self.assertIn("No trained checkpoint is published in this repository", self.app)
        self.assertIn("No trained weights are published in this repository", self.app)

    def test_training_status_pill_is_preserved(self) -> None:
        """Four test suites pin this string; removing it breaks the contract."""
        self.assertIn("MODEL TRAINING DISABLED", self.app)

    def test_index_still_limits_its_claim_to_the_page(self) -> None:
        self.assertIn("The public site does not run model training.", self.index)


class ClaimMatchesRealityTests(unittest.TestCase):
    def test_no_weights_are_committed(self) -> None:
        """If this ever changes, the site's 'not published here' wording must change too."""
        listing = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.split()
        tracked = [name for name in listing if name.lower().endswith(WEIGHT_SUFFIXES)]
        self.assertEqual(tracked, [], f"weight artifacts committed: {tracked}")

    def test_no_release_is_claimed(self) -> None:
        app = APP.read_text(encoding="utf-8")
        self.assertNotIn("release is available", app)
        self.assertNotIn("download the trained", app)


if __name__ == "__main__":
    unittest.main()
