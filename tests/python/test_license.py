"""Licensing and weight-publication policy consistency.

A public repository without a license is "all rights reserved" by default, so
these tests keep the MIT grant, the package metadata, the README statement and
the outbound weight policy from drifting apart.
"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LICENSE = ROOT / "LICENSE"
README = ROOT / "README.md"
PACKAGE = ROOT / "package.json"


class LicenseFileTests(unittest.TestCase):
    def test_license_file_exists(self) -> None:
        self.assertTrue(LICENSE.is_file(), "repository must ship a LICENSE file")

    def test_license_is_mit_with_a_copyright_holder(self) -> None:
        text = LICENSE.read_text(encoding="utf-8")
        self.assertIn("MIT License", text)
        self.assertRegex(text, r"Copyright \(c\) \d{4} \S+")
        for phrase in ("Permission is hereby granted, free of charge",
                       "THE SOFTWARE IS PROVIDED \"AS IS\"",
                       "WITHOUT WARRANTY OF ANY KIND"):
            self.assertIn(phrase, text)

    def test_license_is_plain_ascii(self) -> None:
        text = LICENSE.read_text(encoding="utf-8")
        self.assertTrue(text.isascii(), "keep the legal text byte-identical to the template")


class PackageMetadataTests(unittest.TestCase):
    def test_package_json_declares_the_same_license(self) -> None:
        payload = json.loads(PACKAGE.read_text(encoding="utf-8"))
        self.assertEqual(payload.get("license"), "MIT")

    def test_package_stays_unpublished_but_licensed(self) -> None:
        payload = json.loads(PACKAGE.read_text(encoding="utf-8"))
        self.assertTrue(payload.get("private"), "this is an app, not an npm package")


class ReadmePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = README.read_text(encoding="utf-8")

    def test_readme_states_the_license_and_links_it(self) -> None:
        self.assertIn("MIT License", self.text)
        self.assertIn("](LICENSE)", self.text)

    def test_readme_documents_that_weights_may_be_public(self) -> None:
        self.assertIn("brain-latest", self.text)
        self.assertIn("PUBLISH_TO_GITHUB = False", self.text)
        self.assertIn("publish_checkpoint_to_github.py", self.text)

    def test_readme_records_the_supersession_explicitly(self) -> None:
        self.assertIn("supersedes the earlier", self.text)

    def test_website_claim_stays_consistent(self) -> None:
        """The site ships no weights, so this claim must still be true."""
        self.assertIn("public website still ships no weights", self.text)
        app = (ROOT / "app.js").read_text(encoding="utf-8")
        self.assertIn("MODEL TRAINING DISABLED", app)


class PublisherPolicyTests(unittest.TestCase):
    def test_publisher_warns_that_assets_are_public(self) -> None:
        from tools.publish_checkpoint_to_github import PUBLIC_WARNING

        self.assertIn("PUBLIC", PUBLIC_WARNING)

    def test_notebook_exposes_the_opt_out(self) -> None:
        notebook = json.loads((ROOT / "notebooks" / "ULTRON_TRAINING_COLAB.ipynb")
                              .read_text(encoding="utf-8"))
        source = "".join(
            "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        self.assertRegex(source, r"PUBLISH_TO_GITHUB\s*=\s*(?:True|False)")


if __name__ == "__main__":
    unittest.main()
