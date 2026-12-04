"""Export and Hub-publish tests for a verified ULTRON checkpoint.

The export has to be checkable on its own terms: the safetensors file must load
back to exactly the model that was saved (tied weights declared, never silently
dropped), the config must match the checkpoint, the card must not claim a
capability the metadata does not record, and the upload body must be the bytes
the Hub's commit API asks for. The upload itself is exercised against a fake
opener: no test here touches the network or needs a Hugging Face credential.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from tools.publish_checkpoint_to_hugging_face import (
    PUBLIC_WARNING,
    TOKEN_ENV_NAMES,
    build_model_repository,
    publish,
    resolve_token,
)
from ultron_core.checkpoint import save_checkpoint
from ultron_core.config import NeuroSparseConfig
from ultron_core.math_tokenizer import MathVocabulary
from ultron_core.model import NeuroSparseModel

TOKEN = "hf_secret_value_that_must_never_leak"


def tiny_config(vocab_size: int | None = None) -> NeuroSparseConfig:
    return NeuroSparseConfig(
        vocab_size=vocab_size if vocab_size is not None else len(MathVocabulary.default()),
        hidden_size=32,
        num_layers=2,
        num_experts=4,
        top_k=2,
        expert_multiplier=2,
        max_sequence_length=32,
        num_attention_heads=4,
        fast_memory_slots=8,
        dropout=0.0,
    )


def write_checkpoint(directory: Path, *, step: int = 0, vocab_size: int | None = None):
    torch.manual_seed(0)
    config = tiny_config(vocab_size)
    model = NeuroSparseModel(config)
    path = directory / "brain.pt"
    saved = save_checkpoint(path, model, config, step=step)
    return path, model, config, saved["sha256"]


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8") if payload else b""
        self.status = 200

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    """Records every request; returns canned payloads in order."""

    def __init__(self, responses=None):
        self.calls: list[dict] = []
        self.responses = list(responses or [])

    def open(self, request, timeout=None):  # noqa: ARG002 - urllib signature
        body = request.data
        if hasattr(body, "read"):
            body = body.read()
        self.calls.append({
            "method": request.get_method(),
            "url": request.full_url,
            "headers": {str(key).lower(): value for key, value in request.header_items()},
            "body": body or b"",
        })
        return FakeResponse(self.responses.pop(0) if self.responses else {})


class ModelRepositoryBuildTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.checkpoint, self.model, self.config, self.digest = write_checkpoint(self.root, step=12)
        self.out = self.root / "hub"

    def build(self, **kwargs):
        return build_model_repository(
            self.checkpoint, kwargs.pop("out", self.out),
            repo_id="owner/ultron", log=lambda message: None, **kwargs
        )

    def test_expected_files_are_written(self):
        report = self.build()
        names = {item["name"] for item in report["files"]}
        self.assertEqual(names, {
            "model.safetensors", "config.json", "README.md", "vocab.json",
            "tokenizer_config.json", "ultron_checkpoint.json", "LICENSE",
            "CHECKSUMS.sha256",
        })
        for item in report["files"]:
            self.assertEqual(item["bytes"], (self.out / item["name"]).stat().st_size)

    def test_weights_round_trip_and_tied_weights_are_declared(self):
        from safetensors.torch import load_file

        report = self.build()
        stored = load_file(str(self.out / "model.safetensors"))
        state = self.model.state_dict()
        missing = sorted(set(state) - set(stored))
        self.assertEqual(missing, ["lm_head.weight"])
        self.assertEqual(report["tied_weights"], [{"alias": "lm_head.weight", "stored_as": "embedding.weight"}])
        for name, tensor in stored.items():
            self.assertTrue(torch.equal(tensor, state[name]), msg=name)

    def test_declared_ties_reconstruct_a_strict_model(self):
        from safetensors.torch import load_file

        self.build()
        document = json.loads((self.out / "config.json").read_text(encoding="utf-8"))
        rebuilt = NeuroSparseModel(NeuroSparseConfig(**document["ultron"]["config"]))
        state = load_file(str(self.out / "model.safetensors"))
        for alias in document["ultron"]["tied_weights"]:
            state[alias["alias"]] = state[alias["stored_as"]]
        rebuilt.load_state_dict(state, strict=True)
        original = self.model.state_dict()
        for name, tensor in rebuilt.state_dict().items():
            self.assertTrue(torch.equal(tensor, original[name]), msg=name)

    def test_config_matches_the_checkpoint_and_is_honest_about_transformers(self):
        self.build()
        document = json.loads((self.out / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(document["architectures"], ["UltronNeuroSparseForCausalLM"])
        self.assertEqual(document["model_type"], "ultron-neurosparse")
        self.assertTrue(document["tie_word_embeddings"])
        self.assertNotIn("auto_map", document)
        self.assertEqual(document["ultron"]["checkpoint_sha256"], self.digest)
        self.assertEqual(document["ultron"]["training_steps"], 12)
        self.assertEqual(document["ultron"]["config"], self.config.to_dict())
        self.assertFalse(document["ultron"]["transformers_compatible"])
        self.assertEqual(document["hidden_size"], self.config.hidden_size)

    def test_checksums_cover_every_file(self):
        self.build()
        listed = {}
        for line in (self.out / "CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            listed[name] = digest
        on_disk = {path.name for path in self.out.iterdir() if path.is_file()}
        self.assertEqual(set(listed), on_disk - {"CHECKSUMS.sha256"})
        for name, digest in listed.items():
            self.assertEqual(digest, sha256_of(self.out / name), msg=name)

    def test_vocabulary_is_exported_only_when_it_can_be_proven(self):
        self.build()
        document = json.loads((self.out / "vocab.json").read_text(encoding="utf-8"))
        self.assertEqual(document["tokens"], list(MathVocabulary.default().tokens))
        other = self.root / "narrow.pt"
        torch.manual_seed(1)
        narrow_config = tiny_config(vocab_size=len(MathVocabulary.default()) - 3)
        save_checkpoint(other, NeuroSparseModel(narrow_config), narrow_config, step=1)
        report = build_model_repository(other, self.root / "hub-narrow", log=lambda message: None)
        self.assertFalse((self.root / "hub-narrow" / "vocab.json").exists())
        self.assertIn("tokenizer_config.json", {item["name"] for item in report["files"]})

    def test_export_is_byte_deterministic(self):
        self.build()
        self.build(out=self.root / "hub-again")
        for name in ("model.safetensors", "config.json", "README.md", "ultron_checkpoint.json"):
            self.assertEqual(
                sha256_of(self.out / name), sha256_of(self.root / "hub-again" / name), msg=name
            )

    def test_trained_checkpoint_reports_steps_without_a_capability_claim(self):
        self.build()
        card = (self.out / "README.md").read_text(encoding="utf-8")
        self.assertIn("12 training steps", card)
        self.assertIn("not a capability claim", card)
        self.assertIn(self.digest, card)
        self.assertIn("`AutoModelForCausalLM.from_pretrained(...)` does **not** work", card)

    def test_untrained_checkpoint_says_so_in_the_first_paragraph(self):
        fresh = self.root / "fresh.pt"
        torch.manual_seed(2)
        save_checkpoint(fresh, NeuroSparseModel(self.config), self.config, step=0)
        messages: list[str] = []
        report = build_model_repository(
            fresh, self.root / "hub-fresh", log=messages.append
        )
        self.assertTrue(report["untrained"])
        self.assertEqual(report["step"], 0)
        card = (self.root / "hub-fresh" / "README.md").read_text(encoding="utf-8")
        self.assertIn("**Untrained: zero training steps", card)
        self.assertIn("every output this model produces is meaningless", card)
        self.assertIn("untrained", card.split("---")[1])
        self.assertTrue(any("zero training steps" in message for message in messages))

    def test_provenance_records_the_checkpoint_not_a_training_run(self):
        self.build()
        provenance = json.loads((self.out / "ultron_checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(provenance["checkpoint_sha256"], self.digest)
        self.assertEqual(provenance["checkpoint_step"], 12)
        self.assertFalse(provenance["training_performed_by_exporter"])
        self.assertFalse(provenance["untrained"])

    def test_non_empty_directory_is_refused_without_force(self):
        self.build()
        with self.assertRaises(FileExistsError):
            self.build()
        replaced = self.build(force=True)
        self.assertEqual(replaced["status"], "built")

    def test_missing_checkpoint_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            build_model_repository(self.root / "absent.pt", self.root / "hub-x", log=lambda m: None)

    def test_corrupted_checkpoint_is_refused(self):
        data = bytearray(self.checkpoint.read_bytes())
        data[len(data) // 2] ^= 0xFF
        self.checkpoint.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "integrity"):
            build_model_repository(self.checkpoint, self.root / "hub-bad", log=lambda m: None)


class TokenResolutionTests(unittest.TestCase):
    """The owner's secret name must work; the ecosystem's names must too."""

    def test_the_literal_name_an_owner_may_prefer_is_accepted(self):
        self.assertIn("HUGGINGFACE_TOKEN", TOKEN_ENV_NAMES)
        self.assertEqual(resolve_token({"HUGGINGFACE_TOKEN": TOKEN}), TOKEN)
        self.assertEqual(resolve_token({"HF_TOKEN": TOKEN}), TOKEN)

    def test_first_accepted_name_wins(self):
        both = {"HF_TOKEN": "from_hf", "HUGGINGFACE_TOKEN": "from_literal"}
        self.assertEqual(resolve_token(both), "from_hf")

    def test_empty_values_count_as_absent(self):
        self.assertIsNone(resolve_token({"HUGGINGFACE_TOKEN": "   ", "HF_TOKEN": ""}))
        self.assertEqual(
            resolve_token({"HUGGINGFACE_TOKEN": "  ", "HF_TOKEN": "  " + TOKEN}), TOKEN
        )

    def test_colab_secret_store_is_consulted_by_every_name(self):
        def userdata(name):
            if name == "HUGGINGFACE_TOKEN":
                return TOKEN
            raise KeyError(name)

        self.assertEqual(resolve_token({}, userdata=userdata), TOKEN)

class PublishTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.checkpoint, _, _, _ = write_checkpoint(self.root, step=3)
        self.out = self.root / "hub"
        build_model_repository(self.checkpoint, self.out, repo_id="owner/ultron", log=lambda m: None)

    def publish(self, opener=None, **kwargs):
        kwargs.setdefault("log", lambda message: None)
        return publish(self.out, repo_id="owner/ultron", opener=opener, **kwargs)

    def test_missing_token_skips_instead_of_failing(self):
        opener = FakeOpener()
        summary = self.publish(opener=opener, token=None)
        self.assertEqual(summary["status"], "skipped")
        for name in TOKEN_ENV_NAMES:
            self.assertIn(name, summary["reason"])
        self.assertEqual(opener.calls, [])

    def test_dry_run_never_touches_the_network(self):
        opener = FakeOpener()
        summary = self.publish(opener=opener, token=TOKEN, dry_run=True)
        self.assertEqual(summary["status"], "dry-run")
        self.assertEqual(opener.calls, [])
        self.assertIsNone(summary["public_warning"])
        self.assertEqual(
            {item["name"] for item in summary["files"]},
            {path.name for path in self.out.iterdir() if path.is_file()},
        )

    def test_repository_is_created_privately_by_default(self):
        opener = FakeOpener([{"url": "https://huggingface.co/owner/ultron"}])
        summary = self.publish(opener=opener, token=TOKEN)
        create = opener.calls[0]
        self.assertEqual(create["method"], "POST")
        self.assertEqual(create["url"], "https://huggingface.co/api/repos/create")
        self.assertEqual(create["headers"]["authorization"], "Bearer " + TOKEN)
        payload = json.loads(create["body"])
        self.assertEqual(payload, {
            "name": "ultron", "type": "model", "private": True,
            "exist_ok": True, "organization": "owner",
        })
        self.assertEqual(summary["status"], "published")
        self.assertEqual(summary["repo_url"], "https://huggingface.co/owner/ultron")
        self.assertIsNone(summary["public_warning"])

    def test_public_repository_carries_the_warning(self):
        opener = FakeOpener([{}])
        summary = self.publish(opener=opener, token=TOKEN, private=False)
        self.assertEqual(json.loads(opener.calls[0]["body"])["private"], False)
        self.assertEqual(summary["public_warning"], PUBLIC_WARNING)

    def test_commit_uploads_exactly_the_built_files(self):
        opener = FakeOpener()
        self.publish(opener=opener, token=TOKEN)
        commit = opener.calls[1]
        self.assertEqual(commit["method"], "POST")
        self.assertEqual(
            commit["url"],
            "https://huggingface.co/api/models/owner/ultron/commit/main",
        )
        self.assertEqual(commit["headers"]["authorization"], "Bearer " + TOKEN)
        self.assertTrue(commit["headers"]["content-type"].startswith("multipart/form-data; boundary="))
        self.assertEqual(int(commit["headers"]["content-length"]), len(commit["body"]))

        body = commit["body"]
        expected = sorted(path.name for path in self.out.iterdir() if path.is_file())
        header_block = body.split(b"Content-Type: application/octet-stream\r\n\r\n", 1)[1]
        header_block = header_block.split(b"\r\n--", 1)[0]
        lines = [json.loads(line) for line in header_block.decode("utf-8").splitlines() if line]
        self.assertEqual(lines[0]["key"], "header")
        self.assertEqual(lines[0]["value"]["summary"], "Upload ULTRON checkpoint")
        self.assertEqual([line["value"]["path"] for line in lines[1:]], expected)
        for name in expected:
            self.assertIn(name.encode("utf-8"), body)
            self.assertIn((self.out / name).read_bytes()[:32], body)

    def test_selected_revision_is_used(self):
        opener = FakeOpener()
        self.publish(opener=opener, token=TOKEN, revision="v1")
        self.assertTrue(opener.calls[1]["url"].endswith("/commit/v1"))

    def test_token_never_appears_in_the_summary_or_log(self):
        messages: list[str] = []
        summary = publish(
            self.out, repo_id="owner/ultron", token=TOKEN, opener=FakeOpener(),
            log=messages.append,
        )
        self.assertNotIn(TOKEN, json.dumps(summary))
        self.assertNotIn(TOKEN, "\n".join(messages))

    def test_invalid_repository_identifier_is_rejected(self):
        for repo_id in ("", "   ", "two words/name"):
            with self.subTest(repo_id=repo_id):
                with self.assertRaises(ValueError):
                    publish(self.out, repo_id=repo_id, token=TOKEN, opener=FakeOpener())

    def test_missing_folder_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            publish(self.root / "absent", repo_id="owner/ultron", token=TOKEN)

    def test_empty_folder_is_rejected(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "no files"):
            publish(empty, repo_id="owner/ultron", token=TOKEN)


if __name__ == "__main__":
    unittest.main()
