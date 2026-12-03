"""Tests for the Drive -> GitHub checkpoint publisher."""

import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from tools.publish_checkpoint_to_github import (
    PUBLIC_WARNING,
    publish_checkpoint,
    resolve_token,
)


class FakeResponse:
    def __init__(self, status, payload):
        self.status = status
        self._body = json.dumps(payload).encode("utf-8") if payload is not None else b""

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    """Records requests and replays scripted responses, keyed by (method, suffix)."""

    def __init__(self, responses=None, default=None):
        self.calls = []
        self.responses = responses or {}
        self.default = default

    def open(self, request, timeout=None):
        body = request.data.read() if hasattr(request.data, "read") else request.data
        self.calls.append({
            "method": request.get_method(),
            "url": request.full_url,
            "headers": {k.lower(): v for k, v in request.header_items()},
            "body": body,
        })
        for (method, suffix), result in self.responses.items():
            if request.get_method() == method and request.full_url.endswith(suffix):
                if isinstance(result, urllib.error.HTTPError):
                    raise result
                status, payload = result
                return FakeResponse(status, payload)
        if self.default is not None:
            status, payload = self.default
            return FakeResponse(status, payload)
        raise AssertionError(f"unexpected request {request.get_method()} {request.full_url}")


def _not_found(url="https://api.github.com/repos/o/r/releases/tags/brain-latest"):
    return urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))


class TokenTests(unittest.TestCase):
    def test_environment_token_wins(self) -> None:
        self.assertEqual(resolve_token(env={"GITHUB_TOKEN": "abc123"}, userdata=None), "abc123")

    def test_userdata_is_used_when_env_is_empty(self) -> None:
        self.assertEqual(resolve_token(env={}, userdata=lambda name: "from-userdata"), "from-userdata")

    def test_missing_token_returns_none(self) -> None:
        self.assertIsNone(resolve_token(env={}, userdata=None))

    def test_userdata_errors_do_not_propagate(self) -> None:
        def broken(name):
            raise RuntimeError("secret store unavailable")

        self.assertIsNone(resolve_token(env={}, userdata=broken))


class PublishTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name) / "latest.pt"
        self.checkpoint.write_bytes(b"weights" * 100)
        self.info = Path(self.directory.name) / "brain-info.json"
        self.info.write_text('{"step": 12}', encoding="utf-8")
        self.logs = []

    def _log(self, message):
        self.logs.append(str(message))

    def test_no_token_skips_without_touching_the_network(self) -> None:
        opener = FakeOpener()
        with mock.patch.dict(os.environ, {}, clear=True):
            result = publish_checkpoint(
                self.checkpoint, repo="o/r", token=None, opener=opener, log=self._log
            )
        self.assertEqual(opener.calls, [])
        self.assertEqual(result["status"], "skipped")
        self.assertIn("GITHUB_TOKEN", result["reason"])

    def test_creates_release_then_uploads_checkpoint_and_metadata(self) -> None:
        opener = FakeOpener(
            responses={
                ("GET", "/releases/tags/brain-latest"): _not_found(),
                ("POST", "/releases"): (201, {"id": 7, "html_url": "https://github.com/o/r/releases/tag/brain-latest",
                                              "assets": []}),
                ("POST", "/releases/7/assets?name=latest.pt"): (201, {"browser_download_url": "https://x/latest.pt"}),
                ("POST", "/releases/7/assets?name=brain-info.json"): (201, {"browser_download_url": "https://x/brain-info.json"}),
            },
            default=(201, {}),
        )
        result = publish_checkpoint(
            self.checkpoint, repo="o/r", token="t0ken", extra_files=[self.info],
            opener=opener, log=self._log,
        )
        self.assertEqual(result["status"], "published")
        self.assertEqual([item["name"] for item in result["uploaded"]],
                         ["latest.pt", "brain-info.json"])
        uploads = [call for call in opener.calls if call["method"] == "POST"
                   and "/assets" in call["url"]]
        self.assertEqual(len(uploads), 2)
        self.assertTrue(all(call["url"].startswith("https://uploads.github.com") for call in uploads))
        self.assertTrue(all(call["headers"]["content-length"] == str(len(b"weights" * 100))
                            for call in uploads if call["url"].endswith("latest.pt")))

    def test_existing_asset_is_replaced_not_duplicated(self) -> None:
        opener = FakeOpener(
            responses={
                ("GET", "/releases/tags/brain-latest"): (200, {
                    "id": 9, "html_url": "https://x",
                    "assets": [{"id": 55, "name": "latest.pt"}],
                }),
                ("DELETE", "/releases/assets/55"): (204, {}),
                ("POST", "/releases/9/assets?name=latest.pt"): (201, {}),
            },
            default=(201, {}),
        )
        publish_checkpoint(self.checkpoint, repo="o/r", token="t", opener=opener, log=self._log)
        deleted = [call for call in opener.calls if call["method"] == "DELETE"]
        self.assertEqual(len(deleted), 1)
        self.assertIn("/releases/assets/55", deleted[0]["url"])
        self.assertTrue(any("replaced previous asset latest.pt" in line for line in self.logs))

    def test_oversized_checkpoint_is_rejected_before_any_request(self) -> None:
        opener = FakeOpener()
        from tools import publish_checkpoint_to_github as module

        with mock.patch.object(module, "MAX_ASSET_BYTES", 10):
            with self.assertRaises(ValueError):
                publish_checkpoint(self.checkpoint, repo="o/r", token="t", opener=opener)
        self.assertEqual(opener.calls, [])

    def test_missing_checkpoint_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            publish_checkpoint(Path(self.directory.name) / "nope.pt", repo="o/r", token="t")

    def test_bad_repo_slug_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            publish_checkpoint(self.checkpoint, repo="not-a-slug", token="t")

    def test_token_is_never_returned_or_logged(self) -> None:
        opener = FakeOpener(responses={
            ("GET", "/releases/tags/brain-latest"): (200, {"id": 1, "assets": []}),
            ("POST", "/releases/1/assets?name=latest.pt"): (201, {}),
        }, default=(201, {}))
        result = publish_checkpoint(self.checkpoint, repo="o/r", token="SECRET-TOKEN-VALUE",
                                    opener=opener, log=self._log)
        payload = json.dumps(result) + "".join(self.logs)
        self.assertNotIn("SECRET-TOKEN-VALUE", payload)

    def test_public_warning_is_always_in_the_summary(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            result = publish_checkpoint(self.checkpoint, repo="o/r", token=None,
                                        opener=FakeOpener(), log=self._log)
        self.assertEqual(result["public_warning"], PUBLIC_WARNING)
        self.assertIn("PUBLIC", PUBLIC_WARNING)

    def test_dry_run_reports_without_network(self) -> None:
        opener = FakeOpener()
        result = publish_checkpoint(self.checkpoint, repo="o/r", token="t", opener=opener,
                                    dry_run=True, log=self._log)
        self.assertEqual(result["status"], "dry-run")
        self.assertEqual(opener.calls, [])
        self.assertEqual(result["files"][0]["bytes"], 700)


if __name__ == "__main__":
    unittest.main()
