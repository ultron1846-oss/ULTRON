"""Tests for the retrying download helper used by the dataset importers."""

import io
import unittest
import urllib.error
from unittest import mock

from tools import import_deepmind_math, import_open_math_dataset
from tools.retry_fetch import (
    DEFAULT_ATTEMPTS,
    FetchError,
    backoff_schedule,
    is_retryable,
    open_with_retry,
)


class Response(io.BytesIO):
    """A minimal stand-in for the object urlopen returns."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False


def opener_sequence(errors, payload=b"ok"):
    """An opener that raises each error in turn, then succeeds."""
    calls = []

    def opener(url, timeout=60):
        calls.append(url)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return Response(payload)

    return opener, calls


def http_error(code):
    return urllib.error.HTTPError("https://example.test/x", code, "boom", {}, None)  # type: ignore[arg-type]


class ClassificationTest(unittest.TestCase):
    def test_server_and_rate_limit_errors_are_retryable(self):
        self.assertTrue(is_retryable(http_error(503)))
        self.assertTrue(is_retryable(http_error(500)))
        self.assertTrue(is_retryable(http_error(429)))

    def test_client_errors_are_not_retryable(self):
        for code in (400, 401, 403, 404, 410):
            with self.subTest(code=code):
                self.assertFalse(is_retryable(http_error(code)))

    def test_connection_and_timeout_errors_are_retryable(self):
        self.assertTrue(is_retryable(urllib.error.URLError("dns")))
        self.assertTrue(is_retryable(TimeoutError()))
        self.assertTrue(is_retryable(ConnectionResetError()))

    def test_backoff_grows_geometrically(self):
        self.assertEqual(backoff_schedule(4, 1.0), [1.0, 2.0, 4.0])
        self.assertEqual(backoff_schedule(1, 1.0), [])
        with self.assertRaises(FetchError):
            backoff_schedule(0)


class RetryTest(unittest.TestCase):
    def test_a_healthy_download_makes_one_call(self):
        opener, calls = opener_sequence([])
        response = open_with_retry("u", opener=opener, sleep=lambda _: None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(response.read(), b"ok")

    def test_transient_failures_are_retried_then_succeed(self):
        opener, calls = opener_sequence([http_error(503), TimeoutError()])
        slept: list[float] = []
        response = open_with_retry("u", opener=opener, sleep=slept.append)
        self.assertEqual(len(calls), 3)
        self.assertEqual(slept, [1.5, 3.0])
        self.assertEqual(response.read(), b"ok")

    def test_rate_limit_is_retried(self):
        opener, calls = opener_sequence([http_error(429)])
        open_with_retry("u", opener=opener, sleep=lambda _: None)
        self.assertEqual(len(calls), 2)

    def test_a_missing_page_is_not_retried(self):
        opener, calls = opener_sequence([http_error(404)])
        with self.assertRaises(urllib.error.HTTPError):
            open_with_retry("u", opener=opener, sleep=lambda _: None)
        self.assertEqual(len(calls), 1)

    def test_exhausting_the_budget_reports_the_last_error(self):
        opener, calls = opener_sequence([http_error(503)] * DEFAULT_ATTEMPTS)
        with self.assertRaises(FetchError) as raised:
            open_with_retry("u", opener=opener, sleep=lambda _: None)
        self.assertEqual(len(calls), DEFAULT_ATTEMPTS)
        self.assertIn("after 3 attempts", str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, urllib.error.HTTPError)

    def test_attempts_can_be_raised_and_lowered(self):
        opener, calls = opener_sequence([http_error(503)] * 5)
        with self.assertRaises(FetchError):
            open_with_retry("u", opener=opener, attempts=5, sleep=lambda _: None)
        self.assertEqual(len(calls), 5)
        with self.assertRaises(FetchError):
            open_with_retry("u", opener=opener, attempts=0)

    def test_a_non_callable_opener_is_refused(self):
        with self.assertRaises(FetchError):
            open_with_retry("u", opener=None)  # type: ignore[arg-type]


class ImporterWiringTest(unittest.TestCase):
    """The default openers must actually retry, not just the helper in isolation."""

    def test_open_math_opener_retries_and_sends_a_user_agent(self):
        seen = []

        def fake_urlopen(request, timeout=60):
            seen.append(request)
            if len(seen) < 3:
                raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)  # type: ignore[arg-type]
            return Response(b"payload")

        with mock.patch.object(import_open_math_dataset.urllib.request, "urlopen", fake_urlopen), \
                mock.patch("tools.retry_fetch.time.sleep", lambda _: None):
            response = import_open_math_dataset._opener("https://example.test/file", timeout=5)
        self.assertEqual(len(seen), 3)
        self.assertEqual(response.read(), b"payload")
        self.assertIn("ultron-importer/", seen[0].get_header("User-agent"))

    def test_open_math_opener_does_not_retry_a_missing_file(self):
        seen = []

        def fake_urlopen(request, timeout=60):
            seen.append(request)
            raise urllib.error.HTTPError(request.full_url, 404, "missing", {}, None)  # type: ignore[arg-type]

        with mock.patch.object(import_open_math_dataset.urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(urllib.error.HTTPError):
                import_open_math_dataset._opener("https://example.test/file", timeout=5)
        self.assertEqual(len(seen), 1)

    def test_deepmind_archive_download_retries(self):
        seen = []

        def fake_urlopen(url, timeout=120):
            seen.append(url)
            if len(seen) == 1:
                raise TimeoutError("slow")
            return Response(b"tarball")

        with mock.patch("urllib.request.urlopen", fake_urlopen), \
                mock.patch("tools.retry_fetch.time.sleep", lambda _: None):
            payload = import_deepmind_math._fetch_archive("a" * 40)
        self.assertEqual(payload, b"tarball")
        self.assertEqual(len(seen), 2)
        self.assertIn("codeload.github.com", seen[0])


if __name__ == "__main__":
    unittest.main()
