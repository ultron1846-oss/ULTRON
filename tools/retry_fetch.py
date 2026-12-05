"""Retry a network read when the failure is transient, and only then.

Both dataset importers download a single large file per run: sixty to a hundred and
twenty seconds of transfer, followed by parsing. A single 503 at the ten-second mark
used to throw all of that away, because the download was one unguarded
``urlopen`` call. This module adds the retry that was missing, with the two properties
that keep a retry from making things worse:

* **Only transient failures are retried.** A ``404`` means the URL is wrong, so
  retrying it three times just wastes twelve seconds and reports the same error; a
  ``503`` or a timeout means try again. ``429`` is retried because the server is
  explicitly asking for a pause.
* **Backoff grows.** Attempt *n* waits ``backoff * 2**(n-1)`` seconds, so a struggling
  server sees exponentially less traffic instead of three requests in a row.

The sleep function and the opener are injectable, so the tests can assert the exact
sequence of waits without spending real seconds.
"""

from __future__ import annotations

import http.client
import time
import urllib.error

__all__ = [
    "FetchError",
    "DEFAULT_ATTEMPTS",
    "DEFAULT_BACKOFF_SECONDS",
    "is_retryable",
    "open_with_retry",
    "backoff_schedule",
]

#: Three attempts covers a transient blip without hiding a real outage for long.
DEFAULT_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 1.5


class FetchError(RuntimeError):
    """A download could not be completed within the attempt budget."""


def is_retryable(error: BaseException) -> bool:
    """True for failures that a second attempt could plausibly fix."""
    if isinstance(error, urllib.error.HTTPError):
        # 5xx is the server's fault and may clear; 429 is an explicit "slow down".
        return error.code >= 500 or error.code == 429
    return isinstance(
        error,
        (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException),
    )


def backoff_schedule(attempts: int, backoff: float = DEFAULT_BACKOFF_SECONDS) -> list[float]:
    """The waits *between* attempts: ``backoff, 2·backoff, 4·backoff, …``."""
    if attempts < 1:
        raise FetchError("attempts must be at least 1")
    if backoff < 0:
        raise FetchError("backoff cannot be negative")
    return [backoff * (2 ** index) for index in range(attempts - 1)]


def open_with_retry(
    url: str,
    *,
    opener,
    timeout: float = 60.0,
    attempts: int = DEFAULT_ATTEMPTS,
    backoff: float = DEFAULT_BACKOFF_SECONDS,
    sleep=None,
):
    """Call ``opener(url, timeout=...)``, retrying transient failures.

    ``opener`` is called exactly as a caller would call ``urlopen``, so the default
    openers in the importers can wrap their own ``urlopen`` without changing any other
    call site. Non-retryable errors propagate immediately with their original type, so
    a caller's existing ``except urllib.error.HTTPError`` keeps working.
    """
    if attempts < 1:
        raise FetchError("attempts must be at least 1")
    if not callable(opener):
        raise FetchError("opener must be callable")
    # Resolved here rather than bound as a default: a default argument captures
    # time.sleep at import time, so a test (or a caller) patching it would have no
    # effect and the "no real waiting" tests would silently sleep for real.
    pause = time.sleep if sleep is None else sleep
    waits = backoff_schedule(attempts, backoff)
    last_error: BaseException | None = None
    for attempt in range(attempts):
        try:
            return opener(url, timeout=timeout)
        except BaseException as error:  # noqa: BLE001 - re-raised below
            if not is_retryable(error):
                raise
            last_error = error
            if attempt == attempts - 1:
                break
            pause(waits[attempt])
    raise FetchError(
        f"giving up on {url} after {attempts} attempts: {last_error}"
    ) from last_error
