"""Safe, allow-listed web research for ULTRON's agent runtime.

Provides read-only HTTP GET access to a curated allow-list of domains so an
agent can look up information it doesn't know locally.  All network access is:

* opt-in (enabled only when the caller passes ``enabled=True``)
* allow-listed (domains not on the list are rejected)
* read-only (GET only, no POST/PUT/DELETE, no credentials)
* bounded (per-request timeout and response-size cap)
* credential-free (no Authorization, Cookie, or custom secret headers)

Uses only ``urllib`` from the standard library — no new dependencies — matching
the pattern already used by ``ultron_core.checkpoint_sync``.
"""

from __future__ import annotations

import html as _html
import re as _re
import urllib.error as _urllib_error
import urllib.parse as _urllib_parse
import urllib.request as _urllib_request
from typing import Any

#: Default allow-list.  Add domains here only with explicit owner approval.
#: Each entry is a host (or host:port) that web_research may fetch.
DEFAULT_ALLOWED_DOMAINS: frozenset[str] = frozenset({
    "en.wikipedia.org",
    "developer.mozilla.org",
    "docs.python.org",
    "pypi.org",
    "github.com",
    "raw.githubusercontent.com",
    "arxiv.org",
    "nist.gov",
    "stackexchange.com",
    "mathworld.wolfram.com",
    "duckduckgo.com",
})

#: Maximum bytes to read from any single response.
MAX_RESPONSE_BYTES = 200_000

#: Per-request timeout in seconds.
REQUEST_TIMEOUT_SECONDS = 15

#: User-Agent string sent with every request so sites can identify ULTRON.
USER_AGENT = "ULTRON-Research/1.0 (+https://github.com/ultron1846-oss/ULTRON)"

#: Tags stripped when converting HTML to plain text.
_HTML_TAG_RE = _re.compile(r"<[^>]+>", _re.DOTALL)
_WHITESPACE_RE = _re.compile(r"\s+")


class WebResearchError(RuntimeError):
    """Raised when a web research request cannot be completed safely."""


def _extract_text(html: str) -> str:
    """Very light HTML-to-text conversion: strip tags, unescape entities,
    and collapse whitespace.  No external parser dependency."""
    text = _HTML_TAG_RE.sub(" ", html)
    text = _html.unescape(text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _host_of(url: str) -> str:
    parsed = _urllib_parse.urlparse(url)
    return parsed.hostname or ""


def _is_allowed(host: str, allowed_domains: frozenset[str]) -> bool:
    if not host:
        return False
    host = host.lower()
    # Exact match or subdomain of an allowed domain.
    if host in allowed_domains:
        return True
    for domain in allowed_domains:
        if host.endswith("." + domain):
            return True
    return False


def fetch(url: str, *,
          allowed_domains: frozenset[str] | None = None,
          enabled: bool = False,
          max_bytes: int = MAX_RESPONSE_BYTES,
          timeout: int = REQUEST_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Fetch a URL and return a structured result.

    Parameters
    ----------
    url:
        The https URL to fetch.  http:// and other schemes are rejected.
    allowed_domains:
        Override the default allow-list.  Defaults to ``DEFAULT_ALLOWED_DOMAINS``.
    enabled:
        Must be ``True`` for the request to proceed.  This makes network access
        an explicit, opt-in decision at every call site.
    max_bytes:
        Maximum response body bytes to read.
    timeout:
        Request timeout in seconds.

    Returns
    -------
    dict with keys ``url``, ``status`` (``"ok"`` or ``"error"``), ``text``
    (extracted plain text when ok), ``error`` (message when error), and
    ``fetched_bytes``.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string")

    if not enabled:
        return {
            "url": url,
            "status": "disabled",
            "text": "",
            "error": "web research is not enabled; pass enabled=True to allow",
            "fetched_bytes": 0,
        }

    parsed = _urllib_parse.urlparse(url)
    if parsed.scheme != "https":
        return {
            "url": url,
            "status": "error",
            "text": "",
            "error": f"unsupported scheme {parsed.scheme!r}; only https is allowed",
            "fetched_bytes": 0,
        }

    host = _host_of(url)
    domains = allowed_domains if allowed_domains is not None else DEFAULT_ALLOWED_DOMAINS
    if not _is_allowed(host, domains):
        return {
            "url": url,
            "status": "error",
            "text": "",
            "error": f"domain {host!r} is not on the allow-list",
            "fetched_bytes": 0,
        }

    request = _urllib_request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html, text/plain, */*"},
        method="GET",
    )

    try:
        with _urllib_request.urlopen(request, timeout=timeout) as response:
            raw = response.read(max_bytes + 1)
            content_type = response.headers.get("Content-Type", "")
    except _urllib_error.HTTPError as exc:
        return {
            "url": url,
            "status": "error",
            "text": "",
            "error": f"HTTP {exc.code}: {exc.reason}",
            "fetched_bytes": 0,
        }
    except _urllib_error.URLError as exc:
        return {
            "url": url,
            "status": "error",
            "text": "",
            "error": f"URL error: {exc.reason}",
            "fetched_bytes": 0,
        }
    except OSError as exc:
        return {
            "url": url,
            "status": "error",
            "text": "",
            "error": f"network error: {exc}",
            "fetched_bytes": 0,
        }

    truncated = len(raw) > max_bytes
    body = raw[:max_bytes]
    try:
        text = body.decode(response.headers.get_content_charset() or "utf-8", errors="replace")
    except (LookupError, AttributeError):
        text = body.decode("utf-8", errors="replace")

    if "text/" not in content_type and "json" not in content_type:
        # Non-text content: return a small placeholder rather than dumping binary.
        text = f"[non-text content: {content_type}]"

    extracted = _extract_text(text) if "text/html" in content_type else text
    if truncated:
        extracted += "\n\n[response truncated at max bytes]"

    return {
        "url": url,
        "status": "ok",
        "text": extracted,
        "error": "",
        "fetched_bytes": len(body),
    }


def search(query: str, *,
           allowed_domains: frozenset[str] | None = None,
           enabled: bool = False,
           limit: int = 5) -> dict[str, Any]:
    """Convenience: fetch several candidate URLs for a query and return results.

    This is a *direct URL fetch*, not a search-engine query.  The caller must
    supply concrete https URLs (e.g. a Wikipedia article URL).  Use this when
    you already know which pages might contain the answer.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
        raise ValueError("limit must be an integer from 1 to 20")

    results = []
    # Treat the query as a URL if it looks like one; otherwise try common patterns.
    candidates: list[str] = []
    if query.startswith("https://"):
        candidates.append(query)
    else:
        # Wikipedia article guess: replace spaces with underscores.
        slug = query.strip().replace(" ", "_")
        candidates.append(f"https://en.wikipedia.org/wiki/{slug}")

    for url in candidates[:limit]:
        result = fetch(url,
                       allowed_domains=allowed_domains,
                       enabled=enabled)
        results.append(result)

    return {
        "tool": "web_research",
        "status": "results" if any(r["status"] == "ok" for r in results) else "no_match",
        "query": query,
        "results": results,
        "notice": ("Web research fetches only allow-listed HTTPS URLs and returns "
                   "extracted text.  Treat results as context, not proof."),
    }


def run_web_research(arguments: dict[str, Any]) -> dict[str, Any]:
    """Agent-tool entry point for the ``web_research`` tool.

    Expected arguments: ``{"url": "https://...", "enabled": true}`` or
    ``{"query": "...", "enabled": true}``.
    """
    if not isinstance(arguments, dict):
        raise TypeError("arguments must be a dict")

    url = arguments.get("url")
    query = arguments.get("query")
    enabled = bool(arguments.get("enabled", False))
    limit = arguments.get("limit", 5)

    if url:
        result = fetch(url, enabled=enabled)
        return {
            "tool": "web_research",
            "status": result["status"],
            "url": result["url"],
            "text": result.get("text", ""),
            "error": result.get("error", ""),
            "fetched_bytes": result.get("fetched_bytes", 0),
        }

    if query:
        return search(query, enabled=enabled, limit=limit)

    raise ValueError("web_research requires either 'url' or 'query'")


WEB_RESEARCH_TOOL: dict[str, Any] = {
    "name": "web_research",
    "description": (
        "Look up information on the public web.  Fetches allow-listed HTTPS URLs "
        "(Wikipedia, MDN, Python docs, PyPI, GitHub, arXiv, NIST, StackExchange, "
        "MathWorld, DuckDuckGo) using GET only.  Pass enabled=true to allow "
        "network access.  Use this when local knowledge is insufficient."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "An https URL to fetch and extract text from.",
            },
            "query": {
                "type": "string",
                "description": "A topic or URL to research. If it looks like a URL, "
                               "it is fetched directly; otherwise a Wikipedia article "
                               "is attempted.",
            },
            "enabled": {
                "type": "boolean",
                "description": "Must be true to permit network access.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Maximum number of candidate URLs to try (query mode).",
            },
        },
        "additionalProperties": False,
    },
}
