"""Browser-like web search and source reliability for ULTRON's agent runtime.

Provides:

* ``web_search`` — query a public search engine (DuckDuckGo HTML) and return
  result titles, URLs, and snippets.  Read-only, GET-only, allow-listed.
* ``assess_source`` — score a URL's reliability using transparent heuristics
  (HTTPS, domain type, author/date/citation presence, transparency pages).
  No CAPTCHA bypass, no scraping of protected content, no automation of
  interactive flows.

All network access is opt-in (``enabled=True``) and restricted to the
allow-list in :mod:`ultron_core.web_research`.  Uses only ``urllib`` from the
standard library.
"""

from __future__ import annotations

import html as _html
import re as _re
import urllib.error as _urllib_error
import urllib.parse as _urllib_parse
import urllib.request as _urllib_request
from dataclasses import dataclass, field
from typing import Any

from .web_research import DEFAULT_ALLOWED_DOMAINS, MAX_RESPONSE_BYTES, REQUEST_TIMEOUT_SECONDS, USER_AGENT, fetch

#: DuckDuckGo HTML search endpoint (no API key required).
DUCKDUCKGO_HTML = "https://html.duckduckgo.com/html/"

#: Domains generally considered reliable for factual lookup.
RELIABLE_DOMAIN_HINTS: frozenset[str] = frozenset({
    ".edu",
    ".gov",
    ".org",
    "wikipedia.org",
    "mozilla.org",
    "python.org",
    "pypi.org",
    "github.com",
    "arxiv.org",
    "nist.gov",
    "stackexchange.com",
    "mathworld.wolfram.com",
})

#: Domains known to be low-reliability or content-farm style.
UNRELIABLE_DOMAIN_HINTS: frozenset[str] = frozenset({
    "clickbait",
    "clickhere",
    "freebie",
    "giveaway",
    "crack",
    "keygen",
    "pirate",
    "torrent",
})


class WebBrowserError(RuntimeError):
    """Raised when a browser operation cannot be completed safely."""


def _fetch_html(url: str, *, enabled: bool) -> str:
    """Fetch a URL and return raw HTML text, or raise on failure."""
    result = fetch(url, enabled=enabled)
    if result["status"] != "ok":
        raise WebBrowserError(result.get("error", "fetch failed"))
    return result.get("text", "")


def _strip_tags(html_text: str) -> str:
    """Very light HTML-to-text: remove tags, unescape entities, collapse whitespace."""
    text = _re.sub(r"<script.*?</script>", " ", html_text, flags=_re.DOTALL | _re.IGNORECASE)
    text = _re.sub(r"<style.*?</style>", " ", text, flags=_re.DOTALL | _re.IGNORECASE)
    text = _re.sub(r"<[^>]+>", " ", text)
    text = _html.unescape(text)
    text = _re.sub(r"\s+", " ", text).strip()
    return text


def _extract_duckduckgo_results(html_text: str, limit: int = 5) -> list[dict[str, str]]:
    """Parse DuckDuckGo HTML search results into a list of dicts."""
    results: list[dict[str, str]] = []

    # DuckDuckGo result blocks look like:
    # <div class="result">...<a class="result__a" href="...">Title</a>...<a class="result__snippet">...</a></div>
    block_pattern = _re.compile(
        r'<div[^>]*class="[^"]*result[^"]*"[^>]*>(.*?)</div>\s*</div>',
        _re.DOTALL,
    )
    for block in block_pattern.findall(html_text)[:limit]:
        title_m = _re.search(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, _re.DOTALL)
        snippet_m = _re.search(r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>', block, _re.DOTALL)
        if title_m:
            url = _html.unescape(title_m.group(1))
            title = _strip_tags(title_m.group(2))
            snippet = _strip_tags(snippet_m.group(1)) if snippet_m else ""
            results.append({"title": title, "url": url, "snippet": snippet})

    return results


def web_search(
    query: str,
    *,
    enabled: bool = False,
    limit: int = 5,
    allowed_domains: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Search the public web and return results.

    Uses DuckDuckGo's HTML endpoint (no API key required).  Returns a
    structured dict with ``query``, ``results`` (list of title/url/snippet),
    and ``status``.

    Parameters
    ----------
    query:
        The search query string.
    enabled:
        Must be ``True`` to permit network access.
    limit:
        Maximum number of results to return (1–10).
    allowed_domains:
        Override the default allow-list for fetched result URLs.

    Returns
    -------
    dict with keys ``tool``, ``status``, ``query``, ``results``, ``notice``.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
        raise ValueError("limit must be an integer from 1 to 10")
    if not enabled:
        return {
            "tool": "web_search",
            "status": "disabled",
            "query": query,
            "results": [],
            "notice": "web research is not enabled; pass enabled=True to allow",
        }

    domains = allowed_domains if allowed_domains is not None else DEFAULT_ALLOWED_DOMAINS

    # Build the DuckDuckGo HTML search URL.
    params = _urllib_parse.urlencode({"q": query})
    search_url = f"{DUCKDUCKGO_HTML}?{params}"

    try:
        html = _fetch_html(search_url, enabled=enabled)
    except WebBrowserError as exc:
        return {
            "tool": "web_search",
            "status": "error",
            "query": query,
            "results": [],
            "notice": str(exc),
        }

    raw_results = _extract_duckduckgo_results(html, limit=limit)

    # Filter to allow-listed domains and enrich with reliability.
    results: list[dict[str, Any]] = []
    for item in raw_results:
        url = item.get("url", "")
        host = _urllib_parse.urlparse(url).hostname or ""
        if not _is_allowed(host, domains):
            continue
        results.append(
            {
                "title": item.get("title", ""),
                "url": url,
                "snippet": item.get("snippet", ""),
                "host": host,
            }
        )
        if len(results) >= limit:
            break

    return {
        "tool": "web_search",
        "status": "results" if results else "no_match",
        "query": query,
        "results": results,
        "notice": (
            "Web search uses DuckDuckGo HTML and only returns allow-listed HTTPS URLs. "
            "Treat snippets as context, not proof."
        ),
    }


def _is_allowed(host: str, allowed_domains: frozenset[str]) -> bool:
    if not host:
        return False
    host = host.lower()
    if host in allowed_domains:
        return True
    for domain in allowed_domains:
        if host.endswith("." + domain):
            return True
    return False


@dataclass
class SourceReliabilityAssessment:
    """Structured reliability assessment for one URL."""

    url: str
    host: str
    score: int  # 0–100
    level: str  # "high", "medium", "low", "unknown"
    factors: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def assess_source(
    url: str,
    *,
    enabled: bool = False,
    allowed_domains: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Assess the reliability of a web source using transparent heuristics.

    Does NOT bypass CAPTCHAs, does NOT scrape interactive content, and does
    NOT automate logins.  It fetches the page once (GET only) and scores it
    based on observable properties.

    Parameters
    ----------
    url:
        The https URL to assess.
    enabled:
        Must be ``True`` to permit network access.
    allowed_domains:
        Override the default allow-list.

    Returns
    -------
    dict with keys ``tool``, ``status``, ``url``, ``host``, ``score``,
    ``level`` (high/medium/low/unknown), ``factors``, ``reasons``, ``notice``.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string")
    if not enabled:
        return {
            "tool": "assess_source",
            "status": "disabled",
            "url": url,
            "host": "",
            "score": 0,
            "level": "unknown",
            "factors": {},
            "reasons": ["web research is not enabled; pass enabled=True to allow"],
            "notice": "Source reliability assessment requires enabled=True.",
        }

    parsed = _urllib_parse.urlparse(url)
    if parsed.scheme != "https":
        return {
            "tool": "assess_source",
            "status": "error",
            "url": url,
            "host": parsed.hostname or "",
            "score": 0,
            "level": "unknown",
            "factors": {},
            "reasons": [f"unsupported scheme {parsed.scheme!r}; only https is allowed"],
            "notice": "Only HTTPS URLs can be assessed.",
        }

    host = parsed.hostname or ""
    domains = allowed_domains if allowed_domains is not None else DEFAULT_ALLOWED_DOMAINS
    if not _is_allowed(host, domains):
        return {
            "tool": "assess_source",
            "status": "error",
            "url": url,
            "host": host,
            "score": 0,
            "level": "unknown",
            "factors": {},
            "reasons": [f"domain {host!r} is not on the allow-list"],
            "notice": "Only allow-listed domains can be assessed.",
        }

    factors: dict[str, Any] = {}
    reasons: list[str] = []
    score = 50  # neutral starting point

    # 1. Scheme / HTTPS
    factors["https"] = True
    reasons.append("Uses HTTPS (encrypted transport)")

    # 2. Domain type hints
    host_lower = host.lower()
    is_edu = host_lower.endswith(".edu")
    is_gov = host_lower.endswith(".gov")
    is_org = host_lower.endswith(".org")
    is_known_reliable = any(d in host_lower for d in RELIABLE_DOMAIN_HINTS)
    is_known_unreliable = any(d in host_lower for d in UNRELIABLE_DOMAIN_HINTS)

    factors["domain_edu"] = is_edu
    factors["domain_gov"] = is_gov
    factors["domain_org"] = is_org
    factors["known_reliable"] = is_known_reliable
    factors["known_unreliable"] = is_known_unreliable

    if is_edu:
        score += 20
        reasons.append("Educational domain (.edu)")
    if is_gov:
        score += 20
        reasons.append("Government domain (.gov)")
    if is_org:
        score += 5
        reasons.append("Organization domain (.org)")
    if is_known_reliable:
        score += 10
        reasons.append("Domain matches known reliable hint list")
    if is_known_unreliable:
        score -= 30
        reasons.append("Domain matches low-reliability hint list")

    # 3. Fetch page and inspect content signals.
    try:
        html = _fetch_html(url, enabled=enabled)
    except WebBrowserError as exc:
        return {
            "tool": "assess_source",
            "status": "error",
            "url": url,
            "host": host,
            "score": max(0, score - 20),
            "level": "low",
            "factors": factors,
            "reasons": reasons + [f"could not fetch page: {exc}"],
            "notice": "Page could not be fetched; assessment is partial.",
        }

    text = _strip_tags(html).lower()

    # Author / byline presence
    has_author = bool(
        _re.search(r"\b(?:by|author|written by|byline)\b", text)
        or _re.search(r"<meta[^>]+(?:author|article:author)[^>]*>", html, _re.IGNORECASE)
    )
    factors["has_author"] = has_author
    if has_author:
        score += 5
        reasons.append("Page appears to list an author or byline")

    # Date presence
    has_date = bool(
        _re.search(r"\b(?:published|updated|date|modified|20\d{2})\b", text)
        or _re.search(r"<time[^>]*>", html, _re.IGNORECASE)
        or _re.search(r'<meta[^>]+(?:date|article:published)[^>]*>', html, _re.IGNORECASE)
    )
    factors["has_date"] = has_date
    if has_date:
        score += 5
        reasons.append("Page appears to include a publication or update date")

    # Citations / references / sources section
    has_citations = bool(
        _re.search(r"\b(?:references|sources|bibliography|citations)\b", text)
        or _re.search(r"\<ol\>", html, _re.IGNORECASE)
    )
    factors["has_citations"] = has_citations
    if has_citations:
        score += 10
        reasons.append("Page appears to include references or citations")

    # Transparency: about / contact page links
    has_about = bool(_re.search(r'href="[^"]*(?:about|contact)[^"]*"', html, _re.IGNORECASE))
    factors["has_about_or_contact"] = has_about
    if has_about:
        score += 5
        reasons.append("Site appears to have about or contact pages")

    # Content length (very short pages are often low-value)
    content_len = len(text)
    factors["content_length_chars"] = content_len
    if content_len < 200:
        score -= 10
        reasons.append("Page content is very short (may be low-value)")
    elif content_len > 2000:
        score += 5
        reasons.append("Page has substantial content")

    # Clamp score to 0–100
    score = max(0, min(100, score))

    if score >= 75:
        level = "high"
    elif score >= 50:
        level = "medium"
    elif score >= 25:
        level = "low"
    else:
        level = "unknown"

    return {
        "tool": "assess_source",
        "status": "ok",
        "url": url,
        "host": host,
        "score": score,
        "level": level,
        "factors": factors,
        "reasons": reasons,
        "notice": (
            "Reliability score is a heuristic, not a guarantee. "
            "Treat results as context, not proof. No CAPTCHA bypass or "
            "interactive automation is used."
        ),
    }


# --------------------------------------------------------------------------- agent-tool specs

WEB_SEARCH_TOOL: dict[str, Any] = {
    "name": "web_search",
    "description": (
        "Search the public web using DuckDuckGo HTML. Returns result titles, "
        "URLs, and snippets from allow-listed HTTPS domains only. "
        "Pass enabled=true to permit network access."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query string.",
            },
            "enabled": {
                "type": "boolean",
                "description": "Must be true to permit network access.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": "Maximum number of results to return (1-10).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

ASSESS_SOURCE_TOOL: dict[str, Any] = {
    "name": "assess_source",
    "description": (
        "Assess the reliability of a web source using transparent heuristics "
        "(HTTPS, domain type, author/date/citation presence, transparency pages). "
        "Does not bypass CAPTCHAs or automate logins. Pass enabled=true to permit "
        "network access."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "An https URL to assess for reliability.",
            },
            "enabled": {
                "type": "boolean",
                "description": "Must be true to permit network access.",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    },
}


def run_web_search(arguments: dict[str, Any]) -> dict[str, Any]:
    """Agent-tool entry point for the ``web_search`` tool."""
    if not isinstance(arguments, dict):
        raise TypeError("arguments must be a dict")

    query = arguments.get("query")
    if not query or not isinstance(query, str):
        raise ValueError("web_search requires a non-empty 'query' string")

    return web_search(
        query,
        enabled=bool(arguments.get("enabled", False)),
        limit=int(arguments.get("limit", 5)),
    )


def run_assess_source(arguments: dict[str, Any]) -> dict[str, Any]:
    """Agent-tool entry point for the ``assess_source`` tool."""
    if not isinstance(arguments, dict):
        raise TypeError("arguments must be a dict")

    url = arguments.get("url")
    if not url or not isinstance(url, str):
        raise ValueError("assess_source requires a non-empty 'url' string")

    return assess_source(
        url,
        enabled=bool(arguments.get("enabled", False)),
    )
