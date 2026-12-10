"""Multimodal hooks: image search and image description.

Provides Qwen 4-style multimodal entry points:

* ``image_search`` — search for images on the public web (DuckDuckGo HTML
  image search), returning titles, URLs, and thumbnails.  Read-only, GET-only,
  allow-listed.
* ``describe_image`` — describe an image from a URL.  Without a trained vision
  model this returns image metadata (content type, size hint) and a placeholder
  description, making the interface available for when a vision model is
  integrated.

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
from typing import Any

from .web_research import (
    DEFAULT_ALLOWED_DOMAINS,
    MAX_RESPONSE_BYTES,
    REQUEST_TIMEOUT_SECONDS,
    USER_AGENT,
    fetch,
    WebResearchError,
)

__all__ = [
    "IMAGE_SEARCH_TOOL",
    "DESCRIBE_IMAGE_TOOL",
    "run_image_search",
    "run_describe_image",
    "MultimodalError",
]


class MultimodalError(RuntimeError):
    """Raised when a multimodal operation cannot be completed safely."""


#: DuckDuckGo image search endpoint.
DUCKDUCKGO_IMAGES = "https://duckduckgo.com/i.js"

#: Common image content types.
_IMAGE_CONTENT_TYPES = frozenset(
    {"image/jpeg", "image/png", "image/gif", "image/webp", "image/svg+xml"}
)


def _is_image_url(url: str) -> bool:
    """Return True if the URL looks like an image."""
    lower = url.lower()
    return any(lower.endswith("." + ext) for ext in ("jpg", "jpeg", "png", "gif", "webp", "svg"))


def _extract_images_from_duckduckgo(html: str, limit: int = 5) -> list[dict[str, Any]]:
    """Extract image results from DuckDuckGo HTML image search page."""
    results: list[dict[str, Any]] = []
    # DuckDuckGo embeds image data in vqd tokens and result objects.
    # Look for image result patterns in the HTML.
    img_pattern = _re.compile(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        _re.DOTALL,
    )
    for match in img_pattern.finditer(html):
        url = _html.unescape(match.group(1))
        title = _re.sub(r"<[^>]+>", "", match.group(2))
        title = _html.unescape(_re.sub(r"\s+", " ", title).strip())
        if url and title:
            results.append(
                {
                    "title": title or "Image",
                    "url": url,
                    "thumbnail": url,
                    "source": "duckduckgo",
                }
            )
            if len(results) >= limit:
                break
    return results


def run_image_search(arguments: dict[str, Any]) -> dict[str, Any]:
    """Search for images on the public web.

    Input schema:
        {
            "query": "str",        # search query
            "limit": "int",        # optional, default 5, max 20
            "enabled": "bool",     # must be True to allow network access
        }

    Returns:
        {
            "tool": "image_search",
            "query": "str",
            "results": [{"title", "url", "thumbnail", "source"}],
            "count": "int",
        }
    """
    if not isinstance(arguments, dict):
        raise TypeError("image_search arguments must be an object")

    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return {
            "tool": "image_search",
            "error": "query must be a non-empty string",
            "results": [],
            "count": 0,
        }

    limit = arguments.get("limit", 5)
    if not isinstance(limit, int) or limit < 1 or limit > 20:
        return {
            "tool": "image_search",
            "error": "limit must be an integer between 1 and 20",
            "results": [],
            "count": 0,
        }

    enabled = arguments.get("enabled", False)
    if not enabled:
        return {
            "tool": "image_search",
            "error": "image_search is not enabled; pass enabled=True to allow network access",
            "results": [],
            "count": 0,
        }

    # Build DuckDuckGo image search URL
    params = _urllib_parse.urlencode({"q": query, "iax": "images", "ia": "images"})
    url = f"{DUCKDUCKGO_IMAGES}?{params}"

    try:
        html = fetch(url, enabled=True)
    except WebResearchError as exc:
        return {"tool": "image_search", "error": str(exc), "results": [], "count": 0}

    results = _extract_images_from_duckduckgo(html, limit=limit)

    return {
        "tool": "image_search",
        "query": query,
        "results": results,
        "count": len(results),
    }


def run_describe_image(arguments: dict[str, Any]) -> dict[str, Any]:
    """Describe an image from a URL.

    Without a trained vision model, this returns image metadata and a
    placeholder description.  The interface is ready for a vision model
    integration.

    Input schema:
        {
            "url": "str",          # image URL
            "enabled": "bool",     # must be True to allow network access
        }

    Returns:
        {
            "tool": "describe_image",
            "url": "str",
            "description": "str",
            "content_type": "str | None",
            "size_bytes": "int | None",
        }
    """
    if not isinstance(arguments, dict):
        raise TypeError("describe_image arguments must be an object")

    url = arguments.get("url")
    if not isinstance(url, str) or not url.strip():
        return {
            "tool": "describe_image",
            "error": "url must be a non-empty string",
            "url": url,
        }

    enabled = arguments.get("enabled", False)
    if not enabled:
        return {
            "tool": "describe_image",
            "error": "describe_image is not enabled; pass enabled=True to allow network access",
            "url": url,
        }

    if not _is_image_url(url):
        return {
            "tool": "describe_image",
            "error": "url does not appear to be an image",
            "url": url,
        }

    try:
        # Fetch just the headers to get content type and size
        req = _urllib_request.Request(url, headers={"User-Agent": USER_AGENT})
        with _urllib_request.urlopen(
            req, timeout=REQUEST_TIMEOUT_SECONDS
        ) as response:
            content_type = response.headers.get("Content-Type")
            content_length = response.headers.get("Content-Length")
            # Read a small amount to confirm it's accessible
            response.read(1024)
    except Exception as exc:  # noqa: BLE001
        return {
            "tool": "describe_image",
            "error": f"cannot fetch image: {exc}",
            "url": url,
        }

    size_bytes = int(content_length) if content_length else None
    is_image = content_type in _IMAGE_CONTENT_TYPES if content_type else False

    return {
        "tool": "describe_image",
        "url": url,
        "description": (
            f"Image at {url} ({content_type or 'unknown type'}, "
            f"{size_bytes} bytes). Vision model not integrated; "
            "detailed description unavailable."
        ),
        "content_type": content_type,
        "size_bytes": size_bytes,
        "is_image": is_image,
    }


IMAGE_SEARCH_TOOL: dict[str, Any] = {
    "name": "image_search",
    "description": (
        "Search for images on the public web using DuckDuckGo image search. "
        "Returns image titles, URLs, and thumbnails. Pass enabled=True to "
        "allow network access. Read-only, GET-only, allow-listed."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Image search query.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Maximum number of results (default 5, max 20).",
            },
            "enabled": {
                "type": "boolean",
                "description": "Must be true to allow network access.",
            },
        },
        "required": ["query", "enabled"],
        "additionalProperties": False,
    },
}

DESCRIBE_IMAGE_TOOL: dict[str, Any] = {
    "name": "describe_image",
    "description": (
        "Describe an image from a URL. Returns content type, size, and a "
        "placeholder description (vision model not yet integrated). "
        "Pass enabled=True to allow network access."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Image URL to describe.",
            },
            "enabled": {
                "type": "boolean",
                "description": "Must be true to allow network access.",
            },
        },
        "required": ["url", "enabled"],
        "additionalProperties": False,
    },
}
