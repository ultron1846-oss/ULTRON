"""Tests for multimodal hooks: image search and describe_image."""

from __future__ import annotations

import unittest

from ultron_core.multimodal import (
    DESCRIBE_IMAGE_TOOL,
    IMAGE_SEARCH_TOOL,
    MultimodalError,
    _extract_images_from_duckduckgo,
    _is_image_url,
    run_describe_image,
    run_image_search,
)


class ImageUrlTests(unittest.TestCase):
    """Tests for _is_image_url."""

    def test_image_extensions(self):
        for url in [
            "https://example.com/cat.jpg",
            "https://example.com/cat.jpeg",
            "https://example.com/cat.png",
            "https://example.com/cat.gif",
            "https://example.com/cat.webp",
            "https://example.com/cat.svg",
        ]:
            self.assertTrue(_is_image_url(url))

    def test_non_image_urls(self):
        for url in [
            "https://example.com/page.html",
            "https://example.com/document.pdf",
            "https://example.com/",
            "https://example.com/image?format=json",
        ]:
            self.assertFalse(_is_image_url(url))


class ImageSearchValidationTests(unittest.TestCase):
    """Tests for run_image_search input validation."""

    def test_disabled_returns_error(self):
        result = run_image_search(
            {"query": "cat", "limit": 3, "enabled": False}
        )
        self.assertEqual(result["tool"], "image_search")
        self.assertIn("error", result)
        self.assertEqual(result["results"], [])
        self.assertEqual(result["count"], 0)

    def test_missing_query(self):
        result = run_image_search({"limit": 3, "enabled": True})
        self.assertEqual(result["tool"], "image_search")
        self.assertIn("error", result)
        self.assertEqual(result["results"], [])
        self.assertEqual(result["count"], 0)

    def test_limit_out_of_range(self):
        result = run_image_search(
            {"query": "cat", "limit": 999, "enabled": True}
        )
        self.assertEqual(result["tool"], "image_search")
        self.assertIn("error", result)
        self.assertEqual(result["results"], [])
        self.assertEqual(result["count"], 0)

        result = run_image_search(
            {"query": "cat", "limit": 0, "enabled": True}
        )
        self.assertEqual(result["tool"], "image_search")
        self.assertIn("error", result)
        self.assertEqual(result["results"], [])
        self.assertEqual(result["count"], 0)

    def test_empty_query(self):
        result = run_image_search({"query": "", "enabled": True})
        self.assertEqual(result["tool"], "image_search")
        self.assertIn("error", result)


class DescribeImageValidationTests(unittest.TestCase):
    """Tests for run_describe_image input validation."""

    def test_disabled_returns_error(self):
        result = run_describe_image(
            {"url": "https://example.com/cat.jpg", "enabled": False}
        )
        self.assertEqual(result["tool"], "describe_image")
        self.assertIn("error", result)
        self.assertEqual(result["url"], "https://example.com/cat.jpg")

    def test_missing_url(self):
        result = run_describe_image({"enabled": True})
        self.assertEqual(result["tool"], "describe_image")
        self.assertIn("error", result)

    def test_empty_url(self):
        result = run_describe_image({"url": "", "enabled": True})
        self.assertEqual(result["tool"], "describe_image")
        self.assertIn("error", result)

    def test_non_image_url(self):
        result = run_describe_image(
            {"url": "https://example.com/page.html", "enabled": True}
        )
        self.assertEqual(result["tool"], "describe_image")
        self.assertIn("error", result)


class DuckDuckGoParsingTests(unittest.TestCase):
    """Tests for parsing DuckDuckGo image search HTML."""

    def test_extract_images_from_html(self):
        html = """
        <html>
        <a class=\"result__a\" href=\"https://example.com/cat.jpg\">Cute Cat</a>
        <a class=\"result__a\" href=\"https://example.com/dog.png\">Happy Dog</a>
        </html>
        """
        results = _extract_images_from_duckduckgo(html, limit=5)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["title"], "Cute Cat")
        self.assertEqual(results[0]["url"], "https://example.com/cat.jpg")
        self.assertEqual(results[1]["title"], "Happy Dog")
        self.assertEqual(results[1]["url"], "https://example.com/dog.png")

    def test_extract_images_respects_limit(self):
        html = """
        <html>
        <a class=\"result__a\" href=\"https://example.com/1.jpg\">Image 1</a>
        <a class=\"result__a\" href=\"https://example.com/2.jpg\">Image 2</a>
        <a class=\"result__a\" href=\"https://example.com/3.jpg\">Image 3</a>
        </html>
        """
        results = _extract_images_from_duckduckgo(html, limit=2)
        self.assertEqual(len(results), 2)

    def test_extract_images_empty(self):
        results = _extract_images_from_duckduckgo("<html></html>", limit=5)
        self.assertEqual(len(results), 0)


class ToolSpecTests(unittest.TestCase):
    """Tests for tool specifications."""

    def test_image_search_tool_spec(self):
        self.assertEqual(IMAGE_SEARCH_TOOL["name"], "image_search")
        self.assertIn("input_schema", IMAGE_SEARCH_TOOL)
        schema = IMAGE_SEARCH_TOOL["input_schema"]
        self.assertEqual(schema["type"], "object")
        self.assertIn("query", schema["properties"])
        self.assertIn("enabled", schema["required"])

    def test_describe_image_tool_spec(self):
        self.assertEqual(DESCRIBE_IMAGE_TOOL["name"], "describe_image")
        self.assertIn("input_schema", DESCRIBE_IMAGE_TOOL)
        schema = DESCRIBE_IMAGE_TOOL["input_schema"]
        self.assertEqual(schema["type"], "object")
        self.assertIn("url", schema["properties"])
        self.assertIn("enabled", schema["required"])


if __name__ == "__main__":
    unittest.main()
