"""Tests for Ultron-style thinking mode."""

from __future__ import annotations

import importlib
import unittest

try:
    importlib.import_module("torch")

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from ultron_core.ultron_think import (
    UltronThinkingConfig,
    DEFAULT_PHASE_NAMES,
    UltronThinkingResult,
    MAX_ULTRON_THINKING_BUDGET,
    DEFAULT_ULTRON_THINKING_BUDGET,
    THINKING_OPEN_TAG,
    THINKING_CLOSE_TAG,
    ANSWER_OPEN_TAG,
    ANSWER_CLOSE_TAG,
    ultron_think,
    render_ultron_response,
    extract_block,
)


class UltronThinkingConfigTests(unittest.TestCase):
    """Tests for UltronThinkingConfig."""

    def test_defaults(self):
        config = UltronThinkingConfig()
        self.assertEqual(config.thinking_budget, DEFAULT_ULTRON_THINKING_BUDGET)
        self.assertTrue(config.thinking_visible)
        self.assertEqual(config.max_answer_tokens, 256)
        self.assertEqual(config.temperature, 0.3)
        self.assertTrue(config.self_correction)

    def test_custom_values(self):
        config = UltronThinkingConfig(
            thinking_budget=2048,
            thinking_visible=False,
            max_answer_tokens=512,
            temperature=0.7,
            self_correction=False,
        )
        self.assertEqual(config.thinking_budget, 2048)
        self.assertFalse(config.thinking_visible)
        self.assertEqual(config.max_answer_tokens, 512)
        self.assertEqual(config.temperature, 0.7)
        self.assertFalse(config.self_correction)

    def test_budget_too_low_raises(self):
        with self.assertRaises(ValueError):
            UltronThinkingConfig(thinking_budget=0)

    def test_budget_too_high_raises(self):
        with self.assertRaises(ValueError):
            UltronThinkingConfig(thinking_budget=MAX_ULTRON_THINKING_BUDGET + 1)

    def test_budget_at_max_ok(self):
        config = UltronThinkingConfig(thinking_budget=MAX_ULTRON_THINKING_BUDGET)
        self.assertEqual(config.thinking_budget, MAX_ULTRON_THINKING_BUDGET)

    def test_invalid_temperature_raises(self):
        with self.assertRaises(ValueError):
            UltronThinkingConfig(temperature=3.0)


class UltronThinkingResultTests(unittest.TestCase):
    """Tests for UltronThinkingResult."""

    def test_creation(self):
        result = UltronThinkingResult(
            thinking="reasoning here",
            answer="final answer",
            thinking_tokens=3,
            answer_tokens=2,
            thinking_visible=True,
        )
        self.assertEqual(result.thinking, "reasoning here")
        self.assertEqual(result.answer, "final answer")
        self.assertTrue(result.thinking_visible)

    def test_formatted_with_thinking_visible(self):
        result = UltronThinkingResult(
            thinking="step by step",
            answer="The answer is 42",
            thinking_tokens=3,
            answer_tokens=3,
            thinking_visible=True,
        )
        formatted = result.formatted
        self.assertIn(THINKING_OPEN_TAG, formatted)
        self.assertIn(THINKING_CLOSE_TAG, formatted)
        self.assertIn(ANSWER_OPEN_TAG, formatted)
        self.assertIn(ANSWER_CLOSE_TAG, formatted)
        self.assertIn("step by step", formatted)
        self.assertIn("The answer is 42", formatted)

    def test_formatted_with_thinking_hidden(self):
        result = UltronThinkingResult(
            thinking="secret reasoning",
            answer="The answer is 42",
            thinking_tokens=3,
            answer_tokens=3,
            thinking_visible=False,
        )
        formatted = result.formatted
        self.assertNotIn(THINKING_OPEN_TAG, formatted)
        self.assertNotIn("secret reasoning", formatted)
        self.assertIn("The answer is 42", formatted)

    def test_to_dict(self):
        result = UltronThinkingResult(
            thinking="reasoning",
            answer="answer",
            thinking_tokens=1,
            answer_tokens=1,
            thinking_visible=True,
            budget_used=10,
            budget_total=100,
            duration_seconds=0.5,
        )
        data = result.to_dict()
        self.assertEqual(data["thinking"], "reasoning")
        self.assertEqual(data["answer"], "answer")
        self.assertEqual(data["budget_used"], 10)
        self.assertEqual(data["budget_total"], 100)
        self.assertEqual(data["duration_seconds"], 0.5)
        self.assertTrue(data["thinking_visible"])


class RenderUltronResponseTests(unittest.TestCase):
    """Tests for render_ultron_response."""

    def test_render_with_thinking(self):
        output = render_ultron_response(
            "reasoning here", "final answer", thinking_visible=True
        )
        self.assertIn("<thinking>", output)
        self.assertIn("</thinking>", output)
        self.assertIn("<answer>", output)
        self.assertIn("</answer>", output)
        self.assertIn("reasoning here", output)
        self.assertIn("final answer", output)

    def test_render_without_thinking(self):
        output = render_ultron_response(
            "secret reasoning", "final answer", thinking_visible=False
        )
        self.assertNotIn("<thinking>", output)
        self.assertNotIn("secret reasoning", output)
        self.assertIn("<answer>", output)
        self.assertIn("final answer", output)

    def test_render_empty_thinking(self):
        output = render_ultron_response("", "final answer", thinking_visible=True)
        self.assertIn("<answer>", output)
        self.assertIn("final answer", output)


class ExtractBlockTests(unittest.TestCase):
    """Tests for the extract_block utility function."""

    def test_simple_extraction(self):
        result = extract_block(
            "<thinking>reasoning here</thinking>",
            "<thinking>",
            "</thinking>",
        )
        self.assertEqual(result, "reasoning here")

    def test_extraction_with_whitespace(self):
        result = extract_block(
            "<thinking>  reasoning here  </thinking>",
            "<thinking>",
            "</thinking>",
        )
        self.assertEqual(result, "reasoning here")

    def test_no_tags_returns_empty(self):
        result = extract_block(
            "just some text",
            "<thinking>",
            "</thinking>",
        )
        self.assertEqual(result, "")

    def test_open_tag_only_returns_after_open(self):
        result = extract_block(
            "<thinking>reasoning here",
            "<thinking>",
            "</thinking>",
        )
        self.assertEqual(result, "reasoning here")

    def test_last_occurrence_used(self):
        result = extract_block(
            "<thinking>first</thinking><thinking>second</thinking>",
            "<thinking>",
            "</thinking>",
            last=True,
        )
        self.assertEqual(result, "second")

    def test_first_occurrence_used(self):
        result = extract_block(
            "<thinking>first</thinking><thinking>second</thinking>",
            "<thinking>",
            "</thinking>",
            last=False,
        )
        self.assertEqual(result, "first")

    def test_close_before_open_returns_empty(self):
        result = extract_block(
            "</thinking><thinking>reasoning</thinking>",
            "<thinking>",
            "</thinking>",
        )
        self.assertEqual(result, "reasoning")


class ResultValidationTests(unittest.TestCase):
    """Tests for UltronThinkingResult validation properties."""

    def test_has_thinking_true(self):
        result = UltronThinkingResult(
            thinking="some reasoning",
            answer="answer",
            thinking_tokens=1,
            answer_tokens=1,
        )
        self.assertTrue(result.has_thinking)

    def test_has_thinking_false(self):
        result = UltronThinkingResult(
            thinking="",
            answer="answer",
            thinking_tokens=0,
            answer_tokens=1,
        )
        self.assertFalse(result.has_thinking)

    def test_has_answer_true(self):
        result = UltronThinkingResult(
            thinking="thinking",
            answer="the answer",
            thinking_tokens=1,
            answer_tokens=1,
        )
        self.assertTrue(result.has_answer)

    def test_has_answer_false(self):
        result = UltronThinkingResult(
            thinking="thinking",
            answer="",
            thinking_tokens=1,
            answer_tokens=0,
        )
        self.assertFalse(result.has_answer)

    def test_is_valid_with_answer(self):
        result = UltronThinkingResult(
            thinking="thinking",
            answer="the answer",
            thinking_tokens=1,
            answer_tokens=1,
        )
        self.assertTrue(result.is_valid())

    def test_is_valid_without_answer(self):
        result = UltronThinkingResult(
            thinking="thinking",
            answer="",
            thinking_tokens=1,
            answer_tokens=0,
        )
        self.assertFalse(result.is_valid())

    def test_to_dict_includes_is_valid(self):
        result = UltronThinkingResult(
            thinking="thinking",
            answer="answer",
            thinking_tokens=1,
            answer_tokens=1,
        )
        data = result.to_dict()
        self.assertIn("is_valid", data)
        self.assertTrue(data["is_valid"])


class UltronThinkConvenienceTests(unittest.TestCase):
    """Tests for the ultron_think convenience function."""

    @unittest.skipIf(TORCH_AVAILABLE, "torch is installed; ultron_think() no longer raises ImportError")
    def test_ultron_think_requires_torch(self):
        """ultron_think() raises ImportError when torch is unavailable."""
        with self.assertRaises(ImportError):
            ultron_think("What is 2 + 2?")


class ConstantsTests(unittest.TestCase):
    """Tests for module-level constants."""

    def test_tags(self):
        self.assertEqual(THINKING_OPEN_TAG, "<thinking>")
        self.assertEqual(THINKING_CLOSE_TAG, "</thinking>")
        self.assertEqual(ANSWER_OPEN_TAG, "<answer>")
        self.assertEqual(ANSWER_CLOSE_TAG, "</answer>")

    def test_default_phase_names(self):
        self.assertEqual(
            DEFAULT_PHASE_NAMES,
            ("decomposition", "hypotheses", "red_team", "synthesis"),
        )

    def test_budget_limits(self):
        self.assertEqual(DEFAULT_ULTRON_THINKING_BUDGET, 512)
        self.assertEqual(MAX_ULTRON_THINKING_BUDGET, 4096)


if __name__ == "__main__":
    unittest.main()
