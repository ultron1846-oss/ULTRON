"""Tests for the single-file bundle shrinker.

These tests verify that the shrinker removes comments, docstrings, and
whitespace without losing public names or breaking parsing.
"""

from __future__ import annotations

import ast
import unittest

from tools.shrink_ai_bundle import (
    _find_header_end_line,
    _public_names,
    _remove_inline_comments,
    shrink,
)


class ShrinkHeaderTests(unittest.TestCase):
    """Tests for header docstring detection."""

    def test_header_at_start_of_file(self):
        source = '"""Module header."""\n\nimport os\nprint(1)\n'
        lines = _find_header_end_line(source)
        self.assertEqual(lines, 1)

    def test_no_header(self):
        source = "import os\nprint(1)\n"
        lines = _find_header_end_line(source)
        self.assertEqual(lines, 0)

    def test_header_not_at_start_is_ignored(self):
        # A docstring after imports should NOT be treated as the header.
        source = "import os\n\n\"\"\"This is a module docstring, not the header.\"\"\"\nprint(1)\n"
        lines = _find_header_end_line(source)
        self.assertEqual(lines, 0)

    def test_idempotent_on_shrunk_file(self):
        # Running shrink on an already-shrunk file (starts with imports)
        # must not delete the imports.
        source = "import os\nimport sys\nprint(os, sys)\n"
        shrunk = shrink(source)
        tree = ast.parse(shrunk)
        # Verify imports are still present
        imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertGreaterEqual(len(imports), 2)


class ShrinkInlineCommentTests(unittest.TestCase):
    """Tests for inline comment removal."""

    def test_inline_comment_removed(self):
        source = "x = 1 + 2  # add them\n"
        result = _remove_inline_comments(source)
        self.assertNotIn("#", result)
        self.assertIn("x = 1 + 2", result)

    def test_hash_in_string_not_removed(self):
        source = 'x = "a # b"\n'
        result = _remove_inline_comments(source)
        self.assertIn("#", result)

    def test_hash_in_fstring_not_removed(self):
        source = 'x = f"a #{b}"\n'
        result = _remove_inline_comments(source)
        self.assertIn("#", result)

    def test_multiple_inline_comments(self):
        source = "x = 1  # comment one\ny = 2  # comment two\n"
        result = _remove_inline_comments(source)
        self.assertEqual(result.count("#"), 0)


class ShrinkPublicNamePreservationTests(unittest.TestCase):
    """Tests that shrinking preserves public names."""

    def test_public_function_preserved(self):
        source = '''
def public_func():
    """Docstring."""
    return 1

def _private_func():
    return 2
'''
        shrunk = shrink(source)
        original_public = _public_names(source)
        shrunk_public = _public_names(shrunk)
        self.assertIn("public_func", original_public)
        self.assertIn("public_func", shrunk_public)
        self.assertNotIn("_private_func", original_public)

    def test_public_class_preserved(self):
        source = '''
class MyClass:
    """Class docstring."""
    def method(self):
        pass
'''
        shrunk = shrink(source)
        original_public = _public_names(source)
        shrunk_public = _public_names(shrunk)
        self.assertIn("MyClass", original_public)
        self.assertIn("MyClass", shrunk_public)

    def test_public_assignment_preserved(self):
        source = '''
MY_CONSTANT = 42
_internal = 1
'''
        shrunk = shrink(source)
        original_public = _public_names(source)
        shrunk_public = _public_names(shrunk)
        self.assertIn("MY_CONSTANT", original_public)
        self.assertIn("MY_CONSTANT", shrunk_public)


class ShrinkIntegrationTests(unittest.TestCase):
    """End-to-end shrink tests."""

    def test_shrink_reduces_size(self):
        source = '''
"""Module header docstring."""

import math


def public_func(x):
    """Compute something."""
    # This is a comment
    return x * 2  # inline comment


def _private_helper():
    """Helper docstring."""
    return 1


__all__ = ["public_func"]
'''
        shrunk = shrink(source)
        # Should be shorter
        self.assertLess(len(shrunk), len(source))
        # Should still parse
        ast.parse(shrunk)
        # Public name preserved
        self.assertIn("public_func", _public_names(shrunk))

    def test_shrink_removes_docstrings(self):
        source = '''
def func_with_docstring():
    """This docstring should be removed."""
    return 1
'''
        shrunk = shrink(source)
        self.assertNotIn('"""This docstring should be removed."""', shrunk)
        ast.parse(shrunk)

    def test_shrink_removes_future_import(self):
        source = 'from __future__ import annotations\n\nx = 1\n'
        shrunk = shrink(source)
        self.assertNotIn("from __future__ import annotations", shrunk)
        ast.parse(shrunk)


if __name__ == "__main__":
    unittest.main()
