"""Shrink ultron_core_ai.py into a minimal, behavior-preserving artefact.

Safe minification steps, applied in order:

1. **Remove module-level header docstring** — the build script prepends a
   multi-line docstring describing the file; it is metadata only.
2. **Remove docstrings** — module, class, and function docstrings are string
   literals used as documentation.  Removing them does not change runtime
   behaviour unless code explicitly accesses ``__doc__``.  A docstring that is
   the only statement in a block is replaced with ``pass`` to keep the block
   syntactically valid.
3. **Remove renamed ``__all__`` assignments** — the build script renames these
   to ``_module__all__`` to avoid collisions; they are not needed in a
   single-file bundle where every name is already at top level.
4. **Remove ``from __future__ import annotations``** — Python 3.11+ handles
   annotations without it; the single import in the bundle is harmless but
   unnecessary.
5. **Remove inline comments** — ``code # ...`` comments outside string
   literals are stripped; ``#`` inside strings, docstrings, and f-strings
   is never touched.
6. **Remove full-line comments** — ``# ...`` lines are documentation only.
7. **Collapse blank lines** — consecutive blank lines become one.
8. **Strip trailing whitespace** — from every line.

All changes are verified by re-parsing the result with :mod:`ast` before
writing.
"""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from pathlib import Path

INPUT = Path(__file__).resolve().parent.parent / "ultron_core_ai.py"
OUTPUT = INPUT


# ------------------------------------------------------------------- helpers

def _find_header_end_line(source: str) -> int:
    """Return the number of lines in the module-level header docstring.

    The file starts with ``\"\"\"...\"\"\"``.  We scan character by character to
    find the matching closing ``\"\"\"``, then count newlines to determine how
    many lines to strip.  The newline after the closing ``\"\"\"`` is included
    so the closing delimiter is fully removed.
    """
    i = source.find('"""')
    if i < 0:
        return 0
    if source[:i].strip():
        return 0
    i += 3  # skip opening """
    n = len(source)
    while i < n:
        if source[i:i + 3] == '"""':
            # Include the newline after the closing """
            end = i + 3
            if end < n and source[end] == "\n":
                end += 1
            return source[:end].count("\n")
        i += 1
    return 0


def _docstring_ranges(tree: ast.Module) -> list[tuple[int, int, bool]]:
    """Return (start_line, end_line, is_only_stmt) ranges of all docstrings.

    ``is_only_stmt`` is True when the docstring is the only statement in its
    block — in that case we replace it with ``pass`` instead of deleting it,
    to avoid ``IndentationError`` on empty blocks.
    """
    ranges: list[tuple[int, int, bool]] = []

    def visit(node: ast.AST) -> None:
        # Check this node's own docstring (first statement in its body).
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr):
            val = body[0].value
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                ranges.append((val.lineno, val.end_lineno, len(body) == 1))
        # Recurse into child definition nodes.
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef, ast.Module)):
                visit(child)

    visit(tree)
    return ranges


def _all_assignment_ranges(lines: list[str]) -> list[tuple[int, int]]:
    """Return (start, end) line ranges of renamed ``__all__`` assignments.

    Matches patterns like ``_attention__all__ = [ ... ]`` and finds the
    matching closing bracket by scanning line by line.
    """
    ranges: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if "__all__ = [" in stripped or "__all__ = {" in stripped:
            opener = "[" if "__all__ = [" in stripped else "{"
            closer = "]" if opener == "[" else "}"
            depth = stripped.count(opener) - stripped.count(closer)
            if depth <= 0:
                ranges.append((i, i))
                i += 1
                continue
            j = i + 1
            while j < len(lines) and depth > 0:
                depth += lines[j].count(opener)
                depth -= lines[j].count(closer)
                j += 1
            ranges.append((i, j - 1))
            i = j
        else:
            i += 1
    return ranges


def _collapse_blank_lines(lines: list[str]) -> list[str]:
    """Collapse consecutive blank lines to a single blank line."""
    out: list[str] = []
    prev_blank = False
    for line in lines:
        stripped = line.strip()
        if stripped == "":
            if prev_blank:
                continue
            out.append("\n")
            prev_blank = True
        else:
            newline = "\n" if line.endswith("\n") else ""
            out.append(line.rstrip() + newline)
            prev_blank = False
    return out


def _line_starts(source: str) -> list[int]:
    """Character offset of the start of each line, 1-indexed access."""
    starts = [0]
    for index, character in enumerate(source):
        if character == "\n":
            starts.append(index + 1)
    return starts


def _offset(starts: list[int], position: tuple[int, int]) -> int:
    """Absolute character offset of a (line, column) pair, AST-style 1-based line."""
    line, column = position
    return starts[line - 1] + column


def _remove_inline_comments(source: str) -> str:
    """Remove inline ``# ...`` comments that fall outside string literals.

    Uses the tokenizer so ``#`` inside strings, docstrings, f-strings, and
    raw strings is never touched.  Trailing whitespace left behind is handled
    by the trailing-whitespace strip step.
    """
    starts = _line_starts(source)
    spans: list[tuple[int, int]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                spans.append((_offset(starts, tok.start), _offset(starts, tok.end)))
    except tokenize.TokenError:
        # If the source can't be tokenized, skip inline comment removal
        # rather than corrupting the output.
        return source

    result = source
    for start, end in sorted(spans, reverse=True):
        result = result[:start] + result[end:]
    return result


def _public_names(source: str) -> set[str]:
    """Return top-level public names (not starting with ``_``) defined in source."""
    tree = ast.parse(source)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for leaf in ast.walk(target):
                    if isinstance(leaf, ast.Name) and not leaf.id.startswith("_"):
                        names.add(leaf.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if not node.target.id.startswith("_"):
                names.add(node.target.id)
    return names


# ------------------------------------------------------------------- main shrink

def shrink(source: str) -> str:
    lines = source.splitlines(keepends=True)

    # 1. Remove header docstring
    lines_before = _find_header_end_line(source)
    if lines_before > 0:
        lines = lines[lines_before:]

    # 2. Remove docstrings from AST
    tree = ast.parse("".join(lines))
    ranges = _docstring_ranges(tree)
    for start, end, is_only in sorted(ranges, reverse=True, key=lambda r: r[0]):
        if is_only:
            indent = lines[start - 1][: len(lines[start - 1]) - len(lines[start - 1].lstrip())]
            lines[start - 1:end] = [f"{indent}pass\n"]
        else:
            del lines[start - 1:end]

    # 3. Remove __all__ assignments
    all_ranges = _all_assignment_ranges(lines)
    for start, end in sorted(all_ranges, reverse=True):
        del lines[start:end + 1]

    # 4. Remove `from __future__ import annotations`
    lines = [l for l in lines
             if "from __future__ import annotations" not in l]

    # 5. Remove inline comments (outside string literals)
    text = "".join(lines)
    text = _remove_inline_comments(text)
    lines = text.splitlines(keepends=True)

    # 6. Remove full-line comments and collapse blank lines
    lines = _collapse_blank_lines(lines)

    return "".join(lines)


def main() -> int:
    source = INPUT.read_text(encoding="utf-8")
    original_lines = source.count("\n") + 1
    original_bytes = len(source.encode("utf-8"))

    shrunk = shrink(source)

    # Verify it still parses
    ast.parse(shrunk)

    # Verify no public names were lost to shrinking
    original_public = _public_names(source)
    shrunk_public = _public_names(shrunk)
    lost = original_public - shrunk_public
    if lost:
        print(f"WARNING: {len(lost)} public name(s) lost to shrinking: "
              f"{sorted(lost)}", file=sys.stderr)

    OUTPUT.write_text(shrunk, encoding="utf-8")
    new_lines = shrunk.count("\n") + 1
    new_bytes = len(shrunk.encode("utf-8"))

    print(f"Lines: {original_lines} -> {new_lines} "
          f"({100 * (1 - new_lines / original_lines):.1f}% fewer)")
    print(f"Bytes: {original_bytes / 1024:.1f} KB -> "
          f"{new_bytes / 1024:.1f} KB "
          f"({100 * (1 - new_bytes / original_bytes):.1f}% smaller)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
