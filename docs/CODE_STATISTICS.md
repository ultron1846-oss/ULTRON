# ULTRON Code Statistics

The website's **Code Statistics** page reads the committed `code-stats.json` snapshot through a same-origin static request. It does not call GitHub's API, require an account, or expose any private data.

## Included files

The generator enumerates tracked files using `git ls-files` and includes source extensions:

- Python (`.py`)
- JavaScript (`.js`, `.mjs`, `.cjs`, `.jsx`)
- TypeScript (`.ts`, `.tsx`)
- HTML (`.html`)
- CSS/SCSS (`.css`, `.scss`)
- Shell (`.sh`)

Tests and development tools are included. Markdown documentation, JSON datasets/configuration, lockfiles, and non-source file types are not included.

## Exclusions

Dependency/vendor folders, build output, coverage output, caches, virtual environments, generated/artifact folders, minified/bundled files, package lockfiles, and the tracked TypeScript compiler output `math-engine.js` are excluded. Only files tracked by Git are considered.

## Counting rules

- **Total lines** is the sum of logical lines across included files.
- A final newline does not add an extra blank line; an empty file has zero lines.
- **Blank lines** contain only whitespace.
- **Comment lines** are full-line comments recognized for the file's language (Python/Shell `#`, JavaScript `//` and `/* ... */`, HTML `<!-- ... -->`, CSS/SCSS `/* ... */`).
- Lines containing code and an inline comment are counted as code, not split into two categories.
- Classification is line-oriented, not a full language parser. Multiline strings/docstrings and embedded-language fragments can affect comment classification; the total logical-line count is exact for the included files.
- Language totals sum to the repository totals; each included file is counted once.

Regenerate after source changes with `npm run code:stats`. Verify the committed snapshot with `npm run code:stats:check`; `npm test` runs that verification as part of the test suite.
