# Phase 5 — tokenizer and mathematical representation audit

**Date:** 2026-11-29  
**Branch:** `phase5/tokenizer-contract-representation-2026-11-29`  
**Status:** contract hardening implemented; exact-head CI and benchmark artifact pending.  
**Training:** not performed or authorized by this work.

## Canonical v1 contract

The repository's canonical tokenizer is a deterministic, fixed 240-entry lexical vocabulary:

| Token | ID | Behavior |
| --- | ---: | --- |
| PAD | 0 | Batch padding only; masked from valid attention/loss targets |
| BOS | 1 | Optional sequence-start marker |
| EOS | 2 | Optional sequence-end marker |

The lexer uses longest-match rules for explicitly listed TeX commands/operators and a trie for lookup. It preserves supported source characters and whitespace, reports unsupported characters using Python string code-point offsets, and does not silently normalize, map unknown characters, pad, truncate, or expand the vocabulary. It is a lexical layer—not a parser, semantic math representation, or general LaTeX/Unicode tokenizer.

The canonical order and version are validated when a vocabulary asset is loaded. Model config and checkpoints bind `tokenizer_version`, `vocab_size`, and PAD ID; unsupported versions and mismatches fail closed. Version-1 IDs are not changed by this work.

## Contract defects hardened in this follow-up

- `MathVocabulary` now blocks normal attribute reassignment and exposes its token-ID map as a read-only mapping. This prevents accidental runtime drift between the token tuple, ID map, and lexer's cached trie.
- `MathTokenizer.vocabulary` is read-only after construction; rebinding the public vocabulary property cannot silently leave the trie out of sync.
- `add_bos`, `add_eos`, and `skip_special_tokens` require actual booleans rather than accepting arbitrary truthy/falsy values.
- Added regression coverage for immutable token/version fields, mapping mutation, vocabulary rebinding, and invalid special-token flags.

## Reproducible representation experiment

The benchmark adds 16 fixed mathematical fixtures covering long integer literals, fractions, limits, sums, radicals, Unicode notation, equivalent lexical spellings, and long expressions. It compares:

1. **Canonical v1:** one token per ASCII decimal digit; fixed 240-token vocabulary.
2. **Fixed two-digit chunks:** decimal runs are grouped left-to-right into pairs, with one trailing digit where needed. This candidate adds 100 pair tokens, yielding a hypothetical 340-token v2 vocabulary if appended without changing v1 IDs. The benchmark verifies exact source reconstruction by concatenating the chunks.
3. **Whole numeric literal tokens:** one token per complete decimal run. This reduces sequence length further on the fixture but creates an unbounded literal vocabulary unless a separate bounded numeric encoding is designed; it is not eligible as a canonical vocabulary in this form.
4. **Structured expression input:** not benchmarked. The repository does not yet define a canonical parser/AST serializer with a semantics-preserving interface, so a token-count comparison would not be meaningful or reproducible.

The Phase 1 benchmark workflow emits the exact fixture counts and token reductions in its JSON artifact. These are **sequence-length measurements only**; they do not demonstrate training convergence, mathematical quality, latency improvement, or a reason to migrate checkpoints. The pair-token candidate remains benchmark-only and is not adopted.

## Performance measurement

The existing Phase 1 benchmark compares the trie tokenizer against a reference full-vocabulary longest-match scanner using the same curated inputs, deterministic seed, warmups, and repeated timing. It checks token-ID equivalence before reporting timing. Exact-head CI artifact values will be added after the workflow completes; no local timing or target-device performance is claimed.

## Compatibility and adoption decision

- Keep tokenizer v1 canonical for existing checkpoints.
- Do not adopt v2 based on token-count reduction alone.
- Any future v2 proposal must include a fixed bounded vocabulary, explicit special-token IDs, deterministic token/offset semantics, exact round-trip and boundary tests, old-checkpoint rejection or an explicit migration, and a held-out mathematics benchmark before any quality claim.
- A structured representation requires a versioned parser/AST schema, canonical serialization, and independent round-trip/semantic validation first.

## Safety and limitations

No model weights were allocated or updated, no optimizer step occurred, no training was run, no production dataset was generated or downloaded, and no remote job was started. The experiment uses only fixed source fixtures and does not invoke the model.
