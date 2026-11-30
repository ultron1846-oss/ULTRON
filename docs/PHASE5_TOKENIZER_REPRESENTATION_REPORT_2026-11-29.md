# Phase 5 — tokenizer and mathematical representation audit

**Date:** 2026-11-29  
**Branch:** `phase5/tokenizer-contract-representation-2026-11-29`  
**Status:** contract hardening implemented; exact-head CI passed on head `8feec99fb61a9974b636f7fc60359f4c80351922`. The benchmark artifact is from Phase 1 benchmark run [#46339631303](https://github.com/ultron1846-oss/ULTRON/actions/runs/46339631303).  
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

The exact CI artifact measured 16 fixtures / 387 source characters: v1 used **355 tokens** (maximum fixture 48); fixed two-digit chunks used **282 tokens** (maximum 32), a **20.56% token-count reduction**, with 42 distinct pair/single-digit chunks observed. The hypothetical v2 vocabulary would be 340 entries (240 existing + 100 pair tokens). Whole-literal tokenization used 225 tokens with 28 distinct numeric literals in this fixture set, but the one-token-per-literal policy is unbounded and not an eligible canonical vocabulary.

These are **sequence-length measurements only**; they do not demonstrate training convergence, mathematical quality, latency improvement, or a reason to migrate checkpoints. The pair-token candidate remains benchmark-only and is not adopted.

## Performance measurement

The exact-head CI benchmark used GitHub-hosted CPU (AMD EPYC 7763 64-Core, Python 3.11.18, PyTorch 2.15.0+cpu, one Torch thread), seed `20261128`, 3 warmups and 12 measured iterations on 112 characters / 91 tokens. The reference full-vocabulary scanner median was **0.900 ms**; the trie median was **0.119 ms**, a measured **7.55× ratio** for this small fixture set. The trie processed approximately **763,666 tokens/s** at the median. The result confirms token-ID equivalence and is a single hosted-run microbenchmark, not target-device performance. No local timing or iPad performance is claimed.

## Compatibility and adoption decision

- Keep tokenizer v1 canonical for existing checkpoints.
- Do not adopt v2 based on token-count reduction alone.
- Any future v2 proposal must include a fixed bounded vocabulary, explicit special-token IDs, deterministic token/offset semantics, exact round-trip and boundary tests, old-checkpoint rejection or an explicit migration, and a held-out mathematics benchmark before any quality claim.
- A structured representation requires a versioned parser/AST schema, canonical serialization, and independent round-trip/semantic validation first.

## Safety and limitations

No model weights were allocated or updated, no optimizer step occurred, no training was run, no production dataset was generated or downloaded, and no remote job was started. The experiment uses only fixed source fixtures and does not invoke the model.
