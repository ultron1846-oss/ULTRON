# Phase 5 — bounded Pigeonhole Principle generator

**Status:** implementation candidate; exact-head CI and merge pending.

## Scope

The university curriculum topic `pigeonhole_principle` is implemented as a bounded exact exercise: distribute `n` distinct objects among `k` boxes and determine the minimum occupancy guaranteed in at least one box.

- Difficulty 1–5 controls the upper bounds for boxes and objects.
- The supported range is `2 ≤ k ≤ min(12, 2d + 2)`, `k < n ≤ min(120, 18d + 24)`.
- Inputs are positive strict integers; booleans and non-integer values are rejected.
- The expected guarantee is `ceil(n/k)`.

## Independent verification

The generator formats the result using integer ceiling arithmetic. The verifier derives the quotient and remainder with `divmod(n, k)` and independently computes `q + 1` when the remainder is nonzero. It compares this value with the stored guarantee and requires the entire canonical item to match.

The sharp inequality is checked in the seeded test suite:

`k(q - 1) < n ≤ kq`

This shows that fewer than `q` objects in every box cannot hold for all `n` objects, and that `q` is the smallest guaranteed occupancy.

## Validation in the candidate

- 500 deterministic seed/difficulty samples.
- Quotient/remainder recomputation and the sharp inequality for every sample.
- Exhaustive inequality checks for every `2 ≤ k ≤ 12` and `k < n ≤ 120`.
- Negative/extreme seed replay, strict-type rejection, malformed-input handling, and answer/ingredient tamper rejection.
- The existing prerequisite edge from `counting_principles` is preserved.

## Explicit limitations

This is a single bounded Pigeonhole Principle calculation template, not general combinatorics or a proof assistant. It does not cover generalized pigeonhole constructions, extremal graph theory, infinite sets, or symbolic proofs. The registry remains `generator_available_not_mastered`; no benchmark or mastery status is added.

No production dataset was generated or downloaded. No model weights were trained or updated, no optimizer step was performed, and no remote training job was started.
