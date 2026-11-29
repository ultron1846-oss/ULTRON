# Phase 5 — bounded Chinese remainder generator

**Status:** implementation candidate in PR #230; exact-head CI and merge are pending.

## Scope

The university curriculum topic `Chinese_remainder_theorem` is implemented as a deliberately restricted exact exercise family:

| Difficulty | Number of congruences | Available prime moduli |
|---|---:|---|
| 1 | 2 | 2, 3, 5, 7 |
| 2 | 2 | 2, 3, 5, 7, 11 |
| 3 | 3 | 2, 3, 5, 7, 11, 13 |
| 4 | 3 | 2, 3, 5, 7, 11, 13, 17 |
| 5 | 3 | 2, 3, 5, 7, 11, 13, 17, 19, 23 |

The generator samples distinct pairwise-coprime prime moduli, chooses a hidden solution in the canonical interval `[0, product(moduli))`, and derives the residues. It does not call the verifier to obtain the answer.

## Independent verification

The verifier consumes the declared moduli and residues, checks strict integer types (booleans are rejected), difficulty-specific modulus bounds, residue ranges, congruence count, and pairwise coprimality. It reconstructs the solution with the Chinese Remainder Theorem modular-inverse formula, reduces to the least nonnegative representative, then requires the entire problem object to match its canonical representation.

The verifier rejects repeated/non-coprime moduli, out-of-range and boolean residues, incorrect combined modulus, noncanonical representatives, missing fields, wrong topics, and altered presentation fields.

## Evidence in the candidate

- 500 deterministic seed/difficulty combinations independently checked.
- Negative and extreme integer seeds exercised across all five difficulty levels.
- A deterministic subset is brute-force searched across one complete combined-modulus period to confirm uniqueness.
- Tamper and malformed-input regression tests are included.
- The independent validation manifest, university curriculum map, university registry, and combined registry are updated together.

## Explicit limitations

This is not a generalized CRT solver. Composite moduli, non-coprime systems, inconsistent congruences, very large moduli, and arbitrary symbolic inputs are out of scope. It is one bounded generator template, not general number-theory competence or a mastery claim. The registry state remains `generator_available_not_mastered`; no benchmark or mastery evidence is added.

No production dataset was generated or downloaded. No model weights were trained, no optimizer step was performed, and no remote training job was started.
