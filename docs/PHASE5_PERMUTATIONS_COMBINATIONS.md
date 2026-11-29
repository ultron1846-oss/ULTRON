# Phase 5 — bounded permutations and combinations generator

**Status:** implementation candidate; exact-head CI and merge pending.

## Scope

The university topic `permutations_and_combinations` is implemented as one exact exercise family. Each item asks for the number of ways to select `r` distinct elements from a population of `n` distinct elements, either with order significant (permutation) or order ignored (combination).

The generator selects:

- Population size `2 ≤ n ≤ min(20, 4d + 4)`, where difficulty `d` is 1 through 5.
- Selection size `0 ≤ r ≤ n`.
- One of the two explicitly named selection types.

The question text states whether order matters. The answer is an exact integer.

## Independent verification

The generator obtains a candidate from its seeded random stream and constructs the display using exact factorial formulas. A separate verifier reads only the bounded ingredients, checks strict integer types (booleans rejected), population/difficulty limits, selection-size bounds and the explicit selection type, then independently recomputes the count with multiplicative recurrences (not the generator's factorial path):

- Permutation: `n!/(n-r)!`
- Combination: `n!/(r!(n-r)!)`

It reconstructs and compares the complete canonical problem object. It does not trust the stored answer or stored count.

The dedicated regression test independently recomputes all 500 deterministic seed/difficulty samples and compares bounded small populations against direct enumeration using `itertools.permutations` and `itertools.combinations`. It includes empty and full selections, negative/extreme seed replay, malformed types, invalid selection kinds, missing fields, and answer/count tampering.

## Explicit limitations

This is a narrow exact selection-counting template, not a general combinatorics solver. It does not cover combinations with repetition, circular permutations, multinomial arrangements, constrained selections, inclusion-exclusion, proofs, or word problems. It is not a mastery or benchmark claim.

The existing `counting_principles` topic remains the separate multiplication-rule exercise family; it is not renamed or broadened by this change.

No production dataset was generated/downloaded. No model weights were trained or updated, no optimizer step was performed, and no remote training job was started.
