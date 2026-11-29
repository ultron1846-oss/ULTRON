# Phase 5 — bounded permutations and combinations generator

**Status:** merged PR #231 as `a82efcaf0183c374a184433ca408f3d039ef8a8d`; exact tested head `483c7c073b8ff1daa795cb685c0c93893e6ef364` passed all required workflows.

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

The dedicated regression test independently recomputes all 500 deterministic seed/difficulty samples and compares bounded small populations against direct enumeration using `itertools.permutations` and `itertools.combinations`.

Exact-head CI: Node Tests #1041 (`46240263393`), Python AI Core #992 (`46240263485`; 837 tests in 86.083 seconds plus non-training ablation and CPU smoke), Level 1 Math Tooling #509 (`46240263420`; 5,000 randomized cases), and Security/dependency #143 (`46240263397`) all passed. It includes empty and full selections, negative/extreme seed replay, malformed types, invalid selection kinds, missing fields, and answer/count tampering.

## Explicit limitations

This is a narrow exact selection-counting template, not a general combinatorics solver. It does not cover combinations with repetition, circular permutations, multinomial arrangements, constrained selections, inclusion-exclusion, proofs, or word problems. It is not a mastery or benchmark claim.

The existing `counting_principles` topic remains the separate multiplication-rule exercise family; it is not renamed or broadened by this change.

No production dataset was generated/downloaded. No model weights were trained or updated, no optimizer step was performed, and no remote training job was started.

## Registry status after merge

University curriculum: 73 of 218 topics have generator templates; 145 remain without a generator. The combined registry has 126 of 271 entries generator-available, with 75 independently validated. This topic is `generator_available_not_mastered`, `not_benchmarked`, and `not_mastered`.
