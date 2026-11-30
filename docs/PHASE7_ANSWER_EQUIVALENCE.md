# Phase 7 — bounded answer equivalence

This is a conservative extension to the university evaluation scorer. It does not invoke a model and does not claim full symbolic equivalence or proof verification.

## Modes

`score_university_predictions(...)` defaults to `equivalence_mode="exact"`, which retains canonical string matching.

The opt-in `equivalence_mode="bounded"` supports:

- **Exact rational values** for integer/rational answer types. Decimal and fraction forms are converted to exact `Fraction` values.
- **Exact polynomial normalization** for expression/polynomial/equation answer types, using ULTRON's MathParser and sparse rational Polynomial IR.
- **Polynomial equations** are moved to one side and normalized by a non-zero rational scalar, so `x=2` and `2=x` compare equivalent.

## Resource limits

- Source length: 256 characters
- Tokens: 128
- Parser nesting: 32
- Polynomial total degree: 8
- Polynomial terms: 128
- Exponent: 8
- Rational and polynomial coefficient numerator/denominator: 256 bits

The implementation uses no `eval`/`exec`, no external symbolic engine, and no network access. Division by variable polynomials, functions, negative powers, proof answers, and unsupported answer types are reported as **unverifiable** unless their canonical strings match exactly. They are not automatically marked incorrect.

## Scoring report

Bounded mode separates:
- exact canonical matches;
- equivalent-but-noncanonical matches;
- incorrect parseable answers;
- unverifiable outputs with reason codes;
- malformed outputs and abstentions.

The scorer still accepts caller-supplied predictions only. It does not call a model, train, write a corpus, or mark topics benchmarked/mastered.

## Remaining work

This is not general symbolic equivalence. Broader rational-function/domain equivalence, set/tuple/complex answer comparators, independently checked proofs, and semantic near-duplicate review for a frozen final benchmark remain pending.
