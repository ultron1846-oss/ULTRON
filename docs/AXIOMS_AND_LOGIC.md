# Axioms and logical checking

Owner request: *"give Ultron logical thinking and identify axioms."*

A 61.8M-parameter model trained on generated arithmetic cannot be given logic by adding more
training. It can imitate the shape of a derivation without knowing why a step is legal. What it *can*
be given is a **checker**: a fixed axiom set, an exact decision procedure, and a machine that says
which axiom licenses a step — or that nothing does.

That is what `ultron_core/axioms.py` is. It is also how a model's reasoning gets graded on more than
the final answer.

## The axiom set

| Axiom | Statement |
|---|---|
| `additive_identity` | a + 0 = a |
| `multiplicative_identity` | a · 1 = a |
| `multiplicative_zero` | a · 0 = 0 |
| `additive_inverse` | a + (−a) = 0 |
| `commutativity_of_addition` | a + b = b + a |
| `commutativity_of_multiplication` | a · b = b · a |
| `associativity_of_addition` | (a + b) + c = a + (b + c) |
| `associativity_of_multiplication` | (a · b) · c = a · (b · c) |
| `distributivity` | a · (b + c) = a·b + a·c |
| `subtraction_as_addition` | a − b = a + (−b) |
| `division_as_multiplication` | a / b = a · (1/b), b ≠ 0 |
| `exponent_expansion` | (a + b)² = a² + 2ab + b² |
| `equality_congruence_additive` | a = b ⟹ a + c = b + c |
| `equality_congruence_multiplicative` | a = b ⟹ a·c = b·c, c ≠ 0 |
| `arithmetic_evaluation` | 6 · 7 = 42 (computed exactly; no variables) |

`arithmetic_evaluation` is in the list on purpose. Without it, a numeric step gets dressed up as
"associativity" — a real bug this module had for ten minutes during development. A label that
overstates what was proved is worse than a plain one.

## Two different questions, two different checks

**"Are these two expressions equal?"** — decided exactly by expanding both to a canonical polynomial
over `Fraction` coefficients. If the canonical forms differ, the step is wrong and no axiom is
offered. This is a decision, not a heuristic.

**"Does this equation have the same solutions as that one?"** — decided by solving both exactly and
comparing. A worked solution does not claim `2x+3 = 7` *equals* `2x = 4`; it claims the second
follows from the first. Attributing that step requires comparing **each side separately**:

```
2*x + 3 = 7   →   2*x = 4      both sides lost 3   → equality_congruence_additive
2*x = 4       →   x = 2        both sides × 1/2    → equality_congruence_multiplicative
2*x + 3 = 7   →   2*x = 5      ✗ changes the solution set → invalid
```

## Usage

```bash
python3 -m ultron_core.axioms --axioms                      # the list above
python3 -m ultron_core.axioms --check "2*(x+3)" "2*x+6"     # equivalent? which axiom?
python3 -m ultron_core.axioms --step "2*x + 3 = 7" "2*x = 4"  # preserves solutions?
python3 -m ultron_core.axioms --solve "3*x = 12"            # exact answer
python3 -m ultron_core.axioms --trace "2*x + 3 = 7"         # verified worked solution
python3 -m ultron_core.axioms --audit steps.txt             # audit a list of steps
```

`--trace` will not emit a step that the checker rejects: the generator and the checker share the
same code path, so a trace coming out of it cannot contain an unjustified move.

## What it found in the real data

Auditing imported traces (200 GSM8K rows, 743 steps):

| | |
|---|---|
| Steps containing a checkable `<<expr=result>>` claim | **707 valid, 0 invalid, 36 unparsed** |
| Axiom attributed | `arithmetic_evaluation` × 707 |

Two honest readings of that:

1. The imported data's arithmetic is **sound** — 707 recomputed claims, none wrong. That matches the
   importer's independent verification from a different angle.
2. It is **not symbolic reasoning**. GSM8K's steps are prose with numeric calculator annotations; no
   distributive law, no variable, nothing to attribute beyond arithmetic. The axiom layer found
   exactly that, and said so instead of inventing a law.

## What this does and does not give ULTRON

**Gives:**

- steps in a worked solution can be **graded individually**, not just the final answer;
- a trace that reaches the right answer by an illegal move is now detectable;
- training targets can carry an axiom label, so "show your work" becomes "show which law you used";
- a deterministic opponent for the model to be measured against — the same class of check the
  website's math engine already provides.

**Does not give:**

- general logical reasoning. This is algebra over one variable's linear equations plus polynomial
  equivalence. Geometry proofs, induction, quantifiers and contradiction are **out of scope today**.
- natural-language understanding of a word problem. "She sold half as many" stays unparsed, and
  unparsed is reported as unparsed — never as verified.
- a model that *uses* the axioms on its own. It can be *trained* on axiom-labelled traces and
  *graded* by the checker; it does not get a theorem prover bolted onto its weights.

## Next, in order

1. ~~Generate axiom-labelled traces for linear equations~~ — **done**, see
   [`AXIOM_TRACES.md`](AXIOM_TRACES.md): `ultron_core/axiom_traces.py` builds traces whose every
   step is re-audited at construction *and* at read time.
2. ~~Score traces by step validity~~ — **done**: `tools/evaluate_checkpoint.py --style reasoning`
   now reports `step validity` and `fully justified traces` next to exact match.
3. Extend the axiom set (inequalities, exponent laws, quadratics) — not started, and the honest
   blocker is that `linear_coefficients` and the equivalence prover only speak polynomials in one
   variable, so a new law needs a new decision procedure, not a new string in `AXIOMS`.

A result worth carrying forward: two generator traces were silently broken before this work —
`1*x + 0 = 6` produced **zero steps** and still reported `verified: True`, and
`-3*x = 0 → x = 0` was labelled "no single law isolated" because the zero side vetoed the scale
factor. Both are fixed and covered by tests; both were found by *running* 200 traces, not by
reading the code.
