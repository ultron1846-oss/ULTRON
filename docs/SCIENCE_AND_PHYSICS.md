# Science and physics in the core

Status: **representation layer built and tested. No physics problems are generated
yet, no model has been trained on physics, and the tokenizer does not yet cover
units.** This document says what exists, what it is for, and the honest distance
to the rest.

## Why physics is not just more maths

A maths answer is a number. A physics answer is a number *with a dimension*, and
the dimension is the part that catches errors. `F = m·v` is a plausible slip for
`F = m·a`, and it has the dimension `M L T⁻¹` instead of `M L T⁻²`. A checker that
compares strings accepts it. A checker that compares dimensions refuses it before
any arithmetic happens.

That is the argument for building the representation before the generators: a
physics dataset whose own answers are dimensionally unchecked would be worse than
no physics dataset at all.

## What exists now

### `ultron_core/units.py` — exact quantities

* `Dimension`: exponents over the seven SI base dimensions, with rational
  exponents so `sqrt(area)` is expressible.
* `Unit`: a symbol, an exact rational scale to SI, and a dimension. A real
  recursive-descent parser handles `"kg*m/s^2"`, `"km/h"`, `"J/(mol*K)"`,
  `"W/(m^2*K^4)"`, `"s^-1"` and SI prefixes (`km`, `ms`, `μs`, `MN`).
* `Quantity`: an exact `Fraction` magnitude with a unit. Addition converts before
  adding and refuses mismatched dimensions; multiplication and division combine
  dimensions; conversion between units of the same dimension round-trips exactly.

Every magnitude is a `Fraction`. `"9.81"` parses to `981/100`, not to the nearest
binary float, because a generated answer is compared against a recomputed one and
a comparison between rounded numbers is a coin flip.

The registry carries exact scales for every SI base and derived unit, plus
minutes/hours/days, litres, tonnes, bars, electron-volts, watt-hours, calories,
standard atmosphere, torr, and the imperial units that still appear in textbook
problems (ft, inch, mile, lb, knot).

**Not offered: degrees↔radians.** That conversion needs π, and this module does
not carry approximations. Angles are handled where they belong, in trigonometry.

### `ultron_core/physical_constants.py` — exactness recorded, not assumed

22 constants, split into the ones the 2019 SI **defines** and the ones that are
**measured**:

| exact by definition | measured, with relative uncertainty |
|---|---|
| c, h, e, k_B, N_A, Δν_Cs, K_cd, g_n, atm, R, F | G, m_e, m_p, m_n, u, ε₀, μ₀, α, a₀, R∞, g_local |

`R` and `F` are *computed* from the defining constants rather than copied from a
table, so `R = N_A·k_B` holds exactly instead of to the digits someone typed. A
measured constant cannot be constructed without an uncertainty, and an exact one
cannot be constructed with one — both rules are enforced in `__post_init__` and
both have tests.

**Absent on purpose: ħ, σ (Stefan–Boltzmann).** Both equal an exact expression
times a power of π, so their values are irrational. Any finite decimal for them is
an approximation. My first draft stored them as "exact" with truncated values —
exactly the dishonesty this module exists to prevent, caught by a test that
checked `F = N_A·e` and failed. They are now absent, and a caller multiplies by π
where the approximation is visible.

## What is missing, in dependency order

1. **Physics problem generators** — kinematics, dynamics, energy and momentum,
   circuits, thermodynamics, waves and optics. Each builds its answer symbolically
   and must pass a *dimensional* check before a record exists, in the same shape
   as `column_arithmetic.record()`, so `Level1TrainingDataset` can consume it.
2. **Dimension-aware answer checking** — `answer_checking.py` compares maths text.
   A physics answer needs numeric tolerance derived from the constants' stated
   uncertainties, not from a guessed epsilon.
3. **Tokenizer coverage** — `MathVocabulary` has 240 tokens covering mathematics.
   Units, SI prefixes, and the constants' symbols are not in it. Extending the
   canonical vocabulary changes `vocab_size` and therefore invalidates every
   existing checkpoint, so it needs a versioned vocabulary and a migration note,
   not a quiet edit.
4. **Training data and a run** — nothing here has been trained on. The same
   caveat as the arithmetic traces: the supervision can be verified long before
   the learning can be claimed.

## What this deliberately is not

* Not a units-aware neural model. The model does not know that `m/s^2` exists —
  that is item 3, and it is the largest piece of work on the list.
* Not a claim that ULTRON can solve physics. It can represent and check physical
  quantities exactly; it cannot yet generate a physics problem or answer one.
* Not uncertainty propagation. Constants record their uncertainty; nothing
  propagates it through a calculation yet, and pretending otherwise would produce
  answers with fabricated error bars.
