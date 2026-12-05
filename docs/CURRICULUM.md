# The curriculum: 93 topics, and what is actually behind each one

ULTRON's stated purpose is to be the foundation for ninety-three subjects, from
arithmetic to astrobiology. This document records what that foundation consists
of today, measured rather than asserted, and what it does not consist of.

Run the measurement yourself:

```bash
python tools/topic_coverage.py          # full report
python tools/topic_coverage.py --check  # non-zero exit if any claim is unsupported
```

## The claim, stated once

The curriculum is a **map of what can be checked**, not a list of what has been
learned. Of the 93 topics:

| status | count | meaning |
|---|---|---|
| has a generator | 24 | data can be produced for it today |
| has a checking module | 15 | answers for it can be validated in code |
| no generator at all | 69 | there is no training data for it |

A topic can have a checker and no data, or data and no checker. Both are worth
having; neither is "covered" in the sense a learner would understand.

## Four verification tiers

The central design decision is that topics are not equally checkable, and the
taxonomy says so per topic instead of averaging it into a number.

**`recomputed` (22 topics)** — an independent algorithm in this repository can
recompute the answer from the question. Arithmetic, number theory, exact linear
algebra, finite group theory, combinatorics, probability over the rationals,
graph theory, cryptography, stoichiometry. Data in this tier can be generated
automatically and trusted, because the answer is derivable, not remembered.

**`reference` (47)** — the answer can be checked against a reference
implementation or a stated numerical tolerance, but not re-derived symbolically
at this scale. Trigonometry beyond special angles, differential equations,
statistics, most of physics, numerical analysis. Data here is usable, but every
item carries the tolerance it was checked at.

**`sourced` (24)** — nothing here can recompute the answer, and at this scale
nothing plausibly will. Cell biology, organic chemistry, most of the life
sciences, particle physics data, cosmology. The only honest contract is
provenance. A sourced item must never be labelled `recomputed`; the tests enforce
that the life sciences are not claimed as recomputable.

**`none` (0)** — no target format defined yet. Currently empty only because every
topic has been triaged into one of the three above; if a future topic has no
format, this tier is where it belongs.

## Prerequisites

Each topic declares its prerequisites, and the graph must be acyclic:

```python
from ultron_core.curriculum import topological_order, prerequisites_of

topological_order()[:4]                  # ('Arithmetic', 'Number Theory', 'Set Theory', 'Mathematical Logic')
prerequisites_of("Machine Learning", transitive=True)   # includes Statistics, Probability, Combinatorics, Arithmetic
```

Cycles are rejected at import. A curriculum with a cycle has no teaching order,
and discovering that while generating data is worse than discovering it at load.

## What was built to make one science topic real

`ultron_core/stoichiometry.py` is the first science module, chosen because it is
the one chemistry topic where correctness is decidable: atoms are conserved, so a
balanced equation is an integer solution of a linear system.

```python
from ultron_core.stoichiometry import balance, limiting_reagent, molar_mass

balance("C3H8 + O2 -> CO2 + H2O")        # C3H8 + 5O2 -> 3CO2 + 4H2O
balance("Fe + O2 -> Fe2O3")              # 4Fe + 3O2 -> 2Fe2O3
molar_mass("Fe2O3")                      # 159.687..159.689 g/mol
limiting_reagent(balance("H2 + O2 -> H2O"), {"H2": "4", "O2": "1"}, "H2O")
```

Three kinds of exactness are kept apart there, because conflating them is how
chemistry teaching material becomes subtly wrong:

- **Atom bookkeeping is exact.** Parsing, atom counts, coefficients, mole ratios,
  limiting reagents, yields are integer or rational arithmetic. The tests check
  balance results by an independent atom tally *and* by total mass on each side.
- **Atomic weights are intervals.** Hydrogen is not 1.008; it is `[1.00784,
  1.00811]`, and twelve common elements have no single published value. Molar
  mass therefore returns a `MassRange`, not a number.
- **Empirical formulas from measured percentages are estimates.** Exact rational
  arithmetic on rounded data produces absurd subscripts (`H1121225792456C...`),
  so that function takes an explicit tolerance and raises when no small integer
  ratio fits.

## Classical mechanics: exact where mechanics is arithmetic

`ultron_core/mechanics.py` covers the part of mechanics that is rational
arithmetic, and refuses floats so that it stays that way:

```python
from ultron_core.mechanics import motion, elastic_collision, projectile, kinetic_energy

motion(0, 2, 3)                       # s = 9 m, v = 6 m/s after 3 s
elastic_collision(1, 1, 2, 0)         # equal masses exchange velocities
projectile(3, 4, 10)                  # range 12/5 m, peak 4/5 m, flight 4/5 s
kinetic_energy(2, (3, "m"))           # MechanicsError: L is not L T^-1
```

Every quantity is dimension-checked against `units.py`, so a force must be
`M L T^-2` and a momentum `M L T^-1`; the test suite includes that exact trap.
Collision results are verified in the tests by recomputing momentum and kinetic
energy from the raw velocities, independently of the module's own helpers.

Irrational results do not get a float and a shrug. `period_of_spring` returns an
`InexactValue` carrying the exact ratio it came from:

```python
period_of_spring(1, 4)               # 2*pi*sqrt(1/4) ~= 3.14159 s
```

## Information theory: exact codes, honest logarithms

`ultron_core/information_theory.py` splits the subject where it actually splits:

```python
from ultron_core.information_theory import distribution, shannon_entropy, huffman
from ultron_core.information_theory import expected_code_length, kraft_sum

dist = distribution({"a": "1/2", "b": "1/4", "c": "1/4"})
shannon_entropy(dist)                     # 1.5 bits (= 3/2), exact
shannon_entropy(distribution({"a": "1/3", "b": "1/3", "c": "1/3"}))
                                          # 1.58496 bits = -sum p log2 p, not exact
expected_code_length(dist, huffman(dist)) # 3/2, exact Fraction
kraft_sum([1, 2, 2])                      # 1, exactly
```

Huffman lengths, Kraft sums, prefix-freeness and expected code length are rational
and are returned as `Fraction`. Entropy is `log2` of a rational and usually is
not, so it returns `Bits`, which carries the exact value when one exists (a fair
coin is exactly 1 bit; four equiprobable symbols exactly 2) and otherwise states
the expression `-sum p log2 p` alongside the float. A caller can therefore always
tell a true 1.0 from an approximation that looks tidy.

## Game theory: equilibria that are proved, not approximated

`ultron_core/game_theory.py` solves zero-sum games by exact support enumeration
and screens every candidate against *all* pure strategies, so a strategy that is
merely optimal within its own support cannot pass:

```python
from ultron_core.game_theory import ZeroSumGame, nash_equilibria_2x2

game = ZeroSumGame.from_rows([[3, 0], [0, 2]])
game.value()                              # 6/5
game.optimal_strategies()                 # ((2/5, 3/5), (2/5, 3/5))
ZeroSumGame.from_rows([[1, -1], [-1, 1]]).value()   # 0, matching pennies

nash_equilibria_2x2([[3, 0], [5, 1]], [[3, 5], [0, 1]])   # defect/defect only
```

Iterated removal of weakly dominated rows records which row justified each
removal, so a reduction is auditable rather than mysterious. Games larger than
64 cells are refused instead of silently approximated.

## Genetics: the one biology topic that is arithmetic

Biology is almost entirely `sourced` - statements that cannot be recomputed.
Mendelian inheritance is the exception, and `ultron_core/genetics.py` computes it
exactly:

```python
from ultron_core.genetics import cross, dominant_phenotype, hardy_weinberg

cross("Aa", "Aa").ratio()                             # {'AA': 1, 'Aa': 2, 'aa': 1}
dominant_phenotype(cross("Aa", "Aa"), dominant_allele="A").simplified()
                                                      # {'dominant': 3, 'recessive': 1}
testcross("A", "a").ratio()                           # {'Aa': 1, 'aa': 1}
hardy_weinberg({"A": "1/2", "a": "1/2"})              # 1/4 : 1/2 : 1/4
```

The 3:1 and 9:3:3:1 ratios are **derived**, not stored: a dihybrid cross is the
product of two single-locus crosses, and the tests recover 9:3:3:1 by collapsing
genotypes. Chi-square is computed exactly as a `Fraction`; the p-value is
deliberately not computed, because it needs the incomplete gamma function and
this module does not smuggle floats back in through a special function.

What is deliberately absent: linkage, penetrance, epistasis, population
structure. Those change the answer in ways not derivable from first principles,
and an exact answer to the wrong model is still wrong.

## Thermochemistry: sourced data, exact arithmetic

The clearest case of the distinction the whole curriculum rests on:

```python
from ultron_core.thermochemistry import enthalpy_of_reaction

enthalpy_of_reaction(
    [("CH4", "g", 1), ("O2", "g", 2)],
    [("CO2", "g", 1), ("H2O", "l", 2)],
)                                     # -890.3 kJ/mol, exactly
```

The formation enthalpies are **measured** - they cannot be recomputed, and the
table says so. The Hess's-law combination over them is **exact** rational
arithmetic, so a closed cycle sums to exactly zero rather than to within a
tolerance, and scaling a reaction scales its enthalpy exactly. A lookup for a
compound outside the table raises instead of guessing.

## What does not exist yet, plainly

- 69 topics have no generator. Physics now has one checker (mechanics) but still
  no generator; biology has 13 topics and neither.
- No sampled-output scoring at evaluation time; generators produce answers, not
  graded traces.
- The tokenizer covers mathematical symbols only. Chemistry notation (`Fe2O3`,
  arrows, state labels) is not in the vocabulary, so bonding the science modules
  into training requires a versioned vocabulary change.

## How to extend coverage honestly

1. Pick a topic whose answers are decidable (`recomputed`) or whose tolerance is
   stated (`reference`).
2. Write the module in `ultron_core/`, with an oracle that shares no code with
   the implementation.
3. Add it to `MODULES` in `tools/build_single_file_ai.py` — the single-file
   bundle is CI-enforced, and `tools/topic_coverage.py` fails if a topic claims a
   checker the bundle cannot reach.
4. Name it in `TOPIC_MODULES` in `ultron_core/curriculum.py`.
5. Add a generator under `tools/math_generators/` and name its topic in the
   curriculum entry, or leave the generator list empty and say so.

Step 3 is the one that keeps the foundation honest: a checker that exists in the
tree but not in the shipped file is a checker no model will ever run.
