"""Deterministic science generators, verified by the core's checkers.

The math generators under ``tools/math_generators`` produce exercises whose
answers can be recomputed. These do the same for science, but the contract is
stricter, because science has two kinds of statement:

* what the verifier can recompute exactly (a balanced equation, a limiting
  reagent, a kinematic displacement) - generated here in quantity;
* what it cannot (a melting point, a protein's function) - not generated here at
  all, because a generator that emits unverifiable text is a text generator
  pretending to be a curriculum.

Every problem carries the route by which it was verified, and
``verify_problem`` re-derives the answer by a route that does not reuse the code
that produced it.
"""
