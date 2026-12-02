"""Fixed-seed adversarial fuzzing for bounded rational parsing.

Property under test: for every input, the bounded parsers either return a
correct value or raise one of the documented exception types -- never hang,
never raise anything else, never exhaust memory. The whole suite carries a
hard wall-clock bound so a reintroduced unbounded ``Fraction(...)`` conversion
fails the test instead of wedging CI (the pre-fix ``Fraction("1e999999999")``
bomb does not terminate in reasonable time).

Seed is fixed so failures are reproducible.
"""
import random
import string
import time
import unittest
from fractions import Fraction

from ultron_core.answer_equivalence import (
    _parse_rational,
    compare_answer_equivalence,
)
from ultron_core.exact_rational import (
    MAX_RATIONAL_BITS,
    MAX_RATIONAL_TEXT_CHARS,
    check_rational_text_budgets,
    parse_bounded_rational,
    parse_fraction_text,
)

SEED = 20261202
# OverflowError is answer_equivalence's documented resource-budget signal
# (caught at its public boundary and mapped to an "unverifiable" result);
# ValueError/TypeError/ZeroDivisionError are the standard rejects elsewhere.
ALLOWED = (ValueError, TypeError, ZeroDivisionError, OverflowError)


def _random_ascii(rng, max_len=120):
    length = rng.randint(0, max_len)
    return "".join(rng.choice(string.printable) for _ in range(length))


def _bomb(rng):
    shape = rng.randint(0, 5)
    if shape == 0:  # exponent bomb
        return f"{rng.choice('123456789')}e{rng.choice(['', '+', '-'])}" + "".join(
            rng.choice("0123456789") for _ in range(rng.randint(1, 1500))
        )
    if shape == 1:  # oversized fraction
        left = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 1500)))
        right = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 1500)))
        return f"{rng.choice('+-')}{left}/{right}"
    if shape == 2:  # tiny decimal with huge zero run
        zeros = "".join("0" for _ in range(rng.randint(1, 1600)))
        return f"0.{zeros}1"
    if shape == 3:  # long digit run
        return "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 3000)))
    if shape == 4:  # malformed fraction shapes
        return rng.choice(["1/", "/2", "1.2.3", "1e", "e3", "1__0", "--5", "1 / 2"])
    # random printable junk with occasional structured fragment
    base = _random_ascii(rng, 80)
    return base + rng.choice(["1e999999999", "9" * 1300, "3/4", "0.5"])


def _valid(rng):
    """Within-budget inputs that must parse successfully."""
    form = rng.randint(0, 3)
    if form == 0:
        return str(rng.randint(-10**12, 10**12))
    if form == 1:
        num = rng.randint(-10**6, 10**6)
        den = rng.randint(1, 10**6)
        return f"{num}/{den}"
    if form == 2:
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 40)))
        return f"{rng.choice('+-')}{digits}.{digits}"
    exponent = rng.randint(-40, 40)
    mantissa = rng.randint(1, 10**12)
    return f"{mantissa}e{exponent:+d}"


class RationalFuzzTests(unittest.TestCase):
    def _run_fuzz(self, parser, inputs, wall_seconds):
        started = time.monotonic()
        for value in inputs:
            try:
                parser(value)
            except ALLOWED:
                pass
            except Exception as exc:  # unexpected exception type
                self.fail(
                    f"{parser.__qualname__} raised {type(exc).__name__}: {exc} "
                    f"for input {value[:80]!r}"
                )
        elapsed = time.monotonic() - started
        self.assertLess(
            elapsed, wall_seconds,
            f"{parser.__qualname__} fuzz of {len(inputs)} inputs took {elapsed:.2f}s "
            f"(limit {wall_seconds}s) -- possible unbounded parse",
        )

    def test_parse_fraction_text_fuzz(self):
        rng = random.Random(SEED)
        inputs = [_bomb(rng) for _ in range(3000)] + [_random_ascii(rng) for _ in range(2000)]
        self._run_fuzz(parse_fraction_text, inputs, wall_seconds=10.0)

    def test_parse_bounded_rational_fuzz(self):
        rng = random.Random(SEED + 1)
        inputs = [_bomb(rng) for _ in range(3000)] + [_random_ascii(rng) for _ in range(2000)]
        self._run_fuzz(parse_bounded_rational, inputs, wall_seconds=10.0)

    def test_check_budgets_fuzz(self):
        rng = random.Random(SEED + 2)
        inputs = [_bomb(rng) for _ in range(2000)] + [_random_ascii(rng) for _ in range(2000)]
        self._run_fuzz(check_rational_text_budgets, inputs, wall_seconds=10.0)

    def test_answer_equivalence_parser_fuzz(self):
        rng = random.Random(SEED + 3)
        # answer_equivalence has a 256-char cap; include oversized inputs too.
        inputs = (
            [_bomb(rng) for _ in range(1500)]
            + [_random_ascii(rng) for _ in range(1500)]
            + ["".join(rng.choice(string.printable) for _ in range(rng.randint(257, 600)))
               for _ in range(500)]
        )
        started = time.monotonic()
        for value in inputs:
            try:
                result = _parse_rational(value)
            except ALLOWED:
                continue
            except Exception as exc:
                self.fail(
                    f"_parse_rational raised {type(exc).__name__}: {exc} "
                    f"for input {value[:80]!r}"
                )
            self.assertLessEqual(
                abs(result.numerator).bit_length(), MAX_RATIONAL_BITS,
                "parser returned a value above the documented bit budget",
            )
            self.assertLessEqual(
                result.denominator.bit_length(), MAX_RATIONAL_BITS,
                "parser returned a value above the documented bit budget",
            )
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 10.0, f"answer-equivalence fuzz took {elapsed:.2f}s")

    def test_public_answer_equivalence_never_raises(self):
        # Contract callers rely on: compare_answer_equivalence returns a
        # result object for ANY inputs -- malformed, oversized, adversarial,
        # wrong-typed -- and never propagates an exception.
        rng = random.Random(SEED + 6)
        answer_types = [
            "rational", "integer", "decimal", "fraction",
            "polynomial", "equation", "", "junk", None, 42, ["rational"],
        ]
        inputs = [_bomb(rng) for _ in range(1000)] + [_random_ascii(rng) for _ in range(1000)]
        started = time.monotonic()
        for value in inputs:
            answer_type = rng.choice(answer_types)
            other = rng.choice(inputs)
            try:
                result = compare_answer_equivalence(value, other, answer_type)
            except Exception as exc:
                self.fail(
                    f"compare_answer_equivalence raised {type(exc).__name__}: {exc} "
                    f"for ({value[:60]!r}, {other[:60]!r}, {answer_type!r})"
                )
            self.assertIn(
                result.status, {"equivalent", "not_equivalent", "unverifiable"},
                f"unexpected status {result.status!r}",
            )
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 15.0, f"public API fuzz took {elapsed:.2f}s")

    def test_valid_corpus_always_parses(self):
        rng = random.Random(SEED + 4)
        for _ in range(2000):
            value = _valid(rng)
            self.assertIsInstance(parse_fraction_text(value), Fraction, value)
            self.assertIsInstance(parse_bounded_rational(value), Fraction, value)
            check_rational_text_budgets(value)

    def test_valid_corpus_respects_text_budget(self):
        # Documented limit sanity: valid corpus stays inside the char budget.
        rng = random.Random(SEED + 5)
        for _ in range(500):
            value = _valid(rng)
            self.assertLessEqual(len(value), MAX_RATIONAL_TEXT_CHARS)


if __name__ == "__main__":
    unittest.main()
