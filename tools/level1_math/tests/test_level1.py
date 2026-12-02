import random
import string
import time
from fractions import Fraction
import pytest
from sympy import sympify, solve, Symbol, Eq
from ultron_level1 import generate_problem, verify

@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_generated_problems_verify(difficulty):
    rng = random.Random(12345)
    for _ in range(500):
        p = generate_problem(rng, difficulty)
        assert verify(p, p["answer"])
        assert not verify(p, "999999999999")

def test_invalid_difficulty():
    with pytest.raises(ValueError):
        generate_problem(random.Random(0), "impossible")

def test_adversarial_fuzz_never_hangs():
    # Property: every input either parses or raises a documented exception,
    # within a hard wall-clock bound (a reintroduced unbounded Fraction(...)
    # conversion would blow the bound instead of wedging CI).
    from ultron_level1.verifier import _parse_answer
    rng = random.Random(20261202)
    allowed = (ValueError, TypeError, ZeroDivisionError, OverflowError)
    started = time.monotonic()
    for _ in range(1500):
        shape = rng.randint(0, 3)
        if shape == 0:
            value = "1e" + "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 1500)))
        elif shape == 1:
            value = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 3000)))
        elif shape == 2:
            value = "".join(rng.choice(string.printable) for _ in range(rng.randint(0, 150)))
        else:
            value = rng.choice(["1/0", "abc", "1/2/3", "", "1e", "--5", "3/4", "42"])
        try:
            _parse_answer(value)
        except allowed:
            pass
        except Exception as exc:  # noqa: BLE001 - any escape is a defect
            pytest.fail(f"_parse_answer raised {type(exc).__name__}: {exc} for {value[:80]!r}")
    elapsed = time.monotonic() - started
    assert elapsed < 5.0, f"fuzz of 1500 inputs took {elapsed:.2f}s (limit 5s)"

def test_unbounded_exponent_answers_fail_closed():
    # Regression: caller answers used to reach Fraction() unguarded, where
    # "1e999999999" does not terminate in reasonable time.
    from ultron_level1.verifier import _parse_answer
    p = generate_problem(random.Random(99), "easy")
    assert not verify(p, "1e999999999")
    with pytest.raises(ValueError):
        _parse_answer("1e999999999")
    with pytest.raises(ValueError):
        _parse_answer("9" * 3000)
    assert _parse_answer(" 3/4 ") == Fraction(3, 4)
    assert _parse_answer(42) == Fraction(42)
    assert _parse_answer(Fraction(5, 7)) == Fraction(5, 7)

def test_randomized_sympy_agreement_5000():
    rng = random.Random(20261125)
    x = Symbol("x")
    for _ in range(5000):
        p = generate_problem(rng, rng.choice(("easy", "medium", "hard")))
        if p["kind"] == "arithmetic":
            sympy_answer = Fraction(str(sympify(p["expression"], rational=True)))
        else:
            root = solve(Eq(p["a"]*x + p["b"], p["c"]), x)[0]
            sympy_answer = Fraction(int(root.p), int(root.q))
        assert sympy_answer == Fraction(p["answer"])
        assert verify(p, sympy_answer)
        assert not verify(p, sympy_answer + 1)
