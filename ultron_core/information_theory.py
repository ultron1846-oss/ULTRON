"""Information theory, split into the exact part and the logarithmic part.

Shannon entropy is ``-sum p log2 p``, and log2 of a rational is almost never
rational: the entropy of a fair coin is exactly 1 bit, but the entropy of a
three-symbol uniform source is ``log2 3``. A library that returns floats for
both has quietly thrown away the distinction, and a model trained on its outputs
learns that "entropy" means "a decimal".

So this module separates the two:

*Exact, and checked exactly* - Huffman code lengths, Kraft sums, prefix-freeness,
expected code length, and every operation on the probability distribution itself
(validation, marginalisation, conditioning). Those are rational arithmetic and are
returned as ``Fraction``.

*Logarithmic* - entropy, joint and conditional entropy, mutual information,
divergence, channel capacity. These return :class:`Bits`, which keeps the exact
probability vector it came from alongside the float, and reports an exact value
when one exists (``log2`` of a power of two is an integer, and mutual information
of identical variables equals entropy).

That way "the entropy is 1.585" is always accompanied by "it is log2(3), exactly",
and the exact case is a first-class result rather than a lucky approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping

__all__ = [
    "source_coding_bound_note",
    "Bits",
    "CodingError",
    "Distribution",
    "bucket_codes",
    "channel_capacity_bsc",
    "conditional_entropy",
    "cross_entropy",
    "distribution",
    "shannon_entropy",
    "expected_code_length",
    "huffman",
    "is_prefix_free",
    "joint_entropy",
    "kl_divergence",
    "kraft_sum",
    "marginal",
    "mutual_information",
    "source_coding_bound",
]


class CodingError(ValueError):
    """A distribution or a code is invalid."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise CodingError(f"{where}: booleans are not probabilities")
    if isinstance(value, float):
        raise CodingError(
            f"{where}: floats are refused; pass an int, Fraction or decimal string "
            "so probabilities stay exact"
        )
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise CodingError(f"{where}: {value!r} is not an exact number") from None
    raise CodingError(f"{where}: expected a number, got {type(value).__name__}")


@dataclass(frozen=True)
class Distribution:
    """A probability mass function over named symbols, summing to exactly one."""

    probabilities: Mapping[str, Fraction]

    def __post_init__(self) -> None:
        if not self.probabilities:
            raise CodingError("a distribution needs at least one symbol")
        cleaned: dict[str, Fraction] = {}
        for symbol, value in self.probabilities.items():
            if not isinstance(symbol, str) or not symbol:
                raise CodingError(f"symbol names must be non-empty strings, got {symbol!r}")
            probability = _exact(value, f"p({symbol})")
            if probability < 0:
                raise CodingError(f"p({symbol}) is negative")
            cleaned[symbol] = probability
        total = sum(cleaned.values(), Fraction(0))
        if total != 1:
            raise CodingError(
                f"probabilities sum to {total}, not 1; "
                "normalise deliberately rather than relying on this to guess"
            )
        if all(value == 0 for value in cleaned.values()):
            raise CodingError("every symbol has zero probability")
        object.__setattr__(self, "probabilities", cleaned)

    def __len__(self) -> int:
        return len(self.probabilities)

    @property
    def support(self) -> tuple[str, ...]:
        """Symbols with nonzero probability, in declaration order."""
        return tuple(symbol for symbol, value in self.probabilities.items() if value > 0)

    def normalised(self) -> dict[str, Fraction]:
        """Support probabilities renormalised to sum to one (exact)."""
        total = sum((self.probabilities[symbol] for symbol in self.support), Fraction(0))
        return {symbol: self.probabilities[symbol] / total for symbol in self.support}

    def __getitem__(self, symbol: str) -> Fraction:
        return self.probabilities[symbol]


def distribution(mapping: Mapping[str, object]) -> Distribution:
    """Build a Distribution, converting decimal strings to exact fractions."""
    return Distribution(probabilities={symbol: _exact(value, f"p({symbol})")
                                       for symbol, value in mapping.items()})


@dataclass(frozen=True)
class Bits:
    """A value in bits, with the exact expression it came from.

    ``exact`` is set only when the value is genuinely rational; ``expression``
    records the form (``"-sum p log2 p"``, ``"log2(3)"``) so a consumer can tell
    an honest 1.58496 from a suspiciously tidy number.
    """

    value: float
    expression: str
    exact: Fraction | None = None

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise TypeError("Bits.value must be a number")
        if self.value < 0 and self.value > -1e-12:
            object.__setattr__(self, "value", 0.0)
        if not isinstance(self.expression, str) or not self.expression.strip():
            raise CodingError("a Bits value needs an expression")

    @property
    def is_exact(self) -> bool:
        return self.exact is not None

    def __float__(self) -> float:
        return float(self.value)

    def __str__(self) -> str:
        if self.exact is not None:
            return f"{self.value:g} bits (= {self.exact})"
        return f"{self.value:.6g} bits = {self.expression}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Bits):
            return NotImplemented
        if self.exact is not None and other.exact is not None:
            return self.exact == other.exact
        return math.isclose(self.value, other.value, rel_tol=1e-12, abs_tol=1e-15)


def _log2_fraction(value: Fraction) -> tuple[float, Fraction | None]:
    """``log2`` of a positive rational, exact when the answer is an integer."""
    if value <= 0:
        raise CodingError("logarithm of a non-positive probability")
    # A rational is a power of two exactly when numerator and denominator both
    # are, which makes log2 an integer and lets us avoid the float entirely.
    numerator, denominator = value.numerator, value.denominator
    # A rational is a power of two when both parts are, including 1/2^k, where
    # the numerator's single bit makes the exponent negative rather than absent.
    numerator_is_power = (numerator & (numerator - 1)) == 0
    denominator_is_power = (denominator & (denominator - 1)) == 0
    if numerator_is_power and denominator_is_power:
        exponent = numerator.bit_length() - 1 - (denominator.bit_length() - 1)
        return float(exponent), Fraction(exponent)
    return math.log2(numerator / denominator), None


def shannon_entropy(source: Distribution | Mapping[str, object]) -> Bits:
    """Shannon entropy ``-sum p log2 p`` in bits."""
    dist = source if isinstance(source, Distribution) else distribution(source)
    total = 0.0
    exact_total: Fraction | None = Fraction(0)
    for symbol in dist.support:
        probability = dist.probabilities[symbol]
        contribution, exact = _log2_fraction(probability)
        total -= float(probability) * contribution
        if exact_total is not None:
            exact_total = exact_total - probability * exact if exact is not None else None
    if exact_total is not None:
        return Bits(value=float(exact_total), expression="-sum p log2 p",
                    exact=exact_total)
    return Bits(value=total, expression="-sum p log2 p")


def _joint(source: Distribution) -> dict[tuple[str, str], Fraction]:
    """Split ``"xy"`` symbols into a joint distribution over two coordinates.

    Joint symbols are written as concatenated single characters, which keeps the
    API honest: a joint distribution is a distribution over pairs, not a matrix
    with an ambiguous axis convention.
    """
    joint: dict[tuple[str, str], Fraction] = {}
    for symbol in source.support:
        if len(symbol) != 2:
            raise CodingError(
                f"joint symbol {symbol!r} must be exactly two characters"
            )
        joint[(symbol[0], symbol[1])] = source.probabilities[symbol]
    return joint


def marginal(source: Distribution, axis: int = 0) -> Distribution:
    """Marginalise a joint distribution over one coordinate."""
    if axis not in (0, 1):
        raise CodingError("axis must be 0 or 1")
    joint = _joint(source)
    result: dict[str, Fraction] = {}
    for pair, probability in joint.items():
        symbol = pair[axis]
        result[symbol] = result.get(symbol, Fraction(0)) + probability
    return Distribution(probabilities=result)


def joint_entropy(source: Distribution | Mapping[str, object]) -> Bits:
    dist = source if isinstance(source, Distribution) else distribution(source)
    return shannon_entropy(dist)


def conditional_entropy(joint: Distribution) -> Bits:
    """``H(X|Y) = H(X,Y) - H(Y)``; zero exactly when X is determined by Y."""
    total = joint_entropy(joint)
    marginal_b = marginal(joint, axis=1)
    h_b = shannon_entropy(marginal_b)
    difference = total.value - h_b.value
    if abs(difference) < 1e-12:
        difference = 0.0
    return Bits(
        value=difference,
        expression=f"{total.expression} - H(Y)",
        exact=(total.exact - h_b.exact
               if total.exact is not None and h_b.exact is not None else None),
    )


def mutual_information(joint: Distribution) -> Bits:
    """``I(X;Y) = H(X) + H(Y) - H(X,Y)``."""
    total = joint_entropy(joint)
    h_x = shannon_entropy(marginal(joint, axis=0))
    h_y = shannon_entropy(marginal(joint, axis=1))
    value = h_x.value + h_y.value - total.value
    if abs(value) < 1e-12:
        value = 0.0
    exact = None
    if h_x.exact is not None and h_y.exact is not None and total.exact is not None:
        exact = h_x.exact + h_y.exact - total.exact
    return Bits(value=value, expression="H(X) + H(Y) - H(X,Y)", exact=exact)


def cross_entropy(true_source: Distribution, model: Distribution) -> Bits:
    """``-sum p log2 q``: the cost of coding the truth with the wrong model."""
    if set(true_source.support) - set(model.probabilities):
        missing = set(true_source.support) - set(model.probabilities)
        raise CodingError(f"model has no probability for {sorted(missing)}")
    total = 0.0
    for symbol in true_source.support:
        q = model.probabilities[symbol]
        if q <= 0:
            raise CodingError(f"model assigns zero probability to {symbol!r}, "
                              "so the cross-entropy is infinite")
        total -= float(true_source.probabilities[symbol]) * math.log2(
            q.numerator / q.denominator
        )
    return Bits(value=total, expression="-sum p log2 q")


def kl_divergence(true_source: Distribution, model: Distribution) -> Bits:
    """``D(p||q) = cross-entropy - entropy``, zero exactly when p == q."""
    cross = cross_entropy(true_source, model)
    own = shannon_entropy(true_source)
    difference = cross.value - own.value
    if abs(difference) < 1e-12:
        difference = 0.0
    exact = None
    if set(true_source.probabilities.items()) == set(model.probabilities.items()):
        exact = Fraction(0)
    return Bits(value=difference, expression="cross-entropy - H(p)", exact=exact)


# --------------------------------------------------------------------------- #
# Codes: the part that is exactly checkable
# --------------------------------------------------------------------------- #

def kraft_sum(lengths: Iterable[int]) -> Fraction:
    """``sum 2^-l``, exact. A prefix code has this at most 1; complete has it at 1."""
    total = Fraction(0)
    for index, length in enumerate(lengths):
        if isinstance(length, bool) or not isinstance(length, int):
            raise CodingError(f"length {index} must be an int")
        if length < 1:
            raise CodingError(f"length {index} must be at least 1")
        if length > 4096:
            raise CodingError(f"length {index} is absurdly large")
        total += Fraction(1, 2 ** length)
    return total


def is_prefix_free(codes: Mapping[str, str]) -> bool:
    """True when no codeword is a prefix of another.

    This is the property that makes a code decodable without separators, and it is
    decidable by inspection, so it is checked rather than assumed.
    """
    if not codes:
        raise CodingError("no codewords given")
    words = list(codes.values())
    for index, word in enumerate(words):
        if not isinstance(word, str) or not word:
            raise CodingError(f"codeword {index} must be a non-empty string")
        if any(character not in "01" for character in word):
            raise CodingError(f"codeword {word!r} is not binary")
    for i, left in enumerate(words):
        for j, right in enumerate(words):
            if i != j and right.startswith(left):
                return False
    return True


def huffman(source: Distribution | Mapping[str, object]) -> dict[str, str]:
    """Optimal prefix code by Huffman's algorithm.

    Ties break deterministically on symbol order, so the same distribution always
    yields the same code - a property the tests rely on.
    """
    dist = source if isinstance(source, Distribution) else distribution(source)
    weights = dist.normalised()
    if len(weights) == 1:
        # A single symbol needs one bit to distinguish it from nothing at all.
        return {next(iter(weights)): "0"}
    # Nodes: (weight, tiebreak, label-or-tree)
    forest: list[tuple[Fraction, int, object]] = [
        (weight, index, symbol) for index, (symbol, weight) in enumerate(weights.items())
    ]
    counter = len(forest)
    while len(forest) > 1:
        forest.sort(key=lambda node: (node[0], node[1]))
        low = forest.pop(0)
        high = forest.pop(0)
        merged = (low[0] + high[0], counter, (low[2], high[2]))
        counter += 1
        forest.append(merged)
    _, _, tree = forest[0]
    codes: dict[str, str] = {}

    def walk(node: object, prefix: str) -> None:
        if isinstance(node, str):
            codes[node] = prefix or "0"
            return
        left, right = node  # type: ignore[misc]
        walk(left, prefix + "0")
        walk(right, prefix + "1")

    walk(tree, "")
    if not is_prefix_free(codes):
        raise CodingError("Huffman construction produced a non-prefix-free code")
    return codes


def expected_code_length(source: Distribution, codes: Mapping[str, str]) -> Fraction:
    """``sum p(symbol) * len(code)``, exact because lengths are integers."""
    if not isinstance(source, Distribution):
        source = distribution(source)
    total = Fraction(0)
    for symbol in source.support:
        if symbol not in codes:
            raise CodingError(f"no codeword for {symbol!r}")
        total += source.probabilities[symbol] * len(codes[symbol])
    return total


def bucket_codes(source: Distribution) -> dict[str, str]:
    """A deliberately simple code: the same length for every symbol.

    Included because it gives a clean upper bound for teaching comparisons, and
    because its Kraft sum is exactly 1 which is a useful fixed point in tests.
    """
    if not isinstance(source, Distribution):
        source = distribution(source)
    width = max(1, (len(source.support) - 1).bit_length())
    return {
        symbol: format(index, f"0{width}b")
        for index, symbol in enumerate(source.support)
    }


def channel_capacity_bsc(error_probability) -> Bits:
    """Capacity of a binary symmetric channel: ``1 - H(p)``.

    Logarithmic, so it returns :class:`Bits` and reports the exact value when the
    error probability is a power of two.
    """
    p = _exact(error_probability, "error probability")
    if p < 0 or p > 1:
        raise CodingError("an error probability must lie in [0, 1]")
    if p == 0 or p == 1:
        return Bits(value=1.0, expression="1 - H(p)", exact=Fraction(1))
    binary = Distribution(probabilities={"0": p, "1": 1 - p})
    h = shannon_entropy(binary)
    exact = 1 - h.exact if h.exact is not None else None
    value = 1.0 - h.value
    if abs(value) < 1e-12:
        value = 0.0
    return Bits(value=value, expression="1 - H(p)", exact=exact)


def source_coding_bound(source: Distribution) -> tuple[Fraction, Fraction]:
    """Shannon's bounds as exact integers around the entropy.

    Returns ``(floor(H), ceil(H))``. The source coding theorem says an optimal
    code's mean length lies in ``[H, H+1)``, so these integers bracket what any
    prefix code can achieve, and ``huffman`` should land inside them.
    """
    if not isinstance(source, Distribution):
        source = distribution(source)
    h = shannon_entropy(source)
    floor_value = int(h.value) if h.value >= 0 else -int(-h.value) - 1
    fraction_part = h.value - floor_value
    ceiling_value = floor_value if fraction_part == 0 else floor_value + 1
    return Fraction(floor_value), Fraction(ceiling_value)


def source_coding_bound_note() -> str:
    """The one-sentence statement of what the bound means, for report output."""
    return ("an optimal prefix code averages between H and H+1 bits per symbol")
