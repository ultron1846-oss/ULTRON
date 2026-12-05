"""Exact Mendelian genetics: crosses, ratios, Hardy-Weinberg, chi-square.

Biology is almost entirely a ``sourced`` tier - statements that cannot be
recomputed and can only carry provenance. Mendelian inheritance is the exception,
and it is a large one: given genotypes and a dominance relation, the distribution
of offspring genotypes is exact rational probability, the classic ratios
(3:1, 9:3:3:1) fall out of it rather than being memorised, and Hardy-Weinberg
frequencies are polynomials in the allele frequency.

So this module computes the part of genetics that is mathematics, and refuses to
guess at the rest. There is no attempt to model linkage, penetrance, epistasis or
population structure: those change the answer in ways that are not derivable from
first principles, and pretending otherwise would produce confident nonsense.

What is exact
-------------

*Punnett squares* - the offspring distribution from a cross is a multinomial over
genotypes with rational coefficients, computed by convolving the two parents'
gamete distributions and verified to sum to one.

*Phenotype ratios* - a dominance map turns genotypes into phenotypes, and the
familiar 3:1 monohybrid ratio is derived, not hard-coded. A dihybrid cross gives
9:3:3:1 by independent assortment of two single-gene distributions, which the
tests check by multiplying them.

*Hardy-Weinberg* - ``p^2 : 2pq : q^2`` with ``p`` and ``q`` exact rationals, and
the allele frequencies recovered from genotype counts by exact division.

*Chi-square* - the test statistic ``sum (O - E)^2 / E`` is rational and returned
as a ``Fraction``. The p-value is deliberately not computed: it needs the
incomplete gamma function, and a module that refuses floats should not quietly
reintroduce one through a special function.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Mapping, Sequence

__all__ = [
    "Cross",
    "GeneticsError",
    "PhenotypeRatios",
    "allele_frequencies",
    "chi_square_statistic",
    "cross",
    "dihybrid_cross",
    "dominant_phenotype",
    "gametes",
    "hardy_weinberg",
    "monohybrid_cross",
    "punnett",
    "testcross",
]


class GeneticsError(ValueError):
    """A cross is malformed or a genetic question is ill-posed."""


def _exact(value, where: str) -> Fraction:
    if isinstance(value, bool):
        raise GeneticsError(f"{where}: booleans are not frequencies")
    if isinstance(value, float):
        raise GeneticsError(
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
            raise GeneticsError(f"{where}: {value!r} is not an exact number") from None
    raise GeneticsError(f"{where}: expected a number, got {type(value).__name__}")


def _check_genotype(genotype: str, where: str = "genotype") -> str:
    if not isinstance(genotype, str):
        raise GeneticsError(f"{where}: must be a string")
    if len(genotype) != 2:
        raise GeneticsError(f"{where}: {genotype!r} must have exactly two alleles")
    # Conventional notation pairs a dominant uppercase allele with a recessive
    # lowercase one (Aa), so requiring uppercase would reject every real genotype.
    if not all(character.isalpha() for character in genotype):
        raise GeneticsError(f"{where}: {genotype!r} must be two letters")
    return genotype


def gametes(genotype: str) -> dict[str, Fraction]:
    """Gamete distribution of a genotype, as exact probabilities.

    ``AA`` produces ``A`` with certainty, ``Aa`` produces each with probability
    one half, and a heterozygous allele order never matters because the alleles
    are sorted before the distribution is built.
    """
    cleaned = _check_genotype(genotype)
    first, second = cleaned[0], cleaned[1]
    distribution: dict[str, Fraction] = {}
    for allele in (first, second):
        distribution[allele] = distribution.get(allele, Fraction(0)) + Fraction(1, 2)
    return distribution


@dataclass(frozen=True)
class Cross:
    """The offspring distribution of a cross, with the parents recorded."""

    mother: str
    father: str
    offspring: Mapping[str, Fraction]

    def __post_init__(self) -> None:
        object.__setattr__(self, "offspring", dict(self.offspring))
        total = sum(self.offspring.values(), Fraction(0))
        if total != 1:
            raise GeneticsError(f"offspring probabilities sum to {total}, not 1")
        for genotype in self.offspring:
            _check_genotype(genotype, "offspring genotype")

    def probability(self, genotype: str) -> Fraction:
        """Probability of an exact genotype, in canonical allele order."""
        return self.offspring.get(_canonical(genotype), Fraction(0))

    def ratio(self) -> dict[str, Fraction]:
        """The distribution with the smallest integers that preserve it."""
        scale = 1
        for value in self.offspring.values():
            scale = scale * value.denominator // _gcd(scale, value.denominator)
        integers = {genotype: int(value * scale) for genotype, value in self.offspring.items()}
        divisor = 0
        for value in integers.values():
            divisor = _gcd(divisor, value)
        divisor = divisor or 1
        return {genotype: Fraction(value // divisor) for genotype, value in integers.items()}

    def __str__(self) -> str:
        parts = ", ".join(
            f"{genotype}:{value}" for genotype, value in sorted(self.offspring.items())
        )
        return f"{self.mother} x {self.father} -> {parts}"


def _gcd(a: int, b: int) -> int:
    from math import gcd

    return gcd(a, b)


def _canonical(genotype: str) -> str:
    """Sort the two alleles so ``aA`` and ``Aa`` are the same genotype."""
    cleaned = _check_genotype(genotype)
    return "".join(sorted(cleaned))


def cross(mother: str, father: str) -> Cross:
    """All offspring genotypes from a single-locus cross, with exact probabilities."""
    mother_gametes = gametes(mother)
    father_gametes = gametes(father)
    offspring: dict[str, Fraction] = {}
    for (mother_allele, mother_probability), (father_allele, father_probability) in (
        product(mother_gametes.items(), father_gametes.items())
    ):
        genotype = _canonical(mother_allele + father_allele)
        offspring[genotype] = offspring.get(genotype, Fraction(0)) + (
            mother_probability * father_probability
        )
    return Cross(mother=mother, father=father, offspring=offspring)


#: Alias with the name used in textbooks.
punnett = cross


def monohybrid_cross(dominant: str, recessive: str) -> Cross:
    """A heterozygote by itself, e.g. ``monohybrid_cross("A", "a")`` is ``Aa x Aa``."""
    return cross(dominant + recessive, dominant + recessive)


def testcross(dominant: str, recessive: str) -> Cross:
    """A heterozygote crossed with the homozygous recessive."""
    return cross(dominant + recessive, recessive + recessive)


def dihybrid_cross(first: tuple[str, str], second: tuple[str, str]) -> dict[str, Fraction]:
    """Two independent single-locus crosses, combined by the product rule.

    Returns the joint genotype distribution keyed by ``"<locus1>:<locus2>"``.
    Independence is the assumption being made, and it is stated in the key format
    rather than buried: linked loci do not multiply like this.
    """
    left = cross(first[0] + first[1], first[0] + first[1])
    right = cross(second[0] + second[1], second[0] + second[1])
    combined: dict[str, Fraction] = {}
    for left_genotype, left_probability in left.offspring.items():
        for right_genotype, right_probability in right.offspring.items():
            key = f"{left_genotype}:{right_genotype}"
            combined[key] = left_probability * right_probability
    total = sum(combined.values(), Fraction(0))
    if total != 1:
        raise GeneticsError(f"independent assortment produced total {total}")
    return combined


@dataclass(frozen=True)
class PhenotypeRatios:
    """Phenotype distribution from a cross under a dominance map."""

    phenotypes: Mapping[str, Fraction]

    def __post_init__(self) -> None:
        object.__setattr__(self, "phenotypes", dict(self.phenotypes))
        total = sum(self.phenotypes.values(), Fraction(0))
        if total != 1:
            raise GeneticsError(f"phenotype probabilities sum to {total}, not 1")

    def __getitem__(self, phenotype: str) -> Fraction:
        """Probability of a phenotype; absent phenotypes have probability zero.

        Returning 0 rather than raising is deliberate: in a cross between a
        homozygote and a heterozygote the recessive phenotype genuinely is
        impossible, and a caller asking "what is the chance of a recessive?" wants
        zero, not an exception.
        """
        return self.phenotypes.get(phenotype, Fraction(0))

    def simplified(self) -> dict[str, Fraction]:
        """Integer ratios in lowest terms, e.g. ``{'dominant': 3, 'recessive': 1}``."""
        scale = 1
        for value in self.phenotypes.values():
            scale = scale * value.denominator // _gcd(scale, value.denominator)
        integers = {name: int(value * scale) for name, value in self.phenotypes.items()}
        divisor = 0
        for value in integers.values():
            divisor = _gcd(divisor, value)
        divisor = divisor or 1
        return {name: Fraction(value // divisor) for name, value in integers.items()}

    def __str__(self) -> str:
        return ", ".join(f"{name}:{value}" for name, value in sorted(self.phenotypes.items()))


def dominant_phenotype(
    result: Cross,
    *,
    dominant_allele: str,
    dominant_label: str = "dominant",
    recessive_label: str = "recessive",
) -> PhenotypeRatios:
    """Collapse genotypes to phenotypes under complete dominance.

    Complete dominance means a single dominant allele is enough, which is exactly
    what makes the monohybrid ratio 3:1 rather than 1:2:1.
    """
    if not isinstance(result, Cross):
        raise GeneticsError("expected a Cross")
    _check_genotype(dominant_allele + dominant_allele)
    phenotypes: dict[str, Fraction] = {}
    for genotype, probability in result.offspring.items():
        label = dominant_label if dominant_allele in genotype else recessive_label
        phenotypes[label] = phenotypes.get(label, Fraction(0)) + probability
    return PhenotypeRatios(phenotypes=phenotypes)


def allele_frequencies(genotype_counts: Mapping[str, int]) -> dict[str, Fraction]:
    """Allele frequencies from genotype counts, exact.

    Counting two alleles per individual and dividing by the total is the whole
    computation; doing it exactly means Hardy-Weinberg predictions are exact too.
    """
    if not genotype_counts:
        raise GeneticsError("no genotype counts given")
    totals: dict[str, Fraction] = {}
    individuals = 0
    for genotype, count in genotype_counts.items():
        cleaned = _canonical(genotype)
        if isinstance(count, bool) or not isinstance(count, int):
            raise GeneticsError(f"count for {genotype!r} must be an int")
        if count < 0:
            raise GeneticsError(f"count for {genotype!r} is negative")
        individuals += count
        for allele in cleaned:
            totals[allele] = totals.get(allele, Fraction(0)) + Fraction(count)
    if individuals == 0:
        raise GeneticsError("all genotype counts are zero")
    return {allele: count / (2 * individuals) for allele, count in sorted(totals.items())}


def hardy_weinberg(
    allele_frequencies: Mapping[str, Fraction | str | int],
) -> dict[str, Fraction]:
    """Genotype frequencies at Hardy-Weinberg equilibrium, exact.

    Only meaningful under the assumptions the model makes (random mating, no
    selection, no drift, no migration, no mutation). Those are stated here because
    the arithmetic is exact but the *applicability* is an empirical question, and
    an exact answer to the wrong question is still wrong.
    """
    if len(allele_frequencies) != 2:
        raise GeneticsError("hardy_weinberg expects exactly two alleles")
    alleles = list(allele_frequencies)
    for allele in alleles:
        _check_genotype(allele + allele, "allele")
    frequencies = {
        allele: _exact(allele_frequencies[allele], f"p({allele})") for allele in alleles
    }
    total = sum(frequencies.values(), Fraction(0))
    if total != 1:
        raise GeneticsError(f"allele frequencies sum to {total}, not 1")
    for allele, frequency in frequencies.items():
        if frequency < 0:
            raise GeneticsError(f"frequency of {allele} is negative")
    first, second = alleles
    p, q = frequencies[first], frequencies[second]
    return {
        first + first: p * p,
        _canonical(first + second): 2 * p * q,
        second + second: q * q,
    }


def chi_square_statistic(
    observed: Sequence[int],
    expected: Sequence[Fraction | str | int],
) -> Fraction:
    """``sum (O - E)^2 / E``, exact.

    The statistic is rational; the p-value is not, and is not computed here. A
    caller who wants a verdict should compare against a table and say which table.
    """
    if len(observed) != len(expected):
        raise GeneticsError("observed and expected counts must have the same length")
    if not observed:
        raise GeneticsError("no classes given")
    total = Fraction(0)
    for index, (obs, exp) in enumerate(zip(observed, expected)):
        if isinstance(obs, bool) or not isinstance(obs, int):
            raise GeneticsError(f"observed count {index} must be an int")
        expected_value = _exact(exp, f"expected count {index}")
        if expected_value <= 0:
            raise GeneticsError(f"expected count {index} must be positive")
        difference = Fraction(obs) - expected_value
        total += difference * difference / expected_value
    return total
