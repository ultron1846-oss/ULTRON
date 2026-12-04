# The principles, and how they were checked

These are the rules behind the verified corpus, not copies of it. Each one is a
**method**: given a question of a family, it recomputes the answer by the rule a
textbook would state, without calling the checker that verified the row and -
where the concept *is* the arithmetic - without using the arithmetic shortcut.

22 principles reproduce **13,228 of the 19,800** recomputed rows they claim, with **0 counterexamples**.

| | |
|---|---|
| principles | 22 |
| rows explained | 13,228 |
| bytes of principle | 27,499 |
| bytes of corpus explained | 11,118,120 |
| compression | ~404x (0.25% of the corpus) |

Regenerate with:

```bash
python3 -m ultron_core.principles --out data/principles/principles.jsonl \
    --markdown docs/PRINCIPLES.md
```

The prose below is written here, from the mathematics. No textbook text is copied:
no reachable textbook passed the licence gate (OpenStax's Prealgebra bundle is
CC BY-NC-SA 4.0, whose non-commercial term is refused outright, and a
no-derivatives licence would forbid compression itself). See
[FREE_MATH_DATA_SOURCES.md](FREE_MATH_DATA_SOURCES.md).

## arithmetic/addition-by-place-value

To add two numbers, line up the places, add column by column from the right, and carry one into the next column for every ten the column reaches. Subtraction is the same table run backwards, borrowing one ten from the column on the left when a column would go below zero.

*Why it is true.* A numeral is a count of tens and ones. Adding the ones separately and the tens separately gives the same total as adding the numbers, because the order and grouping of a sum does not change it. A column that reaches ten is exactly one more of the next place, so carrying is renaming, not a trick.

**Worked example.** What is 5225 - 1192? → `4033`

```
align on the units digit, then work column by column
 5225
-1192
-----
 4033
a column that would go below zero borrows one from its left neighbour: the answer is 4033
```

*Evidence.* 557 row(s) of `arithmetic__add_or_sub` reproduced by `column_addition`, 0 counterexamples.

## arithmetic/multiplication-by-partial-products

To multiply, multiply by one digit of one factor at a time, shifting each partial product one place left, and add the partial products.

*Why it is true.* Multiplication distributes over addition: 123 * 45 is 123 * 40 plus 123 * 5. Shifting a partial product left multiplies it by ten, which is why the rows telescope into the product.

**Worked example.** Calculate 2*518.796. → `1037.592`

```
ignore the decimal points for now: 2 * 518796
2 * 6 = 12, shifted 0 place(s) left for the units
2 * 9 = 18, shifted 1 place(s) left for the tens
2 * 7 = 14, shifted 2 place(s) left for the hundreds
2 * 8 = 16, shifted 3 place(s) left for the thousands
2 * 1 = 2, shifted 4 place(s) left for the ten thousands
2 * 5 = 10, shifted 5 place(s) left for the ten thousands
add the partial products: 1037592
the factors had 3 decimal place(s) between them, so the product has that many
```

*Evidence.* 600 row(s) of `arithmetic__mul` reproduced by `partial_products`, 0 counterexamples.

## arithmetic/division-as-repeated-subtraction

Divide by asking how many times the divisor fits: each digit of the quotient counts subtractions in one column, and what cannot be subtracted again is the remainder. A remainder is written as a fraction and reduced by dividing out common factors.

*Why it is true.* Division is the inverse of multiplication. If dividend = quotient * divisor + remainder, then subtracting the divisor quotient times leaves the remainder, and no smaller count of subtractions would. Reducing a fraction by a common factor changes how it is written, not what it is.

**Worked example.** Divide 3175 by -635. → `-5`

```
subtract 635 from 3175 5 times with nothing left over
the remainder is zero, so the quotient is exact
```

*Evidence.* 600 row(s) of `arithmetic__div` reproduced by `long_division`, 0 counterexamples.

## arithmetic/remainders-are-bounded

The remainder of a division is what is left once the divisor has been subtracted as often as it fits, so it is always smaller than the divisor.

*Why it is true.* If the remainder were as large as the divisor, one more subtraction would have fitted, contradicting the count in the quotient.

**Worked example.** Calculate the remainder when 9 is divided by 6. → `3`

```
9 = 1 * 6 + 3
the remainder is always smaller than the divisor
```

*Evidence.* 600 row(s) of `numbers__div_remainder` reproduced by `remainder`, 0 counterexamples.

## numbers/greatest-common-divisor-by-euclid

The greatest common divisor of two numbers is unchanged when the larger is replaced by its remainder on division by the smaller, so repeat that step until the remainder is zero; the last non-zero remainder is the answer.

*Why it is true.* Any number dividing both numbers also divides their difference, and therefore the remainder. The pair keeps the same set of divisors while getting smaller, so the process must stop, and it stops at the largest shared divisor.

**Worked example.** Calculate the highest common factor of 21 and 3. → `3`

```
21 = 7 * 3 + 0
the last non-zero remainder, 3, divides both
```

*Evidence.* 600 row(s) of `numbers__gcd` reproduced by `euclid`, 0 counterexamples.

## numbers/least-common-multiple-from-the-gcd

The least common multiple of two numbers is their product divided by their greatest common divisor - which is why the common denominator of two fractions is found from the gcd of their denominators.

*Why it is true.* Every common multiple is a multiple of the least one, and the product counts each shared factor twice; dividing by the gcd removes the duplication exactly once.

**Worked example.** Calculate the common denominator of 29/9 and 5/8. → `72`

```
gcd(9, 8) = 1
lcm = 9 * 8 / 1 = 72
the lcm is the smallest number both denominators divide
```

*Evidence.* 600 row(s) of `numbers__lcm` reproduced by `lcm_from_gcd`, 0 counterexamples.

## numbers/prime-factorisation-by-trial-division

Every whole number above one is a product of primes, and the primes are found by dividing out the smallest prime that fits, then the next, and so on; the factorisation is unique up to order.

*Why it is true.* If a number had two different prime factorisations, their smallest difference would be a number smaller than either - which no prime can split. Testing primes only up to the square root is enough, because a number with two larger factors would exceed the number itself.

**Worked example.** List the prime factors of 13. → `13`

```
divide out the smallest prime that fits, again and again: [13]
each prime is listed once, however often it divides
```

*Evidence.* 600 row(s) of `numbers__list_prime_factors` reproduced by `trial_division`, 0 counterexamples.

## numbers/positional-notation

A numeral is a sum of digits, each multiplied by the base raised to its position counted from the right: 407 is 4*100 + 0*10 + 7*1. Asking for 'the tens digit' is asking for the digit in position one.

*Why it is true.* Position is what lets a small alphabet of digits name every number: each step left multiplies the digit's worth by the base. This is why zero is indispensable - it holds a position that would otherwise vanish.

**Worked example.** What is the tens digit of 12? → `1`

```
write 12 right to left: units, tens, hundreds, ...
the tens digit is the one 1 place(s) from the right
```

*Evidence.* 600 row(s) of `numbers__place_value` reproduced by `positional_notation`, 0 counterexamples.

## numbers/rounding-by-inspection

To round, keep the digits up to the requested place and look at the next digit: below five it is dropped, five or above it raises the last kept digit by one. An exact half rounds away from zero.

*Why it is true.* Rounding replaces a number by the nearest number with fewer digits, so the only digit that can change the choice is the first one discarded; everything further right is smaller than the gap between the candidates.

**Worked example.** Round -6.605 to 1 dp. → `-6.6`

```
keep 1 decimal place(s); the digit after them decides
0-4 leaves the last kept digit alone, 5-9 raises it by one
```

*Evidence.* 600 row(s) of `numbers__round_number` reproduced by `rounding`, 0 counterexamples.

## numbers/base-conversion

Changing base changes how a number is written, not what it is: read the numeral as a sum of digit * base^position, then collect the remainders of repeated division by the new base, right to left.

*Why it is true.* The remainder of dividing by the base is exactly the last digit in that base, so each division peels off one digit and the number shrinks. Nothing is approximated; the two numerals name the same count.

**Worked example.** 1 (base 13) to base 6 → `1`

```
read 1 in base 13 as a sum of digit * 13^position
that is 1 in base 10
divide 1 by 6 and read the remainders right to left
```

*Evidence.* 600 row(s) of `numbers__base_conversion` reproduced by `base_notation`, 0 counterexamples.

## arithmetic/carrying-in-any-base

Column addition is the same in every base: a column carries one place left when it reaches the base. Base two carries at two, base sixteen at sixteen.

*Why it is true.* Carrying is renaming a full group of the base as one copy of the next place up. Which base is being used decides how many units make a full group, and nothing else.

**Worked example.** In base 7, what is 4 - 3? → `1`

```
work in base 7: a column carries when it reaches 7, not 10
the total is 1 in base 10
write it back in base 7
```

*Evidence.* 600 row(s) of `arithmetic__add_or_sub_in_base` reproduced by `base_carrying`, 0 counterexamples.

## algebra/linear-equations-by-balancing

To solve a linear equation, collect the unknown on one side and the numbers on the other by doing the same operation to both sides, then divide by the coefficient of the unknown.

*Why it is true.* An equation is a claim that two expressions have the same value. Any operation applied to both sides preserves that claim, so the steps are reversible; the last step leaves the unknown alone on one side, which is the solution.

**Worked example.** Solve 7*i = 4*i for i. → `0`

```
collect i on one side: 3*i = 0
divide both sides by 3
whatever is done to one side is done to the other, which is why it stays equal
```

*Evidence.* 600 row(s) of `algebra__linear_1d` reproduced by `balancing`, 0 counterexamples.

## calculus/derivative-by-the-power-rule

Differentiate a polynomial term by term: c*x^n becomes (c*n)*x^(n-1), and a constant term becomes zero. Repeating the rule n times turns x^n into n*(n-1)*...*1.

*Why it is true.* The derivative measures how fast a term grows when x grows a little. For x^n, growing x by h raises the term by n*x^(n-1) copies of h plus terms that shrink away as h shrinks, which is exactly (x^n)' = n*x^(n-1) - the reduction in power is the price of the coefficient.

**Worked example.** What is the derivative of 156*f**4 + 311? → `624*f**3`

```
differentiate term by term with respect to f
each term c*x^n becomes (c*n)*x^(n-1); constants vanish
repeat once more for every further derivative
```

*Evidence.* 71 row(s) of `calculus__differentiate` reproduced by `power_rule`, 0 counterexamples.

## probability/sampling-without-replacement

When things are drawn without replacement, the chance of a particular sequence is the product of each draw's chance given the draws before it: (what is left of that kind) over (how many are left at all).

*Why it is true.* Each draw removes one item, so the counts in the numerator and the denominator both fall. Multiplying conditional chances in order is the multiplication rule; for a set rather than a sequence, count the orders that give the set and divide by the orders that draw that many at all.

**Worked example.** Two letters picked without replacement from bbbhh. Give prob of sequence hh. → `1/10`

```
the first draw has 5 letters to choose from, the next has one fewer
each draw multiplies the running probability
```

*Evidence.* 1200 row(s) of `probability__swr_p_sequence`, `probability__swr_p_level_set` reproduced by `without_replacement`, 0 counterexamples.

## algebra/sequences-are-polynomials

If the differences of a sequence settle down, the sequence is a polynomial in the term number. Build the difference table, extend it by one, and add back up to get the next term.

*Why it is true.* Taking differences lowers the degree of a polynomial by one, so a degree-k sequence has constant k-th differences. A polynomial is the only thing that keeps all its differences consistent, which is why the extension is forced rather than guessed.

**Worked example.** What is next in 19, 31, 43? → `55`

```
take differences of the terms until the row is constant
next difference 12
next difference 0
```

*Evidence.* 600 row(s) of `algebra__sequence_next_term` reproduced by `finite_differences`, 0 counterexamples.

## measurement/clock-arithmetic

Time of day is arithmetic modulo a day: 24 * 60 = 1440 minutes. Adding a duration adds minutes and wraps around midnight; the gap between two times is the same subtraction taken the long way round when it crosses.

*Why it is true.* A clock is a circle, so two times are equal when they differ by a whole day. That is exactly modular arithmetic, and it is why 11:30 PM plus 90 minutes is 1:00 AM and not 25:00.

**Worked example.** What is 92 minutes after 2:04 PM? → `3:36 PM`

```
2:04 PM is 844 minutes after midnight
after 92 minutes: 844 -> 936
take the total modulo 1440 and read it back as a time
```

*Evidence.* 600 row(s) of `measurement__time` reproduced by `clock_arithmetic`, 0 counterexamples.

## comparison/sorting-by-comparison

Sorting is repeated comparison: take the values one at a time and insert each where it belongs among those already placed. No arithmetic beyond 'is this one smaller?' is needed.

*Why it is true.* If every adjacent pair is in the right order, the whole list is: a contradiction anywhere would have to appear at some neighbouring pair. So deciding the order pairwise decides it completely.

**Worked example.** Sort -690, -1248, 4. → `-1248, -690, 4`

```
compare two values at a time and keep the winner in place
2 comparisons were enough to place all 3 values
an order that never contradicts a comparison is the order
```

*Evidence.* 600 row(s) of `comparison__sort` reproduced by `sort_by_comparison`, 0 counterexamples.

## comparison/kth-value-by-comparison

The k-th biggest or smallest value is found by comparison alone: order the candidates, or count how many beat each one, and take the k-th.

*Why it is true.* Rank is defined by counting: a value is k-th exactly when k - 1 values beat it. Nothing about the sizes themselves enters the definition, which is why only comparisons are needed.

**Worked example.** What is the biggest value in -24, 4, 6? → `6`

```
put the values in order by comparison
the 1 value in that order is the one asked for
```

*Evidence.* 600 row(s) of `comparison__kth_biggest` reproduced by `kth_by_comparison`, 0 counterexamples.

## comparison/closest-by-distance

The closest of several values to a target is the one with the smallest distance |value - target|; closeness is a comparison of distances, not of sizes.

*Why it is true.* Distance is symmetric and non-negative, so the target can be to the left or the right of a candidate without changing how far away it is. This is why the closest value can be smaller or larger than the target.

**Worked example.** What is the nearest to 3 in 47, 0.4, 1? → `1`

```
measure each candidate by its distance from 3
the smallest distance is 2
```

*Evidence.* 600 row(s) of `comparison__closest` reproduced by `nearest_by_distance`, 0 counterexamples.

## algebra/collecting-like-terms

Terms that are the same except for their coefficient can be added: 178*z - 85*z - 94*z becomes (178 - 85 - 94)*z. This is addition with the letter held aside, and it is the distributive law read backwards.

*Why it is true.* a*c + b*c = (a + b)*c for every c, so a pile of equal-letter terms is one term whose coefficient is the sum. Nothing is assumed about the letter, which is why the rule works for every value it could take.

**Worked example.** Collect the terms in -1 + 14*n + 1. → `14*n`

```
terms with the same letter and the same power are the same kind of thing
add the coefficients and keep the letter: this is the distributive law backwards
```

*Evidence.* 600 row(s) of `polynomials__collect` reproduced by `collect_like_terms`, 0 counterexamples.

## algebra/evaluation-by-horner

To evaluate a polynomial, start from the highest power and repeatedly do total = total * x + next coefficient. The powers never need to be computed.

*Why it is true.* Expanding shows why: total * x + c multiplies every earlier term by x and adds the new one, which is exactly the next column of the polynomial. This is why one multiply and one add per term is enough.

**Worked example.** Let k(i) = 9*i. What is k(1)? → `9`

```
write 9*i in powers of i, highest first
total = 0 + (9) = 9
total = 9 + (0) = 9
```

*Evidence.* 600 row(s) of `polynomials__evaluate` reproduced by `evaluate_by_horner`, 0 counterexamples.

## numbers/divisibility-is-a-remainder-test

One number is a factor of another exactly when dividing leaves remainder zero, and it is a multiple exactly when the division the other way round leaves none.

*Why it is true.* Remainder zero means the divisor can be subtracted a whole number of times with nothing left, which is what 'divides it' means; any other remainder is the leftover that forbids it.

**Worked example.** Is 9 a factor of 63? → `True`

```
divide 63 by 9: 63 = 7 * 9 + 0
a factor divides with no remainder, so the answer is True
```

*Evidence.* 600 row(s) of `numbers__is_factor` reproduced by `remainder_test`, 0 counterexamples.
