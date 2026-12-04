"""The generator must survive its own validator over a long stream.

`_iter_generated_examples` aborts the whole run when one row fails
`validate_generated_math_sample`. That is the right behaviour - a stream that
silently skips rows would make a dataset unreproducible - but it means a rare
generator/validator disagreement is not a curiosity: it stops every large run.

Found by running 1,400 rows through the mixing tool: `polynomial_definite_integral`
handled ``lower == upper`` by adding 1 to the upper bound, which produced ``x=5``
and ``x=5/3``, both outside the validator's declared ``|numerator| <= 4``.
"""

import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core import data_generation  # noqa: E402
from ultron_core.dataset_math_validation import validate_generated_math_sample  # noqa: E402

STREAM_ROWS = 3000
BOUND_NUMERATOR_LIMIT = 4


class LongStreamTests(unittest.TestCase):
    def test_a_long_all_topic_stream_generates_without_aborting(self) -> None:
        examples = data_generation.generate_examples(seed=7, count=STREAM_ROWS)
        self.assertEqual(len(examples), STREAM_ROWS)
        self.assertEqual({example.topic for example in examples},
                         set(data_generation.SUPPORTED_TOPICS))

    def test_every_row_in_the_stream_passes_independent_validation(self) -> None:
        for example in data_generation.generate_examples(seed=11, count=STREAM_ROWS):
            with self.subTest(index=example.index, topic=example.topic):
                self.assertTrue(validate_generated_math_sample(example.to_dict()))

    def test_integral_bounds_stay_inside_the_declared_range(self) -> None:
        seen = 0
        for example in data_generation.generate_examples(seed=5, count=STREAM_ROWS,
                                                         topics=("polynomial_definite_integral",)):
            parameters = dict(example.generation_parameters)
            for name in ("lower", "upper"):
                value = Fraction(parameters[name])
                with self.subTest(index=example.index, bound=name, value=value):
                    self.assertLessEqual(abs(value.numerator), BOUND_NUMERATOR_LIMIT)
                    self.assertLessEqual(value.denominator, 3)
            self.assertNotEqual(parameters["lower"], parameters["upper"])
            seen += 1
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
