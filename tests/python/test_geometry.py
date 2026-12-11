"""Tests for ultron_core.geometry — exact plane geometry."""

import unittest
from fractions import Fraction

from ultron_core.geometry import (
    Circle,
    GeometryError,
    Point,
    are_collinear,
    distance_squared,
    midpoint,
    polygon_orientation,
    point_relative_to_circle,
    shoelace_area,
    slope,
    triangle_area,
)


class GeometryTests(unittest.TestCase):
    def test_squared_distance(self):
        p: Point = (Fraction(0), Fraction(0))
        q: Point = (Fraction(3), Fraction(4))
        self.assertEqual(distance_squared(p, q), Fraction(25))

    def test_midpoint(self):
        p: Point = (Fraction(0), Fraction(0))
        q: Point = (Fraction(2), Fraction(2))
        self.assertEqual(midpoint(p, q), (Fraction(1), Fraction(1)))

    def test_slope(self):
        p: Point = (Fraction(0), Fraction(0))
        q: Point = (Fraction(2), Fraction(4))
        self.assertEqual(slope(p, q), Fraction(2))

    def test_slope_vertical(self):
        p: Point = (Fraction(0), Fraction(0))
        q: Point = (Fraction(0), Fraction(5))
        with self.assertRaises(GeometryError):
            slope(p, q)

    def test_are_collinear(self):
        self.assertTrue(are_collinear((Fraction(0), Fraction(0)),
                                      (Fraction(1), Fraction(1)),
                                      (Fraction(2), Fraction(2))))
        self.assertFalse(are_collinear((Fraction(0), Fraction(0)),
                                       (Fraction(1), Fraction(0)),
                                       (Fraction(0), Fraction(1))))

    def test_triangle_area(self):
        a: Point = (Fraction(0), Fraction(0))
        b: Point = (Fraction(4), Fraction(0))
        c: Point = (Fraction(0), Fraction(3))
        self.assertEqual(triangle_area(a, b, c), Fraction(6))

    def test_shoelace_area(self):
        square = [(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0)),
                  (Fraction(1), Fraction(1)), (Fraction(0), Fraction(1))]
        self.assertEqual(shoelace_area(square), Fraction(1))

    def test_polygon_orientation(self):
        ccw = [(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0)),
               (Fraction(1), Fraction(1)), (Fraction(0), Fraction(1))]
        cw = [(Fraction(0), Fraction(0)), (Fraction(0), Fraction(1)),
              (Fraction(1), Fraction(1)), (Fraction(1), Fraction(0))]
        self.assertEqual(polygon_orientation(ccw), "ccw")
        self.assertEqual(polygon_orientation(cw), "cw")

    def test_point_relative_to_circle(self):
        c = Circle((Fraction(0), Fraction(0)), Fraction(25))
        self.assertEqual(point_relative_to_circle((Fraction(3), Fraction(4)), c), "on")
        self.assertEqual(point_relative_to_circle((Fraction(0), Fraction(0)), c), "inside")
        self.assertEqual(point_relative_to_circle((Fraction(6), Fraction(0)), c), "outside")


if __name__ == "__main__":
    unittest.main()
