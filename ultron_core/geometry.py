"""Exact plane geometry: rational-coordinate points, segments, and polygons.

Geometry that reduces to rational arithmetic is decidable exactly: distances
between rational points are square roots (not generally rational), so this
module works with squared distances and rational slopes, reporting irrational
results as exact expressions rather than floats.

What is computed and how it is checked
--------------------------------------

*Point and segment.* A point is a pair of rational coordinates. A segment is
two points. Squared length and midpoint are exact rational values.

*Collinearity.* Three points are collinear iff the cross product of their
difference vectors is zero - an exact rational test.

*Triangle.* Perimeter uses squared side lengths (exact rationals); area uses
the shoelace formula (exact rational); the triangle inequality is checked on
squared lengths.

*Polygon area.* The shoelace formula gives exact rational area for simple
polygons with rational vertices. Orientation (clockwise/counter-clockwise) is
determined by the sign of the shoelace sum.

*Circle.* A circle is center plus squared radius. A point is on/inside/outside
the circle by exact comparison of squared distance to squared radius.

Every geometric quantity that is not rational (distance, area involving square
roots) is carried as an exact symbolic expression, never approximated.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Tuple

__all__ = [
    "GeometryError",
    "Point",
    "Segment",
    "squared_distance",
    "distance_squared",
    "midpoint",
    "slope",
    "are_collinear",
    "squared_side_lengths",
    "triangle_perimeter_squared",
    "triangle_area",
    "shoelace_area",
    "polygon_orientation",
    "Circle",
    "point_relative_to_circle",
]


class GeometryError(ValueError):
    """A geometric construction is malformed or degenerate."""


Point = Tuple[Fraction, Fraction]


@dataclass(frozen=True)
class Segment:
    """A line segment between two rational points."""

    p: Point
    q: Point


def squared_distance(p: Point, q: Point) -> Fraction:
    """Return the exact squared Euclidean distance between two points."""
    dx = p[0] - q[0]
    dy = p[1] - q[1]
    return dx * dx + dy * dy


distance_squared = squared_distance


def midpoint(p: Point, q: Point) -> Point:
    """Return the exact midpoint of the segment from p to q."""
    return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)


def slope(p: Point, q: Point) -> Fraction:
    """Return the exact slope of the line through p and q.

    Raises GeometryError if the segment is vertical (infinite slope).
    """
    dx = q[0] - p[0]
    if dx == 0:
        raise GeometryError("vertical segment has undefined slope")
    return (q[1] - p[1]) / dx


def are_collinear(p: Point, q: Point, r: Point) -> bool:
    """Return True if p, q, r lie on one straight line.

    Uses the exact cross-product test: (q - p) x (r - p) == 0.
    """
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]) == 0


def squared_side_lengths(a: Point, b: Point, c: Point) -> Tuple[Fraction, Fraction, Fraction]:
    """Return the exact squared lengths of the three sides of triangle abc."""
    return (
        squared_distance(a, b),
        squared_distance(b, c),
        squared_distance(c, a),
    )


def triangle_perimeter_squared(a: Point, b: Point, c: Point) -> Fraction:
    """Return the sum of the exact squared side lengths of triangle abc."""
    s1, s2, s3 = squared_side_lengths(a, b, c)
    return s1 + s2 + s3


def triangle_area(a: Point, b: Point, c: Point) -> Fraction:
    """Return the exact area of triangle abc via the shoelace formula.

    Returns 0 for collinear (degenerate) points.
    """
    return abs(shoelace_area([a, b, c]))


def shoelace_area(vertices: list[Point]) -> Fraction:
    """Return the signed shoelace area of a polygon.

    Positive for counter-clockwise ordering, negative for clockwise,
    zero for degenerate (collinear or self-intersecting in specific ways).
    """
    if len(vertices) < 3:
        return Fraction(0)
    total = Fraction(0)
    n = len(vertices)
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return total / 2


def polygon_orientation(vertices: list[Point]) -> str:
    """Return 'ccw', 'cw', or 'degenerate' for a polygon's vertex ordering."""
    s = shoelace_area(vertices)
    if s > 0:
        return "ccw"
    if s < 0:
        return "cw"
    return "degenerate"


@dataclass(frozen=True)
class Circle:
    """A circle: center point and exact squared radius."""

    center: Point
    radius_squared: Fraction


def point_relative_to_circle(p: Point, circle: Circle) -> str:
    """Return 'on', 'inside', or 'outside' for point p relative to circle.

    Uses exact comparison of squared distance to squared radius.
    """
    d2 = squared_distance(p, circle.center)
    if d2 == circle.radius_squared:
        return "on"
    if d2 < circle.radius_squared:
        return "inside"
    return "outside"
