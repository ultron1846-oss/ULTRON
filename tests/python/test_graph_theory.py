"""Tests for ultron_core.graph_theory — exact finite graph theory."""

import unittest

from ultron_core.graph_theory import (
    Graph,
    add_edge,
    are_adjacent,
    degree,
    handshaking_verified,
    is_bipartite,
    is_complete,
    is_connected,
    is_eulerian,
    is_tree,
    num_edges,
    num_vertices,
    shortest_path_length,
)


class GraphTheoryTests(unittest.TestCase):
    def test_basic(self):
        g = Graph(frozenset({1, 2, 3}), frozenset({frozenset({1, 2}),
                                                      frozenset({2, 3})}))
        self.assertEqual(num_vertices(g), 3)
        self.assertEqual(num_edges(g), 2)
        self.assertEqual(degree(g, 2), 2)
        self.assertEqual(degree(g, 1), 1)
        self.assertTrue(are_adjacent(g, 1, 2))
        self.assertFalse(are_adjacent(g, 1, 3))

    def test_handshaking(self):
        g = Graph(frozenset({1, 2, 3, 4}),
                  frozenset({frozenset({1, 2}), frozenset({2, 3}),
                             frozenset({3, 4}), frozenset({4, 1})}))
        self.assertTrue(handshaking_verified(g))

    def test_is_connected(self):
        g = Graph(frozenset({1, 2, 3}), frozenset({frozenset({1, 2}),
                                                    frozenset({2, 3})}))
        self.assertTrue(is_connected(g))
        g2 = Graph(frozenset({1, 2, 3}), frozenset({frozenset({1, 2})}))
        self.assertFalse(is_connected(g2))

    def test_is_complete(self):
        k3 = Graph(frozenset({1, 2, 3}),
                   frozenset({frozenset({1, 2}), frozenset({2, 3}),
                              frozenset({1, 3})}))
        self.assertTrue(is_complete(k3))
        p3 = Graph(frozenset({1, 2, 3}),
                   frozenset({frozenset({1, 2}), frozenset({2, 3})}))
        self.assertFalse(is_complete(p3))

    def test_is_bipartite(self):
        c4 = Graph(frozenset({1, 2, 3, 4}),
                   frozenset({frozenset({1, 2}), frozenset({2, 3}),
                              frozenset({3, 4}), frozenset({4, 1})}))
        self.assertTrue(is_bipartite(c4))
        k3 = Graph(frozenset({1, 2, 3}),
                   frozenset({frozenset({1, 2}), frozenset({2, 3}),
                              frozenset({1, 3})}))
        self.assertFalse(is_bipartite(k3))

    def test_is_tree(self):
        t = Graph(frozenset({1, 2, 3, 4}),
                  frozenset({frozenset({1, 2}), frozenset({2, 3}),
                             frozenset({3, 4})}))
        self.assertTrue(is_tree(t))
        c3 = Graph(frozenset({1, 2, 3}),
                   frozenset({frozenset({1, 2}), frozenset({2, 3}),
                              frozenset({1, 3})}))
        self.assertFalse(is_tree(c3))

    def test_shortest_path_length(self):
        g = Graph(frozenset({1, 2, 3, 4}),
                  frozenset({frozenset({1, 2}), frozenset({2, 3}),
                             frozenset({3, 4})}))
        self.assertEqual(shortest_path_length(g, 1, 4), 3)
        self.assertEqual(shortest_path_length(g, 1, 1), 0)

    def test_add_edge(self):
        g = add_edge({1, 2}, [], 1, 2)
        self.assertEqual(num_vertices(g), 2)
        self.assertEqual(num_edges(g), 1)
        self.assertTrue(are_adjacent(g, 1, 2))

    def test_is_eulerian(self):
        c4 = Graph(frozenset({1, 2, 3, 4}),
                   frozenset({frozenset({1, 2}), frozenset({2, 3}),
                              frozenset({3, 4}), frozenset({4, 1})}))
        self.assertTrue(is_eulerian(c4))
        p3 = Graph(frozenset({1, 2, 3}),
                   frozenset({frozenset({1, 2}), frozenset({2, 3})}))
        self.assertTrue(is_eulerian(p3))


if __name__ == "__main__":
    unittest.main()
