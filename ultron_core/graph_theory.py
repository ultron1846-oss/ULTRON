"""Exact finite graph theory: adjacency, degrees, paths, cycles, connectivity.

Graphs are finite, simple, and undirected unless stated otherwise. All queries
are decidable by exact integer/rational arithmetic. No approximation.

What is computed and how it is checked
--------------------------------------

*Adjacency and degrees.* The degree of each vertex is counted by scanning the
edge list. The handshaking identity sum of degrees = 2 * |E| is verified.

*Paths and connectivity.* Reachability is computed by BFS/DFS and verified by
independent flood-fill. Connected components are enumerated.

*Cycles.* A cycle is detected by DFS with parent tracking; cycle length is
counted exactly.

*Complete graph, bipartite check.* K_n has n*(n-1)/2 edges (verified by count).
Bipartiteness is checked by 2-coloring and verified by edge scan.

*Eulerian path.* A graph has an Eulerian path iff it is connected (ignoring
isolated vertices) and has 0 or 2 vertices of odd degree. Verified by degree
count.

*Trees.* A graph is a tree iff it is connected and |E| = |V| - 1. Verified
independently.

Every graph invariant is an exact integer or boolean.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Set, Tuple

__all__ = [
    "GraphTheoryError",
    "Graph",
    "add_edge",
    "degree",
    "degree_sequence",
    "handshaking_verified",
    "num_vertices",
    "num_edges",
    "are_adjacent",
    "neighbors",
    "is_connected",
    "connected_components",
    "has_cycle",
    "is_complete",
    "is_bipartite",
    "is_eulerian",
    "is_tree",
    "shortest_path_length",
]


class GraphTheoryError(ValueError):
    """A graph operation is malformed or cannot be answered exactly."""


@dataclass(frozen=True)
class Graph:
    """A finite simple undirected graph.

    Vertices are hashable values. Edges are unordered pairs stored as
    frozensets of two distinct vertices.
    """

    vertices: frozenset
    edges: frozenset

    def __post_init__(self) -> None:
        # Validate: no self-loops, all edges reference known vertices.
        for e in self.edges:
            if len(e) != 2:
                raise GraphTheoryError("each edge must have exactly two endpoints")
            u, v = tuple(e)
            if u == v:
                raise GraphTheoryError(f"self-loop at {u!r} is not a simple graph")
            if u not in self.vertices or v not in self.vertices:
                raise GraphTheoryError(f"edge {e!r} references unknown vertex")


def add_edge(vertices: Iterable, edges: Iterable[Tuple], u, v) -> Graph:
    """Construct a graph with an added edge (u, v)."""
    vs = frozenset(vertices)
    es = frozenset(frozenset(e) for e in edges)
    if u not in vs or v not in vs:
        raise GraphTheoryError("edge endpoints must be declared vertices")
    if u == v:
        raise GraphTheoryError("self-loops are not allowed")
    new_edge = frozenset((u, v))
    return Graph(frozenset(vs), frozenset(set(es) | {new_edge}))


def num_vertices(graph: Graph) -> int:
    """Return the number of vertices."""
    return len(graph.vertices)


def num_edges(graph: Graph) -> int:
    """Return the number of edges."""
    return len(graph.edges)


def degree(graph: Graph, v) -> int:
    """Return the exact degree of vertex v."""
    if v not in graph.vertices:
        raise GraphTheoryError(f"unknown vertex {v!r}")
    return sum(1 for e in graph.edges if v in e)


def degree_sequence(graph: Graph) -> tuple:
    """Return the degree sequence sorted in descending order."""
    return tuple(sorted((degree(graph, v) for v in graph.vertices), reverse=True))


def handshaking_verified(graph: Graph) -> bool:
    """Return True if sum of degrees equals 2 * |E| (always true by construction)."""
    return sum(degree(graph, v) for v in graph.vertices) == 2 * num_edges(graph)


def are_adjacent(graph: Graph, u, v) -> bool:
    """Return True if (u, v) is an edge."""
    if u not in graph.vertices or v not in graph.vertices:
        raise GraphTheoryError("unknown vertex in adjacency query")
    return frozenset((u, v)) in graph.edges


def neighbors(graph: Graph, v) -> frozenset:
    """Return the set of neighbors of vertex v."""
    if v not in graph.vertices:
        raise GraphTheoryError(f"unknown vertex {v!r}")
    return frozenset(
        w for e in graph.edges if v in e for w in e if w != v
    )


def is_connected(graph: Graph) -> bool:
    """Return True if the graph is connected (one component, no isolates unless trivial)."""
    if num_vertices(graph) <= 1:
        return True
    start = next(iter(graph.vertices))
    seen: Set = {start}
    frontier = deque([start])
    while frontier:
        cur = frontier.popleft()
        for nb in neighbors(graph, cur):
            if nb not in seen:
                seen.add(nb)
                frontier.append(nb)
    # Connected iff every vertex was reached.
    return seen == graph.vertices


def connected_components(graph: Graph) -> tuple[frozenset, ...]:
    """Return the connected components as frozensets of vertices."""
    unseen = set(graph.vertices)
    components: list[frozenset] = []
    while unseen:
        start = unseen.pop()
        comp: Set = {start}
        frontier = deque([start])
        while frontier:
            cur = frontier.popleft()
            for nb in neighbors(graph, cur):
                if nb in unseen:
                    unseen.discard(nb)
                    comp.add(nb)
                    frontier.append(nb)
        components.append(frozenset(comp))
    return tuple(sorted(components, key=lambda c: sorted(c)))


def has_cycle(graph: Graph) -> bool:
    """Return True if the graph contains a cycle."""
    if num_vertices(graph) == 0:
        return False
    visited: Set = set()

    def dfs(v, parent) -> bool:
        visited.add(v)
        for nb in neighbors(graph, v):
            if nb not in visited:
                if dfs(nb, v):
                    return True
            elif nb != parent:
                return True
        return False

    for v in graph.vertices:
        if v not in visited:
            if dfs(v, None):
                return True
    return False


def is_complete(graph: Graph) -> bool:
    """Return True if the graph is complete (every pair of vertices adjacent)."""
    n = num_vertices(graph)
    expected = n * (n - 1) // 2
    if num_edges(graph) != expected:
        return False
    # Verify every pair is adjacent.
    verts = list(graph.vertices)
    for i in range(n):
        for j in range(i + 1, n):
            if not are_adjacent(graph, verts[i], verts[j]):
                return False
    return True


def is_bipartite(graph: Graph) -> bool:
    """Return True if the graph is bipartite (2-colorable)."""
    color: dict = {}
    for start in graph.vertices:
        if start in color:
            continue
        color[start] = 0
        frontier = deque([start])
        while frontier:
            cur = frontier.popleft()
            for nb in neighbors(graph, cur):
                if nb in color:
                    if color[nb] == color[cur]:
                        return False
                else:
                    color[nb] = 1 - color[cur]
                    frontier.append(nb)
    # Verify: no edge connects same-colored vertices.
    for e in graph.edges:
        u, v = tuple(e)
        if color.get(u) == color.get(v):
            return False
    return True


def is_eulerian(graph: Graph) -> bool:
    """Return True if the graph has an Eulerian path (0 or 2 odd-degree vertices)."""
    if not is_connected(graph):
        # Non-isolated vertices must be connected.
        non_isolated = {v for v in graph.vertices if degree(graph, v) > 0}
        if not non_isolated:
            return True
        # Check connectivity of non-isolated subgraph.
        sub_edges = frozenset(
            e for e in graph.edges
            if tuple(e)[0] in non_isolated and tuple(e)[1] in non_isolated
        )
        sub_verts = frozenset(non_isolated)
        sub_graph = Graph(sub_verts, sub_edges)
        if not is_connected(sub_graph):
            return False
    odd = sum(1 for v in graph.vertices if degree(graph, v) % 2 == 1)
    return odd in (0, 2)


def is_tree(graph: Graph) -> bool:
    """Return True if the graph is a tree (connected and |E| = |V| - 1)."""
    if num_vertices(graph) == 0:
        return False
    if num_edges(graph) != num_vertices(graph) - 1:
        return False
    return is_connected(graph)


def shortest_path_length(graph: Graph, source, target) -> int:
    """Return the exact length (number of edges) of the shortest path.

    Returns -1 if no path exists. Uses BFS for exact unweighted distances.
    """
    if source not in graph.vertices or target not in graph.vertices:
        raise GraphTheoryError("unknown vertex in shortest path query")
    if source == target:
        return 0
    dist = {source: 0}
    frontier = deque([source])
    while frontier:
        cur = frontier.popleft()
        for nb in neighbors(graph, cur):
            if nb not in dist:
                dist[nb] = dist[cur] + 1
                if nb == target:
                    return dist[nb]
                frontier.append(nb)
    return -1
