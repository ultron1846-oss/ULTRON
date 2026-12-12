"""
Reasoning engine for the thinking engine.

Provides chain-of-thought, tree-of-thought, and graph-of-thought reasoning
implementations with full data structures, validation, and serialisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import uuid


# ============================================================================
# Chain of Thought
# ============================================================================


@dataclass
class ChainStep:
    """A single step in a reasoning chain."""

    step_index: int
    content: str
    confidence: float = 0.5
    rationale: Optional[str] = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "content": self.content,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChainStep":
        return cls(
            step_index=data["step_index"],
            content=data["content"],
            confidence=data.get("confidence", 0.5),
            rationale=data.get("rationale"),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ChainStep):
            return NotImplemented
        return self.step_index == other.step_index

    def __hash__(self) -> int:
        return hash(self.step_index)

    def __str__(self) -> str:
        return f"ChainStep({self.step_index}: {self.content[:40]}...)"


@dataclass
class ChainOfThought:
    """A complete chain of reasoning."""

    chain_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    steps: list[ChainStep] = field(default_factory=list)
    final_conclusion: Optional[str] = None
    overall_confidence: float = 0.5
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def add_step(self, content: str, confidence: float = 0.5) -> ChainStep:
        """Add a step to the chain."""
        step = ChainStep(
            step_index=len(self.steps),
            content=content,
            confidence=confidence,
        )
        self.steps.append(step)
        return step

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "steps": [s.to_dict() for s in self.steps],
            "final_conclusion": self.final_conclusion,
            "overall_confidence": self.overall_confidence,
            "created_at": self.created_at,
            "step_count": self.step_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChainOfThought":
        return cls(
            chain_id=data.get("chain_id", str(uuid.uuid4())[:8]),
            steps=[ChainStep.from_dict(s) for s in data.get("steps", [])],
            final_conclusion=data.get("final_conclusion"),
            overall_confidence=data.get("overall_confidence", 0.5),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "ChainOfThought":
        return ChainOfThought.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ChainOfThought):
            return NotImplemented
        return self.chain_id == other.chain_id

    def __hash__(self) -> int:
        return hash(self.chain_id)

    def __str__(self) -> str:
        return f"ChainOfThought(id={self.chain_id}, steps={self.step_count})"


# ============================================================================
# Tree of Thought
# ============================================================================


@dataclass
class ThoughtNode:
    """A node in a tree of thought."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    content: str = ""
    parent_id: Optional[str] = None
    confidence: float = 0.5
    children: list[str] = field(default_factory=list)
    visited: bool = False
    pruned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "content": self.content,
            "parent_id": self.parent_id,
            "confidence": self.confidence,
            "children": self.children,
            "visited": self.visited,
            "pruned": self.pruned,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThoughtNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:8]),
            content=data.get("content", ""),
            parent_id=data.get("parent_id"),
            confidence=data.get("confidence", 0.5),
            children=data.get("children", []),
            visited=data.get("visited", False),
            pruned=data.get("pruned", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThoughtNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"ThoughtNode(id={self.node_id}, conf={self.confidence:.2f})"


@dataclass
class TreeOfThought:
    """A tree of reasoning thoughts."""

    tree_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    root_id: Optional[str] = None
    nodes: dict[str, ThoughtNode] = field(default_factory=dict)
    max_depth: int = 5
    branching_factor: int = 3
    pruning_threshold: float = 0.3
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def add_node(
        self,
        content: str,
        parent_id: Optional[str] = None,
        confidence: float = 0.5,
    ) -> ThoughtNode:
        """Add a node to the tree."""
        node = ThoughtNode(
            content=content,
            parent_id=parent_id,
            confidence=confidence,
        )
        self.nodes[node.node_id] = node
        if parent_id is not None and parent_id in self.nodes:
            self.nodes[parent_id].children.append(node.node_id)
        if self.root_id is None:
            self.root_id = node.node_id
        return node

    def get_node(self, node_id: str) -> Optional[ThoughtNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def prune(self, threshold: Optional[float] = None) -> int:
        """Prune nodes below confidence threshold."""
        thr = threshold if threshold is not None else self.pruning_threshold
        pruned = 0
        for node in self.nodes.values():
            if not node.pruned and node.confidence < thr:
                node.pruned = True
                pruned += 1
        return pruned

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "root_id": self.root_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "max_depth": self.max_depth,
            "branching_factor": self.branching_factor,
            "pruning_threshold": self.pruning_threshold,
            "created_at": self.created_at,
            "node_count": self.node_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TreeOfThought":
        return cls(
            tree_id=data.get("tree_id", str(uuid.uuid4())[:8]),
            root_id=data.get("root_id"),
            nodes={
                nid: ThoughtNode.from_dict(n)
                for nid, n in data.get("nodes", {}).items()
            },
            max_depth=data.get("max_depth", 5),
            branching_factor=data.get("branching_factor", 3),
            pruning_threshold=data.get("pruning_threshold", 0.3),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "TreeOfThought":
        return TreeOfThought.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TreeOfThought):
            return NotImplemented
        return self.tree_id == other.tree_id

    def __hash__(self) -> int:
        return hash(self.tree_id)

    def __str__(self) -> str:
        return f"TreeOfThought(id={self.tree_id}, nodes={self.node_count})"


# ============================================================================
# Graph of Thought
# ============================================================================


@dataclass
class ThoughtEdge:
    """An edge in a graph of thought."""

    source_id: str
    target_id: str
    weight: float = 0.5
    relation: str = "leads_to"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "weight": self.weight,
            "relation": self.relation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThoughtEdge":
        return cls(
            source_id=data["source_id"],
            target_id=data["target_id"],
            weight=data.get("weight", 0.5),
            relation=data.get("relation", "leads_to"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ThoughtEdge):
            return NotImplemented
        return self.source_id == other.source_id and self.target_id == other.target_id

    def __hash__(self) -> int:
        return hash((self.source_id, self.target_id))

    def __str__(self) -> str:
        return f"ThoughtEdge({self.source_id} -> {self.target_id})"


@dataclass
class GraphOfThought:
    """A graph of reasoning thoughts."""

    graph_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    nodes: dict[str, str] = field(default_factory=dict)  # node_id -> content
    edges: list[ThoughtEdge] = field(default_factory=list)
    max_nodes: int = 50
    max_edges: int = 100
    convergence_threshold: float = 0.9
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def add_node(self, content: str) -> str:
        """Add a node and return its ID."""
        node_id = str(uuid.uuid4())[:8]
        self.nodes[node_id] = content
        return node_id

    def add_edge(self, source_id: str, target_id: str, weight: float = 0.5) -> ThoughtEdge:
        """Add an edge between two nodes."""
        edge = ThoughtEdge(source_id=source_id, target_id=target_id, weight=weight)
        self.edges.append(edge)
        return edge

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "nodes": self.nodes,
            "edges": [e.to_dict() for e in self.edges],
            "max_nodes": self.max_nodes,
            "max_edges": self.max_edges,
            "convergence_threshold": self.convergence_threshold,
            "created_at": self.created_at,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphOfThought":
        return cls(
            graph_id=data.get("graph_id", str(uuid.uuid4())[:8]),
            nodes=data.get("nodes", {}),
            edges=[ThoughtEdge.from_dict(e) for e in data.get("edges", [])],
            max_nodes=data.get("max_nodes", 50),
            max_edges=data.get("max_edges", 100),
            convergence_threshold=data.get("convergence_threshold", 0.9),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def clone(self) -> "GraphOfThought":
        return GraphOfThought.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphOfThought):
            return NotImplemented
        return self.graph_id == other.graph_id

    def __hash__(self) -> int:
        return hash(self.graph_id)

    def __str__(self) -> str:
        return f"GraphOfThought(id={self.graph_id}, nodes={self.node_count}, edges={self.edge_count})"


# ============================================================================
# Reasoning Result
# ============================================================================


@dataclass
class ReasoningResult:
    """Result of a reasoning process."""

    chain: Optional[ChainOfThought] = None
    tree: Optional[TreeOfThought] = None
    graph: Optional[GraphOfThought] = None
    conclusion: Optional[str] = None
    confidence: float = 0.5
    method: str = "chain"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain": self.chain.to_dict() if self.chain else None,
            "tree": self.tree.to_dict() if self.tree else None,
            "graph": self.graph.to_dict() if self.graph else None,
            "conclusion": self.conclusion,
            "confidence": self.confidence,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReasoningResult":
        return cls(
            chain=ChainOfThought.from_dict(data["chain"]) if data.get("chain") else None,
            tree=TreeOfThought.from_dict(data["tree"]) if data.get("tree") else None,
            graph=GraphOfThought.from_dict(data["graph"]) if data.get("graph") else None,
            conclusion=data.get("conclusion"),
            confidence=data.get("confidence", 0.5),
            method=data.get("method", "chain"),
        )

    def clone(self) -> "ReasoningResult":
        return ReasoningResult.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReasoningResult):
            return NotImplemented
        return self.method == other.method and self.confidence == other.confidence

    def __hash__(self) -> int:
        return hash((self.method, self.confidence))

    def __str__(self) -> str:
        return f"ReasoningResult(method={self.method}, conf={self.confidence:.2f})"


__all__ = [
    "ChainStep",
    "ChainOfThought",
    "ThoughtNode",
    "TreeOfThought",
    "ThoughtEdge",
    "GraphOfThought",
    "ReasoningResult",
]