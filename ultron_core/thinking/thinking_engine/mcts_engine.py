"""
MCTS (Monte Carlo Tree Search) engine for the thinking engine.

Provides MCTS definitions, MCTS nodes, MCTS trees, MCTS simulations,
MCTS backpropagation, and MCTS configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid
import math


@dataclass
class MCTSNode:
    """A single MCTS tree node."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    state: str = ""
    parent_id: Optional[str] = None
    children: list[str] = field(default_factory=list)
    visit_count: int = 0
    total_value: float = 0.0
    prior_probability: float = 0.0
    action: Optional[str] = None
    is_terminal: bool = False
    enabled: bool = True

    @property
    def value(self) -> float:
        """Return the average value of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def ucb1(self, exploration_constant: float = 1.414) -> float:
        """Compute the UCB1 score for this node."""
        if self.visit_count == 0:
            return float("inf")
        if self.parent_id is None:
            return self.value
        parent_visits = 1  # Would need parent reference
        return self.value + exploration_constant * math.sqrt(
            math.log(parent_visits) / self.visit_count
        )

    def add_child(self, child_id: str) -> None:
        """Add a child node ID."""
        if child_id not in self.children:
            self.children.append(child_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "state": self.state,
            "parent_id": self.parent_id,
            "children": self.children,
            "visit_count": self.visit_count,
            "total_value": self.total_value,
            "prior_probability": self.prior_probability,
            "action": self.action,
            "is_terminal": self.is_terminal,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCTSNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            state=data.get("state", ""),
            parent_id=data.get("parent_id"),
            children=data.get("children", []),
            visit_count=data.get("visit_count", 0),
            total_value=data.get("total_value", 0.0),
            prior_probability=data.get("prior_probability", 0.0),
            action=data.get("action"),
            is_terminal=data.get("is_terminal", False),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MCTSNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"MCTSNode(state={self.state[:20]}, visits={self.visit_count}, value={self.value:.3f})"


@dataclass
class MCTSTree:
    """An MCTS search tree."""

    tree_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    root_id: Optional[str] = None
    nodes: dict[str, MCTSNode] = field(default_factory=dict)
    exploration_constant: float = 1.414
    max_depth: int = 100

    def add_node(self, node: MCTSNode, parent_id: Optional[str] = None) -> None:
        """Add a node to the tree."""
        self.nodes[node.node_id] = node
        if parent_id is not None and parent_id in self.nodes:
            node.parent_id = parent_id
            self.nodes[parent_id].add_child(node.node_id)
        elif self.root_id is None:
            self.root_id = node.node_id

    def get_node(self, node_id: str) -> Optional[MCTSNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_children(self, node_id: str) -> list[MCTSNode]:
        """Get children of a node."""
        node = self.nodes.get(node_id)
        if node is None:
            return []
        return [self.nodes[cid] for cid in node.children if cid in self.nodes]

    def select_best_child(self, node_id: str) -> Optional[MCTSNode]:
        """Select the best child using UCB1."""
        children = self.get_children(node_id)
        if not children:
            return None
        best = max(children, key=lambda c: c.ucb1(self.exploration_constant))
        return best

    def node_count(self) -> int:
        """Return the number of nodes."""
        return len(self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "name": self.name,
            "root_id": self.root_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "exploration_constant": self.exploration_constant,
            "max_depth": self.max_depth,
            "node_count": self.node_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCTSTree":
        return cls(
            tree_id=data.get("tree_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            root_id=data.get("root_id"),
            nodes={nid: MCTSNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            exploration_constant=data.get("exploration_constant", 1.414),
            max_depth=data.get("max_depth", 100),
        )

    def clone(self) -> "MCTSTree":
        return MCTSTree.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MCTSTree):
            return NotImplemented
        return self.tree_id == other.tree_id

    def __hash__(self) -> int:
        return hash(self.tree_id)

    def __str__(self) -> str:
        return f"MCTSTree({self.name}, nodes={self.node_count()})"


@dataclass
class MCTSSimulation:
    """A single MCTS simulation result."""

    simulation_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    tree_id: str = ""
    root_state: str = ""
    iterations: int = 0
    total_simulations: int = 0
    best_action: Optional[str] = None
    best_value: float = 0.0
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulation_id": self.simulation_id,
            "tree_id": self.tree_id,
            "root_state": self.root_state,
            "iterations": self.iterations,
            "total_simulations": self.total_simulations,
            "best_action": self.best_action,
            "best_value": self.best_value,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCTSSimulation":
        return cls(
            simulation_id=data.get("simulation_id", str(uuid.uuid4())[:16]),
            tree_id=data.get("tree_id", ""),
            root_state=data.get("root_state", ""),
            iterations=data.get("iterations", 0),
            total_simulations=data.get("total_simulations", 0),
            best_action=data.get("best_action"),
            best_value=data.get("best_value", 0.0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MCTSSimulation):
            return NotImplemented
        return self.simulation_id == other.simulation_id

    def __hash__(self) -> int:
        return hash(self.simulation_id)

    def __str__(self) -> str:
        return f"MCTSSimulation(iterations={self.iterations}, best_value={self.best_value:.3f})"


@dataclass
class MCTSBackpropagation:
    """MCTS backpropagation result."""

    backprop_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    node_id: str = ""
    value: float = 0.0
    visit_count: int = 0
    propagated_to_root: bool = False
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "backprop_id": self.backprop_id,
            "node_id": self.node_id,
            "value": self.value,
            "visit_count": self.visit_count,
            "propagated_to_root": self.propagated_to_root,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCTSBackpropagation":
        return cls(
            backprop_id=data.get("backprop_id", str(uuid.uuid4())[:16]),
            node_id=data.get("node_id", ""),
            value=data.get("value", 0.0),
            visit_count=data.get("visit_count", 0),
            propagated_to_root=data.get("propagated_to_root", False),
            timestamp=data.get("timestamp", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MCTSBackpropagation):
            return NotImplemented
        return self.backprop_id == other.backprop_id

    def __hash__(self) -> int:
        return hash(self.backprop_id)

    def __str__(self) -> str:
        return f"MCTSBackpropagation(node={self.node_id[:8]}, value={self.value:.3f})"


@dataclass
class MCTSManager:
    """A manager of MCTS trees, simulations, and backpropagation."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    trees: dict[str, MCTSTree] = field(default_factory=dict)
    simulations: dict[str, MCTSSimulation] = field(default_factory=dict)
    backpropagations: dict[str, MCTSBackpropagation] = field(default_factory=dict)

    def add_tree(self, tree: MCTSTree) -> None:
        """Add a tree."""
        self.trees[tree.tree_id] = tree

    def add_simulation(self, simulation: MCTSSimulation) -> None:
        """Add a simulation."""
        self.simulations[simulation.simulation_id] = simulation

    def add_backpropagation(self, backprop: MCTSBackpropagation) -> None:
        """Add a backpropagation."""
        self.backpropagations[backprop.backprop_id] = backprop

    def get_tree(self, tree_id: str) -> Optional[MCTSTree]:
        """Get a tree by ID."""
        return self.trees.get(tree_id)

    def get_simulation(self, simulation_id: str) -> Optional[MCTSSimulation]:
        """Get a simulation by ID."""
        return self.simulations.get(simulation_id)

    def get_backpropagation(self, backprop_id: str) -> Optional[MCTSBackpropagation]:
        """Get a backpropagation by ID."""
        return self.backpropagations.get(backprop_id)

    def tree_count(self) -> int:
        """Return the number of trees."""
        return len(self.trees)

    def simulation_count(self) -> int:
        """Return the number of simulations."""
        return len(self.simulations)

    def backpropagation_count(self) -> int:
        """Return the number of backpropagations."""
        return len(self.backpropagations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "trees": {tid: t.to_dict() for tid, t in self.trees.items()},
            "simulations": {sid: s.to_dict() for sid, s in self.simulations.items()},
            "backpropagations": {bid: b.to_dict() for bid, b in self.backpropagations.items()},
            "tree_count": self.tree_count(),
            "simulation_count": self.simulation_count(),
            "backpropagation_count": self.backpropagation_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCTSManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            trees={tid: MCTSTree.from_dict(t) for tid, t in data.get("trees", {}).items()},
            simulations={sid: MCTSSimulation.from_dict(s) for sid, s in data.get("simulations", {}).items()},
            backpropagations={bid: MCTSBackpropagation.from_dict(b) for bid, b in data.get("backpropagations", {}).items()},
        )

    def clone(self) -> "MCTSManager":
        return MCTSManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MCTSManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"MCTSManager({self.name}, trees={self.tree_count()}, sims={self.simulation_count()})"


@dataclass
class MCTSConfig:
    """MCTS engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_exploration_constant: float = 1.414
    default_max_iterations: int = 1000
    default_max_depth: int = 100
    max_trees: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_exploration_constant": self.default_exploration_constant,
            "default_max_iterations": self.default_max_iterations,
            "default_max_depth": self.default_max_depth,
            "max_trees": self.max_trees,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCTSConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_exploration_constant=data.get("default_exploration_constant", 1.414),
            default_max_iterations=data.get("default_max_iterations", 1000),
            default_max_depth=data.get("default_max_depth", 100),
            max_trees=data.get("max_trees", 1000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MCTSConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"MCTSConfig({self.name}, exploration={self.default_exploration_constant})"


__all__ = [
    "MCTSNode",
    "MCTSTree",
    "MCTSSimulation",
    "MCTSBackpropagation",
    "MCTSManager",
    "MCTSConfig",
]