"""
Tree engine for the thinking engine.

Provides tree node definitions, tree traversal, tree results, and tree
configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class TreeNode:
    """A node in a tree structure."""

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    value: Any = None
    parent_id: Optional[str] = None
    children: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    depth: int = 0
    is_leaf: bool = True

    def add_child(self, child_id: str) -> None:
        """Add a child node ID."""
        if child_id not in self.children:
            self.children.append(child_id)
            self.is_leaf = len(self.children) == 0

    def remove_child(self, child_id: str) -> bool:
        """Remove a child node ID. Returns True if removed."""
        if child_id in self.children:
            self.children.remove(child_id)
            self.is_leaf = len(self.children) == 0
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "value": str(self.value) if self.value is not None else None,
            "parent_id": self.parent_id,
            "children": self.children,
            "metadata": self.metadata,
            "depth": self.depth,
            "is_leaf": self.is_leaf,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TreeNode":
        return cls(
            node_id=data.get("node_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            value=data.get("value"),
            parent_id=data.get("parent_id"),
            children=data.get("children", []),
            metadata=data.get("metadata", {}),
            depth=data.get("depth", 0),
            is_leaf=data.get("is_leaf", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TreeNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __str__(self) -> str:
        return f"TreeNode({self.name}, depth={self.depth}, children={len(self.children)})"


@dataclass
class TreeStructure:
    """A tree structure containing nodes."""

    tree_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    root_id: Optional[str] = None
    nodes: dict[str, TreeNode] = field(default_factory=dict)
    max_depth: int = 0
    node_count: int = 0

    def add_node(self, node: TreeNode, parent_id: Optional[str] = None) -> None:
        """Add a node to the tree."""
        self.nodes[node.node_id] = node
        if parent_id is not None and parent_id in self.nodes:
            node.parent_id = parent_id
            node.depth = self.nodes[parent_id].depth + 1
            self.nodes[parent_id].add_child(node.node_id)
        elif self.root_id is None:
            self.root_id = node.node_id
            node.depth = 0
        self.node_count = len(self.nodes)
        self.max_depth = max((n.depth for n in self.nodes.values()), default=0)

    def get_node(self, node_id: str) -> Optional[TreeNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_children(self, node_id: str) -> list[TreeNode]:
        """Get children of a node."""
        node = self.nodes.get(node_id)
        if node is None:
            return []
        return [self.nodes[cid] for cid in node.children if cid in self.nodes]

    def get_path_to_root(self, node_id: str) -> list[str]:
        """Get the path from a node to the root."""
        path: list[str] = []
        current = node_id
        while current is not None:
            path.append(current)
            node = self.nodes.get(current)
            if node is None:
                break
            current = node.parent_id
        return path

    def traverse_depth_first(self, start_id: Optional[str] = None) -> list[str]:
        """Traverse the tree depth-first."""
        if start_id is None:
            start_id = self.root_id
        if start_id is None or start_id not in self.nodes:
            return []
        visited: list[str] = []
        stack: list[str] = [start_id]
        while stack:
            node_id = stack.pop()
            if node_id in visited:
                continue
            visited.append(node_id)
            node = self.nodes.get(node_id)
            if node:
                for child_id in reversed(node.children):
                    if child_id not in visited:
                        stack.append(child_id)
        return visited

    def traverse_breadth_first(self, start_id: Optional[str] = None) -> list[str]:
        """Traverse the tree breadth-first."""
        if start_id is None:
            start_id = self.root_id
        if start_id is None or start_id not in self.nodes:
            return []
        visited: list[str] = []
        queue: list[str] = [start_id]
        while queue:
            node_id = queue.pop(0)
            if node_id in visited:
                continue
            visited.append(node_id)
            node = self.nodes.get(node_id)
            if node:
                for child_id in node.children:
                    if child_id not in visited:
                        queue.append(child_id)
        return visited

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "name": self.name,
            "root_id": self.root_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "max_depth": self.max_depth,
            "node_count": self.node_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TreeStructure":
        return cls(
            tree_id=data.get("tree_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            root_id=data.get("root_id"),
            nodes={nid: TreeNode.from_dict(n) for nid, n in data.get("nodes", {}).items()},
            max_depth=data.get("max_depth", 0),
            node_count=data.get("node_count", 0),
        )

    def clone(self) -> "TreeStructure":
        return TreeStructure.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TreeStructure):
            return NotImplemented
        return self.tree_id == other.tree_id

    def __hash__(self) -> int:
        return hash(self.tree_id)

    def __str__(self) -> str:
        return f"TreeStructure({self.name}, nodes={self.node_count}, max_depth={self.max_depth})"


@dataclass
class TreeResult:
    """Result of a tree operation."""

    tree_id: str
    operation: str = ""
    nodes_visited: int = 0
    max_depth_reached: int = 0
    output: Any = None
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "operation": self.operation,
            "nodes_visited": self.nodes_visited,
            "max_depth_reached": self.max_depth_reached,
            "output": str(self.output) if self.output is not None else None,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TreeResult":
        return cls(
            tree_id=data["tree_id"],
            operation=data.get("operation", ""),
            nodes_visited=data.get("nodes_visited", 0),
            max_depth_reached=data.get("max_depth_reached", 0),
            output=data.get("output"),
            duration_ms=data.get("duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TreeResult):
            return NotImplemented
        return self.tree_id == other.tree_id

    def __hash__(self) -> int:
        return hash(self.tree_id)

    def __str__(self) -> str:
        return f"TreeResult(op={self.operation}, visited={self.nodes_visited})"


@dataclass
class TreeConfig:
    """Tree engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_nodes: int = 10_000
    max_depth: int = 100

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_nodes": self.max_nodes,
            "max_depth": self.max_depth,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TreeConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_nodes=data.get("max_nodes", 10_000),
            max_depth=data.get("max_depth", 100),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TreeConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"TreeConfig({self.name}, max_nodes={self.max_nodes}, max_depth={self.max_depth})"


__all__ = [
    "TreeNode",
    "TreeStructure",
    "TreeResult",
    "TreeConfig",
]