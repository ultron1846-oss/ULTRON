"""
Agent system for the thinking engine.

Provides agent definitions, agent state management, agent communication,
and multi-agent orchestration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import uuid


@dataclass
class AgentState:
    """The state of a single agent."""

    agent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    role: str = "general"
    status: str = "idle"  # idle, thinking, responding, waiting, completed
    confidence: float = 0.5
    messages: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "role": self.role,
            "status": self.status,
            "confidence": self.confidence,
            "messages": self.messages,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentState":
        return cls(
            agent_id=data.get("agent_id", str(uuid.uuid4())[:8]),
            name=data.get("name", ""),
            role=data.get("role", "general"),
            status=data.get("status", "idle"),
            confidence=data.get("confidence", 0.5),
            messages=data.get("messages", []),
            metadata=data.get("metadata", {}),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentState):
            return NotImplemented
        return self.agent_id == other.agent_id

    def __hash__(self) -> int:
        return hash(self.agent_id)

    def __str__(self) -> str:
        return f"AgentState({self.name}, {self.status}, conf={self.confidence:.2f})"


@dataclass
class AgentMessage:
    """A message between agents."""

    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    sender_id: str = ""
    recipient_id: str = ""
    content: str = ""
    message_type: str = "text"  # text, proposal, critique, agreement
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "content": self.content,
            "message_type": self.message_type,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentMessage":
        return cls(
            message_id=data.get("message_id", str(uuid.uuid4())[:8]),
            sender_id=data.get("sender_id", ""),
            recipient_id=data.get("recipient_id", ""),
            content=data.get("content", ""),
            message_type=data.get("message_type", "text"),
            timestamp=data.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
            metadata=data.get("metadata", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentMessage):
            return NotImplemented
        return self.message_id == other.message_id

    def __hash__(self) -> int:
        return hash(self.message_id)

    def __str__(self) -> str:
        return f"AgentMessage({self.sender_id}->{self.recipient_id}: {self.content[:30]}...)"


@dataclass
class AgentResult:
    """Result from an agent."""

    agent_id: str
    output: str
    confidence: float = 0.5
    tokens_used: int = 0
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "output": self.output,
            "confidence": self.confidence,
            "tokens_used": self.tokens_used,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentResult":
        return cls(
            agent_id=data["agent_id"],
            output=data.get("output", ""),
            confidence=data.get("confidence", 0.5),
            tokens_used=data.get("tokens_used", 0),
            duration_ms=data.get("duration_ms", 0.0),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentResult):
            return NotImplemented
        return self.agent_id == other.agent_id

    def __hash__(self) -> int:
        return hash(self.agent_id)

    def __str__(self) -> str:
        return f"AgentResult({self.agent_id}, success={self.success})"


__all__ = [
    "AgentState",
    "AgentMessage",
    "AgentResult",
]