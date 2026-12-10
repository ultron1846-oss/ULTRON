"""
State engine for the thinking engine.

Provides state definitions, state transitions, state machines, state
results, and state configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class StateDefinition:
    """A single state definition."""

    state_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    is_initial: bool = False
    is_final: bool = False
    entry_handler: Optional[Callable] = None
    exit_handler: Optional[Callable] = None
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "name": self.name,
            "description": self.description,
            "is_initial": self.is_initial,
            "is_final": self.is_final,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateDefinition":
        return cls(
            state_id=data.get("state_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            is_initial=data.get("is_initial", False),
            is_final=data.get("is_final", False),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StateDefinition):
            return NotImplemented
        return self.state_id == other.state_id

    def __hash__(self) -> int:
        return hash(self.state_id)

    def __str__(self) -> str:
        return f"StateDefinition({self.name}, initial={self.is_initial}, final={self.is_final})"


@dataclass
class StateTransition:
    """A transition between states."""

    transition_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    from_state_id: str = ""
    to_state_id: str = ""
    condition: Optional[Callable] = None
    handler: Optional[Callable] = None
    triggered_by: Optional[str] = None

    def can_trigger(self, context: dict[str, Any]) -> bool:
        """Check if this transition can be triggered."""
        if self.condition is not None:
            return self.condition(context)
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "name": self.name,
            "from_state_id": self.from_state_id,
            "to_state_id": self.to_state_id,
            "triggered_by": self.triggered_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateTransition":
        return cls(
            transition_id=data.get("transition_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            from_state_id=data.get("from_state_id", ""),
            to_state_id=data.get("to_state_id", ""),
            triggered_by=data.get("triggered_by"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StateTransition):
            return NotImplemented
        return self.transition_id == other.transition_id

    def __hash__(self) -> int:
        return hash(self.transition_id)

    def __str__(self) -> str:
        return f"StateTransition({self.from_state_id[:8]}->{self.to_state_id[:8]}, {self.name})"


@dataclass
class StateMachine:
    """A state machine containing states and transitions."""

    machine_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    states: dict[str, StateDefinition] = field(default_factory=dict)
    transitions: dict[str, StateTransition] = field(default_factory=dict)
    current_state_id: Optional[str] = None
    initial_state_id: Optional[str] = None

    def add_state(self, state: StateDefinition) -> None:
        """Add a state to the machine."""
        self.states[state.state_id] = state
        if state.is_initial:
            self.initial_state_id = state.state_id
            self.current_state_id = state.state_id

    def add_transition(self, transition: StateTransition) -> None:
        """Add a transition to the machine."""
        self.transitions[transition.transition_id] = transition

    def get_state(self, state_id: str) -> Optional[StateDefinition]:
        """Get a state by ID."""
        return self.states.get(state_id)

    def get_transitions_from(self, state_id: str) -> list[StateTransition]:
        """Get all transitions from a state."""
        return [
            t for t in self.transitions.values()
            if t.from_state_id == state_id
        ]

    def transition_to(self, target_state_id: str, context: Optional[dict[str, Any]] = None) -> bool:
        """Transition to a target state."""
        if target_state_id not in self.states:
            return False
        # Find a valid transition
        if self.current_state_id is not None:
            for transition in self.get_transitions_from(self.current_state_id):
                if transition.to_state_id == target_state_id:
                    if context is not None and not transition.can_trigger(context):
                        continue
                    break
            else:
                return False
        if self.current_state_id is not None:
            current_state = self.states[self.current_state_id]
            if current_state.exit_handler is not None:
                current_state.exit_handler(context or {})
        self.current_state_id = target_state_id
        new_state = self.states[target_state_id]
        if new_state.entry_handler is not None:
            new_state.entry_handler(context or {})
        return True

    def is_in_final_state(self) -> bool:
        """Check if the machine is in a final state."""
        if self.current_state_id is None:
            return False
        state = self.states.get(self.current_state_id)
        return state is not None and state.is_final

    def state_count(self) -> int:
        """Return the number of states."""
        return len(self.states)

    def transition_count(self) -> int:
        """Return the number of transitions."""
        return len(self.transitions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine_id": self.machine_id,
            "name": self.name,
            "description": self.description,
            "states": {sid: s.to_dict() for sid, s in self.states.items()},
            "transitions": {tid: t.to_dict() for tid, t in self.transitions.items()},
            "current_state_id": self.current_state_id,
            "initial_state_id": self.initial_state_id,
            "state_count": self.state_count(),
            "transition_count": self.transition_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateMachine":
        return cls(
            machine_id=data.get("machine_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            states={sid: StateDefinition.from_dict(s) for sid, s in data.get("states", {}).items()},
            transitions={tid: StateTransition.from_dict(t) for tid, t in data.get("transitions", {}).items()},
            current_state_id=data.get("current_state_id"),
            initial_state_id=data.get("initial_state_id"),
        )

    def clone(self) -> "StateMachine":
        return StateMachine.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StateMachine):
            return NotImplemented
        return self.machine_id == other.machine_id

    def __hash__(self) -> int:
        return hash(self.machine_id)

    def __str__(self) -> str:
        return f"StateMachine({self.name}, states={self.state_count()}, current={self.current_state_id})"


@dataclass
class StateResult:
    """Result of a state operation."""

    machine_id: str
    operation: str = ""
    previous_state_id: Optional[str] = None
    current_state_id: Optional[str] = None
    transition_id: Optional[str] = None
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine_id": self.machine_id,
            "operation": self.operation,
            "previous_state_id": self.previous_state_id,
            "current_state_id": self.current_state_id,
            "transition_id": self.transition_id,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateResult":
        return cls(
            machine_id=data["machine_id"],
            operation=data.get("operation", ""),
            previous_state_id=data.get("previous_state_id"),
            current_state_id=data.get("current_state_id"),
            transition_id=data.get("transition_id"),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StateResult):
            return NotImplemented
        return self.machine_id == other.machine_id

    def __hash__(self) -> int:
        return hash(self.machine_id)

    def __str__(self) -> str:
        return f"StateResult(op={self.operation}, state={self.current_state_id})"


@dataclass
class StateConfig:
    """State engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_states: int = 1000
    max_transitions: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_states": self.max_states,
            "max_transitions": self.max_transitions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_states=data.get("max_states", 1000),
            max_transitions=data.get("max_transitions", 10_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StateConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"StateConfig({self.name}, max_states={self.max_states})"


__all__ = [
    "StateDefinition",
    "StateTransition",
    "StateMachine",
    "StateResult",
    "StateConfig",
]