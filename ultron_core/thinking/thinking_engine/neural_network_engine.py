"""
Neural network engine for the thinking engine.

Provides neural network definitions, layers, neurons, activations,
network training, and neural network configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class NeuronDefinition:
    """A single neuron definition."""

    neuron_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    activation_function: str = "relu"  # relu, sigmoid, tanh, linear, softmax
    bias: float = 0.0
    weights: list[float] = field(default_factory=list)
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "neuron_id": self.neuron_id,
            "name": self.name,
            "activation_function": self.activation_function,
            "bias": self.bias,
            "weights": self.weights,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuronDefinition":
        return cls(
            neuron_id=data.get("neuron_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            activation_function=data.get("activation_function", "relu"),
            bias=data.get("bias", 0.0),
            weights=data.get("weights", []),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def activate(self, inputs: list[float]) -> float:
        """Activate the neuron with given inputs."""
        if len(inputs) != len(self.weights):
            return 0.0
        z = self.bias + sum(w * x for w, x in zip(self.weights, inputs))
        if self.activation_function == "relu":
            return max(0.0, z)
        elif self.activation_function == "sigmoid":
            return 1.0 / (1.0 + __import__("math").exp(-z))
        elif self.activation_function == "tanh":
            return __import__("math").tanh(z)
        elif self.activation_function == "linear":
            return z
        return z

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NeuronDefinition):
            return NotImplemented
        return self.neuron_id == other.neuron_id

    def __hash__(self) -> int:
        return hash(self.neuron_id)

    def __str__(self) -> str:
        return f"NeuronDefinition({self.name}, activation={self.activation_function}, weights={len(self.weights)})"


@dataclass
class LayerDefinition:
    """A single layer definition."""

    layer_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    layer_type: str = "dense"  # dense, conv2d, pooling, dropout, input, output
    neuron_count: int = 0
    input_size: int = 0
    output_size: int = 0
    activation: str = "relu"
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "name": self.name,
            "layer_type": self.layer_type,
            "neuron_count": self.neuron_count,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "activation": self.activation,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LayerDefinition":
        return cls(
            layer_id=data.get("layer_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            layer_type=data.get("layer_type", "dense"),
            neuron_count=data.get("neuron_count", 0),
            input_size=data.get("input_size", 0),
            output_size=data.get("output_size", 0),
            activation=data.get("activation", "relu"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LayerDefinition):
            return NotImplemented
        return self.layer_id == other.layer_id

    def __hash__(self) -> int:
        return hash(self.layer_id)

    def __str__(self) -> str:
        return f"LayerDefinition({self.name}, type={self.layer_type}, neurons={self.neuron_count})"


@dataclass
class NetworkDefinition:
    """A neural network definition."""

    network_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    layers: list[LayerDefinition] = field(default_factory=list)
    input_size: int = 0
    output_size: int = 0
    learning_rate: float = 0.01
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def add_layer(self, layer: LayerDefinition) -> None:
        """Add a layer to the network."""
        self.layers.append(layer)

    def remove_layer(self, layer_id: str) -> bool:
        """Remove a layer by ID. Returns True if removed."""
        for i, layer in enumerate(self.layers):
            if layer.layer_id == layer_id:
                del self.layers[i]
                return True
        return False

    def layer_count(self) -> int:
        """Return the number of layers."""
        return len(self.layers)

    def total_parameters(self) -> int:
        """Return the total number of parameters."""
        total = 0
        for layer in self.layers:
            total += layer.input_size * layer.output_size + layer.output_size
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "network_id": self.network_id,
            "name": self.name,
            "layers": [l.to_dict() for l in self.layers],
            "input_size": self.input_size,
            "output_size": self.output_size,
            "learning_rate": self.learning_rate,
            "enabled": self.enabled,
            "properties": self.properties,
            "layer_count": self.layer_count(),
            "total_parameters": self.total_parameters(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NetworkDefinition":
        return cls(
            network_id=data.get("network_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            layers=[LayerDefinition.from_dict(l) for l in data.get("layers", [])],
            input_size=data.get("input_size", 0),
            output_size=data.get("output_size", 0),
            learning_rate=data.get("learning_rate", 0.01),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NetworkDefinition):
            return NotImplemented
        return self.network_id == other.network_id

    def __hash__(self) -> int:
        return hash(self.network_id)

    def __str__(self) -> str:
        return f"NetworkDefinition({self.name}, layers={self.layer_count()}, params={self.total_parameters()})"


@dataclass
class TrainingSession:
    """A training session record."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    network_id: str = ""
    epochs: int = 0
    batch_size: int = 32
    learning_rate: float = 0.01
    loss_history: list[float] = field(default_factory=list)
    accuracy_history: list[float] = field(default_factory=list)
    final_loss: Optional[float] = None
    final_accuracy: Optional[float] = None
    converged: bool = False
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "network_id": self.network_id,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "loss_history": self.loss_history,
            "accuracy_history": self.accuracy_history,
            "final_loss": self.final_loss,
            "final_accuracy": self.final_accuracy,
            "converged": self.converged,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingSession":
        return cls(
            session_id=data.get("session_id", str(uuid.uuid4())[:16]),
            network_id=data.get("network_id", ""),
            epochs=data.get("epochs", 0),
            batch_size=data.get("batch_size", 32),
            learning_rate=data.get("learning_rate", 0.01),
            loss_history=data.get("loss_history", []),
            accuracy_history=data.get("accuracy_history", []),
            final_loss=data.get("final_loss"),
            final_accuracy=data.get("final_accuracy"),
            converged=data.get("converged", False),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrainingSession):
            return NotImplemented
        return self.session_id == other.session_id

    def __hash__(self) -> int:
        return hash(self.session_id)

    def __str__(self) -> str:
        return f"TrainingSession(epochs={self.epochs}, final_loss={self.final_loss}, converged={self.converged})"


@dataclass
class NeuralNetworkManager:
    """A manager of neural networks, layers, neurons, and training sessions."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    networks: dict[str, NetworkDefinition] = field(default_factory=dict)
    layers: dict[str, LayerDefinition] = field(default_factory=dict)
    neurons: dict[str, NeuronDefinition] = field(default_factory=dict)
    sessions: dict[str, TrainingSession] = field(default_factory=dict)

    def add_network(self, network: NetworkDefinition) -> None:
        """Add a network."""
        self.networks[network.network_id] = network

    def add_layer(self, layer: LayerDefinition) -> None:
        """Add a layer."""
        self.layers[layer.layer_id] = layer

    def add_neuron(self, neuron: NeuronDefinition) -> None:
        """Add a neuron."""
        self.neurons[neuron.neuron_id] = neuron

    def add_session(self, session: TrainingSession) -> None:
        """Add a training session."""
        self.sessions[session.session_id] = session

    def get_network(self, network_id: str) -> Optional[NetworkDefinition]:
        """Get a network by ID."""
        return self.networks.get(network_id)

    def get_layer(self, layer_id: str) -> Optional[LayerDefinition]:
        """Get a layer by ID."""
        return self.layers.get(layer_id)

    def get_neuron(self, neuron_id: str) -> Optional[NeuronDefinition]:
        """Get a neuron by ID."""
        return self.neurons.get(neuron_id)

    def get_session(self, session_id: str) -> Optional[TrainingSession]:
        """Get a session by ID."""
        return self.sessions.get(session_id)

    def network_count(self) -> int:
        """Return the number of networks."""
        return len(self.networks)

    def layer_count(self) -> int:
        """Return the number of layers."""
        return len(self.layers)

    def neuron_count(self) -> int:
        """Return the number of neurons."""
        return len(self.neurons)

    def session_count(self) -> int:
        """Return the number of sessions."""
        return len(self.sessions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "networks": {nid: n.to_dict() for nid, n in self.networks.items()},
            "layers": {lid: l.to_dict() for lid, l in self.layers.items()},
            "neurons": {nid: n.to_dict() for nid, n in self.neurons.items()},
            "sessions": {sid: s.to_dict() for sid, s in self.sessions.items()},
            "network_count": self.network_count(),
            "layer_count": self.layer_count(),
            "neuron_count": self.neuron_count(),
            "session_count": self.session_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuralNetworkManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            networks={nid: NetworkDefinition.from_dict(n) for nid, n in data.get("networks", {}).items()},
            layers={lid: LayerDefinition.from_dict(l) for lid, l in data.get("layers", {}).items()},
            neurons={nid: NeuronDefinition.from_dict(n) for nid, n in data.get("neurons", {}).items()},
            sessions={sid: TrainingSession.from_dict(s) for sid, s in data.get("sessions", {}).items()},
        )

    def clone(self) -> "NeuralNetworkManager":
        return NeuralNetworkManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NeuralNetworkManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"NeuralNetworkManager({self.name}, nets={self.network_count()}, layers={self.layer_count()})"


@dataclass
class NeuralNetworkConfig:
    """Neural network engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_learning_rate: float = 0.01
    default_batch_size: int = 32
    default_epochs: int = 100
    max_networks: int = 1000
    enable_gpu: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_learning_rate": self.default_learning_rate,
            "default_batch_size": self.default_batch_size,
            "default_epochs": self.default_epochs,
            "max_networks": self.max_networks,
            "enable_gpu": self.enable_gpu,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuralNetworkConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_learning_rate=data.get("default_learning_rate", 0.01),
            default_batch_size=data.get("default_batch_size", 32),
            default_epochs=data.get("default_epochs", 100),
            max_networks=data.get("max_networks", 1000),
            enable_gpu=data.get("enable_gpu", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NeuralNetworkConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"NeuralNetworkConfig({self.name}, lr={self.default_learning_rate}, epochs={self.default_epochs})"


__all__ = [
    "NeuronDefinition",
    "LayerDefinition",
    "NetworkDefinition",
    "TrainingSession",
    "NeuralNetworkManager",
    "NeuralNetworkConfig",
]