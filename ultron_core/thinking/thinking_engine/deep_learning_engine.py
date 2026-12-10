"""
Deep learning engine for the thinking engine.

Provides deep learning definitions, model architectures, training
configurations, training results, and deep learning configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class ModelArchitecture:
    """A deep learning model architecture definition."""

    architecture_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    architecture_type: str = "feedforward"  # feedforward, cnn, rnn, transformer, lstm
    input_shape: tuple[int, ...] = field(default_factory=tuple)
    output_shape: tuple[int, ...] = field(default_factory=tuple)
    layers: list[dict[str, Any]] = field(default_factory=list)
    activation: str = "relu"
    optimizer: str = "adam"
    loss_function: str = "mse"
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture_id": self.architecture_id,
            "name": self.name,
            "architecture_type": self.architecture_type,
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "layers": self.layers,
            "activation": self.activation,
            "optimizer": self.optimizer,
            "loss_function": self.loss_function,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelArchitecture":
        return cls(
            architecture_id=data.get("architecture_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            architecture_type=data.get("architecture_type", "feedforward"),
            input_shape=tuple(data.get("input_shape", [])),
            output_shape=tuple(data.get("output_shape", [])),
            layers=data.get("layers", []),
            activation=data.get("activation", "relu"),
            optimizer=data.get("optimizer", "adam"),
            loss_function=data.get("loss_function", "mse"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def layer_count(self) -> int:
        """Return the number of layers."""
        return len(self.layers)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelArchitecture):
            return NotImplemented
        return self.architecture_id == other.architecture_id

    def __hash__(self) -> int:
        return hash(self.architecture_id)

    def __str__(self) -> str:
        return f"ModelArchitecture({self.name}, type={self.architecture_type}, layers={self.layer_count()})"


@dataclass
class TrainingConfiguration:
    """A deep learning training configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    optimizer: str = "adam"
    loss_function: str = "mse"
    metrics: list[str] = field(default_factory=list)
    early_stopping: bool = False
    patience: int = 10
    validation_split: float = 0.2
    shuffle: bool = True
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "optimizer": self.optimizer,
            "loss_function": self.loss_function,
            "metrics": self.metrics,
            "early_stopping": self.early_stopping,
            "patience": self.patience,
            "validation_split": self.validation_split,
            "shuffle": self.shuffle,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingConfiguration":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            epochs=data.get("epochs", 100),
            batch_size=data.get("batch_size", 32),
            learning_rate=data.get("learning_rate", 0.001),
            optimizer=data.get("optimizer", "adam"),
            loss_function=data.get("loss_function", "mse"),
            metrics=data.get("metrics", []),
            early_stopping=data.get("early_stopping", False),
            patience=data.get("patience", 10),
            validation_split=data.get("validation_split", 0.2),
            shuffle=data.get("shuffle", True),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrainingConfiguration):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"TrainingConfiguration({self.name}, epochs={self.epochs}, lr={self.learning_rate})"


@dataclass
class TrainingResult:
    """A deep learning training result."""

    result_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    model_id: str = ""
    epochs_completed: int = 0
    final_loss: float = 0.0
    final_accuracy: Optional[float] = None
    validation_loss: float = 0.0
    validation_accuracy: Optional[float] = None
    loss_history: list[float] = field(default_factory=list)
    accuracy_history: list[float] = field(default_factory=list)
    val_loss_history: list[float] = field(default_factory=list)
    val_accuracy_history: list[float] = field(default_factory=list)
    converged: bool = False
    best_epoch: int = 0
    duration_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "model_id": self.model_id,
            "epochs_completed": self.epochs_completed,
            "final_loss": self.final_loss,
            "final_accuracy": self.final_accuracy,
            "validation_loss": self.validation_loss,
            "validation_accuracy": self.validation_accuracy,
            "loss_history": self.loss_history,
            "accuracy_history": self.accuracy_history,
            "val_loss_history": self.val_loss_history,
            "val_accuracy_history": self.val_accuracy_history,
            "converged": self.converged,
            "best_epoch": self.best_epoch,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingResult":
        return cls(
            result_id=data.get("result_id", str(uuid.uuid4())[:16]),
            model_id=data.get("model_id", ""),
            epochs_completed=data.get("epochs_completed", 0),
            final_loss=data.get("final_loss", 0.0),
            final_accuracy=data.get("final_accuracy"),
            validation_loss=data.get("validation_loss", 0.0),
            validation_accuracy=data.get("validation_accuracy"),
            loss_history=data.get("loss_history", []),
            accuracy_history=data.get("accuracy_history", []),
            val_loss_history=data.get("val_loss_history", []),
            val_accuracy_history=data.get("val_accuracy_history", []),
            converged=data.get("converged", False),
            best_epoch=data.get("best_epoch", 0),
            duration_ms=data.get("duration_ms", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrainingResult):
            return NotImplemented
        return self.result_id == other.result_id

    def __hash__(self) -> int:
        return hash(self.result_id)

    def __str__(self) -> str:
        return f"TrainingResult(epochs={self.epochs_completed}, loss={self.final_loss:.4f}, converged={self.converged})"


@dataclass
class DeepLearningModel:
    """A deep learning model."""

    model_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    architecture: Optional[ModelArchitecture] = None
    training_config: Optional[TrainingConfiguration] = None
    training_result: Optional[TrainingResult] = None
    weights: list[float] = field(default_factory=list)
    enabled: bool = True
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "architecture": self.architecture.to_dict() if self.architecture else None,
            "training_config": self.training_config.to_dict() if self.training_config else None,
            "training_result": self.training_result.to_dict() if self.training_result else None,
            "weights": self.weights,
            "enabled": self.enabled,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeepLearningModel":
        return cls(
            model_id=data.get("model_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            architecture=ModelArchitecture.from_dict(data["architecture"]) if data.get("architecture") else None,
            training_config=TrainingConfiguration.from_dict(data["training_config"]) if data.get("training_config") else None,
            training_result=TrainingResult.from_dict(data["training_result"]) if data.get("training_result") else None,
            weights=data.get("weights", []),
            enabled=data.get("enabled", True),
            created_at=data.get("created_at", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DeepLearningModel):
            return NotImplemented
        return self.model_id == other.model_id

    def __hash__(self) -> int:
        return hash(self.model_id)

    def __str__(self) -> str:
        return f"DeepLearningModel({self.name}, trained={self.training_result is not None})"


@dataclass
class DeepLearningManager:
    """A manager of deep learning models, architectures, and training."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    models: dict[str, DeepLearningModel] = field(default_factory=dict)
    architectures: dict[str, ModelArchitecture] = field(default_factory=dict)
    training_configs: dict[str, TrainingConfiguration] = field(default_factory=dict)
    training_results: dict[str, TrainingResult] = field(default_factory=dict)

    def add_model(self, model: DeepLearningModel) -> None:
        """Add a model."""
        self.models[model.model_id] = model

    def add_architecture(self, architecture: ModelArchitecture) -> None:
        """Add an architecture."""
        self.architectures[architecture.architecture_id] = architecture

    def add_training_config(self, config: TrainingConfiguration) -> None:
        """Add a training configuration."""
        self.training_configs[config.config_id] = config

    def add_training_result(self, result: TrainingResult) -> None:
        """Add a training result."""
        self.training_results[result.result_id] = result

    def get_model(self, model_id: str) -> Optional[DeepLearningModel]:
        """Get a model by ID."""
        return self.models.get(model_id)

    def get_architecture(self, architecture_id: str) -> Optional[ModelArchitecture]:
        """Get an architecture by ID."""
        return self.architectures.get(architecture_id)

    def get_training_config(self, config_id: str) -> Optional[TrainingConfiguration]:
        """Get a training configuration by ID."""
        return self.training_configs.get(config_id)

    def get_training_result(self, result_id: str) -> Optional[TrainingResult]:
        """Get a training result by ID."""
        return self.training_results.get(result_id)

    def model_count(self) -> int:
        """Return the number of models."""
        return len(self.models)

    def architecture_count(self) -> int:
        """Return the number of architectures."""
        return len(self.architectures)

    def config_count(self) -> int:
        """Return the number of training configs."""
        return len(self.training_configs)

    def result_count(self) -> int:
        """Return the number of training results."""
        return len(self.training_results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "models": {mid: m.to_dict() for mid, m in self.models.items()},
            "architectures": {aid: a.to_dict() for aid, a in self.architectures.items()},
            "training_configs": {cid: c.to_dict() for cid, c in self.training_configs.items()},
            "training_results": {rid: r.to_dict() for rid, r in self.training_results.items()},
            "model_count": self.model_count(),
            "architecture_count": self.architecture_count(),
            "config_count": self.config_count(),
            "result_count": self.result_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeepLearningManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            models={mid: DeepLearningModel.from_dict(m) for mid, m in data.get("models", {}).items()},
            architectures={aid: ModelArchitecture.from_dict(a) for aid, a in data.get("architectures", {}).items()},
            training_configs={cid: TrainingConfiguration.from_dict(c) for cid, c in data.get("training_configs", {}).items()},
            training_results={rid: TrainingResult.from_dict(r) for rid, r in data.get("training_results", {}).items()},
        )

    def clone(self) -> "DeepLearningManager":
        return DeepLearningManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DeepLearningManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"DeepLearningManager({self.name}, models={self.model_count()}, archs={self.architecture_count()})"


@dataclass
class DeepLearningConfig:
    """Deep learning engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_epochs: int = 100
    default_batch_size: int = 32
    default_learning_rate: float = 0.001
    max_models: int = 1000
    enable_gpu: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_epochs": self.default_epochs,
            "default_batch_size": self.default_batch_size,
            "default_learning_rate": self.default_learning_rate,
            "max_models": self.max_models,
            "enable_gpu": self.enable_gpu,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeepLearningConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_epochs=data.get("default_epochs", 100),
            default_batch_size=data.get("default_batch_size", 32),
            default_learning_rate=data.get("default_learning_rate", 0.001),
            max_models=data.get("max_models", 1000),
            enable_gpu=data.get("enable_gpu", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DeepLearningConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"DeepLearningConfig({self.name}, epochs={self.default_epochs})"


__all__ = [
    "ModelArchitecture",
    "TrainingConfiguration",
    "TrainingResult",
    "DeepLearningModel",
    "DeepLearningManager",
    "DeepLearningConfig",
]