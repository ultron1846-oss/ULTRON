"""
Plugin system for the thinking engine.

Provides plugin registration, plugin metadata, plugin lifecycle
management, and plugin configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time
import uuid


@dataclass
class PluginMetadata:
    """Metadata for a plugin."""

    plugin_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    version: str = "1.0.0"
    description: Optional[str] = None
    author: Optional[str] = None
    entry_point: str = ""
    enabled: bool = True
    dependencies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plugin_id": self.plugin_id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "entry_point": self.entry_point,
            "enabled": self.enabled,
            "dependencies": self.dependencies,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PluginMetadata":
        return cls(
            plugin_id=data.get("plugin_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            version=data.get("version", "1.0.0"),
            description=data.get("description"),
            author=data.get("author"),
            entry_point=data.get("entry_point", ""),
            enabled=data.get("enabled", True),
            dependencies=data.get("dependencies", []),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PluginMetadata):
            return NotImplemented
        return self.plugin_id == other.plugin_id

    def __hash__(self) -> int:
        return hash(self.plugin_id)

    def __str__(self) -> str:
        return f"PluginMetadata({self.name} v{self.version})"


@dataclass
class PluginState:
    """Runtime state of a plugin."""

    plugin_id: str = ""
    loaded: bool = False
    loaded_at: Optional[float] = None
    error: Optional[str] = None
    activation_count: int = 0

    def mark_loaded(self, timestamp: float) -> None:
        """Mark the plugin as loaded."""
        self.loaded = True
        self.loaded_at = timestamp
        self.error = None

    def mark_error(self, timestamp: float, error: str) -> None:
        """Mark the plugin as having an error."""
        self.loaded = False
        self.loaded_at = timestamp
        self.error = error

    def increment_activation(self) -> None:
        """Increment the activation count."""
        self.activation_count += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "plugin_id": self.plugin_id,
            "loaded": self.loaded,
            "loaded_at": self.loaded_at,
            "error": self.error,
            "activation_count": self.activation_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PluginState":
        return cls(
            plugin_id=data.get("plugin_id", ""),
            loaded=data.get("loaded", False),
            loaded_at=data.get("loaded_at"),
            error=data.get("error"),
            activation_count=data.get("activation_count", 0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PluginState):
            return NotImplemented
        return self.plugin_id == other.plugin_id

    def __hash__(self) -> int:
        return hash(self.plugin_id)

    def __str__(self) -> str:
        return f"PluginState({self.plugin_id}, loaded={self.loaded})"


@dataclass
class PluginConfig:
    """Plugin configuration."""

    config_id: str = ""
    auto_load: bool = True
    plugin_directory: Optional[str] = None
    max_plugins: int = 100

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "auto_load": self.auto_load,
            "plugin_directory": self.plugin_directory,
            "max_plugins": self.max_plugins,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PluginConfig":
        return cls(
            config_id=data.get("config_id", ""),
            auto_load=data.get("auto_load", True),
            plugin_directory=data.get("plugin_directory"),
            max_plugins=data.get("max_plugins", 100),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PluginConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"PluginConfig(auto_load={self.auto_load}, max={self.max_plugins})"


__all__ = [
    "PluginMetadata",
    "PluginState",
    "PluginConfig",
]