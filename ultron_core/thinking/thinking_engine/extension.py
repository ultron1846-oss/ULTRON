"""
Extension engine for the thinking engine.

Provides extension registration, extension hooks, extension lifecycle,
and extension configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import uuid


@dataclass
class ExtensionHook:
    """A hook point for extensions."""

    hook_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    handler: Optional[Callable] = None
    priority: int = 0
    enabled: bool = True

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the hook handler if enabled."""
        if self.enabled and self.handler is not None:
            return self.handler(*args, **kwargs)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hook_id": self.hook_id,
            "name": self.name,
            "description": self.description,
            "priority": self.priority,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExtensionHook":
        return cls(
            hook_id=data.get("hook_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            priority=data.get("priority", 0),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExtensionHook):
            return NotImplemented
        return self.hook_id == other.hook_id

    def __hash__(self) -> int:
        return hash(self.hook_id)

    def __str__(self) -> str:
        return f"ExtensionHook({self.name}, priority={self.priority})"


@dataclass
class ExtensionRegistration:
    """Registration of an extension."""

    extension_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    version: str = "1.0.0"
    hooks: list[str] = field(default_factory=list)
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "extension_id": self.extension_id,
            "name": self.name,
            "version": self.version,
            "hooks": self.hooks,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExtensionRegistration":
        return cls(
            extension_id=data.get("extension_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            version=data.get("version", "1.0.0"),
            hooks=data.get("hooks", []),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExtensionRegistration):
            return NotImplemented
        return self.extension_id == other.extension_id

    def __hash__(self) -> int:
        return hash(self.extension_id)

    def __str__(self) -> str:
        return f"ExtensionRegistration({self.name} v{self.version})"


@dataclass
class ExtensionConfig:
    """Extension configuration."""

    config_id: str = ""
    auto_discover: bool = True
    extension_directory: Optional[str] = None
    max_extensions: int = 50

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "auto_discover": self.auto_discover,
            "extension_directory": self.extension_directory,
            "max_extensions": self.max_extensions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExtensionConfig":
        return cls(
            config_id=data.get("config_id", ""),
            auto_discover=data.get("auto_discover", True),
            extension_directory=data.get("extension_directory"),
            max_extensions=data.get("max_extensions", 50),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExtensionConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ExtensionConfig(auto_discover={self.auto_discover}, max={self.max_extensions})"


__all__ = [
    "ExtensionHook",
    "ExtensionRegistration",
    "ExtensionConfig",
]