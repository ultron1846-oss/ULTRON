"""
Version management for the thinking engine.

Provides version tracking, compatibility checking, migration support,
and version resolution with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class VersionInfo:
    """Version information for a component."""

    component: str = ""
    major: int = 0
    minor: int = 0
    patch: int = 0
    pre_release: Optional[str] = None
    build_metadata: Optional[str] = None

    @property
    def version_string(self) -> str:
        """Return the version string in semver format."""
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.pre_release:
            base += f"-{self.pre_release}"
        if self.build_metadata:
            base += f"+{self.build_metadata}"
        return base

    @property
    def tuple(self) -> tuple[int, int, int]:
        """Return the version as a tuple."""
        return (self.major, self.minor, self.patch)

    def is_compatible_with(self, other: "VersionInfo") -> bool:
        """Check if this version is compatible with another (same major)."""
        return self.major == other.major

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "major": self.major,
            "minor": self.minor,
            "patch": self.patch,
            "pre_release": self.pre_release,
            "build_metadata": self.build_metadata,
            "version_string": self.version_string,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VersionInfo":
        return cls(
            component=data.get("component", ""),
            major=data.get("major", 0),
            minor=data.get("minor", 0),
            patch=data.get("patch", 0),
            pre_release=data.get("pre_release"),
            build_metadata=data.get("build_metadata"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VersionInfo):
            return NotImplemented
        return self.tuple == other.tuple

    def __hash__(self) -> int:
        return hash(self.tuple)

    def __str__(self) -> str:
        return self.version_string


@dataclass
class CompatibilityCheck:
    """Result of a compatibility check."""

    compatible: bool = True
    component: str = ""
    required_version: str = ""
    installed_version: str = ""
    message: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "compatible": self.compatible,
            "component": self.component,
            "required_version": self.required_version,
            "installed_version": self.installed_version,
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompatibilityCheck":
        return cls(
            compatible=data.get("compatible", True),
            component=data.get("component", ""),
            required_version=data.get("required_version", ""),
            installed_version=data.get("installed_version", ""),
            message=data.get("message"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CompatibilityCheck):
            return NotImplemented
        return self.compatible == other.compatible

    def __hash__(self) -> int:
        return hash(self.compatible)

    def __str__(self) -> str:
        return f"CompatibilityCheck(component={self.component}, compatible={self.compatible})"


__all__ = [
    "VersionInfo",
    "CompatibilityCheck",
]