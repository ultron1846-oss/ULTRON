"""
Hash and checksum utilities for the thinking engine.

Provides hash algorithm support, salt management, iteration configuration,
and checksum computation with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import hashlib


@dataclass
class HashConfig:
    """Hash configuration."""

    config_id: str = ""
    algorithm: str = "sha256"  # sha256, sha512, blake2b
    salt_length: int = 16
    iterations: int = 100_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "algorithm": self.algorithm,
            "salt_length": self.salt_length,
            "iterations": self.iterations,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HashConfig":
        return cls(
            config_id=data.get("config_id", ""),
            algorithm=data.get("algorithm", "sha256"),
            salt_length=data.get("salt_length", 16),
            iterations=data.get("iterations", 100_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HashConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"HashConfig(algo={self.algorithm}, iterations={self.iterations})"


def compute_hash(data: str | bytes, algorithm: str = "sha256") -> str:
    """Compute a hash of data."""
    if isinstance(data, str):
        data = data.encode()
    if algorithm == "sha256":
        return hashlib.sha256(data).hexdigest()
    elif algorithm == "sha512":
        return hashlib.sha512(data).hexdigest()
    elif algorithm == "blake2b":
        return hashlib.blake2b(data).hexdigest()
    else:
        raise ValueError(f"unsupported algorithm: {algorithm}")


def compute_checksum(data: str | bytes, algorithm: str = "sha256") -> str:
    """Compute a checksum of data (alias for compute_hash)."""
    return compute_hash(data, algorithm)


__all__ = [
    "HashConfig",
    "compute_hash",
    "compute_checksum",
]