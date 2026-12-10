"""
Serialisation engine for the thinking engine.

Provides serialisation format support, compression settings, checksum
algorithms, and serialisation configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import json
import gzip


@dataclass
class SerialisationConfig:
    """Serialisation configuration."""

    config_id: str = ""
    format: str = "json"  # json, msgpack, pickle
    compression_level: int = 6
    max_compression_level: int = 9
    checksum_algorithm: str = "sha256"
    include_version: bool = True
    include_timestamp: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "format": self.format,
            "compression_level": self.compression_level,
            "max_compression_level": self.max_compression_level,
            "checksum_algorithm": self.checksum_algorithm,
            "include_version": self.include_version,
            "include_timestamp": self.include_timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SerialisationConfig":
        return cls(
            config_id=data.get("config_id", ""),
            format=data.get("format", "json"),
            compression_level=data.get("compression_level", 6),
            max_compression_level=data.get("max_compression_level", 9),
            checksum_algorithm=data.get("checksum_algorithm", "sha256"),
            include_version=data.get("include_version", True),
            include_timestamp=data.get("include_timestamp", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SerialisationConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"SerialisationConfig(format={self.format}, compression={self.compression_level})"


def serialise_json(data: Any, indent: Optional[int] = 2) -> str:
    """Serialise data to JSON."""
    return json.dumps(data, indent=indent, default=str)


def serialise_json_compressed(data: Any, compress_level: int = 6) -> bytes:
    """Serialise data to compressed JSON bytes."""
    raw = json.dumps(data, default=str).encode()
    return gzip.compress(raw, compresslevel=compress_level)


def deserialise_json(text: str) -> Any:
    """Deserialise JSON text."""
    return json.loads(text)


__all__ = [
    "SerialisationConfig",
    "serialise_json",
    "serialise_json_compressed",
    "deserialise_json",
]