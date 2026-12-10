"""
Thinking cache system for the thinking engine.

Provides cache entry management, TTL-based eviction, hit tracking,
cache statistics, and cache operations with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import hashlib
import uuid


@dataclass
class CacheEntry:
    """A single cache entry."""

    key: str
    value: Any
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    ttl_seconds: int = 3600
    hit_count: int = 0
    last_accessed: Optional[str] = None
    size_bytes: int = 0

    def is_expired(self) -> bool:
        """Return True if the entry's TTL has elapsed."""
        created = datetime.fromisoformat(self.created_at)
        elapsed = (datetime.now(timezone.utc) - created).total_seconds()
        return elapsed > self.ttl_seconds

    def record_hit(self) -> None:
        """Record a cache hit."""
        self.hit_count += 1
        self.last_accessed = datetime.now(timezone.utc).isoformat()

    def age_seconds(self) -> float:
        """Return the age of this entry in seconds."""
        created = datetime.fromisoformat(self.created_at)
        return (datetime.now(timezone.utc) - created).total_seconds()

    def time_to_live_seconds(self) -> float:
        """Return the remaining TTL in seconds (0 if expired)."""
        remaining = self.ttl_seconds - self.age_seconds()
        return max(0.0, remaining)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "created_at": self.created_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "last_accessed": self.last_accessed,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheEntry":
        return cls(
            key=data["key"],
            value=data.get("value"),
            created_at=data.get(
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            ),
            ttl_seconds=data.get("ttl_seconds", 3600),
            hit_count=data.get("hit_count", 0),
            last_accessed=data.get("last_accessed"),
            size_bytes=data.get("size_bytes", 0),
        )

    def clone(self) -> "CacheEntry":
        return CacheEntry.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CacheEntry):
            return NotImplemented
        return self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __str__(self) -> str:
        return f"CacheEntry(key={self.key[:12]}..., hits={self.hit_count})"


@dataclass
class CacheStats:
    """Cache statistics."""

    total_entries: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expired: int = 0
    total_size_bytes: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total

    @property
    def miss_rate(self) -> float:
        return 1.0 - self.hit_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expired": self.expired,
            "total_size_bytes": self.total_size_bytes,
            "hit_rate": self.hit_rate,
            "miss_rate": self.miss_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheStats":
        return cls(
            total_entries=data.get("total_entries", 0),
            hits=data.get("hits", 0),
            misses=data.get("misses", 0),
            evictions=data.get("evictions", 0),
            expired=data.get("expired", 0),
            total_size_bytes=data.get("total_size_bytes", 0),
        )

    def clone(self) -> "CacheStats":
        return CacheStats.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CacheStats):
            return NotImplemented
        return self.hit_rate == other.hit_rate

    def __hash__(self) -> int:
        return hash(self.hit_rate)

    def __str__(self) -> str:
        return f"CacheStats(hit_rate={self.hit_rate:.2%}, entries={self.total_entries})"


@dataclass
class CacheConfig:
    """Configuration for the cache system."""

    max_entries: int = 10_000
    ttl_seconds: int = 3600
    enable_eviction: bool = True
    eviction_policy: str = "lru"  # lru, fifo, lfu
    enable_compression: bool = False
    compression_level: int = 6

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl_seconds,
            "enable_eviction": self.enable_eviction,
            "eviction_policy": self.eviction_policy,
            "enable_compression": self.enable_compression,
            "compression_level": self.compression_level,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheConfig":
        return cls(
            max_entries=data.get("max_entries", 10_000),
            ttl_seconds=data.get("ttl_seconds", 3600),
            enable_eviction=data.get("enable_eviction", True),
            eviction_policy=data.get("eviction_policy", "lru"),
            enable_compression=data.get("enable_compression", False),
            compression_level=data.get("compression_level", 6),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CacheConfig):
            return NotImplemented
        return self.max_entries == other.max_entries

    def __hash__(self) -> int:
        return hash(self.max_entries)

    def __str__(self) -> str:
        return f"CacheConfig(max={self.max_entries}, ttl={self.ttl_seconds}s, policy={self.eviction_policy})"


def compute_cache_key(prompt: str, config: Any = None) -> str:
    """Compute a cache key from a prompt and optional config."""
    data = prompt
    if config is not None:
        config_str = str(sorted(config.to_dict().items()) if hasattr(config, "to_dict") else config)
        data = f"{prompt}|{config_str}"
    return hashlib.sha256(data.encode()).hexdigest()[:16]


__all__ = [
    "CacheEntry",
    "CacheStats",
    "CacheConfig",
    "compute_cache_key",
]