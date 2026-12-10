"""
Concurrency engine for the thinking engine.

Provides concurrency configuration, worker pool management, batch
processing settings, and synchronization primitives with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ConcurrencyConfig:
    """Concurrency configuration."""

    config_id: str = ""
    default_workers: int = 4
    max_workers: int = 64
    thread_pool_size: int = 8
    max_thread_pool_size: int = 128
    default_batch_size: int = 32
    max_batch_size: int = 512
    prefetch_factor: int = 2
    lock_timeout_seconds: float = 30.0
    semaphore_acquire_timeout_seconds: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "default_workers": self.default_workers,
            "max_workers": self.max_workers,
            "thread_pool_size": self.thread_pool_size,
            "max_thread_pool_size": self.max_thread_pool_size,
            "default_batch_size": self.default_batch_size,
            "max_batch_size": self.max_batch_size,
            "prefetch_factor": self.prefetch_factor,
            "lock_timeout_seconds": self.lock_timeout_seconds,
            "semaphore_acquire_timeout_seconds": self.semaphore_acquire_timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConcurrencyConfig":
        return cls(
            config_id=data.get("config_id", ""),
            default_workers=data.get("default_workers", 4),
            max_workers=data.get("max_workers", 64),
            thread_pool_size=data.get("thread_pool_size", 8),
            max_thread_pool_size=data.get("max_thread_pool_size", 128),
            default_batch_size=data.get("default_batch_size", 32),
            max_batch_size=data.get("max_batch_size", 512),
            prefetch_factor=data.get("prefetch_factor", 2),
            lock_timeout_seconds=data.get("lock_timeout_seconds", 30.0),
            semaphore_acquire_timeout_seconds=data.get("semaphore_acquire_timeout_seconds", 10.0),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConcurrencyConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ConcurrencyConfig(workers={self.default_workers}, batch={self.default_batch_size})"


@dataclass
class WorkerStats:
    """Statistics for a worker pool."""

    worker_id: str = ""
    tasks_completed: int = 0
    tasks_failed: int = 0
    total_duration_ms: float = 0.0
    active: bool = True

    @property
    def success_rate(self) -> float:
        total = self.tasks_completed + self.tasks_failed
        if total == 0:
            return 0.0
        return self.tasks_completed / total

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "tasks_completed": self.tasks_completed,
            "tasks_failed": self.tasks_failed,
            "total_duration_ms": self.total_duration_ms,
            "active": self.active,
            "success_rate": self.success_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkerStats":
        return cls(
            worker_id=data.get("worker_id", ""),
            tasks_completed=data.get("tasks_completed", 0),
            tasks_failed=data.get("tasks_failed", 0),
            total_duration_ms=data.get("total_duration_ms", 0.0),
            active=data.get("active", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WorkerStats):
            return NotImplemented
        return self.worker_id == other.worker_id

    def __hash__(self) -> int:
        return hash(self.worker_id)

    def __str__(self) -> str:
        return f"WorkerStats({self.worker_id}, completed={self.tasks_completed})"


__all__ = [
    "ConcurrencyConfig",
    "WorkerStats",
]