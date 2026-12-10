"""
Generation 13 — Thinking-aware prefix caching.

Reasoning blocks are cached per prefix so shared context pays for thinking once.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ultron_core.lm import UltronLM

__all__ = [
    "ThinkingCacheEntry",
    "ThinkingPrefixCacheStore",
    "ThinkingCacheManager",
    "compute_thinking_cache_key",
    "cache_thinking_result",
    "retrieve_cached_thinking",
]


@dataclass
class ThinkingCacheEntry:
    cache_key: str
    thinking_tokens: list[int]
    phases: list[dict[str, Any]]
    thinking_text: str
    token_count: int
    creation_time: float
    hit_count: int = 0
    last_access: float = 0.0
    quantized: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        self.hit_count += 1
        self.last_access = time.time()


@dataclass
class CacheStats:
    total_entries: int = 0
    total_hits: int = 0
    total_misses: int = 0
    hit_rate: float = 0.0
    total_tokens_saved: int = 0
    evictions: int = 0

    def record_hit(self, tokens_saved: int = 0) -> None:
        self.total_hits += 1
        self.total_tokens_saved += tokens_saved
        self._recompute()

    def record_miss(self) -> None:
        self.total_misses += 1
        self._recompute()

    def record_eviction(self) -> None:
        self.evictions += 1

    def _recompute(self) -> None:
        total = self.total_hits + self.total_misses
        self.hit_rate = self.total_hits / total if total > 0 else 0.0


class ThinkingPrefixCacheStore:
    def __init__(
        self,
        max_entries: int = 1000,
        ttl_seconds: Optional[float] = None,
        normalise_prompts: bool = True,
    ) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.normalise_prompts = normalise_prompts
        self._entries: dict[str, ThinkingCacheEntry] = {}
        self._access_order: list[str] = []
        self._stats = CacheStats()

    def _normalise(self, prompt_text: str) -> str:
        if not self.normalise_prompts:
            return prompt_text
        return " ".join(prompt_text.lower().split()).strip()

    def _compute_key(
        self,
        prompt_text: str,
        phase_names: tuple[str, ...],
        protocol_version: int = 1,
    ) -> str:
        normalised = self._normalise(prompt_text)
        content = f"{normalised}|{'|'.join(phase_names)}|v{protocol_version}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self.max_entries:
            if self._access_order:
                oldest = self._access_order.pop(0)
                self._entries.pop(oldest, None)
                self._stats.record_eviction()
            else:
                break

    def get(
        self,
        prompt_text: str,
        phase_names: tuple[str, ...],
        protocol_version: int = 1,
    ) -> Optional[ThinkingCacheEntry]:
        key = self._compute_key(prompt_text, phase_names, protocol_version)
        entry = self._entries.get(key)
        if entry is None:
            self._stats.record_miss()
            return None
        entry.touch()
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)
        self._stats.record_hit(tokens_saved=entry.token_count)
        return entry

    def put(
        self,
        prompt_text: str,
        phase_names: tuple[str, ...],
        thinking_tokens: list[int],
        phases: list[dict[str, Any]],
        thinking_text: str,
        quantized: bool = False,
        protocol_version: int = 1,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ThinkingCacheEntry:
        key = self._compute_key(prompt_text, phase_names, protocol_version)
        now = time.time()
        entry = ThinkingCacheEntry(
            cache_key=key,
            thinking_tokens=list(thinking_tokens),
            phases=list(phases),
            thinking_text=thinking_text,
            token_count=len(thinking_tokens),
            creation_time=now,
            last_access=now,
            quantized=quantized,
            metadata=metadata or {},
        )
        self._entries[key] = entry
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)
        self._evict_if_needed()
        self._stats.total_entries = len(self._entries)
        return entry

    def stats(self) -> CacheStats:
        return self._stats

    def clear(self) -> None:
        self._entries.clear()
        self._access_order.clear()
        self._stats = CacheStats()


class ThinkingCacheManager:
    def __init__(
        self,
        model: UltronLM,
        store: Optional[ThinkingPrefixCacheStore] = None,
        enabled: bool = True,
    ) -> None:
        self.model = model
        self.store = store or ThinkingPrefixCacheStore()
        self.enabled = enabled

    def lookup(
        self,
        prompt_text: str,
        phase_names: tuple[str, ...],
        protocol_version: int = 1,
    ) -> Optional[ThinkingCacheEntry]:
        if not self.enabled:
            return None
        return self.store.get(prompt_text, phase_names, protocol_version)

    def store_result(
        self,
        prompt_text: str,
        phase_names: tuple[str, ...],
        thinking_tokens: list[int],
        phases: list[dict[str, Any]],
        thinking_text: str,
        quantized: bool = False,
        protocol_version: int = 1,
    ) -> ThinkingCacheEntry:
        if not self.enabled:
            return ThinkingCacheEntry(
                cache_key="",
                thinking_tokens=list(thinking_tokens),
                phases=list(phases),
                thinking_text=thinking_text,
                token_count=len(thinking_tokens),
                creation_time=time.time(),
            )
        return self.store.put(
            prompt_text=prompt_text,
            phase_names=phase_names,
            thinking_tokens=thinking_tokens,
            phases=phases,
            thinking_text=thinking_text,
            quantized=quantized,
            protocol_version=protocol_version,
        )

    def stats(self):
        return self.store.stats()

    def clear(self) -> None:
        self.store.clear()


def compute_thinking_cache_key(
    prompt_text: str,
    phase_names: tuple[str, ...],
    protocol_version: int = 1,
    normalise: bool = True,
) -> str:
    if normalise:
        prompt_text = " ".join(prompt_text.lower().split()).strip()
    content = f"{prompt_text}|{'|'.join(phase_names)}|v{protocol_version}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def cache_thinking_result(
    store: ThinkingPrefixCacheStore,
    prompt_text: str,
    phase_names: tuple[str, ...],
    thinking_tokens: list[int],
    phases: list[dict[str, Any]],
    thinking_text: str,
    **kwargs: Any,
) -> ThinkingCacheEntry:
    return store.put(
        prompt_text=prompt_text,
        phase_names=phase_names,
        thinking_tokens=thinking_tokens,
        phases=phases,
        thinking_text=thinking_text,
        **kwargs,
    )


def retrieve_cached_thinking(
    store: ThinkingPrefixCacheStore,
    prompt_text: str,
    phase_names: tuple[str, ...],
    **kwargs: Any,
) -> Optional[ThinkingCacheEntry]:
    return store.get(prompt_text, phase_names, **kwargs)
