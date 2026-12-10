"""
Generation 17 — Cross-turn memory.

Facts learned in one turn are stored and retrieved in later turns.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "MemoryEntry",
    "MemoryStore",
    "MemoryManager",
    "MemoryResult",
    "extract_memory_entries",
    "retrieve_memory",
    "build_memory_context",
]


@dataclass
class MemoryEntry:
    key: str
    value: str
    confidence: float = 0.8
    source_turn: int = 0
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "confidence": self.confidence,
            "source_turn": self.source_turn,
            "timestamp": self.timestamp,
        }


@dataclass
class MemoryResult:
    entries_retrieved: int
    entries_added: int
    memory_context: str
    retrieved_entries: list[MemoryEntry]
    added_entries: list[MemoryEntry]


class MemoryStore:
    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path else None
        self.entries: list[MemoryEntry] = []
        if self.path is not None:
            self.load()

    def add(self, entry: MemoryEntry) -> None:
        self.entries.append(entry)
        self._maybe_save()

    def retrieve(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        if not self.entries:
            return []
        query_words = set(query.lower().split())
        if not query_words:
            return []
        scored: list = []
        for entry in self.entries:
            entry_words = set(entry.value.lower().split())
            overlap = len(query_words & entry_words) / max(1, len(query_words | entry_words))
            weighted = overlap * entry.confidence
            if weighted > 0:
                scored.append((entry, weighted))
        scored.sort(key=lambda x: -x[1])
        return [entry for entry, _ in scored[:top_k]]

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w") as f:
            for entry in self.entries:
                f.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        self.entries = []
        with self.path.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    self.entries.append(MemoryEntry(**data))
                except Exception:
                    continue

    def _maybe_save(self) -> None:
        if self.path is not None:
            self.save()

    def clear(self) -> None:
        self.entries.clear()
        if self.path is not None:
            self.save()

    def entry_count(self) -> int:
        return len(self.entries)


class MemoryManager:
    def __init__(
        self,
        store: Optional[MemoryStore] = None,
        max_context_entries: int = 5,
        extraction_enabled: bool = True,
    ) -> None:
        self.store = store or MemoryStore()
        self.max_context_entries = max_context_entries
        self.extraction_enabled = extraction_enabled

    def retrieve_for_prompt(self, prompt_text: str) -> MemoryResult:
        retrieved = self.store.retrieve(prompt_text, top_k=self.max_context_entries)
        memory_context = ""
        if retrieved:
            memory_context = " ".join(f"{e.key}={e.value}" for e in retrieved)
        return MemoryResult(
            entries_retrieved=len(retrieved),
            entries_added=0,
            memory_context=memory_context,
            retrieved_entries=list(retrieved),
            added_entries=[],
        )

    def extract_from_thinking(self, thinking_text: str, turn_index: int) -> list[MemoryEntry]:
        if not self.extraction_enabled:
            return []
        entries = extract_memory_entries(thinking_text, turn_index)
        for entry in entries:
            self.store.add(entry)
        return entries

    def add_entry(self, entry: MemoryEntry) -> None:
        self.store.add(entry)

    def clear(self) -> None:
        self.store.clear()


_MEMORY_PATTERNS = [
    r"\b(I|my|user|prefer|always|never)\b",
    r"\b(I like|I don't like|I want|I need)\b",
    r"\b(user prefers|user wants|user needs)\b",
]


def extract_memory_entries(thinking_text: str, turn_index: int) -> list[MemoryEntry]:
    entries: list[MemoryEntry] = []
    sentences = re.split(r"[.!?]+", thinking_text)
    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        if any(re.search(p, s, re.I) for p in _MEMORY_PATTERNS):
            entries.append(MemoryEntry(
                key=s[:50],
                value=s,
                confidence=0.8,
                source_turn=turn_index,
            ))
    return entries


def retrieve_memory(
    store: MemoryStore,
    query: str,
    top_k: int = 5,
) -> list[MemoryEntry]:
    return store.retrieve(query, top_k=top_k)


def build_memory_context(entries: list[MemoryEntry]) -> str:
    if not entries:
        return ""
    return " ".join(f"{e.key}={e.value}" for e in entries)
