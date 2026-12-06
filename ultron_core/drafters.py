"""Drafters: the guesses a speculative decoder has to earn.

A speculative decoder proposes several tokens cheaply and lets the target model verify them
in one pass. Everything about how much it wins depends on the drafter, so a drafter here is
an object with one method - ``propose(context, k)`` - and no opinion about verification.

Two kinds ship:

* :class:`PromptLookupDrafter` needs no model at all: it looks for the most recent copy of
  the last few tokens inside the context and proposes what followed it. It costs almost
  nothing and wins wherever text repeats, which this workload's arithmetic answers do not.
* :class:`ModelDrafter` runs a real (smaller) model greedily. It costs model time, and pays
  when its guesses are right about half the time or better.

Both are measured against the same target in ``tools/speculative_bench.py``, because the
interesting number is not the acceptance rate on its own but accepted tokens per
verification step against the cost of producing them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

import torch

__all__ = [
    "DrafterError",
    "Drafter",
    "PromptLookupDrafter",
    "ModelDrafter",
]


class DrafterError(ValueError):
    """The drafter was built with settings that cannot work."""


class Drafter(Protocol):
    """What a speculative decoder needs: ``k`` guesses given everything so far."""

    def propose(self, context: Sequence[int], k: int) -> list[int]: ...


@dataclass
class PromptLookupDrafter:
    """Propose by copying what followed the last occurrence of the current suffix.

    The cheapest useful drafter: no weights, no forward pass, and an exact hit whenever the
    context contains the pattern before. ``max_ngram`` caps how long a suffix it searches
    for, because a longer match is rarer and cheaper to miss than to look for.
    """

    max_ngram: int = 3
    min_ngram: int = 1

    def __post_init__(self) -> None:
        if self.min_ngram < 1 or self.max_ngram < self.min_ngram:
            raise DrafterError(
                f"need 1 <= min_ngram <= max_ngram, got {self.min_ngram}, {self.max_ngram}")

    def propose(self, context: Sequence[int], k: int) -> list[int]:
        if k < 1:
            raise DrafterError(f"k must be positive, got {k!r}")
        tokens = list(context)
        if len(tokens) < self.min_ngram:
            return []
        for size in range(min(self.max_ngram, len(tokens)), self.min_ngram - 1, -1):
            suffix = tokens[-size:]
            for start in range(len(tokens) - size - 1, -1, -1):
                if tokens[start:start + size] == suffix:
                    following = tokens[start + size:start + size + k]
                    if following:
                        return list(following)
        return []


@dataclass
class ModelDrafter:
    """Propose with a real model: ``k`` greedy tokens from its own distribution.

    The draft keeps its own KV cache and rewinds it to the accepted prefix between rounds.
    Rebuilding the cache each round is what makes a naive drafter *slower* than no
    speculation at all: measured on the 830k target, a drafter that re-prefilled its whole
    context per round ran at 0.32x. Feeding only the new tokens is the difference between a
    speculative decoder and a second decoder.
    """

    model: object
    k_default: int = 4
    _cache: list | None = field(default=None, init=False, repr=False)
    _fed: list[int] = field(default_factory=list, init=False, repr=False)
    _logits: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not hasattr(self.model, "generate"):
            raise DrafterError("a model drafter needs a model with generate()")

    def reset(self) -> None:
        self._cache = None
        self._fed = []
        self._logits = None

    def _align(self, context: list[int]) -> None:
        """Rewind the draft cache to the longest prefix it shares with ``context``."""
        limit = getattr(self.model.config, "context", len(context))
        keep = 0
        while keep < min(len(context), len(self._fed), limit) and \
                context[keep] == self._fed[keep]:
            keep += 1
        if self._cache is None or keep < len(self._fed):
            if self._cache is not None and keep:
                for cache in self._cache:
                    cache.truncate(keep)
            else:
                self._cache = self.model.stack.new_caches(
                    batch_size=1, max_sequence_length=self.model.config.context)
            self._fed = self._fed[:keep]
        if len(context) > len(self._fed):
            new = context[len(self._fed):]
            base = len(self._fed)
            self._logits, _ = self.model.forward(
                torch.as_tensor([new], dtype=torch.long), caches=self._cache,
                positions=torch.arange(base, base + len(new)))
            self._fed = list(context)
        elif self._logits is None:
            self._logits, _ = self.model.forward(
                torch.as_tensor([self._fed], dtype=torch.long), caches=self._cache,
                positions=torch.arange(len(self._fed)))

    def propose(self, context: Sequence[int], k: int) -> list[int]:
        if k < 1:
            raise DrafterError(f"k must be positive, got {k!r}")
        tokens = list(context)
        room = self.model.config.context - len(tokens)
        if room < 1 or not tokens:
            return []
        with torch.no_grad():
            self._align(tokens)
            proposed: list[int] = []
            for _ in range(min(k, room)):
                token = int(self._logits[0, -1, :].float().argmax())
                proposed.append(token)
                self._fed.append(token)
                self._logits, _ = self.model.forward(
                    torch.tensor([[token]], dtype=torch.long), caches=self._cache,
                    positions=torch.tensor([len(self._fed) - 1]))
            return proposed
