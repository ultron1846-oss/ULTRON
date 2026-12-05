"""Byte-level BPE: a tokenizer that can represent any input, including ones it never saw.

A word-level vocabulary has an out-of-vocabulary problem, and a character vocabulary
has a sequence-length problem. Byte-level BPE has neither: the base alphabet is the
256 byte values, so every string in every language - and every emoji, and every
malformed UTF-8 fragment scraped from the web - is representable, while frequent
byte sequences are merged into single tokens so text stays short.

This is the standard algorithm (Sennrich et al.; GPT-2's byte variant):

1. pretokenise the corpus into chunks with a regex, so merges never cross a space or
   a digit boundary ("the" and " the" stay different tokens, and "12345" does not
   fuse into a token that only occurs once);
2. start with each chunk as a tuple of byte ids;
3. repeatedly merge the most frequent adjacent pair across all chunks, weighting by
   how often each chunk occurs;
4. encode by applying the merges in learned order.

The implementation here is the *incremental* one: pair counts are maintained
incrementally and only the chunks containing the winning pair are rewritten, so a
vocabulary of a few thousand merges trains in seconds instead of re-counting every
pair after every merge. :func:`train_bpe` on the repository's own documentation is
the fixture the tests use, and the round-trip property is asserted on text the
trainer never saw.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "BPEError",
    "BPETokenizer",
    "pretokenize",
    "train_bpe",
    "corpus_token_count",
    "DEFAULT_PRETOKEN_PATTERN",
]

#: Split on whitespace runs, word runs and punctuation runs. Keeping the leading
#: space attached to a word is what lets " the" become one token, which is where a
#: large share of English tokens go.
DEFAULT_PRETOKEN_PATTERN = r"\s+|\w+|[^\w\s]"


class BPEError(ValueError):
    """A tokenizer configuration or input cannot be handled."""


def pretokenize(text: str, pattern: str = DEFAULT_PRETOKEN_PATTERN) -> list[str]:
    """Split ``text`` into the chunks the merge loop operates inside of."""
    if not isinstance(text, str):
        raise BPEError("pretokenize expects a string")
    if not pattern:
        raise BPEError("pattern cannot be empty")
    return re.findall(pattern, text)


@dataclass
class BPETokenizer:
    """Merges, special tokens, and the byte fallback that makes this lossless."""

    merges: list[tuple[int, int]] = field(default_factory=list)
    specials: list[str] = field(default_factory=list)
    pattern: str = DEFAULT_PRETOKEN_PATTERN
    _ranks: dict[tuple[int, int], int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rebuild()

    def _rebuild(self) -> None:
        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}

    # -- vocabulary ------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.specials)

    @property
    def eos_token_id(self) -> int | None:
        """The id of ``<|endoftext|>`` when it is a special token, else ``None``."""
        return self.special_id("<|endoftext|>")

    def special_id(self, token: str) -> int | None:
        if token not in self.specials:
            return None
        return 256 + len(self.merges) + self.specials.index(token)

    def token_bytes(self, token_id: int) -> bytes:
        """The byte string a token stands for; specials map to their literal text."""
        if token_id < 0:
            raise BPEError("token ids are non-negative")
        if token_id < 256:
            return bytes([token_id])
        if token_id < 256 + len(self.merges):
            left, right = self.merges[token_id - 256]
            return self.token_bytes(left) + self.token_bytes(right)
        index = token_id - 256 - len(self.merges)
        if index >= len(self.specials):
            raise BPEError(f"token id {token_id} is outside the vocabulary")
        return self.specials[index].encode("utf-8")

    # -- encoding --------------------------------------------------------------

    def _merge_chunk(self, ids: list[int]) -> list[int]:
        if len(ids) < 2:
            return ids
        while True:
            best_rank = None
            best_index = -1
            for index in range(len(ids) - 1):
                rank = self._ranks.get((ids[index], ids[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index
            if best_rank is None:
                return ids
            ids = (
                ids[:best_index]
                + [256 + best_rank]
                + ids[best_index + 2:]
            )

    def encode(self, text: str) -> list[int]:
        """Encode ``text``; specials are matched literally wherever they appear."""
        if not isinstance(text, str):
            raise BPEError("encode expects a string")
        if not self.specials:
            return self._encode_plain(text)
        # Split around specials so they are never merged into ordinary bytes.
        pattern = "(" + "|".join(re.escape(token) for token in self.specials) + ")"
        pieces = re.split(pattern, text)
        ids: list[int] = []
        for piece in pieces:
            if not piece:
                continue
            special = self.special_id(piece)
            if special is not None:
                ids.append(special)
            else:
                ids.extend(self._encode_plain(piece))
        return ids

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in pretokenize(text, self.pattern):
            ids.extend(self._merge_chunk(list(chunk.encode("utf-8"))))
        return ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(text) for text in texts]

    # -- decoding --------------------------------------------------------------

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Decode ids back to text; invalid UTF-8 is replaced, never raised."""
        if not isinstance(ids, (list, tuple)):
            raise BPEError("decode expects a sequence of ids")
        payload = bytearray()
        for token_id in ids:
            token_id = int(token_id)
            if skip_special_tokens and token_id >= 256 + len(self.merges):
                continue
            payload.extend(self.token_bytes(token_id))
        return payload.decode("utf-8", errors="replace")

    # -- persistence -----------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "merges": [[left, right] for left, right in self.merges],
            "specials": list(self.specials),
            "pattern": self.pattern,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise BPEError(f"unsupported tokenizer version {payload.get('version')!r}")
        merges = [tuple(int(value) for value in pair) for pair in payload["merges"]]
        return cls(
            merges=merges,
            specials=list(payload.get("specials", [])),
            pattern=payload.get("pattern", DEFAULT_PRETOKEN_PATTERN),
        )

    # -- measurement -----------------------------------------------------------

    def compression(self, text: str) -> float:
        """Characters per token on ``text``: the number that decides context cost."""
        ids = self.encode(text)
        if not ids:
            return 0.0
        return len(text) / len(ids)

    def describe(self) -> dict[str, float]:
        return {
            "vocab_size": float(self.vocab_size),
            "merges": float(len(self.merges)),
            "specials": float(len(self.specials)),
        }


def _chunk_counts(text: str, pattern: str) -> Counter[tuple[int, ...]]:
    counts: Counter[tuple[int, ...]] = Counter()
    for chunk in pretokenize(text, pattern):
        counts[tuple(chunk.encode("utf-8"))] += 1
    return counts


def train_bpe(
    text: str,
    vocab_size: int = 1024,
    *,
    specials: list[str] | None = None,
    pattern: str = DEFAULT_PRETOKEN_PATTERN,
    max_chunks: int = 50_000,
) -> BPETokenizer:
    """Learn merges until the vocabulary reaches ``vocab_size``.

    ``max_chunks`` keeps only the most frequent distinct chunks, which is what makes
    training on a large corpus practical: a chunk that occurs once contributes one
    pair count and can never win a merge for long, but it costs a rewrite every time
    its pairs do win.
    """
    specials = list(specials or [])
    if not isinstance(text, str) or not text:
        raise BPEError("training needs a non-empty corpus")
    if vocab_size <= 256 + len(specials):
        raise BPEError("vocab_size must exceed the byte alphabet plus the specials")
    for token in specials:
        if token in text:
            # Specials must be split out before counting, or their bytes get merged.
            text = text.replace(token, " ")
    counts = _chunk_counts(text, pattern)
    if not counts:
        raise BPEError("corpus produced no chunks")
    if len(counts) > max_chunks:
        counts = Counter(dict(counts.most_common(max_chunks)))

    words: list[list[int]] = [list(chunk) for chunk in counts]
    weights: list[int] = list(counts.values())
    pair_counts: Counter[tuple[int, int]] = Counter()
    pair_words: dict[tuple[int, int], set[int]] = {}
    for index, word in enumerate(words):
        weight = weights[index]
        for left, right in zip(word, word[1:]):
            pair_counts[(left, right)] += weight
            pair_words.setdefault((left, right), set()).add(index)

    merges: list[tuple[int, int]] = []
    target = vocab_size - 256 - len(specials)
    while len(merges) < target and pair_counts:
        # Deterministic tie-break: higher count, then the lexicographically smaller
        # pair. Without it the same corpus can produce different vocabularies.
        best = max(pair_counts, key=lambda pair: (pair_counts[pair], -pair[0], -pair[1]))
        if pair_counts[best] <= 0:
            break
        new_id = 256 + len(merges)
        merges.append(best)
        affected = pair_words.pop(best, set())
        pair_counts.pop(best, None)
        for index in affected:
            word = words[index]
            weight = weights[index]
            old_pairs = list(zip(word, word[1:]))
            merged: list[int] = []
            position = 0
            while position < len(word):
                if (
                    position + 1 < len(word)
                    and word[position] == best[0]
                    and word[position + 1] == best[1]
                ):
                    merged.append(new_id)
                    position += 2
                else:
                    merged.append(word[position])
                    position += 1
            new_pairs = list(zip(merged, merged[1:]))
            for pair in old_pairs:
                pair_counts[pair] -= weight
                bucket = pair_words.get(pair)
                if bucket is not None:
                    bucket.discard(index)
                    if not bucket:
                        pair_words.pop(pair, None)
            words[index] = merged
            for pair in new_pairs:
                pair_counts[pair] += weight
                pair_words.setdefault(pair, set()).add(index)
    return BPETokenizer(merges=merges, specials=specials, pattern=pattern)


def corpus_token_count(tokenizer: BPETokenizer, texts: list[str]) -> int:
    """Total tokens these texts cost: the number a training budget is built on."""
    return sum(len(tokenizer.encode(text)) for text in texts)
