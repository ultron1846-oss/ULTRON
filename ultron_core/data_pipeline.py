"""Corpus → token ids → packed training windows, deterministically.

Three things decide whether a training run is reproducible, and all three are easy
to get subtly wrong:

* **Splitting by document, not by character.** A character-level split leaks the
  second half of a document into validation, where the first half was trained on.
  This module splits at document boundaries and refuses to build a validation set
  that shares a document with training.
* **Packing.** Sequences shorter than the context window waste compute on padding,
  and padding participates in the loss unless it is masked. Concatenating documents
  with an end-of-text token between them fills every window completely and needs no
  padding mask at all, because every position is a real token.
* **Shifted targets.** ``y`` is ``x`` moved one to the left, so position *t* predicts
  token *t+1*; an off-by-one here trains a model to copy its input and the loss
  looks fine while the model learns nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .bpe import BPETokenizer, BPEError

__all__ = [
    "DataError",
    "DocumentSet",
    "TokenWindows",
    "load_documents",
    "split_documents",
    "encode_documents",
    "pack_tokens",
    "window_count",
    "packing_efficiency",
]


class DataError(ValueError):
    """A corpus or batching request cannot be honoured."""


@dataclass(frozen=True)
class DocumentSet:
    """Documents for training and validation, kept apart by construction."""

    train: list[str]
    validation: list[str]

    @property
    def train_chars(self) -> int:
        return sum(len(text) for text in self.train)

    @property
    def validation_chars(self) -> int:
        return sum(len(text) for text in self.validation)

    def describe(self) -> dict[str, float]:
        return {
            "train_documents": float(len(self.train)),
            "validation_documents": float(len(self.validation)),
            "train_chars": float(self.train_chars),
            "validation_chars": float(self.validation_chars),
        }


def load_documents(paths: list[str | Path], min_chars: int = 1) -> list[str]:
    """Read every file in ``paths``; directories are searched recursively for text."""
    if not paths:
        raise DataError("no paths given")
    documents: list[str] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            candidates = sorted(p for p in path.rglob("*") if p.is_file())
        elif path.is_file():
            candidates = [path]
        else:
            raise DataError(f"{path} does not exist")
        for candidate in candidates:
            if candidate.suffix.lower() not in {".md", ".txt", ".rst", ".py", ".json"}:
                continue
            try:
                text = candidate.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if len(text) >= min_chars:
                documents.append(text)
    if not documents:
        raise DataError("no readable document found")
    return documents


def split_documents(
    documents: list[str], validation_fraction: float = 0.1, seed: int = 0
) -> DocumentSet:
    """Hold out whole documents, shuffled deterministically."""
    if not documents:
        raise DataError("nothing to split")
    if not 0.0 < validation_fraction < 1.0:
        raise DataError("validation_fraction must lie in (0, 1)")
    if len(documents) < 2:
        raise DataError("need at least two documents to hold one out")
    order = torch.randperm(len(documents), generator=torch.Generator().manual_seed(seed)).tolist()
    shuffled = [documents[index] for index in order]
    held = max(1, int(round(len(shuffled) * validation_fraction)))
    held = min(held, len(shuffled) - 1)
    return DocumentSet(train=shuffled[held:], validation=shuffled[:held])


def encode_documents(
    tokenizer: BPETokenizer, documents: list[str], separator_id: int | None = None
) -> list[int]:
    """Tokenise and concatenate, with ``separator_id`` between documents.

    ``separator_id=None`` concatenates without any separator; callers that want the
    usual document boundary pass ``tokenizer.eos_token_id`` explicitly, so the
    default cannot quietly insert a token the caller did not ask for.
    """
    if separator_id is not None and not 0 <= separator_id < tokenizer.vocab_size:
        raise DataError("separator id is outside the vocabulary")
    ids: list[int] = []
    for document in documents:
        try:
            ids.extend(tokenizer.encode(document))
        except BPEError as error:  # pragma: no cover - defensive
            raise DataError(str(error)) from error
        if separator_id is not None:
            ids.append(separator_id)
    return ids


def window_count(tokens: int, context: int) -> int:
    """Complete, non-overlapping windows of ``context + 1`` tokens that fit."""
    if context <= 0:
        raise DataError("context must be positive")
    if tokens < 0:
        raise DataError("tokens cannot be negative")
    return tokens // (context + 1)


def packing_efficiency(tokens: int, context: int) -> float:
    """Fraction of tokens that end up inside a window rather than in the tail."""
    if tokens <= 0:
        raise DataError("tokens must be positive")
    windows = window_count(tokens, context)
    if not windows:
        return 0.0
    return (windows * (context + 1)) / tokens


def pack_tokens(ids: list[int], context: int) -> torch.Tensor:
    """Return an ``[windows, context + 1]`` tensor of overlapping-free windows."""
    if context <= 0:
        raise DataError("context must be positive")
    if len(ids) < context + 1:
        raise DataError(f"{len(ids)} tokens cannot fill one window of {context + 1}")
    stream = torch.tensor(ids, dtype=torch.long)
    windows = window_count(len(ids), context)
    usable = windows * (context + 1)
    return stream[:usable].view(windows, context + 1)


class TokenWindows:
    """Packed windows with deterministic, epoch-dependent shuffling."""

    def __init__(self, windows: torch.Tensor):
        if windows.dim() != 2:
            raise DataError("windows must be 2-D")
        if windows.shape[1] < 2:
            raise DataError("a window needs at least one input and one target")
        self.windows = windows

    def __len__(self) -> int:
        return self.windows.shape[0]

    @property
    def context(self) -> int:
        return self.windows.shape[1] - 1

    @property
    def tokens(self) -> int:
        return int(self.windows.numel())

    def batch(self, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inputs and shifted targets for a set of window indices."""
        if index.numel() == 0:
            raise DataError("empty batch")
        if int(index.max()) >= len(self) or int(index.min()) < 0:
            raise DataError("window index out of range")
        chosen = self.windows.index_select(0, index)
        return chosen[:, :-1], chosen[:, 1:]

    def batches(self, batch_size: int, seed: int = 0, epoch: int = 0):
        """Yield ``(inputs, targets)`` batches; the last partial batch is dropped."""
        if batch_size <= 0:
            raise DataError("batch_size must be positive")
        return self._batches(batch_size, seed, epoch)

    def _batches(self, batch_size: int, seed: int, epoch: int):
        generator = torch.Generator().manual_seed(seed + 1_000_003 * epoch)
        order = torch.randperm(len(self), generator=generator)
        usable = (len(self) // batch_size) * batch_size
        for start in range(0, usable, batch_size):
            yield self.batch(order[start:start + batch_size])

    def summary(self) -> dict[str, float]:
        return {
            "windows": float(len(self)),
            "context": float(self.context),
            "tokens": float(self.tokens),
        }
