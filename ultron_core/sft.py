"""Supervised fine-tuning: teach the model to answer instead of to continue.

A pretrained next-token model continues text; it does not answer questions. The step
that changes that is the one every frontier recipe starts post-training with: show it
prompt/answer pairs and compute the loss **only on the answer tokens**. If the prompt
tokens contribute to the loss, the model spends its gradient learning to reproduce
questions it was already given, which is the most common way an SFT run looks healthy
and produces nothing.

The mechanism is small and exact:

* a chat format turns an example into ``prompt_ids`` and ``answer_ids``;
* the training targets are the shifted label stream with ``-100`` over every prompt
  position, so ``cross_entropy(..., ignore_index=-100)`` - already the model's loss -
  ignores them;
* truncation drops the *oldest prompt tokens* when an example is too long, never the
  answer, because a truncated answer is a wrong label;
* evaluation is greedy exact match after normalisation, so "7" and "7." agree.

This module deliberately reuses :class:`ultron_core.pretrain.Trainer` unchanged: the
trainer only ever sees ``(inputs, targets)``, and the masking lives in the targets.
"""

from __future__ import annotations

import re
from typing import Callable
from dataclasses import dataclass, field

import torch

from .bpe import BPEError, BPETokenizer
from .lm import UltronLM

__all__ = [
    "SFTError",
    "IGNORE_INDEX",
    "ChatFormat",
    "InstructionExample",
    "SupervisedWindows",
    "build_windows",
    "normalise_answer",
    "exact_match",
    "accuracy",
    "evaluate_answers",
    "answer_only_targets",
]

#: Positions whose target is masked out of the loss.
IGNORE_INDEX = -100


class SFTError(ValueError):
    """An instruction example, format or window cannot be honoured."""


@dataclass(frozen=True)
class InstructionExample:
    """One prompt and the answer it should produce."""

    prompt: str
    answer: str

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not isinstance(self.answer, str):
            raise SFTError("prompt and answer must be strings")
        if not self.prompt.strip():
            raise SFTError("prompt cannot be empty")
        if not self.answer.strip():
            raise SFTError("answer cannot be empty")


@dataclass(frozen=True)
class ChatFormat:
    """The three markers that separate a turn from an answer.

    The tags are ordinary strings that must be registered as special tokens on the
    tokenizer, otherwise they are split into pieces and the model learns that
    "<|assistant|>" is the sequence "<", "|", "a", ... which works but wastes context.
    """

    user_tag: str = "<|user|>"
    assistant_tag: str = "<|assistant|>"
    end_tag: str = "<|endoftext|>"
    newline: str = "\n"

    def specials(self) -> list[str]:
        return [self.user_tag, self.assistant_tag, self.end_tag]

    def prompt_text(self, example: InstructionExample) -> str:
        return (f"{self.user_tag}{self.newline}{example.prompt}{self.newline}"
                f"{self.assistant_tag}{self.newline}")

    def answer_text(self, example: InstructionExample) -> str:
        return example.answer + self.end_tag

    def check(self, tokenizer: BPETokenizer) -> None:
        """Every tag must be a single token, or the format is silently expensive."""
        missing = [tag for tag in self.specials() if tokenizer.special_id(tag) is None]
        if missing:
            raise SFTError(f"tokenizer is missing specials {missing}")


@dataclass
class SupervisedWindows:
    """Fixed-width ``(inputs, targets)`` with ``-100`` over prompt positions."""

    inputs: torch.Tensor
    targets: torch.Tensor
    padded: int = 0
    skipped: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.inputs.shape != self.targets.shape:
            raise SFTError("inputs and targets must have the same shape")
        if self.inputs.dim() != 2:
            raise SFTError("windows must be 2-D")
        if not bool((self.targets == IGNORE_INDEX).any()):
            raise SFTError("no masked positions: this is pretraining, not SFT")
        if not bool((self.targets != IGNORE_INDEX).any()):
            raise SFTError("every target is masked: the loss would be undefined")

    def __len__(self) -> int:
        return self.inputs.shape[0]

    @property
    def context(self) -> int:
        return self.inputs.shape[1]

    @property
    def tokens(self) -> int:
        return int((self.targets != IGNORE_INDEX).sum())

    def batch(self, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if index.numel() == 0:
            raise SFTError("empty batch")
        if int(index.max()) >= len(self) or int(index.min()) < 0:
            raise SFTError("window index out of range")
        return (self.inputs.index_select(0, index), self.targets.index_select(0, index))

    def batches(self, batch_size: int, seed: int = 0, epoch: int = 0):
        if batch_size <= 0:
            raise SFTError("batch_size must be positive")
        return self._batches(batch_size, seed, epoch)

    def _batches(self, batch_size: int, seed: int, epoch: int):
        generator = torch.Generator().manual_seed(seed + 7_000_003 * epoch)
        order = torch.randperm(len(self), generator=generator)
        usable = (len(self) // batch_size) * batch_size
        for start in range(0, usable, batch_size):
            yield self.batch(order[start:start + batch_size])

    def summary(self) -> dict[str, float]:
        return {
            "windows": float(len(self)),
            "context": float(self.context),
            "answer_tokens": float(self.tokens),
        }


def answer_only_targets(
    prompt_ids: list[int], answer_ids: list[int], context: int
) -> tuple[list[int], list[int]]:
    """One example as ``(inputs, targets)`` with the prompt masked out of the targets.

    The label stream is shifted by one, so the target at position *t* is the token at
    *t+1*. Positions whose target would be a prompt token are ``-100``; the boundary
    position - the one predicting the first answer token - stays live.
    """
    if context < 2:
        raise SFTError("context must be at least 2")
    if not answer_ids:
        raise SFTError("answer encoded to nothing")
    if len(answer_ids) >= context:
        raise SFTError(f"answer of {len(answer_ids)} tokens does not fit context {context}")
    keep = max(0, context - len(answer_ids))  # prompt tokens we can afford to keep
    prompt = prompt_ids[-keep:] if keep else []
    stream = prompt + answer_ids
    start = len(stream) - len(answer_ids)  # index of the first answer token
    inputs = stream[:-1]
    targets = [IGNORE_INDEX if position < start - 1 else stream[position + 1]
               for position in range(len(inputs))]
    if all(target == IGNORE_INDEX for target in targets):
        raise SFTError("every target was masked; the prompt fills the window")
    return inputs, targets


def build_windows(
    tokenizer: BPETokenizer,
    examples: list[InstructionExample],
    context: int,
    format: ChatFormat | None = None,
    *,
    max_skipped: int = 0,
) -> SupervisedWindows:
    """Pack examples into fixed-width windows, masking prompts and padding."""
    if not examples:
        raise SFTError("no examples")
    chat = format or ChatFormat()
    chat.check(tokenizer)
    pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise SFTError("the tokenizer has no end-of-text token to pad with")
    inputs_rows: list[list[int]] = []
    targets_rows: list[list[int]] = []
    padded = 0
    skipped: list[str] = []
    for example in examples:
        try:
            prompt_ids = tokenizer.encode(chat.prompt_text(example))
            answer_ids = tokenizer.encode(chat.answer_text(example))
            inputs, targets = answer_only_targets(prompt_ids, answer_ids, context)
        except (SFTError, BPEError) as error:
            skipped.append(f"{example.prompt[:40]!r}: {error}")
            continue
        width = len(inputs)
        if width < context:
            inputs = inputs + [pad_id] * (context - width)
            targets = targets + [IGNORE_INDEX] * (context - width)
            padded += 1
        inputs_rows.append(inputs)
        targets_rows.append(targets)
    if len(skipped) > max_skipped:
        raise SFTError(f"{len(skipped)} examples could not be used: {skipped[:3]}")
    if not inputs_rows:
        raise SFTError("every example was skipped")
    return SupervisedWindows(
        inputs=torch.tensor(inputs_rows, dtype=torch.long),
        targets=torch.tensor(targets_rows, dtype=torch.long),
        padded=padded,
        skipped=skipped,
    )


_WHITESPACE = re.compile(r"\s+")
_TRAILING_PUNCTUATION = re.compile(r"[\s.!]+$")


def normalise_answer(text: str) -> str:
    """Lowercase, collapse whitespace, drop a trailing full stop.

    Exact match is the strictest automatic scorer there is, and half its failures are
    typography. This normalisation removes only typography: no number rewriting, no
    unit conversion, no "close enough".
    """
    if not isinstance(text, str):
        raise SFTError("answer must be a string")
    return _TRAILING_PUNCTUATION.sub("", _WHITESPACE.sub(" ", text).strip().lower())


def exact_match(prediction: str, reference: str) -> bool:
    return normalise_answer(prediction) == normalise_answer(reference)


def accuracy(pairs: list[tuple[str, str]]) -> float:
    if not pairs:
        raise SFTError("no pairs to score")
    return sum(1 for prediction, reference in pairs if exact_match(prediction, reference)) / len(pairs)


@torch.no_grad()
def evaluate_answers(
    model: UltronLM,
    tokenizer: BPETokenizer,
    examples: list[InstructionExample],
    format: ChatFormat | None = None,
    max_new_tokens: int = 16,
    limit: int | None = None,
    answer_extractor: Callable[[str], str] | None = None,
) -> dict[str, object]:
    """Greedy generation on every example, scored by exact match.

    ``answer_extractor`` maps a generated answer to the part that is actually scored.
    A scratchpad answer shows its working before the result, so scoring the whole text
    would mark a correct computation wrong for a stray character; extracting the final
    number scores the answer instead of the transcript.
    """
    extract = answer_extractor or (lambda text: text)
    if not examples:
        raise SFTError("no examples to evaluate")
    chat = format or ChatFormat()
    chat.check(tokenizer)
    end_id = tokenizer.special_id(chat.end_tag)
    chosen = examples[:limit] if limit else examples
    model.eval()
    prompts = [tokenizer.encode(chat.prompt_text(example)) for example in chosen]
    budgets = [min(max_new_tokens, model.config.context - len(ids)) for ids in prompts]
    # Greedy continuation is prefix-deterministic, so a row generated with its own
    # budget produces exactly what it would produce inside a larger batch. Rows that
    # share a budget are generated together; that is the whole optimisation.
    produced: list[list[int] | None] = [None] * len(chosen)
    by_budget: dict[int, list[int]] = {}
    for index, budget in enumerate(budgets):
        if budget >= 1:
            by_budget.setdefault(budget, []).append(index)
    for budget, indices in by_budget.items():
        outputs = model.generate_batch([prompts[index] for index in indices],
                                       max_new_tokens=budget, eos_token_id=end_id)
        for index, tokens in zip(indices, outputs):
            produced[index] = tokens
    rows: list[dict[str, object]] = []
    pairs: list[tuple[str, str]] = []
    for example, tokens in zip(chosen, produced):
        if tokens is None:
            rows.append({"prompt": example.prompt, "reference": example.answer,
                         "prediction": "", "correct": False, "error": "prompt fills context"})
            pairs.append(("", example.answer))
            continue
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        correct = exact_match(extract(text), extract(example.answer))
        pairs.append((text, example.answer))
        rows.append({"prompt": example.prompt, "reference": example.answer,
                     "prediction": text, "correct": correct})
    return {
        "examples": len(chosen),
        "correct": sum(1 for row in rows if row["correct"]),
        "accuracy": sum(1 for row in rows if row["correct"]) / len(rows),
        "rows": rows,
    }
