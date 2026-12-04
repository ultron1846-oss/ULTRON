"""Lazy, verified Level 1 training source.

This module only creates examples when a caller explicitly constructs the
source with training_authorized=True. It never runs an optimizer or training.
The fixed held-out benchmark is not imported or consumed here.
"""
from __future__ import annotations

import random
import hashlib
import json

import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler

from .column_arithmetic import VALIDATION_STATUS, record as column_record
from .math_tokenizer import MathTokenizer, MathVocabulary
from .resumable_sampler import ResumableRandomSampler
from tools.level1_math.ultron_level1 import DIFFICULTIES, generate_problem, verify


TARGET_SOURCE = "ultron_level1.generate_problem"
TARGET_TYPE = "generator_worked_solution"
VERIFIER_ROLE = "independent_exact_validation_only"

# A second target style, and a better one. The generator's `steps` restate the
# question ("Compute 19 - 18." -> "Result = 1."), so a model trained on them is
# still asked to do the arithmetic in one forward pass; the multi-digit case is
# then out of reach at any parameter count, because depth, not width, is the
# binding constraint. Column traces name every carry and are replayed by
# ultron_core.column_arithmetic before admission, so the supervision is a
# procedure the model can learn to execute one token at a time.
TRACE_TARGET_TYPE = "column_trace"
TRACE_SOURCE = "ultron_core.column_arithmetic"
TARGET_STYLES = ("generator", "column_trace")

# Operand digit counts per difficulty. The digit counts are the point: one digit
# is learnable in a single step, four digits is not, and the trace is what
# closes the gap.
_TRACE_OPERANDS = {
    "easy": (1, 2),
    "medium": (2, 3),
    "hard": (3, 4),
}


def _serialize_generator_problem(problem: dict) -> str:
    """Serialize only allowlisted generator fields into the supervised sequence.

    Unknown fields (including any accidental tool_output/tool_answer field) are
    intentionally ignored and never become model targets.
    """
    if not isinstance(problem, dict):
        raise TypeError("generator problem must be a dictionary")
    prompt, answer = problem.get("prompt"), problem.get("answer")
    steps = problem.get("steps")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("generator problem prompt must be non-empty text")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("generator problem answer must be non-empty text")
    if (not isinstance(steps, list) or not steps
            or any(not isinstance(step, str) or not step.strip() for step in steps)):
        raise ValueError("generator problem must contain non-empty worked steps")
    return ("Question: " + prompt + "\nWorking:\n"
            + "\n".join(steps) + "\nAnswer: " + answer)


def _serialize_trace_record(record) -> str:
    """Wrap a verified column trace in the same Question/Working envelope.

    The envelope is unchanged so a run can mix both styles without the model
    learning two prompting conventions; what changes is that the lines under
    ``Working:`` now carry the arithmetic instead of restating the answer.
    """
    return "Question: " + record.input_text + "\nWorking:\n" + record.target_text


def _draw_trace(rng: random.Random, difficulty: str):
    """Draw an operator and operands, then verify before returning anything.

    Subtraction is drawn as (large, small) because a negative result has no
    elementary column trace; the record constructor would refuse it anyway.
    """
    low, high = _TRACE_OPERANDS[difficulty]
    operator = rng.choice(("+", "-", "*"))
    a = rng.randrange(10 ** (high - 1), 10 ** high)
    b = rng.randrange(10 ** (low - 1), 10 ** low)
    if operator == "-" and a < b:
        a, b = b, a
    return column_record(operator, a, b)


class Level1TrainingDataset(Dataset):
    """Create verified arithmetic/linear examples for a future training run.

    Construction requires the same explicit authorization boundary used by the
    training controller. This prevents accidental generation during preflight.
    """
    def __init__(self, *, count: int, seed: int, training_authorized: bool = False,
                 tokenizer: MathTokenizer | None = None,
                 target_style: str = "generator"):
        if training_authorized is not True:
            raise PermissionError("explicit training authorization is required to generate Level 1 training examples")
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100_000:
            raise ValueError("count must be an integer in [1, 100000]")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if target_style not in TARGET_STYLES:
            raise ValueError(f"target_style must be one of {TARGET_STYLES}")
        self.tokenizer = tokenizer or MathTokenizer(MathVocabulary.default())
        self.target_style = target_style
        trace_style = target_style == "column_trace"
        rng = random.Random(seed)
        examples = []
        for index in range(count):
            difficulty = DIFFICULTIES[index % len(DIFFICULTIES)]
            if trace_style:
                drawn = _draw_trace(rng, difficulty)
                text = _serialize_trace_record(drawn)
                topic, validation_status = drawn.topic, VALIDATION_STATUS
            else:
                problem = generate_problem(rng, difficulty)
                if verify(problem, problem["answer"]) is not True:
                    raise RuntimeError(f"Level 1 verifier rejected generated example at index {index}")
                text = _serialize_generator_problem(problem)
                topic, validation_status = problem["kind"], "semantically_checked"
            token_ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
            if len(token_ids) < 3:
                raise RuntimeError("generated training sequence is too short")
            examples.append({"input_ids": torch.tensor(token_ids, dtype=torch.long),
                             "example_index": index,
                             "topic": topic,
                             "difficulty": difficulty,
                             "validation_status": validation_status,
                             "target_source": TRACE_SOURCE if trace_style else TARGET_SOURCE,
                             "target_type": TRACE_TARGET_TYPE if trace_style else TARGET_TYPE,
                             "verifier_role": VERIFIER_ROLE})
        self.examples = tuple(examples)
        self.seed = seed
        vocab_sha256 = hashlib.sha256(self.tokenizer.vocabulary.to_json().encode("utf-8")).hexdigest()
        self.target_contract = {
            "source": TRACE_SOURCE if trace_style else TARGET_SOURCE,
            "target_type": TRACE_TARGET_TYPE if trace_style else TARGET_TYPE,
            "verifier_role": VERIFIER_ROLE,
            "tool_outputs_in_targets": False,
            "trace_replayed": trace_style,
        }
        manifest_payload = {
            "schema_version": 1,
            "generator": "ultron-level1",
            "generator_version": "0.1.0",
            "seed": seed,
            "count": count,
            "vocabulary_sha256": vocab_sha256,
            "target_contract": self.target_contract,
            "examples": [item["input_ids"].tolist() for item in self.examples],
        }
        canonical = json.dumps(manifest_payload, sort_keys=True, separators=(",", ":"))
        self.dataset_manifest_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        item = self.examples[index]
        return {"input_ids": item["input_ids"].clone()}


def collate_level1_batch(items: list[dict], *, pad_token_id: int = 0) -> dict[str, torch.Tensor]:
    """Right-pad generated sequences into the training controller's batch shape."""
    if not items:
        raise ValueError("cannot collate an empty batch")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int) or pad_token_id != 0:
        raise ValueError("canonical ULTRON padding token ID must be 0")
    sequences = [item.get("input_ids") for item in items]
    if any(not isinstance(seq, torch.Tensor) or seq.ndim != 1 or seq.dtype != torch.long
           or seq.numel() < 2 for seq in sequences):
        raise ValueError("each item must contain a 1D int64 input_ids sequence")
    max_length = max(seq.numel() for seq in sequences)
    batch = torch.full((len(sequences), max_length), pad_token_id, dtype=torch.long)
    for row, seq in enumerate(sequences):
        batch[row, :seq.numel()] = seq
    return {"input_ids": batch, "attention_mask": batch.ne(pad_token_id)}


def build_level1_training_loader(*, count: int, seed: int, batch_size: int,
                                 training_authorized: bool = False,
                                 tokenizer: MathTokenizer | None = None,
                                 shuffle: bool = True) -> DataLoader:
    """Build the Level 1 training DataLoader at the authorized training boundary."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 1024:
        raise ValueError("batch_size must be an integer in [1, 1024]")
    if not isinstance(shuffle, bool):
        raise TypeError("shuffle must be boolean")
    dataset = Level1TrainingDataset(count=count, seed=seed,
                                   training_authorized=training_authorized,
                                   tokenizer=tokenizer)
    if shuffle:
        sampler = ResumableRandomSampler(
            dataset, seed=seed,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        )
    else:
        sampler = SequentialSampler(dataset)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                        num_workers=0, drop_last=False,
                        collate_fn=collate_level1_batch)
    # Caller passes loader.sampler to run_training_steps and binds this hash
    # into validated preflight/checkpoint metadata.
    loader.dataset_manifest_sha256 = dataset.dataset_manifest_sha256
    return loader
