"""RL with verifiable rewards: sample answers, score them by a rule, learn from the gap.

The supervised model is taught to copy answers. This module teaches it to *find* them:
the model samples several completions per question, a deterministic checker scores each
one (correct answer, and the answer formatted the way the format asks), and the weights
move toward the completions that scored better than their siblings.

That is GRPO in its simplest honest form: no value network, no reward model, no learned
critic - the group's own mean reward is the baseline. It is only as trustworthy as the
rule, which is why the reward here is a number comparison and a tag check and nothing
else. Two properties matter and are easy to get wrong:

* **The rule is the same for training and evaluation.** Scoring uses the same
  ``normalise_answer``/``final_integer`` path the held-out accuracy uses, so a reward
  cannot be earned by writing something the evaluator would reject.
* **Advantages are group-relative.** A group where everything scored the same teaches
  nothing, and dividing by a standard deviation of zero is not allowed to produce
  infinities, so such groups contribute zero advantage rather than noise.

    from ultron_core.rlvr import RLVRConfig, train_rlvr

    history = train_rlvr(model, tokenizer, prompts, references, config=RLVRConfig(steps=200))
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from .arithmetic_tasks import final_integer
from .bpe import BPETokenizer
from .lm import UltronLM
from .sft import ChatFormat, normalise_answer

__all__ = [
    "Completion",
    "RLVRError",
    "RLVRConfig",
    "RLVRHistory",
    "Reward",
    "RewardRules",
    "completion_logprobs",
    "group_advantages",
    "sample_groups",
    "score_completion",
    "train_rlvr",
]


class RLVRError(ValueError):
    """A configuration or an input the loop cannot act on."""


@dataclass(frozen=True)
class Reward:
    """What one sampled completion earned, and why."""

    correct: bool
    formatted: bool
    total: float


@dataclass(frozen=True)
class RewardRules:
    """Rule-based reward: an exact answer, plus a small bonus for closing the turn.

    The format bonus is deliberately smaller than one correct answer, so a model cannot
    buy reward by formatting alone: ``group_size`` well-formatted wrong answers (0.1 each)
    score less than one correct one (1.0 + 0.1).
    """

    correct: float = 1.0
    format: float = 0.1

    def __post_init__(self) -> None:
        if self.correct <= 0:
            raise RLVRError("the correct-answer reward must be positive")
        if self.format < 0:
            raise RLVRError("the format reward cannot be negative")

    def score(self, text: str, reference: str, *, end_tag: str,
              extractor: Callable[[str], str] = final_integer) -> Reward:
        if not isinstance(text, str) or not isinstance(reference, str):
            raise RLVRError("text and reference must be strings")
        answer = extractor(text)
        correct = bool(answer) and normalise_answer(answer) == normalise_answer(reference)
        formatted = text.rstrip().endswith(end_tag)
        total = (self.correct if correct else 0.0) + (self.format if formatted else 0.0)
        return Reward(correct=correct, formatted=formatted, total=total)


def score_completion(text: str, reference: str, *, end_tag: str,
                     rules: RewardRules | None = None,
                     extractor: Callable[[str], str] = final_integer) -> Reward:
    return (rules or RewardRules()).score(text, reference, end_tag=end_tag,
                                          extractor=extractor)


def group_advantages(rewards: Sequence[float]) -> list[float]:
    """Centre a group's rewards and scale them; a flat group teaches nothing.

    The standard deviation is the population one, and a group whose rewards are all equal
    (including a group of one) returns zeros rather than dividing by zero. Every member
    then has exactly zero advantage, so the gradient is zero and no noise is injected.
    """
    if not rewards:
        raise RLVRError("a group cannot be empty")
    values = [float(value) for value in rewards]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    if variance <= 1e-12:
        return [0.0] * len(values)
    deviation = variance ** 0.5
    return [(value - mean) / deviation for value in values]


@dataclass(frozen=True)
class Completion:
    """One sampled answer, with the prompt it answered."""

    prompt: str
    reference: str
    prompt_ids: tuple[int, ...]
    generated: tuple[int, ...]
    text: str
    reward: Reward


def _batched_sample(model: UltronLM, prompts: Sequence[Sequence[int]], *, max_new_tokens: int,
                    temperature: float, eos_id: int | None,
                    generator: torch.Generator) -> list[list[int]]:
    """Sample one continuation per prompt, all prompts the same length.

    Rows advance in lockstep because the KV cache does: a row that has already emitted
    the end tag keeps decoding into a buffer nobody reads. Uniform prompt length is the
    caller's job (``sample_groups`` groups by length), because a padded prompt would be
    attended to by the tokens after it and silently change the distribution.
    """
    if not prompts:
        raise RLVRError("no prompts to sample")
    length = len(prompts[0])
    if any(len(prompt) != length for prompt in prompts):
        raise RLVRError("sampled prompts must share a length")
    if temperature <= 0:
        raise RLVRError("sampling needs a positive temperature; greedy is not exploration")
    batch = len(prompts)
    ids = torch.as_tensor([list(prompt) for prompt in prompts], dtype=torch.long)
    caches = model.stack.new_caches(batch_size=batch, max_sequence_length=model.config.context)
    logits, _ = model.forward(ids, caches=caches, positions=torch.arange(length))
    produced: list[list[int]] = [[] for _ in range(batch)]
    finished = [False] * batch
    for _ in range(max_new_tokens):
        if all(finished):
            break
        next_logits = logits[:, -1, :].float() / temperature
        tokens = torch.multinomial(torch.softmax(next_logits, dim=-1), 1,
                                   generator=generator).squeeze(-1)
        step = tokens.reshape(batch, 1)
        for row in range(batch):
            if finished[row]:
                continue
            token = int(tokens[row])
            produced[row].append(token)
            if eos_id is not None and token == eos_id:
                finished[row] = True
        positions = torch.tensor([caches[0].length])
        logits, _ = model.forward(step, caches=caches, positions=positions)
    return produced


def sample_groups(
    model: UltronLM,
    tokenizer: BPETokenizer,
    prompts: Sequence[str],
    references: Sequence[str],
    *,
    group_size: int,
    max_new_tokens: int = 8,
    temperature: float = 0.9,
    format: ChatFormat | None = None,
    rules: RewardRules | None = None,
    extractor: Callable[[str], str] = final_integer,
    generator: torch.Generator | None = None,
) -> list[list[Completion]]:
    """``group_size`` sampled answers per prompt, scored by the rule.

    Prompts are grouped by token length so every forward pass is a rectangular batch
    without padding. Prompt order is preserved in the returned list.
    """
    if group_size < 2:
        raise RLVRError("a group needs at least two samples to have a baseline")
    if max_new_tokens < 1:
        raise RLVRError("max_new_tokens must be positive")
    if len(prompts) != len(references):
        raise RLVRError("every prompt needs exactly one reference")
    if not prompts:
        raise RLVRError("no prompts to sample")
    chat = format or ChatFormat()
    chat.check(tokenizer)
    end_id = tokenizer.special_id(chat.end_tag)
    generator = generator or torch.Generator().manual_seed(0)
    encoded = [tokenizer.encode(chat.prompt_text(_Pair(prompt=prompt, answer=reference)))
               for prompt, reference in zip(prompts, references)]
    by_length: dict[int, list[int]] = {}
    for index, ids in enumerate(encoded):
        by_length.setdefault(len(ids), []).append(index)

    groups: dict[int, list[Completion]] = {}
    model.eval()
    for length, indices in by_length.items():
        # One batched pass per length, expanded to ``group_size`` rows per prompt.
        rows = [index for index in indices for _ in range(group_size)]
        sampled = _batched_sample(model, [encoded[index] for index in rows],
                                  max_new_tokens=max_new_tokens, temperature=temperature,
                                  eos_id=end_id, generator=generator)
        for position, index in enumerate(indices):
            completions: list[Completion] = []
            for slot in range(group_size):
                token_ids = sampled[position * group_size + slot]
                text = tokenizer.decode(token_ids, skip_special_tokens=False)
                reward = score_completion(text, references[index], end_tag=chat.end_tag,
                                          rules=rules, extractor=extractor)
                completions.append(Completion(
                    prompt=prompts[index], reference=references[index],
                    prompt_ids=tuple(encoded[index]), generated=tuple(token_ids),
                    text=text, reward=reward))
            groups[index] = completions
    return [groups[index] for index in range(len(prompts))]


@dataclass(frozen=True)
class _Pair:
    """The two fields ``ChatFormat.prompt_text`` reads."""

    prompt: str
    answer: str


def completion_logprobs(
    model: UltronLM,
    prompts: Sequence[Sequence[int]],
    generated: Sequence[Sequence[int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token log-probabilities of the sampled tokens, and the mask that counts them.

    One forward pass over the padded sequences; positions outside a row's own completion
    are masked out so padding cannot contribute to the loss.
    """
    if len(prompts) != len(generated):
        raise RLVRError("every prompt needs one completion")
    if not prompts:
        raise RLVRError("nothing to score")
    batch = len(prompts)
    width = max(len(prompt) + len(completion)
                for prompt, completion in zip(prompts, generated))
    ids = torch.zeros(batch, width, dtype=torch.long)
    positions = torch.full((batch, max(1, max(len(c) for c in generated))), -1, dtype=torch.long)
    tokens = torch.zeros_like(positions)
    for row, (prompt, completion) in enumerate(zip(prompts, generated)):
        if not completion:
            continue
        ids[row, :len(prompt)] = torch.as_tensor(list(prompt), dtype=torch.long)
        ids[row, len(prompt):len(prompt) + len(completion)] = torch.as_tensor(
            list(completion), dtype=torch.long)
        for slot, token in enumerate(completion):
            positions[row, slot] = len(prompt) - 1 + slot
            tokens[row, slot] = token
    logits, _ = model.forward(ids)
    log_probs = torch.log_softmax(logits.float(), dim=-1).reshape(-1, logits.shape[-1])
    mask = (positions >= 0).float()
    safe_positions = positions.clamp(min=0)
    flat = (torch.arange(batch).unsqueeze(1) * width + safe_positions).reshape(-1)
    chosen = log_probs[flat].gather(1, tokens.reshape(-1, 1)).reshape(batch, -1)
    chosen = torch.where(mask > 0, chosen, torch.zeros_like(chosen))
    return chosen, mask


@dataclass
class RLVRConfig:
    """The loop's knobs. Defaults are sized for a 0.8M-parameter model on two CPUs."""

    prompts_per_step: int = 8
    group_size: int = 4
    temperature: float = 0.9
    max_new_tokens: int = 8
    learning_rate: float = 2e-4
    steps: int = 200
    seed: int = 0
    gradient_clip: float = 1.0
    kl_coef: float = 0.0  # penalty on divergence from the starting policy
    log_every: int = 0

    def __post_init__(self) -> None:
        if self.prompts_per_step < 1:
            raise RLVRError("prompts_per_step must be at least 1")
        if self.group_size < 2:
            raise RLVRError("group_size must be at least 2")
        if self.steps < 1:
            raise RLVRError("steps must be at least 1")
        if self.learning_rate <= 0:
            raise RLVRError("learning_rate must be positive")
        if self.temperature <= 0:
            raise RLVRError("temperature must be positive")
        if self.max_new_tokens < 1:
            raise RLVRError("max_new_tokens must be positive")
        if self.kl_coef < 0:
            raise RLVRError("kl_coef cannot be negative")


@dataclass
class RLVRHistory:
    """What the loop did, step by step - enough to plot or to doubt."""

    steps: int = 0
    samples: int = 0
    seconds: float = 0.0
    losses: list[float] = field(default_factory=list)
    kl: list[float] = field(default_factory=list)
    mean_rewards: list[float] = field(default_factory=list)
    correct_rates: list[float] = field(default_factory=list)
    flat_groups: int = 0    # groups whose members all scored the same
    flat_batches: int = 0   # steps skipped because every group in them was flat
    clipped_steps: int = 0

    @property
    def first_correct_rate(self) -> float:
        return self.correct_rates[0] if self.correct_rates else 0.0

    @property
    def last_correct_rate(self) -> float:
        return self.correct_rates[-1] if self.correct_rates else 0.0

    def summary(self) -> dict[str, float]:
        return {
            "steps": float(self.steps),
            "samples": float(self.samples),
            "seconds": round(self.seconds, 2),
            "first_correct_rate": round(self.first_correct_rate, 4),
            "last_correct_rate": round(self.last_correct_rate, 4),
            "mean_loss": round(sum(self.losses) / len(self.losses), 4) if self.losses else 0.0,
            "flat_groups": float(self.flat_groups),
            "flat_batches": float(self.flat_batches),
            "clipped_steps": float(self.clipped_steps),
            "mean_kl": round(sum(self.kl) / len(self.kl), 5) if self.kl else 0.0,
        }


def train_rlvr(
    model: UltronLM,
    tokenizer: BPETokenizer,
    prompts: Sequence[str],
    references: Sequence[str],
    *,
    config: RLVRConfig | None = None,
    format: ChatFormat | None = None,
    rules: RewardRules | None = None,
    extractor: Callable[[str], str] = final_integer,
    on_log: Callable[[int, RLVRHistory], None] | None = None,
    sampler: Callable[[Sequence[str], Sequence[str], RLVRConfig],
                      list[list[Completion]]] | None = None,
) -> RLVRHistory:
    """Run the loop: sample, score, advantage, one policy-gradient step, repeat.

    On-policy and one step per batch, so no ratio clipping is needed - the samples that
    produced the gradient are the samples that were scored. ``sampler`` exists so the
    update rule can be tested against fixed groups; the default is ``sample_groups``. ``flat_groups`` counts groups
    where every sibling scored the same and therefore taught nothing; it is reported
    because a loop that mostly sees flat groups is not learning, it is wandering.
    """
    if len(prompts) != len(references):
        raise RLVRError("every prompt needs exactly one reference")
    if len(prompts) < 2:
        raise RLVRError("at least two distinct prompts are needed")
    settings = config or RLVRConfig()
    chat = format or ChatFormat()
    chat.check(tokenizer)
    generator = torch.Generator().manual_seed(settings.seed)
    torch.manual_seed(settings.seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    # A frozen copy of the starting policy. Without it the only thing stopping the model
    # from drifting away from behaviour it already had is the size of the step; with it,
    # divergence is paid for token by token.
    reference: UltronLM | None = None
    if settings.kl_coef > 0:
        reference = copy.deepcopy(model)
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        reference.eval()
    history = RLVRHistory()
    started = time.monotonic()
    order = list(range(len(prompts)))

    for step in range(settings.steps):
        picked = torch.randperm(len(order), generator=generator)[:settings.prompts_per_step]
        chosen = [order[int(index)] for index in picked]
        step_prompts = [prompts[index] for index in chosen]
        step_refs = [references[index] for index in chosen]

        model.eval()
        if sampler is None:
            groups = sample_groups(model, tokenizer, step_prompts, step_refs,
                                   group_size=settings.group_size,
                                   max_new_tokens=settings.max_new_tokens,
                                   temperature=settings.temperature, format=chat,
                                   rules=rules, extractor=extractor, generator=generator)
        else:
            groups = sampler(step_prompts, step_refs, settings)
        if len(groups) != len(step_prompts):
            raise RLVRError("the sampler must return one group per prompt")
        flat = [completion for group in groups for completion in group]
        advantages = []
        for group in groups:
            rewards = [completion.reward.total for completion in group]
            values = group_advantages(rewards)
            if all(value == 0.0 for value in values):
                history.flat_groups += 1
            advantages.extend(values)
        history.samples += len(flat)
        history.mean_rewards.append(sum(c.reward.total for c in flat) / len(flat))
        history.correct_rates.append(sum(1 for c in flat if c.reward.correct) / len(flat))

        if all(advantage == 0.0 for advantage in advantages):
            # Nothing to learn from this batch; the weights are left alone rather than
            # moved by noise.
            history.flat_batches += 1
            history.losses.append(0.0)
            if settings.log_every and (step + 1) % settings.log_every == 0 and on_log:
                on_log(step + 1, history)
            continue

        model.train()
        chosen_log_probs, mask = completion_logprobs(
            model, [c.prompt_ids for c in flat], [c.generated for c in flat])
        advantage_tensor = torch.tensor(advantages, dtype=torch.float32).unsqueeze(1)
        total = mask.sum().clamp(min=1.0)
        loss = -(advantage_tensor * chosen_log_probs * mask).sum() / total
        if reference is not None:
            with torch.no_grad():
                reference_log_probs, _ = completion_logprobs(
                    reference, [c.prompt_ids for c in flat], [c.generated for c in flat])
            # k1 estimator: sampled-token log-ratio, which is unbiased for the KL and costs
            # nothing extra because the samples already exist.
            kl = ((chosen_log_probs - reference_log_probs) * mask).sum() / total
            history.kl.append(float(kl.detach()))
            loss = loss + settings.kl_coef * kl
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        clipped = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip)
        if float(clipped) > settings.gradient_clip:
            history.clipped_steps += 1
        optimiser.step()
        history.losses.append(float(loss.detach()))
        history.steps += 1
        if settings.log_every and (step + 1) % settings.log_every == 0 and on_log:
            on_log(step + 1, history)

    history.seconds = time.monotonic() - started
    return history
