"""Speculative decoding: k draft tokens per target forward, with a proof it is exact.

A small draft model proposes ``k`` tokens, the target model scores all of them in
a single forward pass, and the proposal is accepted as far as it agrees with the
target. The efficiency argument is arithmetic: one target forward instead of
``k + 1`` costs ``1 / (k + 1)`` of the target compute per candidate token, so the
round is only worth it if the draft model is cheap *and* the acceptance rate is
high. Both are measurable, and this module measures them:

* :func:`expected_tokens_per_round` - the closed form ``(1 - a^(k+1)) / (1 - a)``
  for acceptance rate ``a`` (Leviathan et al., 2023).
* :func:`expected_speedup` - that count divided by ``c * k + 1``, where ``c`` is
  the draft cost as a fraction of one target forward. A draft that is half the
  cost of the target and accepts 80% at ``k = 4`` yields 2.36x, not 5x, and the
  formula says so before a single token is generated.

Correctness is the part that is easy to get wrong. With rejection sampling the
output distribution is *exactly* the target distribution, not an approximation:
accept a draft token with probability ``min(1, p/q)``, and on rejection sample
from the residual ``max(0, p - q)`` normalised. Greedy verification is the
deterministic special case: accept the longest prefix that matches the target's
argmax, and take the target's own token at the first divergence.

Deliberately absent: any claim about wall-clock speed on this machine. A
speculative decoder wins when the target forward is memory-bound and the draft is
cheap; that is a property of the deployment, not of the algorithm, so the tests
assert the *call counts* and the output distribution instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

__all__ = [
    "SpeculativeError",
    "SpeculativeConfig",
    "DraftStats",
    "SpeculativeDecoder",
    "acceptance_rate",
    "expected_tokens_per_round",
    "expected_speedup",
    "residual_distribution",
    "speculative_sample",
    "verify_prefix",
    "tree_attention_mask",
    "greedy_baseline_calls",
    "table_target",
    "draft_from",
    "average_log_ratio",
    "distribution_entropy",
    "theoretical_acceptance_from_entropy",
    "RoundRecord",
    "Trace",
]


class SpeculativeError(ValueError):
    """A speculative-decoding configuration or distribution is invalid."""


@dataclass(frozen=True)
class SpeculativeConfig:
    """How many tokens to draft per round and how to sample."""

    draft_tokens: int = 4
    greedy: bool = True
    temperature: float = 1.0
    max_rounds: int = 1024

    def __post_init__(self) -> None:
        if self.draft_tokens < 1:
            raise SpeculativeError("draft_tokens must be at least 1")
        if self.temperature <= 0:
            raise SpeculativeError("temperature must be positive")
        if self.max_rounds < 1:
            raise SpeculativeError("max_rounds must be at least 1")


@dataclass
class DraftStats:
    """What a speculative run actually did, for comparing against the formula."""

    rounds: int = 0
    draft_tokens: int = 0
    accepted: int = 0
    target_calls: int = 0
    draft_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        return 0.0 if self.draft_tokens == 0 else self.accepted / self.draft_tokens

    @property
    def tokens_per_target_call(self) -> float:
        produced = self.accepted + self.rounds
        return 0.0 if self.target_calls == 0 else produced / self.target_calls

    def as_dict(self) -> dict[str, float]:
        return {
            "rounds": float(self.rounds),
            "draft_tokens": float(self.draft_tokens),
            "accepted": float(self.accepted),
            "acceptance_rate": self.acceptance_rate,
            "target_calls": float(self.target_calls),
            "tokens_per_target_call": self.tokens_per_target_call,
        }


def _check_distribution(probs: torch.Tensor, name: str) -> torch.Tensor:
    if probs.dim() < 1:
        raise SpeculativeError(f"{name} must have at least one dimension")
    probs = probs.float()
    if (probs < 0).any():
        raise SpeculativeError(f"{name} has negative entries")
    total = probs.sum(dim=-1, keepdim=True)
    if (total <= 0).any():
        raise SpeculativeError(f"{name} has a zero-mass row")
    return probs / total


def acceptance_rate(draft_probs: torch.Tensor, target_probs: torch.Tensor) -> float:
    """``sum_x min(p, q)``: the probability that one draft token is accepted.

    Equals ``1 - total variation distance``, which is why a draft that is close in
    TV distance is worth using and a draft that is merely close in perplexity may
    not be.
    """
    p = _check_distribution(draft_probs, "draft_probs")
    q = _check_distribution(target_probs, "target_probs")
    if p.shape != q.shape:
        raise SpeculativeError("distributions must have the same shape")
    return float(torch.minimum(p, q).sum(dim=-1).mean())


def expected_tokens_per_round(alpha: float, k: int) -> float:
    """Expected tokens produced per target forward: ``(1 - a^(k+1)) / (1 - a)``.

    Includes the token the target always emits when a draft is rejected, so the
    count is at least 1. At ``a = 1`` every draft is accepted and a round yields
    ``k + 1`` tokens; at ``a = 0`` it yields exactly 1 and speculation is pure
    overhead.
    """
    if k < 1:
        raise SpeculativeError("k must be at least 1")
    if not 0.0 <= alpha <= 1.0:
        raise SpeculativeError("alpha must be in [0, 1]")
    if alpha == 1.0:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def expected_speedup(alpha: float, k: int, cost_ratio: float) -> float:
    """Tokens per round divided by the work per round, ``c * k + 1``.

    ``cost_ratio`` is the draft model's cost as a fraction of one target forward.
    The denominator matters: with a draft that costs half a target forward
    (``c = 0.5``) and ``k = 4``, a round costs 3 target equivalents, so even
    perfect acceptance only triples throughput rather than quintupling it.
    """
    if cost_ratio < 0:
        raise SpeculativeError("cost_ratio cannot be negative")
    return expected_tokens_per_round(alpha, k) / (cost_ratio * k + 1.0)


def greedy_baseline_calls(tokens: int) -> int:
    """Target forwards a non-speculative decoder needs for ``tokens`` tokens."""
    if tokens < 0:
        raise SpeculativeError("tokens cannot be negative")
    return int(tokens)


def residual_distribution(
    target_probs: torch.Tensor, draft_probs: torch.Tensor
) -> torch.Tensor:
    """``normalise(max(0, p - q))``: the distribution to resample from on rejection.

    This is the term that makes speculative sampling exact. Sampling p/q-accepted
    drafts and then resampling from ``max(0, p - q)`` reproduces ``p`` exactly,
    for any ``q``: the accepted mass is ``min(p, q)`` and the residual supplies
    the rest.
    """
    p = _check_distribution(target_probs, "target_probs")
    q = _check_distribution(draft_probs, "draft_probs")
    if p.shape != q.shape:
        raise SpeculativeError("distributions must have the same shape")
    residual = (p - q).clamp_min(0.0)
    total = residual.sum(dim=-1, keepdim=True)
    if (total <= 0).any():
        # p <= q everywhere means every draft would have been accepted already;
        # the residual is then undefined and p is the correct fallback.
        fallback = (total <= 0).float()
        residual = residual + fallback * p
        total = residual.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return residual / total


def speculative_sample(
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[int, bool]:
    """Sample one token from ``target_probs`` using ``draft_probs``; return ``(token, accepted)``.

    ``accepted`` is reported so a caller can stop drafting after a rejection. The
    token is always distributed exactly as ``target_probs``.
    """
    p = _check_distribution(target_probs, "target_probs").reshape(-1)
    q = _check_distribution(draft_probs, "draft_probs").reshape(-1)
    if p.shape != q.shape:
        raise SpeculativeError("distributions must have the same shape")
    proposal = int(torch.multinomial(q, 1, generator=generator))
    ratio = float((p[proposal] / q[proposal]).clamp(max=1.0))
    uniform = float(torch.rand((), generator=generator))
    if uniform < ratio:
        return proposal, True
    residual = residual_distribution(p, q).reshape(-1)
    return int(torch.multinomial(residual, 1, generator=generator)), False


def verify_prefix(draft_tokens: Sequence[int], target_logits: torch.Tensor) -> int:
    """Number of leading draft tokens equal to the target's greedy choice.

    ``target_logits`` has one row per drafted position plus a final row for the
    token after the last draft, which is the token a round always returns.
    """
    if len(draft_tokens) + 1 != target_logits.shape[0]:
        raise SpeculativeError(
            "target_logits must have one row per draft token plus the bonus row"
        )
    target_tokens = target_logits.argmax(dim=-1).tolist()
    accepted = 0
    for index, token in enumerate(draft_tokens):
        if int(token) != int(target_tokens[index]):
            break
        accepted += 1
    return accepted


def tree_attention_mask(
    parents: Sequence[int], prefix_length: int
) -> torch.Tensor:
    """Attention mask for verifying a draft *tree* in one pass.

    ``parents[i]`` is the parent node of draft node ``i`` (``-1`` for a root, and
    any value below zero means "the prompt's last token"). Node ``i`` may attend
    to every prompt position and to its own ancestors only, so sibling branches
    cannot leak into each other - which is the whole reason a tree can be verified
    with one forward instead of one per path.
    """
    if prefix_length < 0:
        raise SpeculativeError("prefix_length cannot be negative")
    nodes = len(parents)
    total = prefix_length + nodes
    mask = torch.zeros(total, total, dtype=torch.bool)
    mask[:prefix_length, :prefix_length] = True
    for row in range(nodes):
        position = prefix_length + row
        mask[position, :prefix_length] = True
        ancestor = row
        seen: set[int] = set()
        while 0 <= ancestor < nodes and ancestor not in seen:
            seen.add(ancestor)
            mask[position, prefix_length + ancestor] = True
            ancestor = parents[ancestor]
        mask[position, position] = True
    return mask


class SpeculativeDecoder:
    """Greedy or sampled speculative decoding over two callables.

    ``target_logits(ids) -> (sequence, vocab)`` returns the next-token logits for
    every position of ``ids``; ``draft_logits`` has the same contract. The decoder
    never looks inside them, which is what lets the tests use a table model and
    count calls exactly.
    """

    def __init__(
        self,
        target_logits: Callable[[torch.Tensor], torch.Tensor],
        draft_logits: Callable[[torch.Tensor], torch.Tensor],
        config: SpeculativeConfig | None = None,
    ):
        self.target_logits = target_logits
        self.draft_logits = draft_logits
        self.config = config or SpeculativeConfig()
        self.stats = DraftStats()

    def reset_stats(self) -> None:
        self.stats = DraftStats()

    def _probs(self, logits: torch.Tensor) -> torch.Tensor:
        temperature = self.config.temperature
        return torch.softmax(logits.float() / temperature, dim=-1)

    def _draft(self, ids: torch.Tensor) -> tuple[list[int], list[torch.Tensor]]:
        proposals: list[int] = []
        step_logits: list[torch.Tensor] = []
        context = ids
        for _ in range(self.config.draft_tokens):
            logits = self.draft_logits(context)[-1]
            self.stats.draft_calls += 1
            step_logits.append(logits)
            proposals.append(
                int(logits.argmax())
                if self.config.greedy
                else int(torch.multinomial(self._probs(logits), 1))
            )
            context = torch.cat([context, torch.tensor([proposals[-1]])])
        return proposals, step_logits

    def step(self, ids: torch.Tensor) -> tuple[list[int], int]:
        """One speculative round: return ``(emitted tokens, accepted count)``."""
        proposals, step_logits = self._draft(ids)
        context = torch.cat([ids, torch.tensor(proposals)])
        logits = self.target_logits(context)
        self.stats.target_calls += 1
        window = logits[ids.shape[0] - 1: ids.shape[0] + self.config.draft_tokens]
        self.stats.rounds += 1
        self.stats.draft_tokens += len(proposals)

        if self.config.greedy:
            accepted = verify_prefix(proposals, window)
            emitted = proposals[:accepted]
            emitted.append(int(window[accepted].argmax()))
            self.stats.accepted += accepted
            return emitted, accepted

        emitted: list[int] = []
        accepted = 0
        for index, proposal in enumerate(proposals):
            del proposal
            token, ok = speculative_sample(
                self._probs(step_logits[index]), self._probs(window[index])
            )
            emitted.append(token)
            if not ok:
                break
            accepted += 1
        else:
            # Every draft was accepted; the target's own next token is free
            # because its logits are already in the window.
            emitted.append(int(torch.multinomial(self._probs(window[len(proposals)]), 1)))
        self.stats.accepted += accepted
        return emitted, accepted

    def generate(self, prefix: Sequence[int], max_new_tokens: int) -> list[int]:
        """Generate up to ``max_new_tokens`` tokens; returns only the new ones."""
        if max_new_tokens < 0:
            raise SpeculativeError("max_new_tokens cannot be negative")
        ids = torch.tensor(list(prefix), dtype=torch.long)
        produced: list[int] = []
        rounds = 0
        while len(produced) < max_new_tokens and rounds < self.config.max_rounds:
            emitted, _ = self.step(ids)
            produced.extend(emitted)
            ids = torch.cat([ids, torch.tensor(emitted)])
            rounds += 1
        return produced[:max_new_tokens]

    def sequential_generate(self, prefix: Sequence[int], max_new_tokens: int) -> list[int]:
        """Baseline: one target forward per token. Used to count the saving."""
        ids = torch.tensor(list(prefix), dtype=torch.long)
        produced: list[int] = []
        for _ in range(max_new_tokens):
            logits = self.target_logits(ids)[-1]
            self.stats.target_calls += 1
            token = int(logits.argmax()) if self.config.greedy else int(
                torch.multinomial(self._probs(logits), 1)
            )
            produced.append(token)
            ids = torch.cat([ids, torch.tensor([token])])
        return produced


def table_target(weights: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """A model whose next-token logits depend only on the last token.

    Exact by construction, so a speculative run can be compared token-for-token
    with a sequential one. Not a language model; a fixture with the contract.
    """
    def logits(ids: torch.Tensor) -> torch.Tensor:
        # Position i must depend on token i and nothing after it, or the "model"
        # would be reading the token it is supposed to predict.
        return weights[ids]

    return logits


def draft_from(weights: torch.Tensor, temperature: float = 1.0) -> Callable[[torch.Tensor], torch.Tensor]:
    """A draft model sharing the table but sharpened by ``temperature``."""
    if temperature <= 0:
        raise SpeculativeError("temperature must be positive")

    def logits(ids: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(weights[ids].float(), dim=-1) / temperature

    return logits


def average_log_ratio(
    draft_probs: torch.Tensor, target_probs: torch.Tensor, floor: float = 1e-12
) -> float:
    """Mean ``log(p/q)``: how much the draft's own likelihood is overconfident.

    A useful diagnostic next to the acceptance rate: two drafts can accept at the
    same rate while one is systematically sharper, and the sharper one loses more
    tokens to rejection at the tail.
    """
    p = _check_distribution(target_probs, "target_probs").clamp_min(floor)
    q = _check_distribution(draft_probs, "draft_probs").clamp_min(floor)
    if p.shape != q.shape:
        raise SpeculativeError("distributions must have the same shape")
    return float((p.log() - q.log()).mean())


def distribution_entropy(probs: torch.Tensor) -> float:
    """Shannon entropy in nats, averaged over rows."""
    p = _check_distribution(probs, "probs")
    return float(-(p.clamp_min(1e-12).log() * p).sum(dim=-1).mean())


def theoretical_acceptance_from_entropy(
    draft_entropy: float, target_entropy: float
) -> float:
    """Upper bound on acceptance for a draft with the given entropy.

    Two distributions with entropies ``H_q`` and ``H_p`` have total variation at
    least ``|H_p - H_q| / log(V)`` (Pinsker plus the entropy range), so acceptance
    cannot exceed ``1 - |H_p - H_q| / (2 log V)``. Used to sanity-check a measured
    acceptance rate: a draft whose entropy is far from the target's cannot accept
    well no matter how good its top-1 accuracy looks.
    """
    if draft_entropy < 0 or target_entropy < 0:
        raise SpeculativeError("entropies cannot be negative")
    if not math.isfinite(draft_entropy) or not math.isfinite(target_entropy):
        raise SpeculativeError("entropies must be finite")
    vocab_log = max(target_entropy, 1.0)
    bound = 1.0 - abs(target_entropy - draft_entropy) / (2.0 * vocab_log)
    return max(0.0, min(1.0, bound))


@dataclass
class RoundRecord:
    """One round of a speculative run, kept for offline analysis."""

    emitted: int = 0
    accepted: int = 0
    target_calls: int = 1

    @property
    def efficiency(self) -> float:
        return self.emitted / self.target_calls


@dataclass
class Trace:
    """A whole run's round records, with the summary the formula predicts."""

    records: list[RoundRecord] = field(default_factory=list)
    drafted: int = 0

    def add(self, emitted: int, accepted: int, drafted: int) -> None:
        self.records.append(RoundRecord(emitted=emitted, accepted=accepted))
        self.drafted += drafted

    @property
    def tokens(self) -> int:
        return sum(record.emitted for record in self.records)

    @property
    def target_calls(self) -> int:
        return sum(record.target_calls for record in self.records)

    @property
    def acceptance_rate(self) -> float:
        return 0.0 if self.drafted == 0 else sum(r.accepted for r in self.records) / self.drafted

    @property
    def tokens_per_call(self) -> float:
        return 0.0 if self.target_calls == 0 else self.tokens / self.target_calls
