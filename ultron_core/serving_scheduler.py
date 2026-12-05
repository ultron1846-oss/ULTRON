"""Continuous batching: admit a request the moment a slot frees, not at wave ends.

The obvious way to serve a model is wave batching: take the next ``batch_size``
requests, run them together until *all* of them finish, then start the next wave.
It is easy to implement and it wastes the machine, because a request that needs 8
tokens keeps a slot busy while it waits for a request that needs 300.

Continuous batching (Orca, Anyscale) schedules at *iteration* granularity: every
decode step, finished requests leave and waiting ones take their slots. The cost is
a scheduler and paged KV blocks (:mod:`ultron_core.paged_kv_cache`); the benefit is
the slot-time utilisation, which this module measures against wave batching on the
same request trace.

Two further facts are measured rather than asserted:

* **Admission is bounded by memory, not by the slot count.** A request needs blocks
  for its prompt plus its next token; a scheduler that admits on slots alone
  overcommits the cache and has to preempt. :class:`ContinuousBatcher` admits only
  when the block allocator can honour the request.
* **Preemption policy matters.** When the cache is full the choices are to stop
  admitting (head-of-line blocking) or to evict a running request and recompute it
  later. The recompute variant keeps the batch full at the cost of duplicated
  prefill, and the count of those is reported.

Everything here is deterministic: a request generates one token per step and the
workload is a list of (arrival, prompt length, output length). That makes the
measurements exact integers, so a test can assert a number instead of a trend.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

from .paged_kv_cache import PageConfig, PagedKVCache, block_count

__all__ = [
    "SchedulerError",
    "Request",
    "Session",
    "BatchPlan",
    "SchedulerStats",
    "ContinuousBatcher",
    "WaveBatcher",
    "skewed_workload",
    "uniform_workload",
    "utilisation_gain",
    "throughput_gain",
    "makespan",
]


class SchedulerError(ValueError):
    """A scheduling configuration or workload is invalid."""


@dataclass(frozen=True)
class Request:
    """One generation request: when it arrives and how much work it represents."""

    request_id: int
    prompt_tokens: int
    output_tokens: int
    arrival_step: int = 0

    def __post_init__(self) -> None:
        if self.request_id < 0:
            raise SchedulerError("request_id cannot be negative")
        if self.prompt_tokens < 0:
            raise SchedulerError("prompt_tokens cannot be negative")
        if self.output_tokens < 1:
            raise SchedulerError("a request must generate at least one token")
        if self.arrival_step < 0:
            raise SchedulerError("arrival_step cannot be negative")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


@dataclass
class Session:
    """A request that has been admitted, plus its cache and progress."""

    request: Request
    generated: int = 0
    prefill_tokens: int = 0
    preempted: int = 0
    admitted_at: int | None = None
    first_token_at: int | None = None
    finished_at: int | None = None
    reserved: int = 0

    @property
    def done(self) -> bool:
        return self.generated >= self.request.output_tokens

    @property
    def length(self) -> int:
        """Tokens currently occupying the cache: the prompt plus what is emitted."""
        return self.prefill_tokens + self.generated


@dataclass(frozen=True)
class BatchPlan:
    """What one step decided to do."""

    step: int
    running: tuple[int, ...]
    admitted: tuple[int, ...]
    finished: tuple[int, ...]
    preempted: tuple[int, ...]
    waiting: int

    @property
    def batch_size(self) -> int:
        return len(self.running)


@dataclass
class SchedulerStats:
    """Totals for a run, in the units that decide whether a server is efficient."""

    steps: int = 0
    generated: int = 0
    slot_steps: int = 0
    admissions: int = 0
    preemptions: int = 0
    recomputed_tokens: int = 0
    high_water_blocks: int = 0
    latencies: list[int] = field(default_factory=list)
    first_token_steps: list[int] = field(default_factory=list)

    @property
    def utilisation(self) -> float:
        """Fraction of slot-steps that produced a token."""
        return 0.0 if self.slot_steps == 0 else self.generated / self.slot_steps

    @property
    def mean_batch(self) -> float:
        return 0.0 if self.steps == 0 else self.generated / self.steps

    @property
    def mean_latency(self) -> float:
        return 0.0 if not self.latencies else sum(self.latencies) / len(self.latencies)

    @property
    def mean_first_token(self) -> float:
        return 0.0 if not self.first_token_steps else sum(self.first_token_steps) / len(self.first_token_steps)

    def as_dict(self) -> dict[str, float]:
        return {
            "steps": float(self.steps),
            "generated": float(self.generated),
            "utilisation": self.utilisation,
            "mean_batch": self.mean_batch,
            "mean_latency": self.mean_latency,
            "mean_first_token": self.mean_first_token,
            "preemptions": float(self.preemptions),
            "high_water_blocks": float(self.high_water_blocks),
        }


class ContinuousBatcher:
    """Iteration-level batching over a paged cache.

    ``slots`` is the maximum concurrent sequences, ``max_blocks`` the cache size.
    Admission requires both a free slot and enough blocks for the prompt plus the
    next token, so a run can never be asked to hold more than the cache.

    With ``preemption="none"`` admission instead reserves the *whole* generation, so
    the cache can never be exhausted mid-decode: concurrency drops, and preemption
    becomes impossible rather than rare.
    """

    def __init__(
        self,
        slots: int = 8,
        max_blocks: int = 512,
        page: PageConfig | None = None,
        preemption: str = "recompute",
    ):
        if slots <= 0:
            raise SchedulerError("slots must be positive")
        if max_blocks <= 0:
            raise SchedulerError("max_blocks must be positive")
        if preemption not in {"recompute", "none"}:
            raise SchedulerError("preemption must be 'recompute' or 'none'")
        self.slots = slots
        self.page = page or PageConfig(block_size=8, num_kv_heads=1, head_dim=2)
        self.preemption = preemption
        self.cache = PagedKVCache(self.page, max_blocks=max_blocks)
        self.sessions: dict[int, Session] = {}
        self.waiting: deque[Request] = deque()
        self.next_id = 0
        self.reserved_blocks = 0
        self.stats = SchedulerStats()

    # -- helpers ---------------------------------------------------------------

    def _blocks_needed(self, tokens: int) -> int:
        return block_count(tokens, self.page.block_size)

    def _blocks_available(self) -> int:
        report = self.cache.report()
        return self.cache.keys.shape[0] - report.blocks

    def _admit(self, request: Request, step: int) -> Session:
        sequence = self.next_id
        self.next_id += 1
        session = Session(request=request, admitted_at=step)
        self.cache.allocate(sequence)
        # The prompt enters the cache in one prefill; padded allocation is the
        # scheduler's job, and the cache refuses if there is no room.
        if self._blocks_needed(request.prompt_tokens) > self._blocks_available():
            self.cache.free(sequence)
            raise SchedulerError("admission admitted a request the cache cannot hold")
        session.prefill_tokens = request.prompt_tokens
        self.sessions[sequence] = session
        self.cache.append(
            sequence,
            _dummy_tokens(request.prompt_tokens, self.page),
            _dummy_tokens(request.prompt_tokens, self.page),
        )
        self.stats.admissions += 1
        return session

    def _evict(self, sequence: int) -> None:
        """Recompute preemption: free the blocks and requeue the request."""
        session = self.sessions.pop(sequence)
        self.cache.free(sequence)
        self.reserved_blocks -= session.reserved
        session.preempted += 1
        self.stats.preemptions += 1
        self.stats.recomputed_tokens += session.length
        # A preempted request restarts from its prompt with nothing generated.
        restarted = Request(
            request_id=session.request.request_id,
            prompt_tokens=session.request.prompt_tokens,
            output_tokens=session.request.output_tokens,
            arrival_step=0,
        )
        self.waiting.appendleft(restarted)

    # -- one step --------------------------------------------------------------

    def step(self, step: int) -> BatchPlan:
        admitted: list[int] = []
        for request in list(self.waiting):
            if len(self.sessions) >= self.slots:
                break
            # Conservative admission reserves the whole run, so decode can never
            # run out of blocks and therefore never has to preempt.
            reserve = self.preemption == "none"
            needed = self._blocks_needed(
                request.prompt_tokens + (request.output_tokens if reserve else 1)
            )
            headroom = self._blocks_available() - self.reserved_blocks
            if needed > headroom:
                if self.preemption == "recompute" and self.sessions:
                    victim = max(self.sessions)
                    self._evict(victim)
                    continue
                break
            self.waiting.remove(request)
            session = self._admit(request, step)
            if reserve:
                session.reserved = needed
                self.reserved_blocks += needed
            admitted.append(session.request.request_id)

        running = sorted(self.sessions)
        finished: list[int] = []
        for sequence in running:
            session = self.sessions[sequence]
            if session.first_token_at is None:
                session.first_token_at = step
                self.stats.first_token_steps.append(step - (session.admitted_at or step))
            # Grow the cache by one token; a new block is taken at the boundary.
            next_length = session.length + 1
            if self._blocks_needed(next_length) > self._blocks_needed(session.length):
                if self._blocks_available() < 1:
                    if self.preemption == "none":
                        # Unreachable by construction; loud rather than silently
                        # dropping a token.
                        raise SchedulerError("cache exhausted under conservative admission")
                    self._evict(sequence)
                    continue
            self.cache.append(
                sequence, _dummy_tokens(1, self.page), _dummy_tokens(1, self.page)
            )
            session.generated += 1
            self.stats.generated += 1
            if session.done:
                session.finished_at = step
                self.stats.latencies.append(step - (session.admitted_at or step) + 1)
                self.cache.free(sequence)
                self.reserved_blocks -= session.reserved
                finished.append(session.request.request_id)
                self.sessions.pop(sequence)

        self.stats.steps += 1
        self.stats.slot_steps += len(running)
        self.stats.high_water_blocks = max(self.stats.high_water_blocks, self.cache.report().blocks)
        return BatchPlan(
            step=step,
            running=tuple(sorted(self.sessions)),
            admitted=tuple(admitted),
            finished=tuple(finished),
            preempted=(),
            waiting=len(self.waiting),
        )

    # -- the whole trace -------------------------------------------------------

    def run(self, requests: list[tuple[int, Request]], max_steps: int = 10_000) -> SchedulerStats:
        """Schedule ``(arrival_step, request)`` pairs until everything is done."""
        pending = sorted(requests, key=lambda item: (item[0], item[1].request_id))
        index = 0
        for step in range(max_steps):
            while index < len(pending) and pending[index][0] <= step:
                self.waiting.append(pending[index][1])
                index += 1
            if not self.waiting and not self.sessions:
                if index >= len(pending):
                    break
                continue
            self.step(step)
        return self.stats


class WaveBatcher:
    """The baseline: fixed waves, each drained before the next starts.

    A slot is held for the longest request in its wave, whether or not that slot's
    request is still generating - which is exactly the waste continuous batching
    removes, and the reason this class exists in the module at all.
    """

    def __init__(self, slots: int = 8, block_size: int = 8):
        if slots <= 0:
            raise SchedulerError("slots must be positive")
        self.slots = slots
        self.block_size = block_size
        self.stats = SchedulerStats()

    def run(self, requests: list[tuple[int, Request]], max_steps: int = 10_000) -> SchedulerStats:
        pending = sorted(requests, key=lambda item: (item[0], item[1].request_id))
        index = 0
        step = 0
        while index < len(pending) and step < max_steps:
            step = max(step, pending[index][0])
            wave = [request for _, request in pending[index:index + self.slots]]
            index += len(wave)
            longest = max(request.output_tokens for request in wave)
            for offset in range(longest):
                self.stats.steps += 1
                # Every slot is held for the whole wave, even after its own
                # request produced its last token.
                self.stats.slot_steps += len(wave)
                self.stats.generated += sum(
                    1 for request in wave if request.output_tokens > offset
                )
                step += 1
            self.stats.latencies.extend([longest] * len(wave))
            self.stats.first_token_steps.extend([0] * len(wave))
            self.stats.admissions += len(wave)
            held = sum(
                block_count(request.prompt_tokens + request.output_tokens, self.block_size)
                for request in wave
            )
            self.stats.high_water_blocks = max(self.stats.high_water_blocks, held)
        return self.stats


def _dummy_tokens(count: int, page: PageConfig):
    """Zero-filled cache rows: the scheduler measures occupancy, not values."""
    return torch.zeros(count, page.num_kv_heads * page.head_dim)


def skewed_workload(size: int = 32, slots: int = 8) -> list[tuple[int, Request]]:
    """A realistic mix: most requests are short, a few are long.

    The long tail is what wave batching pays for: every short request that shares a
    wave with a long one keeps its slot until the long one finishes.
    """
    requests = []
    for index in range(size):
        length = 8 if index % 8 else 200
        requests.append((0, Request(request_id=index, prompt_tokens=16, output_tokens=length)))
    return requests


def uniform_workload(size: int = 32, length: int = 16) -> list[tuple[int, Request]]:
    """Every request the same length: wave batching is at its best here."""
    return [(0, Request(request_id=index, prompt_tokens=8, output_tokens=length)) for index in range(size)]


def utilisation_gain(continuous: SchedulerStats, wave: SchedulerStats) -> float:
    """How many times more slot-efficient continuous batching was."""
    if wave.utilisation <= 0:
        raise SchedulerError("the wave baseline produced nothing")
    return continuous.utilisation / wave.utilisation


def throughput_gain(continuous: SchedulerStats, wave: SchedulerStats) -> float:
    """How many times more tokens per step continuous batching produced.

    The honest headline number: both schedulers hold the same slots, so the ratio
    of tokens per step is the ratio of useful work.
    """
    if wave.mean_batch <= 0:
        raise SchedulerError("the wave baseline produced nothing")
    return continuous.mean_batch / wave.mean_batch


def makespan(requests: list[tuple[int, Request]], slots: int, continuous: bool = True) -> int:
    """Steps from start to last finish, for a quick comparison."""
    if continuous:
        batch = ContinuousBatcher(slots=slots)
        return batch.run(list(requests)).steps
    wave = WaveBatcher(slots=slots)
    return wave.run(list(requests)).steps
