"""Real-model serving stack: continuous batching, prefix KV cache, and learned reranker.

:mod:`ultron_core.serving_scheduler` measures occupancy on zero-filled dummy tensors.
This module wires the serving loop to a real :class:`~ultron_core.lm.UltronLM`:

* :class:`PrefixCacheStore` — bounded LRU cache of prefilled KV caches (float32 or int8
  :class:`~ultron_core.kv_quant.QuantizedKVCache`), handing callers independent copies.
* :class:`ContinuousBatchServer` — iteration-level scheduler that admits waiting requests
  the moment a slot frees, batches active decode slots that share a KV position, and
  measures live cache bytes, slot utilisation, TTFT, and p50/p95 latency.
* :func:`batch_all_serve` and :func:`wave_serve` — real-model baselines on the exact same
  :class:`ServeRequest` workload so latency and throughput deltas are apples-to-apples.
* :class:`CandidateReranker` and :func:`candidate_features` — deterministic L2-regularised
  logistic reranker trained on disjoint candidate groups (log-probabilities, sibling vote
  fraction, format indicators), refusing single-class fits rather than inventing weights.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from .arithmetic_tasks import final_integer
from .lm import UltronLM
from .sft import normalise_answer

__all__ = [
    "FEATURE_NAMES",
    "ServingError",
    "ServeRequest",
    "ServeResult",
    "PrefixCacheStore",
    "ContinuousBatchServer",
    "CandidateReranker",
    "batch_all_serve",
    "wave_serve",
    "percentile",
    "latency_summary",
    "candidate_features",
]

_INT_RE = re.compile(r"^-?\d+$")

#: Ordered feature schema produced by :func:`candidate_features`.
FEATURE_NAMES: tuple[str, ...] = (
    "mean_logprob",
    "sum_logprob",
    "min_logprob",
    "logprob_margin",
    "vote_fraction",
    "is_greedy",
    "eos_closed",
    "is_integer",
    "length_ratio",
)


class ServingError(ValueError):
    """A serving request, cache configuration, or reranker input is invalid."""


@dataclass(frozen=True)
class ServeRequest:
    """One generation request submitted to a serving policy."""

    request_id: int
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    prefix_ids: tuple[int, ...] = ()
    arrival_step: int = 0
    eos_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.request_id < 0:
            raise ServingError("request_id cannot be negative")
        if not self.prompt_ids:
            raise ServingError("prompt_ids cannot be empty")
        if self.max_new_tokens < 0:
            raise ServingError("max_new_tokens cannot be negative")
        if self.arrival_step < 0:
            raise ServingError("arrival_step cannot be negative")

    @property
    def full_prompt(self) -> list[int]:
        return list(self.prefix_ids) + list(self.prompt_ids)


@dataclass(frozen=True)
class ServeResult:
    """One completed request with tokens and measured timings."""

    request_id: int
    output_tokens: tuple[int, ...]
    prompt_tokens: int
    prefix_tokens: int
    prefix_hit: bool
    ttft_ms: float
    latency_ms: float
    admitted_step: int
    finished_step: int


def _cache_list_bytes(caches: Sequence[Any]) -> int:
    return sum(int(cache.nbytes()) for cache in caches)


def _validate_requests(model: UltronLM, requests: Sequence[ServeRequest]) -> list[ServeRequest]:
    if not requests:
        raise ServingError("requests cannot be empty")
    ordered = list(requests)
    seen: set[int] = set()
    context = model.config.context
    for req in ordered:
        if req.request_id in seen:
            raise ServingError(f"duplicate request_id {req.request_id}")
        seen.add(req.request_id)
        total = len(req.prefix_ids) + len(req.prompt_ids) + req.max_new_tokens
        if total > context:
            raise ServingError(
                f"request {req.request_id} needs {total} tokens, exceeding context {context}"
            )
    return ordered


class PrefixCacheStore:
    """Bounded LRU store of prefilled prefix KV caches (float32 or int8)."""

    def __init__(self, max_entries: int = 16, *, quantized: bool = False) -> None:
        if max_entries < 1:
            raise ServingError("max_entries must be at least 1")
        self.max_entries = max_entries
        self.quantized = bool(quantized)
        self._entries: OrderedDict[tuple[int, ...], list[Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def lookup_copy(self, model: UltronLM, prefix_ids: Sequence[int]) -> tuple[list[Any], bool]:
        """Return ``(independent_cache_copy, cache_hit)`` for ``prefix_ids``."""
        key = tuple(int(tok) for tok in prefix_ids)
        if not key:
            raise ServingError("prefix_ids cannot be empty")
        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            return model.copy_caches(cached), True
        self.misses += 1
        fresh = model.prefill(list(key), quantized_cache=self.quantized)
        if len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
            self.evictions += 1
        self._entries[key] = fresh
        return model.copy_caches(fresh), False

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def bytes_stored(self) -> int:
        return sum(_cache_list_bytes(caches) for caches in self._entries.values())

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile for ``q`` in ``[0, 100]``."""
    if not values:
        raise ServingError("cannot compute percentile of empty sequence")
    if not 0.0 <= q <= 100.0 or math.isnan(q):
        raise ServingError(f"percentile q must be in [0, 100], got {q!r}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (q / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def latency_summary(
    results: Sequence[ServeResult],
    elapsed_seconds: float,
    *,
    peak_cache_bytes: int = 0,
    slot_steps: int = 0,
) -> dict[str, float | int]:
    """Aggregate throughput, TTFT, tail latency, memory, and slot utilisation."""
    if not results:
        raise ServingError("results cannot be empty")
    if elapsed_seconds < 0:
        raise ServingError("elapsed_seconds cannot be negative")
    safe_elapsed = max(elapsed_seconds, 1e-9)
    latencies = [r.latency_ms for r in results]
    ttfts = [r.ttft_ms for r in results]
    prompt_tokens = sum(r.prefix_tokens + r.prompt_tokens for r in results)
    generated_tokens = sum(len(r.output_tokens) for r in results)
    total_tokens = prompt_tokens + generated_tokens
    utilisation = generated_tokens / slot_steps if slot_steps > 0 else 0.0
    return {
        "requests": len(results),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "total_tokens": total_tokens,
        "elapsed_seconds": round(elapsed_seconds, 4),
        "tokens_per_second": round(generated_tokens / safe_elapsed, 2),
        "total_tokens_per_second": round(total_tokens / safe_elapsed, 2),
        "requests_per_second": round(len(results) / safe_elapsed, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50.0), 3),
        "ttft_p95_ms": round(percentile(ttfts, 95.0), 3),
        "ttft_mean_ms": round(sum(ttfts) / len(ttfts), 3),
        "latency_p50_ms": round(percentile(latencies, 50.0), 3),
        "latency_p95_ms": round(percentile(latencies, 95.0), 3),
        "latency_mean_ms": round(sum(latencies) / len(latencies), 3),
        "latency_max_ms": round(max(latencies), 3),
        "peak_cache_bytes": int(peak_cache_bytes),
        "slot_steps": int(slot_steps),
        "slot_utilisation": round(utilisation, 6),
    }


@dataclass
class _ActiveSlot:
    request: ServeRequest
    caches: list[Any]
    prefix_hit: bool
    admitted_step: int
    enqueue_time: float
    ttft_ms: float = 0.0
    last_token: int = 0
    output: list[int] = field(default_factory=list)


def _stack_caches(slots: Sequence[_ActiveSlot], length: int, quantized: bool) -> list[Any]:
    """Pack single-row caches of identical ``length`` into a ``[B, H, L+1, D]`` batch."""
    batch = len(slots)
    layers = len(slots[0].caches)
    stacked: list[Any] = []
    for layer in range(layers):
        sample = slots[0].caches[layer]
        if quantized:
            batched = type(sample)(
                batch_size=batch,
                num_kv_heads=sample.num_kv_heads,
                max_sequence_length=length + 1,
                head_dim=sample.head_dim,
                levels=sample.levels,
                device=sample.keys.device,
            )
            for row, slot in enumerate(slots):
                src = slot.caches[layer]
                batched.keys[row, :, :length] = src.keys[0, :, :length]
                batched.values[row, :, :length] = src.values[0, :, :length]
                batched.key_scales[row, :, :length] = src.key_scales[0, :, :length]
                batched.value_scales[row, :, :length] = src.value_scales[0, :, :length]
        else:
            batched = type(sample)(
                batch_size=batch,
                num_kv_heads=sample.num_kv_heads,
                max_sequence_length=length + 1,
                head_dim=sample.head_dim,
                dtype=sample.dtype,
                device=sample.keys.device,
            )
            for row, slot in enumerate(slots):
                src = slot.caches[layer]
                batched.keys[row, :, :length] = src.keys[0, :, :length]
                batched.values[row, :, :length] = src.values[0, :, :length]
        batched.length = length
        stacked.append(batched)
    return stacked


def _scatter_last_position(
    slots: Sequence[_ActiveSlot], batched: Sequence[Any], position: int, quantized: bool
) -> None:
    """Write the single newly appended KV position back into each slot's own cache."""
    nxt = position + 1
    for layer, src in enumerate(batched):
        for row, slot in enumerate(slots):
            dst = slot.caches[layer]
            dst.keys[0, :, position:nxt] = src.keys[row, :, position:nxt]
            dst.values[0, :, position:nxt] = src.values[row, :, position:nxt]
            if quantized:
                dst.key_scales[0, :, position:nxt] = src.key_scales[row, :, position:nxt]
                dst.value_scales[0, :, position:nxt] = src.value_scales[row, :, position:nxt]
            dst.length = nxt


def _expand_prefix_caches(prefix_caches: Sequence[Any], batch: int, total_len: int,
                          quantized: bool) -> list[Any]:
    """Broadcast a single-row prefix cache to ``[batch, H, total_len, D]`` for batched suffix prefill."""
    plen = prefix_caches[0].length
    expanded: list[Any] = []
    for src in prefix_caches:
        if quantized:
            dst = type(src)(
                batch_size=batch,
                num_kv_heads=src.num_kv_heads,
                max_sequence_length=total_len,
                head_dim=src.head_dim,
                levels=src.levels,
                device=src.keys.device,
            )
            dst.keys[:, :, :plen] = src.keys[:, :, :plen]
            dst.values[:, :, :plen] = src.values[:, :, :plen]
            dst.key_scales[:, :, :plen] = src.key_scales[:, :, :plen]
            dst.value_scales[:, :, :plen] = src.value_scales[:, :, :plen]
        else:
            dst = type(src)(
                batch_size=batch,
                num_kv_heads=src.num_kv_heads,
                max_sequence_length=total_len,
                head_dim=src.head_dim,
                dtype=src.dtype,
                device=src.keys.device,
            )
            dst.keys[:, :, :plen] = src.keys[:, :, :plen]
            dst.values[:, :, :plen] = src.values[:, :, :plen]
        dst.length = plen
        expanded.append(dst)
    return expanded


def _split_batched_caches(
    model: UltronLM, batched: Sequence[Any], batch: int, length: int, quantized: bool
) -> list[list[Any]]:
    """Extract independent single-row caches sized to ``model.config.context``."""
    per_row: list[list[Any]] = [
        model.stack.new_caches(
            batch_size=1, max_sequence_length=model.config.context, quantized=quantized
        )
        for _ in range(batch)
    ]
    for layer, src in enumerate(batched):
        for row in range(batch):
            dst = per_row[row][layer]
            dst.keys[0, :, :length] = src.keys[row, :, :length]
            dst.values[0, :, :length] = src.values[row, :, :length]
            if quantized:
                dst.key_scales[0, :, :length] = src.key_scales[row, :, :length]
                dst.value_scales[0, :, :length] = src.value_scales[row, :, :length]
            dst.length = length
    return per_row


class ContinuousBatchServer:
    """Iteration-level continuous batching engine backed by a real :class:`UltronLM`."""

    def __init__(
        self,
        model: UltronLM,
        *,
        max_batch_size: int = 8,
        prefix_cache: PrefixCacheStore | None = None,
        quantized_cache: bool = False,
    ) -> None:
        if max_batch_size < 1:
            raise ServingError("max_batch_size must be at least 1")
        if prefix_cache is not None and prefix_cache.quantized != bool(quantized_cache):
            raise ServingError(
                "prefix_cache.quantized must match ContinuousBatchServer.quantized_cache"
            )
        self.model = model
        self.max_batch_size = max_batch_size
        self.prefix_cache = prefix_cache
        self.quantized_cache = bool(quantized_cache)

    def _prefill_slot(
        self, req: ServeRequest, step: int, enqueue_time: float
    ) -> tuple[_ActiveSlot, int | None]:
        use_cache = self.prefix_cache is not None and bool(req.prefix_ids)
        prefix_hit = False
        if use_cache:
            caches, prefix_hit = self.prefix_cache.lookup_copy(self.model, req.prefix_ids)
            offset = len(req.prefix_ids)
            ids = torch.as_tensor([list(req.prompt_ids)], dtype=torch.long)
            positions = torch.arange(offset, offset + len(req.prompt_ids))
        else:
            full = req.full_prompt
            caches = self.model.stack.new_caches(
                batch_size=1,
                max_sequence_length=self.model.config.context,
                quantized=self.quantized_cache,
            )
            ids = torch.as_tensor([full], dtype=torch.long)
            positions = torch.arange(len(full))
        logits, _ = self.model.forward(ids, caches=caches, positions=positions)
        slot = _ActiveSlot(
            request=req,
            caches=caches,
            prefix_hit=prefix_hit,
            admitted_step=step,
            enqueue_time=enqueue_time,
        )
        if req.max_new_tokens == 0:
            return slot, None
        token = int(logits[0, -1, :].float().argmax())
        return slot, token

    def _prefill_group(
        self,
        items: Sequence[tuple[ServeRequest, float]],
        step: int,
        use_cache: bool,
    ) -> list[tuple[_ActiveSlot, int | None]]:
        """Prefill one length-matched admission group in a single batched forward."""
        if len(items) == 1:
            req, enq = items[0]
            return [self._prefill_slot(req, step, enq)]
        batch = len(items)
        first_req = items[0][0]
        if use_cache:
            if self.prefix_cache is None:
                raise ServingError("prefix cache requested without a PrefixCacheStore")
            prefix = first_req.prefix_ids
            offset = len(prefix)
            suffix_len = len(first_req.prompt_ids)
            total_len = offset + suffix_len
            hits: list[bool] = []
            proto_caches = None
            for _ in items:
                c, hit = self.prefix_cache.lookup_copy(self.model, prefix)
                hits.append(hit)
                if proto_caches is None:
                    proto_caches = c
            batched = _expand_prefix_caches(proto_caches, batch, total_len, self.quantized_cache)
            ids = torch.as_tensor([list(r.prompt_ids) for r, _ in items], dtype=torch.long)
            positions = torch.arange(offset, total_len)
        else:
            hits = [False] * batch
            fulls = [r.full_prompt for r, _ in items]
            total_len = len(fulls[0])
            batched = self.model.stack.new_caches(
                batch_size=batch,
                max_sequence_length=total_len,
                quantized=self.quantized_cache,
            )
            ids = torch.as_tensor(fulls, dtype=torch.long)
            positions = torch.arange(total_len)

        logits, _ = self.model.forward(ids, caches=batched, positions=positions)
        next_tokens = [int(t) for t in logits[:, -1, :].float().argmax(dim=-1)]
        row_caches = _split_batched_caches(self.model, batched, batch, total_len, self.quantized_cache)
        out: list[tuple[_ActiveSlot, int | None]] = []
        for (req, enq), caches, hit, tok in zip(items, row_caches, hits, next_tokens):
            slot = _ActiveSlot(
                request=req,
                caches=caches,
                prefix_hit=hit,
                admitted_step=step,
                enqueue_time=enq,
            )
            out.append((slot, None if req.max_new_tokens == 0 else tok))
        return out

    @torch.no_grad()
    def serve(
        self, requests: Sequence[ServeRequest]
    ) -> tuple[list[ServeResult], dict[str, float | int]]:
        """Run greedy continuous batching until every request finishes."""
        ordered = _validate_requests(self.model, requests)
        pending = sorted(ordered, key=lambda r: (r.arrival_step, r.request_id))
        pending_index = 0
        waiting: deque[tuple[ServeRequest, float]] = deque()
        active: list[_ActiveSlot] = []
        completed: list[ServeResult] = []

        hits_start = self.prefix_cache.hits if self.prefix_cache else 0
        misses_start = self.prefix_cache.misses if self.prefix_cache else 0
        evictions_start = self.prefix_cache.evictions if self.prefix_cache else 0

        self.model.eval()
        started = time.perf_counter()
        step = 0
        slot_steps = 0
        peak_cache_bytes = self.prefix_cache.bytes_stored() if self.prefix_cache else 0
        batched_prefill_calls = 0
        single_prefill_calls = 0
        batched_decode_calls = 0
        single_decode_calls = 0

        def finish(slot: _ActiveSlot, now: float, step_num: int) -> None:
            completed.append(
                ServeResult(
                    request_id=slot.request.request_id,
                    output_tokens=tuple(slot.output),
                    prompt_tokens=len(slot.request.prompt_ids),
                    prefix_tokens=len(slot.request.prefix_ids),
                    prefix_hit=slot.prefix_hit,
                    ttft_ms=slot.ttft_ms,
                    latency_ms=(now - slot.enqueue_time) * 1000.0,
                    admitted_step=slot.admitted_step,
                    finished_step=step_num,
                )
            )

        while pending_index < len(pending) or waiting or active:
            now_step = time.perf_counter()
            if not waiting and not active and pending_index < len(pending):
                step = max(step, pending[pending_index].arrival_step)
            while pending_index < len(pending) and pending[pending_index].arrival_step <= step:
                req = pending[pending_index]
                # Requests arriving at step 0 share server start so latency matches batch_all.
                enq = started if req.arrival_step == 0 else now_step
                waiting.append((req, enq))
                pending_index += 1

            continuing = list(active)
            newly_active: list[_ActiveSlot] = []

            # 1. Admit waiting requests into free slots, batching prefills of equal shape.
            to_admit: list[tuple[ServeRequest, float]] = []
            while waiting and len(continuing) + len(to_admit) < self.max_batch_size:
                to_admit.append(waiting.popleft())

            if to_admit:
                prefill_groups: dict[tuple[bool, tuple[int, ...], int], list[tuple[ServeRequest, float]]] = {}
                for item in to_admit:
                    req = item[0]
                    use_cache = self.prefix_cache is not None and bool(req.prefix_ids)
                    key = (
                        use_cache,
                        req.prefix_ids if use_cache else (),
                        len(req.prompt_ids) if use_cache else len(req.prefix_ids) + len(req.prompt_ids),
                    )
                    prefill_groups.setdefault(key, []).append(item)

                admitted_slots: list[tuple[_ActiveSlot, int | None]] = []
                for (use_cache, _, _), group in prefill_groups.items():
                    if len(group) == 1:
                        single_prefill_calls += 1
                    else:
                        batched_prefill_calls += 1
                    admitted_slots.extend(self._prefill_group(group, step, use_cache))

                now = time.perf_counter()
                live_bytes = (
                    sum(_cache_list_bytes(s.caches) for s in continuing)
                    + sum(_cache_list_bytes(s.caches) for s, _ in admitted_slots)
                    + (self.prefix_cache.bytes_stored() if self.prefix_cache else 0)
                )
                if live_bytes > peak_cache_bytes:
                    peak_cache_bytes = live_bytes

                for slot, first_tok in admitted_slots:
                    req = slot.request
                    slot.ttft_ms = (now - slot.enqueue_time) * 1000.0
                    if first_tok is None:
                        finish(slot, now, step)
                        continue
                    slot.output.append(first_tok)
                    slot.last_token = first_tok
                    slot_steps += 1
                    done = len(slot.output) >= req.max_new_tokens or (
                        req.eos_token_id is not None and first_tok == req.eos_token_id
                    )
                    if done:
                        finish(slot, now, step)
                    else:
                        newly_active.append(slot)

            # 2. Step already-active slots by one token, batching those at equal KV length.
            still_running: list[_ActiveSlot] = []
            by_length: dict[int, list[_ActiveSlot]] = {}
            for slot in continuing:
                by_length.setdefault(slot.caches[0].length, []).append(slot)
            for length, group in by_length.items():
                slot_steps += len(group)
                if len(group) == 1:
                    single_decode_calls += 1
                    slot = group[0]
                    step_in = torch.tensor([[slot.last_token]], dtype=torch.long)
                    logits, _ = self.model.forward(
                        step_in, caches=slot.caches, positions=torch.tensor([length])
                    )
                    next_tokens = [int(logits[0, -1, :].float().argmax())]
                else:
                    batched_decode_calls += 1
                    batched = _stack_caches(group, length, self.quantized_cache)
                    step_in = torch.tensor([[s.last_token] for s in group], dtype=torch.long)
                    logits, _ = self.model.forward(
                        step_in, caches=batched, positions=torch.tensor([length])
                    )
                    _scatter_last_position(group, batched, length, self.quantized_cache)
                    next_tokens = [int(t) for t in logits[:, -1, :].float().argmax(dim=-1)]

                now = time.perf_counter()
                live_bytes = (
                    sum(_cache_list_bytes(s.caches) for s in continuing)
                    + sum(_cache_list_bytes(s.caches) for s in newly_active)
                    + (self.prefix_cache.bytes_stored() if self.prefix_cache else 0)
                )
                if live_bytes > peak_cache_bytes:
                    peak_cache_bytes = live_bytes

                for slot, tok in zip(group, next_tokens):
                    slot.output.append(tok)
                    slot.last_token = tok
                    req = slot.request
                    done = len(slot.output) >= req.max_new_tokens or (
                        req.eos_token_id is not None and tok == req.eos_token_id
                    )
                    if done:
                        finish(slot, now, step)
                    else:
                        still_running.append(slot)

            active = still_running + newly_active
            step += 1

        elapsed = time.perf_counter() - started
        completed.sort(key=lambda r: r.request_id)
        summary = latency_summary(
            completed, elapsed, peak_cache_bytes=peak_cache_bytes, slot_steps=slot_steps
        )
        hits = (self.prefix_cache.hits - hits_start) if self.prefix_cache else 0
        misses = (self.prefix_cache.misses - misses_start) if self.prefix_cache else 0
        evictions = (self.prefix_cache.evictions - evictions_start) if self.prefix_cache else 0
        lookups = hits + misses
        summary.update({
            "steps": step,
            "max_batch_size": self.max_batch_size,
            "quantized_cache": int(self.quantized_cache),
            "prefix_hits": hits,
            "prefix_misses": misses,
            "prefix_evictions": evictions,
            "prefix_hit_rate": round(hits / lookups, 6) if lookups else 0.0,
            "prefix_cached_bytes": self.prefix_cache.bytes_stored() if self.prefix_cache else 0,
            "batched_prefill_calls": batched_prefill_calls,
            "single_prefill_calls": single_prefill_calls,
            "batched_decode_calls": batched_decode_calls,
            "single_decode_calls": single_decode_calls,
        })
        return completed, summary


def _trim_eos(tokens: Sequence[int], limit: int, eos_token_id: int | None) -> tuple[int, ...]:
    trimmed = list(tokens[:limit])
    if eos_token_id is not None and eos_token_id in trimmed:
        trimmed = trimmed[:trimmed.index(eos_token_id) + 1]
    return tuple(trimmed)


def _bucket_cache_bytes(model: UltronLM, batch: int, seq_len: int) -> int:
    head_dim = model.config.hidden_size // model.config.num_heads
    return 2 * model.config.num_layers * batch * model.config.num_kv_heads * seq_len * head_dim * 4


@torch.no_grad()
def batch_all_serve(
    model: UltronLM, requests: Sequence[ServeRequest]
) -> tuple[list[ServeResult], dict[str, float | int]]:
    """Baseline: group all requests by ``(max_new_tokens, eos_token_id)`` via ``generate_batch``."""
    ordered = _validate_requests(model, requests)
    model.eval()
    started = time.perf_counter()
    results: list[ServeResult] = []
    peak_cache_bytes = 0
    slot_steps = 0

    groups: dict[tuple[int, int | None], list[ServeRequest]] = {}
    for req in sorted(ordered, key=lambda r: (r.arrival_step, r.request_id)):
        groups.setdefault((req.max_new_tokens, req.eos_token_id), []).append(req)

    for (budget, eos_id), group in groups.items():
        prompts = [req.full_prompt for req in group]
        outputs = model.generate_batch(prompts, max_new_tokens=budget, eos_token_id=eos_id)
        done_ms = (time.perf_counter() - started) * 1000.0

        by_len: dict[int, list[int]] = {}
        for idx, prompt in enumerate(prompts):
            by_len.setdefault(len(prompt), []).append(idx)
        for plen, idxs in by_len.items():
            longest = max((len(outputs[i]) for i in idxs), default=0)
            slot_steps += len(idxs) * longest
            peak_cache_bytes = max(peak_cache_bytes, _bucket_cache_bytes(model, len(idxs), plen + longest))

        for req, out in zip(group, outputs):
            toks = tuple(out)
            results.append(
                ServeResult(
                    request_id=req.request_id,
                    output_tokens=toks,
                    prompt_tokens=len(req.prompt_ids),
                    prefix_tokens=len(req.prefix_ids),
                    prefix_hit=False,
                    ttft_ms=done_ms,
                    latency_ms=done_ms,
                    admitted_step=0,
                    finished_step=max(0, len(toks) - 1),
                )
            )

    elapsed = time.perf_counter() - started
    results.sort(key=lambda r: r.request_id)
    summary = latency_summary(
        results, elapsed, peak_cache_bytes=peak_cache_bytes, slot_steps=slot_steps
    )
    return results, summary


@torch.no_grad()
def wave_serve(
    model: UltronLM, requests: Sequence[ServeRequest], *, max_batch_size: int = 8
) -> tuple[list[ServeResult], dict[str, float | int]]:
    """Baseline: static fixed-size waves where every slot waits for the longest request."""
    if max_batch_size < 1:
        raise ServingError("max_batch_size must be at least 1")
    ordered = _validate_requests(model, requests)
    pending = sorted(ordered, key=lambda r: (r.arrival_step, r.request_id))
    model.eval()
    started = time.perf_counter()
    results: list[ServeResult] = []
    peak_cache_bytes = 0
    slot_steps = 0
    step_cursor = 0

    for start in range(0, len(pending), max_batch_size):
        wave = pending[start:start + max_batch_size]
        step_cursor = max(step_cursor, wave[0].arrival_step)
        wave_budget = max(req.max_new_tokens for req in wave)

        # Sub-bucket by usable budget against model context so mixed waves never overflow.
        produced: dict[int, tuple[int, ...]] = {}
        by_budget: dict[int, list[ServeRequest]] = {}
        for req in wave:
            full_len = len(req.prefix_ids) + len(req.prompt_ids)
            usable = min(wave_budget, model.config.context - full_len)
            by_budget.setdefault(usable, []).append(req)

        wave_cache_bytes = 0
        for usable, sub in by_budget.items():
            prompts = [req.full_prompt for req in sub]
            # Run without shared eos if requests disagree on eos_token_id, then trim per row.
            eos_set = {req.eos_token_id for req in sub}
            shared_eos = next(iter(eos_set)) if len(eos_set) == 1 else None
            raw = model.generate_batch(prompts, max_new_tokens=usable, eos_token_id=shared_eos)
            for req, prompt, out in zip(sub, prompts, raw):
                toks = _trim_eos(out, req.max_new_tokens, req.eos_token_id)
                produced[req.request_id] = toks
                wave_cache_bytes += _bucket_cache_bytes(model, 1, len(prompt) + usable)

        peak_cache_bytes = max(peak_cache_bytes, wave_cache_bytes)
        longest = max((len(produced[req.request_id]) for req in wave), default=0)
        slot_steps += len(wave) * longest
        done_ms = (time.perf_counter() - started) * 1000.0
        finish_step = step_cursor + max(0, longest - 1)
        for req in wave:
            results.append(
                ServeResult(
                    request_id=req.request_id,
                    output_tokens=produced[req.request_id],
                    prompt_tokens=len(req.prompt_ids),
                    prefix_tokens=len(req.prefix_ids),
                    prefix_hit=False,
                    ttft_ms=done_ms,
                    latency_ms=done_ms,
                    admitted_step=step_cursor,
                    finished_step=finish_step,
                )
            )
        step_cursor += max(1, longest)

    elapsed = time.perf_counter() - started
    results.sort(key=lambda r: r.request_id)
    summary = latency_summary(
        results, elapsed, peak_cache_bytes=peak_cache_bytes, slot_steps=slot_steps
    )
    summary["max_batch_size"] = max_batch_size
    summary["steps"] = step_cursor
    return results, summary


def _canonical_vote_key(text: str) -> str:
    extracted = final_integer(text)
    if extracted:
        return normalise_answer(extracted)
    return normalise_answer(text)


def candidate_features(
    texts: Sequence[str],
    token_ids: Sequence[Sequence[int]],
    token_logprobs: Sequence[Sequence[float]],
    *,
    eos_token_id: int | None = None,
    greedy_index: int | None = 0,
    empty_logprob: float = -10.0,
) -> list[list[float]]:
    """Build one numeric feature vector per sampled candidate in a question group."""
    count = len(texts)
    if count == 0:
        raise ServingError("candidate group cannot be empty")
    if len(token_ids) != count or len(token_logprobs) != count:
        raise ServingError("texts, token_ids, and token_logprobs must have the same length")

    keys = [_canonical_vote_key(t) for t in texts]
    votes = Counter(keys)
    mean_lps: list[float] = []
    sum_lps: list[float] = []
    min_lps: list[float] = []
    lengths: list[int] = []
    for ids, lps in zip(token_ids, token_logprobs):
        if len(ids) != len(lps):
            raise ServingError("token_ids and token_logprobs length mismatch")
        lengths.append(len(ids))
        if not lps:
            mean_lps.append(empty_logprob)
            sum_lps.append(empty_logprob)
            min_lps.append(empty_logprob)
        else:
            vals = [float(x) for x in lps]
            total = sum(vals)
            mean_lps.append(total / len(vals))
            sum_lps.append(total)
            min_lps.append(min(vals))

    best_mean_lp = max(mean_lps)
    mean_len = sum(lengths) / count if sum(lengths) > 0 else 1.0
    greedy_key = keys[greedy_index] if (greedy_index is not None and 0 <= greedy_index < count) else None

    rows: list[list[float]] = []
    for idx in range(count):
        ids = token_ids[idx]
        eos_closed = 1.0 if (eos_token_id is not None and ids and ids[-1] == eos_token_id) else 0.0
        stripped = normalise_answer(texts[idx])
        is_int = 1.0 if _INT_RE.match(stripped) else 0.0
        is_greedy = 1.0 if (greedy_key is not None and keys[idx] == greedy_key) else 0.0
        rows.append([
            mean_lps[idx],
            sum_lps[idx],
            min_lps[idx],
            mean_lps[idx] - best_mean_lp,
            votes[keys[idx]] / count,
            is_greedy,
            eos_closed,
            is_int,
            lengths[idx] / mean_len,
        ])
    return rows


@dataclass(frozen=True)
class CandidateReranker:
    """Deterministic L2-regularised logistic scorer over :data:`FEATURE_NAMES`."""

    weights: tuple[float, ...]
    bias: float
    means: tuple[float, ...]
    stds: tuple[float, ...]
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __post_init__(self) -> None:
        dim = len(self.feature_names)
        if not (len(self.weights) == len(self.means) == len(self.stds) == dim):
            raise ServingError(f"expected {dim} features for weights, means, and stds")
        if any(s <= 0.0 or not math.isfinite(s) for s in self.stds):
            raise ServingError("stds must be positive and finite")
        if not math.isfinite(self.bias) or any(not math.isfinite(w) for w in self.weights):
            raise ServingError("weights and bias must be finite")

    @classmethod
    def fit(
        cls,
        feature_rows: Sequence[Sequence[float]],
        labels: Sequence[int],
        *,
        steps: int = 300,
        lr: float = 0.15,
        l2: float = 1e-2,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
    ) -> "CandidateReranker":
        """Fit by deterministic full-batch gradient descent on binary cross-entropy.

        Requires both positive and negative labels: a saturated split with only correct
        answers cannot teach a reranker what a mistake looks like.
        """
        if not feature_rows:
            raise ServingError("feature_rows cannot be empty")
        if len(feature_rows) != len(labels):
            raise ServingError("feature_rows and labels must have equal length")
        if steps < 1 or lr <= 0.0 or l2 < 0.0:
            raise ServingError("invalid optimisation hyperparameters")
        dim = len(feature_names)
        for row in feature_rows:
            if len(row) != dim:
                raise ServingError(f"expected {dim} features per row, got {len(row)}")
        checked_labels: list[float] = []
        for label in labels:
            if isinstance(label, bool) or label not in (0, 1):
                raise ServingError(f"labels must be 0 or 1, got {label!r}")
            checked_labels.append(float(label))
        unique = set(checked_labels)
        if unique != {0.0, 1.0}:
            kind = "only positives" if unique == {1.0} else "only negatives"
            raise ServingError(f"reranker fit requires both classes; received {kind}")

        x = torch.tensor(feature_rows, dtype=torch.float64)
        y = torch.tensor(checked_labels, dtype=torch.float64)
        mean = x.mean(dim=0)
        std = x.std(dim=0, unbiased=False)
        safe_std = torch.where(std > 1e-8, std, torch.ones_like(std))
        xn = (x - mean) / safe_std

        w = torch.zeros(dim, dtype=torch.float64)
        p0 = float(y.mean().clamp(1e-6, 1.0 - 1e-6))
        b = math.log(p0 / (1.0 - p0))
        n = float(len(checked_labels))
        for _ in range(steps):
            logits = xn @ w + b
            probs = torch.sigmoid(logits)
            diff = (probs - y) / n
            grad_w = xn.t() @ diff + l2 * w
            grad_b = float(diff.sum())
            w = w - lr * grad_w
            b = b - lr * grad_b

        return cls(
            weights=tuple(float(v) for v in w.tolist()),
            bias=float(b),
            means=tuple(float(v) for v in mean.tolist()),
            stds=tuple(float(v) for v in safe_std.tolist()),
            feature_names=feature_names,
        )

    def score(self, feature_rows: Sequence[Sequence[float]]) -> list[float]:
        """Predicted correctness probability in ``(0, 1)`` for each candidate."""
        if not feature_rows:
            raise ServingError("feature_rows cannot be empty")
        dim = len(self.feature_names)
        scores: list[float] = []
        for row in feature_rows:
            if len(row) != dim:
                raise ServingError(f"expected {dim} features per row, got {len(row)}")
            z = self.bias
            for val, m, s, w in zip(row, self.means, self.stds, self.weights):
                z += ((float(val) - m) / s) * w
            if z >= 0:
                ez = math.exp(-z)
                scores.append(1.0 / (1.0 + ez))
            else:
                ez = math.exp(z)
                scores.append(ez / (1.0 + ez))
        return scores

    def choose(
        self, texts: Sequence[str], feature_rows: Sequence[Sequence[float]]
    ) -> tuple[int, str, float]:
        """Select the highest-scoring candidate; ties break on the lowest index."""
        if len(texts) != len(feature_rows) or not texts:
            raise ServingError("texts and feature_rows must be non-empty and equal length")
        scores = self.score(feature_rows)
        best_idx = 0
        best_score = scores[0]
        for idx in range(1, len(scores)):
            if scores[idx] > best_score:
                best_score = scores[idx]
                best_idx = idx
        return best_idx, texts[best_idx], best_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "weights": list(self.weights),
            "bias": self.bias,
            "means": list(self.means),
            "stds": list(self.stds),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CandidateReranker":
        return cls(
            weights=tuple(float(v) for v in payload["weights"]),
            bias=float(payload["bias"]),
            means=tuple(float(v) for v in payload["means"]),
            stds=tuple(float(v) for v in payload["stds"]),
            feature_names=tuple(str(n) for n in payload["feature_names"]),
        )
