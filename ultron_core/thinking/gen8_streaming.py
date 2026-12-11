"""
Generation 8 — Streaming thinking blocks.

Thinking blocks are streamed token-by-token via a callback, then the answer is
streamed after thinking completes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ultron_core.lm import LMError, UltronLM

__all__ = [
    "StreamEvent",
    "StreamingConfig",
    "ThinkingStreamer",
    "stream_thinking_generation",
    "default_stream_callback",
    "StreamingResult",
    "noop_callback",
    "collect_events_callback",
]


@dataclass
class StreamEvent:
    token_id: int
    token_text: str
    phase: str
    timestamp: float
    cumulative_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "token_text": self.token_text,
            "phase": self.phase,
            "timestamp": self.timestamp,
            "cumulative_tokens": self.cumulative_tokens,
        }


@dataclass
class StreamingConfig:
    enabled: bool = True
    callback: Optional[Callable[[int, str, str], None]] = None
    chunk_size: int = 1
    flush_interval_ms: float = 0.0
    max_events: int = 10000
    capture_events: bool = False


@dataclass
class StreamingResult:
    thinking: str = ""
    answer: str = ""
    thinking_tokens: int = 0
    answer_tokens: int = 0
    raw_tokens: int = 0
    raw_text: str = ""
    events: list[StreamEvent] = field(default_factory=list)
    ttft_seconds: Optional[float] = None
    ttfa_seconds: Optional[float] = None
    streamed: bool = False
    callback_errors: int = 0
    early_stop: bool = False

    def __post_init__(self) -> None:
        self.raw_tokens = self.thinking_tokens + self.answer_tokens
        self.raw_text = self.thinking + self.answer


def default_stream_callback(token_id: int, token_text: str, phase: str) -> None:
    print(token_text, end="", flush=True)


def noop_callback(token_id: int, token_text: str, phase: str) -> None:
    pass


def collect_events_callback(events: list[StreamEvent]) -> Callable[[int, str, str], None]:
    def callback(token_id: int, token_text: str, phase: str) -> None:
        events.append(StreamEvent(
            token_id=token_id,
            token_text=token_text,
            phase=phase,
            timestamp=time.time(),
            cumulative_tokens=len(events) + 1,
        ))
    return callback


class ThinkingStreamer:
    def __init__(
        self,
        model: UltronLM,
        config: Optional[StreamingConfig] = None,
    ) -> None:
        self.model = model
        self.config = config or StreamingConfig()
        self._events: list[StreamEvent] = []
        self._callback_errors = 0
        self._stream_count = 0

    def stream_thinking(
        self,
        prompt_ids: list[int],
        thinking_tokens: list[int],
        answer_tokens: list[int],
        callback: Optional[Callable[[int, str, str], None]] = None,
    ) -> StreamingResult:
        self._stream_count += 1
        cb = callback or self.config.callback
        start = time.perf_counter()
        ttft: Optional[float] = None
        ttfa: Optional[float] = None
        result = StreamingResult(streamed=cb is not None)
        chunk_buffer: list = []
        phase = "thinking"

        def flush_chunk() -> None:
            nonlocal ttft, ttfa
            if not chunk_buffer:
                return
            tid, ttext, ph = chunk_buffer[0]
            now = time.perf_counter() - start
            if ttft is None and ph == "thinking":
                ttft = now
            if ttfa is None and ph == "answer":
                ttfa = now
            event = StreamEvent(
                token_id=tid, token_text=ttext, phase=ph,
                timestamp=now, cumulative_tokens=len(result.events) + 1,
            )
            result.events.append(event)
            result.raw_text += ttext
            if ph == "thinking":
                result.thinking += ttext
                result.thinking_tokens += 1
            else:
                result.answer += ttext
                result.answer_tokens += 1
            try:
                if cb is not None:
                    cb(tid, ttext, ph)
            except Exception:
                result.callback_errors += 1
                result.early_stop = True
            chunk_buffer.clear()

        for tid in thinking_tokens:
            ttext = str(tid)
            chunk_buffer.append((tid, ttext, phase))
            if len(chunk_buffer) >= self.config.chunk_size:
                flush_chunk()
            if "</thinking>" in result.thinking:
                phase = "answer"
        flush_chunk()

        phase = "answer"
        for tid in answer_tokens:
            ttext = str(tid)
            chunk_buffer.append((tid, ttext, phase))
            if len(chunk_buffer) >= self.config.chunk_size:
                flush_chunk()
            if result.early_stop:
                break
        flush_chunk()

        result.ttft_seconds = ttft
        result.ttfa_seconds = ttfa
        result.streamed = cb is not None
        return result

    def stream_generation(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 64,
        thinking_budget: int = 32,
        callback: Optional[Callable[[int, str, str], None]] = None,
    ) -> StreamingResult:
        if isinstance(prompt, str):
            prompt_ids = [ord(c) % self.model.config.vocab_size for c in prompt]
        elif isinstance(prompt, list):
            prompt_ids = list(prompt)
        else:
            raise LMError("prompt must be a string or list of ints")
        if not prompt_ids:
            raise LMError("prompt cannot be empty")

        thinking_tokens = self.model.generate(prompt_ids, max_new_tokens=thinking_budget, temperature=0.0)
        answer_prompt = prompt_ids + thinking_tokens
        answer_tokens = self.model.generate(answer_prompt, max_new_tokens=max_new_tokens)
        return self.stream_thinking(prompt_ids, thinking_tokens, answer_tokens, callback=callback)

    def stream_count(self) -> int:
        return self._stream_count

    def reset(self) -> None:
        self._events.clear()
        self._callback_errors = 0
        self._stream_count = 0


def stream_thinking_generation(
    model: UltronLM,
    prompt: str | list[int],
    max_new_tokens: int = 64,
    thinking_budget: int = 32,
    callback: Optional[Callable[[int, str, str], None]] = None,
    chunk_size: int = 1,
) -> StreamingResult:
    config = StreamingConfig(enabled=callback is not None, chunk_size=chunk_size)
    streamer = ThinkingStreamer(model, config=config)
    return streamer.stream_generation(
        prompt, max_new_tokens=max_new_tokens, thinking_budget=thinking_budget, callback=callback,
    )
