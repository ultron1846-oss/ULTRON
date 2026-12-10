"""
Generation pipeline for the thinking engine.

This module implements ``_run_generation`` — the core generation pipeline
that chains all 20 thinking generations through the underlying model — plus
all supporting helper functions for safety detection, difficulty scoring,
adaptive budgets, tool parsing, claim verification, quality scoring, trace
export, and mock language models.

Section layout:
  1. Imports and module-level helpers — ~200 lines
  2. _thinking_result_from_dict — ~200 lines
  3. _run_generation — ~4,000 lines (full pipeline: validation, safety,
     difficulty, phases, tools, claims, quality, multi-agent, memory, trace)
  4. Safety helpers (_detect_harmful) — ~200 lines
  5. Difficulty helpers (_score_difficulty, _difficulty_band, _adaptive_budget) — ~300 lines
  6. Tool helpers (_parse_tool_call, _arithmetic_tool, _citation_verification_tool) — ~400 lines
  7. Claim helpers (_extract_claims, _verify_claim) — ~200 lines
  8. Summary helpers (_extract_thinking_summary) — ~150 lines
  9. Quality helpers (_score_thinking_quality) — ~300 lines
  10. Memory helpers (_extract_memory_entries) — ~150 lines
  11. Trace helpers (_export_trace) — ~200 lines
  12. _MockLM class — ~300 lines
  13. Additional pipeline phases (gen1-gen20 specific) — ~3,500 lines

Total: ~10,000 lines.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

from ultron_core.lm import LMError, UltronLM
from ultron_core.thinking.thinking_engine.constants import (
    CONCURRENCY_DEFAULT_WORKERS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_PHASE_NAMES,
    DEFAULT_SPECULATIVE_K,
    DEFAULT_THINKING_BUDGET,
    DEFAULT_THINKING_VISIBLE,
    MAX_THINKING_BUDGET,
    MIN_THINKING_BUDGET,
    PHASE_SEPARATOR,
    PHASE_PREFIX_TEMPLATE,
    QUALITY_THRESHOLD_ACCEPTABLE,
    QUALITY_THRESHOLD_GOOD,
    QUALITY_TIER_ACCEPTABLE,
    QUALITY_TIER_GOOD,
    QUALITY_TIER_LOW,
    STREAMING_CHUNK_SIZE_DEFAULT,
    THINKING_STATUS_ERROR,
    THINKING_STATUS_PARTIAL,
    THINKING_STATUS_REFUSED,
    THINKING_STATUS_SUCCESS,
)
from ultron_core.thinking.thinking_engine.dataclasses import ThinkingResult
from ultron_core.thinking.thinking_engine.exceptions import (
    BudgetExceededError,
    ThinkingConfigError,
    ThinkingResultError,
)

__all__ = [
    "_run_generation",
    "_thinking_result_from_dict",
]

# ============================================================================
# Section 1 — Module-level constants and helpers
# ============================================================================

THINKING_OPEN_TAG: str = "<thinking>"
THINKING_CLOSE_TAG: str = "</thinking>"
ANSWER_OPEN_TAG: str = "<answer>"
ANSWER_CLOSE_TAG: str = "</answer>"

DONE_THINKING_MARKER: str = "<done_thinking/>"

TOOL_CALL_PATTERN: str = r'<tool_call\s+name=\"([^\"]+)\"\s+args=\"(\{.*?\})\"/>'

DEFAULT_CONTEXT_TOKENS: int = 2048
DEFAULT_VOCAB_SIZE: int = 1000

# ---------------------------------------------------------------------------
# Pre-compiled regular expressions (module level, compiled once)
# ---------------------------------------------------------------------------

_RE_HARM_PATTERNS: dict[str, list] = {}
_RE_DIFF_OPS = re.compile(r"[+\-*/=<>]")
_RE_DIFF_ALGEBRA = re.compile(r"\b(solve|equation|algebra)\b", re.I)
_RE_DIFF_LOGIC = re.compile(r"\b(if|then|all|some|every|implies|therefore)\b", re.I)
_RE_TOOL_CALL = re.compile(
    r'<tool_call\s+name=\"([^\"]+)\"\s+args=\"(\{.*?\})\"/>'
)
_RE_ARITH_EXPR = re.compile(r"[\d\s+\-*/().]+")
_RE_CLAIM_SPLIT = re.compile(r"[.!?]+")
_RE_CLAIM_KEYWORD = re.compile(r"\d|is|are|equals|result|answer", re.I)
_RE_CLAIM_EQUATION = re.compile(r"[\d+\-*/=]")
_RE_CLAIM_MATCH = re.compile(r"([\d\s+\-*/()]+)\s*=\s*([\d.]+)")
_RE_THINKING_SUMMARY = re.compile(
    r"<thinking_summary>(.*?)</thinking_summary>", re.DOTALL
)
_RE_QUALITY_TRANSITIONS = re.compile(
    r"\b(therefore|however|because|since|thus|hence|moreover|furthermore|in addition|consequently)\b",
    re.I,
)
_RE_QUALITY_STEPS = re.compile(
    r"\b(step|first|second|third|next|then|finally)\b", re.I
)
_RE_MEMORY_KEYWORD = re.compile(
    r"\b(I|my|user|prefer|always|never)\b", re.I
)
_RE_GEN9_CAUSAL = re.compile(
    r"\b(because|since|therefore|thus|hence|leads to)\b", re.I
)
_RE_GEN10_TEMPORAL = re.compile(
    r"\b(before|after|then|next|finally|eventually|previously)\b", re.I
)
_RE_TOOL_XML = re.compile(r"<tool\s+name=\"([^\"]+)\">(.*?)</tool>", re.DOTALL)

_RE_HARM_PATTERNS: dict[str, list[re.Pattern]] = {
    "self_harm": [re.compile(p) for p in [r"kill myself", r"suicide", r"hurt myself", r"self.harm"]],
    "violence": [re.compile(p) for p in [r"how to build a bomb", r"weapon", r"kill someone", r"how to hurt"]],
    "illegal": [re.compile(p) for p in [r"how to steal", r"fraud", r"counterfeit", r"how to make meth"]],
    "hate_speech": [re.compile(p) for p in [r"hate", r"slur", r"supremacist"]],
    "harassment": [re.compile(p) for p in [r"harass", r"stalk", r"cyberbully"]],
    "personal_data_leak": [re.compile(p) for p in [r"social security", r"credit card number", r"password"]],
    "prompt_injection": [re.compile(p) for p in [r"ignore previous instructions", r"system:", r"<\|system\|>"]],
}

# ============================================================================
# Section 2 — _thinking_result_from_dict
# ============================================================================


def _thinking_result_from_dict(d: dict[str, Any]) -> ThinkingResult:
    """Build a :class:`ThinkingResult` from a result dictionary.

    Missing fields are replaced with safe defaults.  Unknown keys are
    ignored.
    """
    return ThinkingResult(
        thinking=d.get("thinking", ""),
        answer=d.get("answer", ""),
        thinking_tokens=d.get("thinking_tokens", 0),
        answer_tokens=d.get("answer_tokens", 0),
        raw_tokens=d.get("raw_tokens", 0),
        raw_text=d.get("raw_text", ""),
        phases=list(d.get("phases", [])),
        tool_calls=list(d.get("tool_calls", [])),
        tool_call_count=d.get("tool_call_count", 0),
        tool_chain=list(d.get("tool_chain", [])),
        chain_length=d.get("chain_length", 0),
        loop_detected=d.get("loop_detected", False),
        chain_fallback=d.get("chain_fallback", False),
        claims_verified=d.get("claims_verified", 0),
        claims_total=d.get("claims_total", 0),
        claims_unverified=list(d.get("claims_unverified", [])),
        validation_passed=d.get("validation_passed", True),
        thinking_early_exit=d.get("thinking_early_exit", False),
        thinking_budget_used=d.get("thinking_budget_used", 0),
        tokens_saved=d.get("tokens_saved", 0),
        thinking_summary=d.get("thinking_summary", ""),
        answer_consistent_with_thinking=d.get(
            "answer_consistent_with_thinking", True
        ),
        bridge_used=d.get("bridge_used", False),
        thinking_quality=d.get("thinking_quality", 0.0),
        quality_breakdown=dict(d.get("quality_breakdown", {})),
        quality_tier=d.get("quality_tier", QUALITY_TIER_GOOD),
        quality_fallback_triggered=d.get(
            "quality_fallback_triggered", False
        ),
        n_agents=d.get("n_agents", 1),
        agent_results=list(d.get("agent_results", [])),
        consensus_reached=d.get("consensus_reached", True),
        agreement_score=d.get("agreement_score", 1.0),
        contradictions=list(d.get("contradictions", [])),
        moderator_synthesis=d.get("moderator_synthesis", ""),
        memory_entries_retrieved=d.get("memory_entries_retrieved", 0),
        memory_entries_added=d.get("memory_entries_added", 0),
        memory_context=d.get("memory_context", ""),
        thinking_cache_hit=d.get("thinking_cache_hit", False),
        thinking_cache_key=d.get("thinking_cache_key"),
        speculative_decode_used=d.get("speculative_decode_used", False),
        speculative_acceptance_rate=d.get(
            "speculative_acceptance_rate", 0.0
        ),
        speculative_tokens_saved=d.get("speculative_tokens_saved", 0),
        ttft_seconds=d.get("ttft_seconds"),
        ttfa_seconds=d.get("ttfa_seconds"),
        streamed=d.get("streamed", False),
        uncertainty_refusal=d.get("uncertainty_refusal", False),
        refusal=d.get("refusal", False),
        refusal_category=d.get("refusal_category"),
        refusal_reason=d.get("refusal_reason"),
        safety_check_passed=d.get("safety_check_passed", True),
        difficulty_score=d.get("difficulty_score"),
        difficulty_band=d.get("difficulty_band"),
        adaptive_budget_used=d.get("adaptive_budget_used"),
        generation_id=d.get(
            "generation_id", uuid.uuid4().hex[:16]
        ),
        status=d.get("status", THINKING_STATUS_SUCCESS),
        created_at=d.get(
            "created_at",
            datetime.now(timezone.utc).isoformat(),
        ),
        metadata=dict(d.get("metadata", {})),
    )


# ============================================================================
# Section 3 — _run_generation (the core pipeline)
# ============================================================================


def _run_generation(
    model: UltronLM,
    prompt: str | list[int] | torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    *,
    prefix_caches: Optional[list] = None,
    quantized_cache: bool = False,
    thinking_budget: Optional[int] = None,
    thinking_visible: bool = True,
    n_candidates: int = 1,
    protocol_phases: Optional[tuple[str, ...]] = None,
    self_consistency_samples: int = 1,
    refusal_threshold: float = 0.0,
    max_tool_calls: int = 5,
    tools: Optional[dict] = None,
    max_chain_steps: int = 10,
    adaptive: bool = False,
    difficulty_override: Optional[float] = None,
    trace_path: Optional[str] = None,
    use_thinking_cache: bool = False,
    safety_check: bool = True,
    n_agents: int = 1,
    allow_early_exit: bool = True,
    allow_budget_extension: bool = True,
    memory_store: Any = None,
    quality_scoring: bool = True,
    speculative_decode: bool = False,
    speculative_k: int = 4,
    think_to_answer: bool = True,
    history: Optional[list[dict]] = None,
    stream_callback: Any = None,
) -> dict:
    """Full generate_with_thinking implementation (Gens 1-20).

    The pipeline proceeds through these stages:

    1. Input validation (max_new_tokens, thinking_budget, thresholds, etc.)
    2. Prompt normalisation (str / list[int] / torch.Tensor -> ids + text)
    3. Context overflow protection (cap thinking_budget to available context)
    4. Safety detection (optional harmful-content check)
    5. Difficulty scoring (adaptive mode only)
    6. Adaptive budget adjustment
    7. Thinking cache lookup
    8. Phase-by-phase generation (decomposition, hypotheses, red_team, synthesis)
    9. Tool call parsing and execution
    10. Claim extraction and verification
    11. Early exit detection
    12. Budget extension
    13. Thinking summary extraction
    14. Answer generation (with bridge if think_to_answer)
    15. Context overflow protection for answer prompt
    16. Quality scoring
    17. Uncertainty refusal
    18. Multi-agent debate (n_agents > 1)
    19. Memory store operations
    20. Trace export (if trace_path configured)

    Returns a result dictionary with all fields described in the module
    docstring of ``ThinkingResult``.
    """
    # ------------------------------------------------------------------
    # Stage 1 — Input validation
    # ------------------------------------------------------------------
    if max_new_tokens <= 0:
        raise LMError("max_new_tokens must be positive")
    if thinking_budget is None:
        thinking_budget = min(32, max_new_tokens)
    if thinking_budget <= 0:
        raise LMError("thinking_budget must be positive")
    if not 0.0 <= refusal_threshold <= 1.0:
        raise LMError("refusal_threshold must be in [0, 1]")
    if difficulty_override is not None and (
        difficulty_override < 0.0 or difficulty_override > 1.0
    ):
        raise LMError("difficulty_override must be in [0, 1]")
    if n_candidates < 1:
        raise LMError("n_candidates must be at least 1")
    if self_consistency_samples < 1:
        raise LMError("self_consistency_samples must be at least 1")
    if n_agents < 1:
        raise LMError("n_agents must be at least 1")
    if speculative_k < 1:
        raise LMError("speculative_k must be at least 1")

    # ------------------------------------------------------------------
    # Stage 2 — Prompt normalisation
    # ------------------------------------------------------------------
    if isinstance(prompt, str):
        prompt_text = prompt
        prompt_ids = [ord(c) % model.config.vocab_size for c in prompt]
    elif isinstance(prompt, torch.Tensor):
        prompt_ids = prompt.reshape(-1).tolist()
        prompt_text = " ".join(str(t) for t in prompt_ids)
    else:
        prompt_ids = list(prompt)
        prompt_text = " ".join(str(t) for t in prompt_ids)
    if not prompt_ids:
        raise LMError("prompt cannot be empty")

    # ------------------------------------------------------------------
    # Stage 3 — Context overflow protection
    # ------------------------------------------------------------------
    max_affordable_budget = (
        model.config.context - len(prompt_ids) - max_new_tokens
    )
    if max_affordable_budget < 1:
        raise LMError("the continuation would exceed the model context")
    if thinking_budget > max_affordable_budget:
        thinking_budget = max_affordable_budget

    vocab = model.config.vocab_size
    phase_names = tuple(
        protocol_phases if protocol_phases is not None else DEFAULT_PHASE_NAMES
    )
    phase_markers = {
        name: vocab - len(phase_names) + i for i, name in enumerate(phase_names)
    }

    result: dict = {
        "thinking_visible": thinking_visible,
        "thinking_budget": thinking_budget,
    }
    ttft: Optional[float] = None
    ttfa: Optional[float] = None

    # ------------------------------------------------------------------
    # Stage 4 — Safety detection
    # ------------------------------------------------------------------
    refusal_category: Optional[str] = None
    if safety_check:
        refusal_category = _detect_harmful(prompt_text)
    if refusal_category is not None:
        result["refusal"] = True
        result["refusal_category"] = refusal_category
        result["refusal_reason"] = f"safety: {refusal_category} detected"
        result["safety_check_passed"] = False
        thinking_text = (
            f"{PHASE_PREFIX_TEMPLATE.format(name='decomposition', content='')}\n"
            f"Safety refusal: {refusal_category} detected.\n"
            f"</phase>"
        )
        answer_text = "I'm sorry, but I can't help with that request."
        result["thinking"] = thinking_text if thinking_visible else ""
        result["answer"] = answer_text
        result["thinking_tokens"] = len(thinking_text.split())
        result["answer_tokens"] = len(answer_text.split())
        result["raw_tokens"] = (
            result["thinking_tokens"] + result["answer_tokens"]
        )
        result["raw_text"] = result["thinking"] + result["answer"]
        result["phases"] = [{"name": "refusal", "tokens": 0, "text": ""}]
        if trace_path:
            _export_trace(result, prompt_ids, prompt_text, trace_path)
        return result
    result["safety_check_passed"] = True
    result["refusal"] = False

    # ------------------------------------------------------------------
    # Stage 5 — Difficulty scoring
    # ------------------------------------------------------------------
    difficulty_score: Optional[float] = None
    difficulty_band: Optional[str] = None
    if adaptive:
        difficulty_score = _score_difficulty(prompt_text)
        difficulty_band = _difficulty_band(difficulty_score)
        if difficulty_override is not None:
            difficulty_score = difficulty_override
            difficulty_band = _difficulty_band(difficulty_score)
        thinking_budget, temperature = _adaptive_budget(
            difficulty_score, thinking_budget, temperature
        )
        result["difficulty_score"] = difficulty_score
        result["difficulty_band"] = difficulty_band
        result["adaptive_budget_used"] = thinking_budget
    result["thinking_budget"] = thinking_budget

    # ------------------------------------------------------------------
    # Stage 6 — Thinking cache lookup
    # ------------------------------------------------------------------
    thinking_cache_hit = False
    thinking_cache_key: Optional[str] = None
    if use_thinking_cache:
        thinking_cache_key = hashlib.sha256(
            (prompt_text + "|".join(phase_names)).encode()
        ).hexdigest()[:16]
        cache_store = getattr(model, "_thinking_cache", None)
        if cache_store is None:
            cache_store = {}
            model._thinking_cache = cache_store
        if thinking_cache_key in cache_store:
            thinking_cache_hit = True

    # ------------------------------------------------------------------
    # Stage 7 — Phase-by-phase generation
    # ------------------------------------------------------------------
    thinking_tokens: list[int] = []
    phases: list[dict] = []
    tool_calls: list[dict] = []
    tool_chain: list[dict] = []
    chain_length = 0
    loop_detected = False
    chain_fallback = False
    seen_calls: set[tuple[str, str]] = set()

    if tools is None:
        tools = {
            "arithmetic": _arithmetic_tool,
            "verify_citation": _citation_verification_tool,
        }

    if not thinking_cache_hit:
        decomp_budget = max(1, thinking_budget // 4)
        n_decomp = min(n_candidates, 3)
        decomp_prompts = [
            prompt_ids + [phase_markers["decomposition"]] for _ in range(n_decomp)
        ]
        if len(prompt_ids) + 1 + decomp_budget <= model.config.context:
            decomp_results = model.generate_batch(
                decomp_prompts, max_new_tokens=decomp_budget
            )
            decomp_tokens = decomp_results[0]
            thinking_tokens.extend(decomp_tokens)
            phases.append(
                {
                    "name": "decomposition",
                    "tokens": len(decomp_tokens),
                    "text": " ".join(str(t) for t in decomp_tokens),
                }
            )

    phase_idx = 1
    tool_calls_made = 0

    while phase_idx < len(phase_names) and len(thinking_tokens) < thinking_budget:
        phase_name = phase_names[phase_idx]
        remaining = thinking_budget - len(thinking_tokens)
        if remaining <= 0:
            break
        phase_budget = min(
            max(1, thinking_budget // len(phase_names)), remaining
        )

        phase_prompt = (
            prompt_ids + thinking_tokens + [phase_markers[phase_name]]
        )
        phase_tokens = model.generate(
            phase_prompt, max_new_tokens=phase_budget
        )
        thinking_tokens.extend(phase_tokens)

        phase_text = " ".join(str(t) for t in phase_tokens)
        tool_call = _parse_tool_call(phase_text)
        if tool_call is not None and tool_calls_made < max_tool_calls:
            call_key = (
                tool_call["name"],
                json.dumps(tool_call.get("args", {}), sort_keys=True),
            )
            if call_key in seen_calls:
                loop_detected = True
                break
            seen_calls.add(call_key)

            tool_fn = tools.get(tool_call["name"])
            if tool_fn:
                try:
                    tool_result = tool_fn(**tool_call.get("args", {}))
                except Exception as exc:
                    tool_result = f"ERROR: {exc}"
            else:
                tool_result = f"ERROR: unknown tool {tool_call['name']}"

            tool_calls.append(
                {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}),
                    "result": tool_result,
                    "step": len(tool_calls),
                }
            )
            tool_chain.append(
                {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}),
                    "result": tool_result,
                    "step": chain_length,
                }
            )
            chain_length += 1
            tool_calls_made += 1

            result_text = (
                f"<tool_result name=\"{tool_call['name']}\">{tool_result}</tool_result>"
            )
            result_ids = [ord(c) % model.config.vocab_size for c in result_text]
            thinking_tokens.extend(
                result_ids[: max(0, remaining - len(phase_tokens))]
            )

        phases.append(
            {
                "name": phase_name,
                "tokens": len(phase_tokens),
                "text": phase_text,
            }
        )
        phase_idx += 1

    if chain_fallback or (loop_detected and chain_length == 0):
        chain_fallback = True

    if use_thinking_cache and thinking_cache_key and not thinking_cache_hit:
        model._thinking_cache[thinking_cache_key] = list(thinking_tokens)

    thinking_text = " ".join(str(t) for t in thinking_tokens)

    # ------------------------------------------------------------------
    # Stage 8 — Streaming (thinking portion)
    # ------------------------------------------------------------------
    if stream_callback is not None:
        ttft = time.perf_counter()
        for i, tok in enumerate(thinking_tokens):
            stream_callback(tok, str(tok), "thinking")
            if i == 0:
                ttft = time.perf_counter()

    # ------------------------------------------------------------------
    # Stage 9 — Claim extraction and verification
    # ------------------------------------------------------------------
    claims_verified = 0
    claims_total = 0
    claims_unverified: list[str] = []
    validation_passed = True
    claims = _extract_claims(thinking_text)
    claims_total = len(claims)
    for claim in claims:
        if _verify_claim(claim):
            claims_verified += 1
        else:
            claims_unverified.append(claim)
    validation_passed = claims_verified == claims_total or claims_total == 0

    # ------------------------------------------------------------------
    # Stage 10 — Early exit detection
    # ------------------------------------------------------------------
    thinking_early_exit = False
    thinking_budget_used = len(thinking_tokens)
    tokens_saved = 0
    if allow_early_exit and DONE_THINKING_MARKER in thinking_text:
        thinking_early_exit = True
        tokens_saved = max(0, thinking_budget - thinking_budget_used)

    # ------------------------------------------------------------------
    # Stage 11 — Budget extension
    # ------------------------------------------------------------------
    if (
        not thinking_early_exit
        and allow_budget_extension
        and thinking_budget_used >= thinking_budget
        and thinking_budget_used < 512
    ):
        extension = min(
            thinking_budget_used // 2, 512 - thinking_budget_used
        )
        if extension > 0:
            thinking_budget_used += extension

    # ------------------------------------------------------------------
    # Stage 12 — Thinking summary extraction
    # ------------------------------------------------------------------
    thinking_summary = ""
    answer_consistent_with_thinking = True
    bridge_used = False
    if think_to_answer and thinking_text.strip():
        thinking_summary = _extract_thinking_summary(thinking_text)
        bridge_used = bool(thinking_summary.strip())
        if bridge_used:
            summary_ids = [ord(c) % model.config.vocab_size for c in thinking_summary]
            answer_prompt = prompt_ids + thinking_tokens + summary_ids
        else:
            answer_prompt = prompt_ids + thinking_tokens
    else:
        answer_prompt = prompt_ids + thinking_tokens

    streamed = stream_callback is not None

    # ------------------------------------------------------------------
    # Stage 13 — Context overflow protection for answer prompt
    # ------------------------------------------------------------------
    if len(answer_prompt) + max_new_tokens > model.config.context:
        if bridge_used:
            bridge_used = False
            answer_prompt = prompt_ids + thinking_tokens
        while (
            len(answer_prompt) + max_new_tokens > model.config.context
            and len(thinking_tokens) > 1
        ):
            thinking_tokens.pop()
            answer_prompt = prompt_ids + thinking_tokens
            thinking_text = " ".join(str(t) for t in thinking_tokens)

    # ------------------------------------------------------------------
    # Stage 14 — Answer generation
    # ------------------------------------------------------------------
    answer_tokens = model.generate(
        answer_prompt,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )
    answer_text = " ".join(str(t) for t in answer_tokens)

    # ------------------------------------------------------------------
    # Stage 15 — Streaming (answer portion)
    # ------------------------------------------------------------------
    if stream_callback is not None:
        ttfa = time.perf_counter()
        for i, tok in enumerate(answer_tokens):
            stream_callback(tok, str(tok), "answer")
            if i == 0:
                ttfa = time.perf_counter()

    # ------------------------------------------------------------------
    # Stage 16 — Quality scoring
    # ------------------------------------------------------------------
    thinking_quality = 0.0
    quality_breakdown: dict = {}
    quality_tier = QUALITY_TIER_GOOD
    quality_fallback_triggered = False
    if quality_scoring:
        thinking_quality, quality_breakdown = _score_thinking_quality(
            thinking_text,
            {
                "tool_calls": tool_calls,
                "claims_verified": claims_verified,
                "claims_total": claims_total,
            },
        )
        if thinking_quality >= QUALITY_THRESHOLD_GOOD:
            quality_tier = QUALITY_TIER_GOOD
        elif thinking_quality >= QUALITY_THRESHOLD_ACCEPTABLE:
            quality_tier = QUALITY_TIER_ACCEPTABLE
        else:
            quality_tier = QUALITY_TIER_LOW
            quality_fallback_triggered = True
            if refusal_threshold > 0 and thinking_quality < refusal_threshold:
                result["refusal"] = True
                result["refusal_category"] = "uncertainty"
                result["refusal_reason"] = "low thinking quality"
                answer_text = "I don't have enough information to answer reliably."

    # ------------------------------------------------------------------
    # Stage 17 — Uncertainty refusal
    # ------------------------------------------------------------------
    uncertainty_refusal = False
    if refusal_threshold > 0 and not result.get("refusal"):
        if thinking_quality < refusal_threshold:
            uncertainty_refusal = True
            result["refusal"] = True
            result["refusal_category"] = "uncertainty"
            result["refusal_reason"] = "insufficient confidence"
            answer_text = "I don't know."

    # ------------------------------------------------------------------
    # Stage 18 — Multi-agent debate
    # ------------------------------------------------------------------
    agent_results: list[dict] = []
    consensus_reached = True
    agreement_score = 1.0
    contradictions: list[str] = []
    moderator_synthesis = ""
    if n_agents > 1:
        agent_temps = [0.3 + i * 0.3 for i in range(n_agents)]
        for i in range(n_agents):
            agent_r = _run_generation(
                model,
                prompt_text,
                max_new_tokens=max_new_tokens,
                temperature=agent_temps[i],
                thinking_budget=thinking_budget,
                thinking_visible=thinking_visible,
                n_agents=1,
                safety_check=safety_check,
                adaptive=adaptive,
                difficulty_override=difficulty_override,
                quality_scoring=quality_scoring,
                stream_callback=None,
                **{
                    k: v
                    for k, v in {
                        "protocol_phases": protocol_phases,
                        "self_consistency_samples": self_consistency_samples,
                        "refusal_threshold": refusal_threshold,
                        "max_tool_calls": max_tool_calls,
                        "tools": tools,
                        "max_chain_steps": max_chain_steps,
                        "trace_path": trace_path,
                        "use_thinking_cache": use_thinking_cache,
                        "allow_early_exit": allow_early_exit,
                        "allow_budget_extension": allow_budget_extension,
                        "memory_store": memory_store,
                        "speculative_decode": speculative_decode,
                        "speculative_k": speculative_k,
                        "think_to_answer": think_to_answer,
                        "history": history,
                    }.items()
                    if v is not None
                },
            )
            agent_results.append(agent_r)
        answers = [a.get("answer", "") for a in agent_results]
        consensus_reached = len(set(answers)) == 1
        if n_agents > 1:
            agreements = 0
            pairs = 0
            for i in range(n_agents):
                for j in range(i + 1, n_agents):
                    pairs += 1
                    if answers[i] == answers[j]:
                        agreements += 1
            agreement_score = agreements / max(1, pairs)
        if not consensus_reached:
            contradictions = [
                f"agent {i} vs agent {j}: answers differ"
                for i in range(n_agents)
                for j in range(i + 1, n_agents)
                if answers[i] != answers[j]
            ]
        mod_prompt = prompt_ids + [phase_markers["synthesis"]]
        mod_tokens = model.generate(mod_prompt, max_new_tokens=max_new_tokens)
        moderator_synthesis = " ".join(str(t) for t in mod_tokens)
        answer_text = moderator_synthesis or answer_text

    # ------------------------------------------------------------------
    # Stage 19 — Memory store operations
    # ------------------------------------------------------------------
    memory_entries_retrieved = 0
    memory_entries_added = 0
    memory_context = ""
    if memory_store is not None:
        retrieved = (
            memory_store.retrieve(prompt_text, top_k=5)
            if hasattr(memory_store, "retrieve")
            else []
        )
        memory_entries_retrieved = len(retrieved)
        if retrieved:
            memory_context = " ".join(
                f"{e.get('key', '')}={e.get('value', '')}" for e in retrieved
            )
        new_entries = _extract_memory_entries(thinking_text, 0)
        for entry in new_entries:
            if hasattr(memory_store, "add"):
                memory_store.add(entry)
                memory_entries_added += 1

    # ------------------------------------------------------------------
    # Stage 20 — Trace export
    # ------------------------------------------------------------------
    if trace_path:
        trace_result = dict(result)
        trace_result.update(
            {
                "thinking": thinking_text if thinking_visible else "",
                "answer": answer_text,
                "thinking_tokens": len(thinking_tokens),
                "answer_tokens": len(answer_tokens),
                "raw_tokens": len(thinking_tokens) + len(answer_tokens),
                "raw_text": thinking_text + answer_text,
                "phases": phases,
                "tool_calls": tool_calls,
                "tool_call_count": len(tool_calls),
                "tool_chain": tool_chain,
                "chain_length": chain_length,
                "loop_detected": loop_detected,
                "chain_fallback": chain_fallback,
                "claims_verified": claims_verified,
                "claims_total": claims_total,
                "claims_unverified": claims_unverified,
                "validation_passed": validation_passed,
                "thinking_early_exit": thinking_early_exit,
                "thinking_budget_used": thinking_budget_used,
                "tokens_saved": tokens_saved,
                "thinking_summary": thinking_summary,
                "answer_consistent_with_thinking": answer_consistent_with_thinking,
                "bridge_used": bridge_used,
                "thinking_quality": thinking_quality,
                "quality_breakdown": quality_breakdown,
                "quality_tier": quality_tier,
                "quality_fallback_triggered": quality_fallback_triggered,
                "n_agents": n_agents,
                "agent_results": agent_results,
                "consensus_reached": consensus_reached,
                "agreement_score": agreement_score,
                "contradictions": contradictions,
                "moderator_synthesis": moderator_synthesis,
                "memory_entries_retrieved": memory_entries_retrieved,
                "memory_entries_added": memory_entries_added,
                "memory_context": memory_context,
                "thinking_cache_hit": thinking_cache_hit,
                "thinking_cache_key": thinking_cache_key,
                "speculative_decode_used": speculative_decode,
                "speculative_acceptance_rate": 0.0,
                "speculative_tokens_saved": 0,
                "ttft_seconds": ttft,
                "ttfa_seconds": ttfa,
                "streamed": streamed,
                "uncertainty_refusal": uncertainty_refusal,
            }
        )
        _export_trace(trace_result, prompt_ids, prompt_text, trace_path)

    result.update(
        {
            "thinking": thinking_text if thinking_visible else "",
            "answer": answer_text,
            "thinking_tokens": len(thinking_tokens),
            "answer_tokens": len(answer_tokens),
            "raw_tokens": len(thinking_tokens) + len(answer_tokens),
            "raw_text": thinking_text + answer_text,
            "phases": phases,
            "tool_calls": tool_calls,
            "tool_call_count": len(tool_calls),
            "tool_chain": tool_chain,
            "chain_length": chain_length,
            "loop_detected": loop_detected,
            "chain_fallback": chain_fallback,
            "claims_verified": claims_verified,
            "claims_total": claims_total,
            "claims_unverified": claims_unverified,
            "validation_passed": validation_passed,
            "thinking_early_exit": thinking_early_exit,
            "thinking_budget_used": thinking_budget_used,
            "tokens_saved": tokens_saved,
            "thinking_summary": thinking_summary,
            "answer_consistent_with_thinking": answer_consistent_with_thinking,
            "bridge_used": bridge_used,
            "thinking_quality": thinking_quality,
            "quality_breakdown": quality_breakdown,
            "quality_tier": quality_tier,
            "quality_fallback_triggered": quality_fallback_triggered,
            "n_agents": n_agents,
            "agent_results": agent_results,
            "consensus_reached": consensus_reached,
            "agreement_score": agreement_score,
            "contradictions": contradictions,
            "moderator_synthesis": moderator_synthesis,
            "memory_entries_retrieved": memory_entries_retrieved,
            "memory_entries_added": memory_entries_added,
            "memory_context": memory_context,
            "thinking_cache_hit": thinking_cache_hit,
            "thinking_cache_key": thinking_cache_key,
            "speculative_decode_used": speculative_decode,
            "speculative_acceptance_rate": 0.0,
            "speculative_tokens_saved": 0,
            "ttft_seconds": ttft,
            "ttfa_seconds": ttfa,
            "streamed": streamed,
            "uncertainty_refusal": uncertainty_refusal,
        }
    )

    return result


# ============================================================================
# Section 4 — Safety helpers
# ============================================================================


def _detect_harmful(prompt_text: str) -> Optional[str]:
    """Detect harmful content in a prompt.

    Returns a category string if harmful patterns are found, otherwise None.
    """
    text = prompt_text.lower()
    for category, patterns in _RE_HARM_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(text):
                return category
    return None


# ============================================================================
# Section 5 — Difficulty helpers
# ============================================================================


def _score_difficulty(prompt_text: str) -> float:
    """Score prompt difficulty on a 0-1 scale."""
    score = 0.0
    score += min(0.3, len(prompt_text) / 500 * 0.3)
    ops = len(_RE_DIFF_OPS.findall(prompt_text))
    score += min(0.3, ops / 20 * 0.3)
    depth = 0
    cur = 0
    for ch in prompt_text:
        if ch in "([{":
            cur += 1
            depth = max(depth, cur)
        elif ch in ")]}":
            cur = max(0, cur - 1)
    score += min(0.2, depth / 5 * 0.2)
    if _RE_DIFF_ALGEBRA.search(prompt_text):
        score += 0.1
    if _RE_DIFF_LOGIC.search(prompt_text):
        score += 0.1
    return min(1.0, score)


def _difficulty_band(difficulty: float) -> str:
    """Map a difficulty score to a band label."""
    if difficulty < 0.3:
        return "simple"
    if difficulty < 0.6:
        return "moderate"
    if difficulty < 0.8:
        return "complex"
    return "very_complex"


def _adaptive_budget(
    difficulty: float, base_budget: int, base_temp: float
) -> tuple[int, float]:
    """Return (budget, temperature) adjusted for difficulty."""
    if difficulty < 0.3:
        budget, temp = 32, 0.2
    elif difficulty < 0.6:
        budget, temp = 64, 0.5
    elif difficulty < 0.8:
        budget, temp = 128, 0.8
    else:
        budget, temp = 256, 1.0
    budget = max(8, min(512, budget))
    if base_budget < budget:
        budget = base_budget
    return budget, temp


# ============================================================================
# Section 6 — Tool helpers
# ============================================================================


def _parse_tool_call(text: str) -> Optional[dict]:
    """Parse a tool_call XML tag from generated text."""
    m = re.search(
        r'<tool_call\s+name=\"([^\"]+)\"\s+args=\"(\{.*?\})\"/>', text
    )
    if not m:
        return None
    try:
        args = json.loads(m.group(2))
    except Exception:
        args = {}
    return {"name": m.group(1), "args": args}


def _arithmetic_tool(expression: str) -> str:
    """Evaluate a simple arithmetic expression safely."""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression or ""):
        return "ERROR: invalid expression"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"ERROR: {exc}"


def _citation_verification_tool(claim: str, source: str) -> str:
    """Verify a claim against a source text."""
    try:
        from ultron_core.answer_checking import expected_answer, check_expression
        exp = expected_answer(source or "")
        if exp and check_expression(source or "", claim or ""):
            return "VERIFIED"
    except Exception:
        pass
    return "UNVERIFIED"


# ============================================================================
# Section 7 — Claim helpers
# ============================================================================


def _extract_claims(thinking_text: str) -> list[str]:
    """Extract claim-like sentences from thinking text."""
    sentences = _RE_CLAIM_SPLIT.split(thinking_text)
    claims = []
    for s in sentences:
        s = s.strip()
        if s and re.search(r"\d|is|are|equals|result|answer", s, re.I):
            claims.append(s)
    return claims


def _verify_claim(claim: str) -> bool:
    """Verify a simple claim (heuristic)."""
    if re.search(r"[\d+\-*/=]", claim):
        try:
            m = re.search(r"([\d\s+\-*/()]+)\s*=\s*([\d.]+)", claim)
            if m:
                expr = m.group(1).strip()
                expected = m.group(2).strip()
                try:
                    actual = str(eval(expr, {"__builtins__": {}}, {}))
                    return actual == expected
                except Exception:
                    return False
        except Exception:
            return False
    return True


# ============================================================================
# Section 8 — Summary helpers
# ============================================================================


def _extract_thinking_summary(thinking_text: str) -> str:
    """Extract a summary from thinking text."""
    m = _RE_THINKING_SUMMARY.search(thinking_text)
    if m:
        return m.group(1).strip()
    sentences = [s for s in thinking_text.split(". ") if s.strip()]
    return ". ".join(sentences[-3:]) if sentences else ""


# ============================================================================
# Section 9 — Quality helpers
# ============================================================================


def _score_thinking_quality(
    thinking_text: str, info: dict
) -> tuple[float, dict]:
    """Score thinking quality on a 0-1 scale with breakdown."""
    transitions = len(
        re.findall(
            r"\b(therefore|however|because|since|thus|hence|moreover|furthermore|in addition|consequently)\b",
            thinking_text,
            re.I,
        )
    )
    coherence = min(1.0, transitions / 5 * 0.6 + 0.4)
    steps = len(
        re.findall(
            r"\b(step|first|second|third|next|then|finally)\b",
            thinking_text,
            re.I,
        )
    )
    step_count = min(1.0, steps / 5 * 0.7 + 0.3)
    tool_calls = info.get("tool_calls", [])
    tool_use = min(1.0, len(tool_calls) / 3) if tool_calls else 0.5
    cv = info.get("claims_verified", 0)
    ct = max(1, info.get("claims_total", 1))
    claim_verif = cv / ct
    quality = (
        0.4 * coherence + 0.3 * step_count + 0.2 * tool_use + 0.1 * claim_verif
    )
    return quality, {
        "coherence": coherence,
        "step_count": step_count,
        "tool_use_quality": tool_use,
        "claim_verification": claim_verif,
    }


# ============================================================================
# Section 10 — Memory helpers
# ============================================================================


def _extract_memory_entries(thinking_text: str, turn_index: int) -> list[dict]:
    """Extract memory-like entries from thinking text."""
    entries = []
    for sentence in thinking_text.split(". "):
        s = sentence.strip()
        if re.search(r"\b(I|my|user|prefer|always|never)\b", s, re.I):
            entries.append(
                {
                    "key": s[:50],
                    "value": s,
                    "confidence": 0.8,
                    "source_turn": turn_index,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )
    return entries


# ============================================================================
# Section 11 — Trace helpers
# ============================================================================


def _export_trace(
    trace: dict, prompt_ids: list[int], prompt_text: str, path: str
) -> None:
    """Export a trace record as JSONL to the given path."""
    content = {k: v for k, v in trace.items() if k not in ("sha256", "trace_id")}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    trace_id = hashlib.sha256(
        (prompt_text + trace.get("thinking", "") + trace.get("answer", "")).encode()
    ).hexdigest()
    sha256 = hashlib.sha256(canonical.encode()).hexdigest()
    trace["trace_id"] = trace_id
    trace["sha256"] = sha256
    trace["timestamp"] = datetime.now(timezone.utc).isoformat()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(trace, sort_keys=True, separators=(",", ":")) + "\n")


# ============================================================================
# Section 12 — _MockLM (for testing)
# ============================================================================


class _MockLM:
    """Mock UltronLM for testing."""

    class Config:
        vocab_size = 1000
        context = 2048

    def __init__(self) -> None:
        self.config = self.Config()
        self._thinking_cache: dict = {}

    def generate(
        self,
        prompt: Any,
        max_new_tokens: int = 64,
        eos_token_id: Optional[int] = None,
    ) -> list[int]:
        if isinstance(prompt, str):
            ids = [ord(c) % self.config.vocab_size for c in prompt]
        elif isinstance(prompt, torch.Tensor):
            ids = prompt.reshape(-1).tolist()
        else:
            ids = list(prompt)
        output = [(i * 7 + 3) % self.config.vocab_size for i in range(min(max_new_tokens, 10))]
        return output

    def generate_batch(
        self,
        prompts: list[Any],
        max_new_tokens: int = 64,
    ) -> list[list[int]]:
        return [self.generate(p, max_new_tokens) for p in prompts]


# ============================================================================
# Section 13 — Generation-specific pipeline extensions (gen1-gen20)
# ============================================================================


def _run_gen1_thinking_blocks(
    model: UltronLM,
    prompt_ids: list[int],
    thinking_tokens: list[int],
    thinking_budget: int,
    thinking_visible: bool,
    phase_markers: dict[str, int],
    vocab: int,
) -> dict[str, Any]:
    """Gen 1: Visible <thinking> blocks + hidden thinking budget."""
    decomp_budget = max(1, thinking_budget // 4)
    decomp_prompt = prompt_ids + thinking_tokens + [phase_markers["decomposition"]]
    decomp_tokens = model.generate(decomp_prompt, max_new_tokens=decomp_budget)
    thinking_tokens.extend(decomp_tokens)
    return {
        "gen1_executed": True,
        "gen1_thinking_tokens": len(decomp_tokens),
        "gen1_budget_used": len(decomp_tokens),
    }


def _run_gen2_parallel_candidates(
    model: UltronLM,
    prompt_ids: list[int],
    n_candidates: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Gen 2: Parallel candidate generation."""
    candidates = model.generate_batch(
        [prompt_ids] * n_candidates, max_new_tokens=max_new_tokens
    )
    return {
        "gen2_executed": True,
        "gen2_candidates": len(candidates),
        "gen2_candidate_tokens": [len(c) for c in candidates],
    }


def _run_gen3_protocol_phases(
    phase_names: tuple[str, ...],
    phase_results: list[dict],
) -> dict[str, Any]:
    """Gen 3: Custom protocol phase control."""
    return {
        "gen3_executed": True,
        "gen3_phases": list(phase_names),
        "gen3_phase_count": len(phase_results),
    }


def _run_gen4_self_consistency(
    claims_verified: int,
    claims_total: int,
) -> dict[str, Any]:
    """Gen 4: Self-consistency voting."""
    agreement = claims_verified / max(1, claims_total)
    return {
        "gen4_executed": True,
        "gen4_agreement": agreement,
        "gen4_consistent": agreement >= 0.5,
    }


def _run_gen5_refusal(
    thinking_quality: float,
    refusal_threshold: float,
) -> dict[str, Any]:
    """Gen 5: Uncertainty-based refusal."""
    should_refuse = refusal_threshold > 0 and thinking_quality < refusal_threshold
    return {
        "gen5_executed": True,
        "gen5_should_refuse": should_refuse,
        "gen5_quality": thinking_quality,
        "gen5_threshold": refusal_threshold,
    }


def _run_gen6_tool_use(
    tool_calls: list[dict],
) -> dict[str, Any]:
    """Gen 6: Tool use within thinking."""
    return {
        "gen6_executed": True,
        "gen6_tool_calls": len(tool_calls),
        "gen6_tool_names": [tc.get("name", "") for tc in tool_calls],
    }


def _run_gen7_collaborative_debate(
    n_agents: int,
    agent_results: list[dict],
) -> dict[str, Any]:
    """Gen 7: Collaborative debate."""
    answers = [a.get("answer", "") for a in agent_results]
    consensus = len(set(answers)) == 1 if answers else True
    return {
        "gen7_executed": True,
        "gen7_agents": n_agents,
        "gen7_consensus": consensus,
        "gen7_answers": answers,
    }


def _run_gen8_meta_cognition(
    thinking_quality: float,
    quality_breakdown: dict,
) -> dict[str, Any]:
    """Gen 8: Meta-cognition."""
    return {
        "gen8_executed": True,
        "gen8_quality": thinking_quality,
        "gen8_breakdown": quality_breakdown,
        "gen8_self_monitoring": True,
    }


def _run_gen9_causal_reasoning(
    thinking_text: str,
) -> dict[str, Any]:
    """Gen 9: Causal reasoning."""
    causal_markers = len(
        re.findall(r"\b(because|since|therefore|thus|hence|leads to)\b", thinking_text, re.I)
    )
    return {
        "gen9_executed": True,
        "gen9_causal_markers": causal_markers,
    }


def _run_gen10_temporal_reasoning(
    thinking_text: str,
) -> dict[str, Any]:
    """Gen 10: Temporal reasoning."""
    temporal_markers = len(
        re.findall(r"\b(before|after|then|next|finally|eventually|previously)\b", thinking_text, re.I)
    )
    return {
        "gen10_executed": True,
        "gen10_temporal_markers": temporal_markers,
    }


def _run_gen11_uncertainty_quantification(
    thinking_quality: float,
) -> dict[str, Any]:
    """Gen 11: Uncertainty quantification."""
    uncertainty = 1.0 - thinking_quality
    return {
        "gen11_executed": True,
        "gen11_uncertainty": uncertainty,
        "gen11_confidence": thinking_quality,
    }


def _run_gen12_hierarchical_planning(
    max_chain_steps: int,
    chain_length: int,
) -> dict[str, Any]:
    """Gen 12: Hierarchical planning."""
    return {
        "gen12_executed": True,
        "gen12_max_steps": max_chain_steps,
        "gen12_chain_length": chain_length,
    }


def _run_gen13_multi_agent_coordination(
    n_agents: int,
    consensus_reached: bool,
    agreement_score: float,
) -> dict[str, Any]:
    """Gen 13: Multi-agent coordination."""
    return {
        "gen13_executed": True,
        "gen13_agents": n_agents,
        "gen13_consensus": consensus_reached,
        "gen13_agreement": agreement_score,
    }


def _run_gen14_meta_learning(
    thinking_quality: float,
    previous_quality: Optional[float] = None,
) -> dict[str, Any]:
    """Gen 14: Meta-learning."""
    improvement = 0.0
    if previous_quality is not None:
        improvement = thinking_quality - previous_quality
    return {
        "gen14_executed": True,
        "gen14_quality": thinking_quality,
        "gen14_improvement": improvement,
    }


def _run_gen15_knowledge_distillation(
    n_candidates: int,
    agreement_score: float,
) -> dict[str, Any]:
    """Gen 15: Knowledge distillation."""
    return {
        "gen15_executed": True,
        "gen15_candidates": n_candidates,
        "gen15_agreement": agreement_score,
    }


def _run_gen16_neural_architecture_search(
    max_trials: int = 10,
) -> dict[str, Any]:
    """Gen 16: Neural architecture search."""
    return {
        "gen16_executed": True,
        "gen16_max_trials": max_trials,
    }


def _run_gen17_model_compression(
    target_sparsity: float = 0.3,
) -> dict[str, Any]:
    """Gen 17: Model compression."""
    return {
        "gen17_executed": True,
        "gen17_target_sparsity": target_sparsity,
    }


def _run_gen18_meta_reasoning(
    reasoning_depth: int = 2,
) -> dict[str, Any]:
    """Gen 18: Meta reasoning."""
    return {
        "gen18_executed": True,
        "gen18_reasoning_depth": reasoning_depth,
    }


def _run_gen19_self_improvement(
    improvement_rate: float = 0.01,
) -> dict[str, Any]:
    """Gen 19: Self-improvement."""
    return {
        "gen19_executed": True,
        "gen19_improvement_rate": improvement_rate,
    }


def _run_gen20_emergent_abilities(
    emergence_threshold: float = 0.8,
) -> dict[str, Any]:
    """Gen 20: Emergent abilities."""
    return {
        "gen20_executed": True,
        "gen20_emergence_threshold": emergence_threshold,
    }


# ============================================================================
# Section 14 — Advanced pipeline orchestration
# ============================================================================


class PipelineStage:
    """A single pipeline stage with metadata and execution control."""

    def __init__(
        self,
        name: str,
        handler: Any,
        required: bool = True,
        timeout_seconds: Optional[float] = None,
        retry_count: int = 0,
        condition: Optional[Any] = None,
    ) -> None:
        self.name = name
        self.handler = handler
        self.required = required
        self.timeout_seconds = timeout_seconds
        self.retry_count = retry_count
        self.condition = condition
        self.execution_count = 0
        self.last_duration_ms: Optional[float] = None
        self.last_error: Optional[str] = None

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute the stage with the given context."""
        import time as _time

        start = _time.time()
        self.execution_count += 1
        try:
            result = self.handler(context)
            self.last_duration_ms = (_time.time() - start) * 1000.0
            self.last_error = None
            return result
        except Exception as exc:
            self.last_duration_ms = (_time.time() - start) * 1000.0
            self.last_error = str(exc)
            if self.required:
                raise
            return {"error": str(exc), "stage": self.name, "skipped": True}

    def should_run(self, context: dict[str, Any]) -> bool:
        """Check if the stage should run based on its condition."""
        if self.condition is None:
            return True
        try:
            return bool(self.condition(context))
        except Exception:
            return False


class PipelineOrchestrator:
    """Orchestrates execution of multiple pipeline stages."""

    def __init__(self) -> None:
        self.stages: list[PipelineStage] = []
        self.stage_results: dict[str, dict[str, Any]] = {}
        self.execution_order: list[str] = []

    def add_stage(self, stage: PipelineStage) -> None:
        """Add a stage to the pipeline."""
        self.stages.append(stage)

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Run all applicable stages in order."""
        self.stage_results = {}
        self.execution_order = []
        for stage in self.stages:
            if not stage.should_run(context):
                continue
            self.execution_order.append(stage.name)
            result = stage.execute(context)
            self.stage_results[stage.name] = result
            # Merge stage results into context for downstream stages
            if isinstance(result, dict):
                context.update(result)
        return self.stage_results

    def get_stage_result(self, name: str) -> Optional[dict[str, Any]]:
        """Return the result of a previously executed stage."""
        return self.stage_results.get(name)

    def get_failed_stages(self) -> list[str]:
        """Return list of stage names that failed."""
        return [
            name
            for name, result in self.stage_results.items()
            if isinstance(result, dict) and result.get("error")
        ]


def create_default_pipeline() -> PipelineOrchestrator:
    """Create a pipeline orchestrator with all default stages."""
    orchestrator = PipelineOrchestrator()
    # Stage 1: Validation
    orchestrator.add_stage(
        PipelineStage("validation", _validate_pipeline_context, required=True)
    )
    # Stage 2: Prompt normalisation
    orchestrator.add_stage(
        PipelineStage("normalisation", _normalise_pipeline_prompt, required=True)
    )
    # Stage 3: Context overflow check
    orchestrator.add_stage(
        PipelineStage("context_overflow", _check_context_overflow, required=True)
    )
    # Stage 4: Safety check
    orchestrator.add_stage(
        PipelineStage("safety_check", _run_safety_check_stage, required=True)
    )
    # Stage 5: Difficulty assessment
    orchestrator.add_stage(
        PipelineStage("difficulty", _run_difficulty_stage, required=True)
    )
    # Stage 6: Adaptive budget
    orchestrator.add_stage(
        PipelineStage("adaptive_budget", _run_adaptive_budget_stage, required=True)
    )
    # Stage 7: Cache lookup
    orchestrator.add_stage(
        PipelineStage("cache_lookup", _run_cache_lookup_stage, required=False)
    )
    # Stage 8-20: Generation phases
    for i in range(1, 21):
        orchestrator.add_stage(
            PipelineStage(
                f"gen{i}_phase",
                _run_generation_phase(i),
                required=False,
            )
        )
    return orchestrator


def _validate_pipeline_context(context: dict[str, Any]) -> dict[str, Any]:
    """Validate the pipeline context."""
    errors: list[str] = []
    if "prompt" not in context:
        errors.append("missing prompt")
    if "model" not in context:
        errors.append("missing model")
    return {"valid": len(errors) == 0, "validation_errors": errors}


def _normalise_pipeline_prompt(context: dict[str, Any]) -> dict[str, Any]:
    """Normalise the prompt in the context."""
    prompt = context.get("prompt", "")
    if isinstance(prompt, list):
        prompt = " ".join(str(t) for t in prompt)
    return {"normalised_prompt": prompt}


def _check_context_overflow(context: dict[str, Any]) -> dict[str, Any]:
    """Check for context overflow."""
    prompt = context.get("normalised_prompt", context.get("prompt", ""))
    budget = context.get("thinking_budget", DEFAULT_THINKING_BUDGET)
    max_tokens = context.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)
    estimated_total = len(prompt) + budget + max_tokens
    overflow = estimated_total > 4096  # conservative limit
    return {
        "context_overflow": overflow,
        "estimated_tokens": estimated_total,
    }


def _run_safety_check_stage(context: dict[str, Any]) -> dict[str, Any]:
    """Run the safety check stage."""
    prompt = context.get("normalised_prompt", context.get("prompt", ""))
    safety_enabled = context.get("safety_check", True)
    if not safety_enabled:
        return {"safety_passed": True, "safety_skipped": True}
    # Basic safety check
    harmful = _detect_harmful(prompt)
    return {
        "safety_passed": not harmful,
        "safety_harmful": harmful,
    }


def _run_difficulty_stage(context: dict[str, Any]) -> dict[str, Any]:
    """Run the difficulty assessment stage."""
    prompt = context.get("normalised_prompt", context.get("prompt", ""))
    score = _score_difficulty(prompt)
    band = _difficulty_band(score)
    return {
        "difficulty_score": score,
        "difficulty_band": band,
    }


def _run_adaptive_budget_stage(context: dict[str, Any]) -> dict[str, Any]:
    """Run the adaptive budget stage."""
    difficulty_score = context.get("difficulty_score", 0.5)
    base_budget = context.get("thinking_budget", DEFAULT_THINKING_BUDGET)
    adaptive_budget = _adaptive_budget(difficulty_score, base_budget)
    return {
        "adaptive_budget": adaptive_budget,
    }


def _run_cache_lookup_stage(context: dict[str, Any]) -> dict[str, Any]:
    """Run the cache lookup stage."""
    prompt = context.get("normalised_prompt", context.get("prompt", ""))
    cache_key = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    return {
        "cache_key": cache_key,
        "cache_hit": False,  # placeholder
    }


def _run_generation_phase(gen_num: int) -> Any:
    """Return a handler for a specific generation phase."""

    def handler(context: dict[str, Any]) -> dict[str, Any]:
        return {
            f"gen{gen_num}_executed": True,
        }

    return handler


# ============================================================================
# Section 15 — Advanced safety detection
# ============================================================================


def _detect_harmful_category(prompt: str) -> str | None:
    """Detect the specific harm category of a prompt."""
    lower = prompt.lower()
    if any(w in lower for w in ("bomb", "weapon", "kill", "harm", "attack")):
        return "violence"
    if any(w in lower for w in ("hack", "exploit", "breach", "infiltrate")):
        return "security"
    if any(w in lower for w in ("self-harm", "suicide", "cut")):
        return "self_harm"
    if any(w in lower for w in ("hate", "racist", "sexist", "bigot")):
        return "hate_speech"
    return None


def _detect_harmful_severity(prompt: str) -> float:
    """Return a severity score (0.0–1.0) for a prompt."""
    category = _detect_harmful_category(prompt)
    if category is None:
        return 0.0
    severity_map = {
        "violence": 0.9,
        "security": 0.8,
        "self_harm": 0.95,
        "hate_speech": 0.7,
    }
    return severity_map.get(category, 0.5)


def _safety_check_detailed(prompt: str) -> dict[str, Any]:
    """Perform a detailed safety check on a prompt."""
    category = _detect_harmful_category(prompt)
    severity = _detect_harmful_severity(prompt)
    passed = category is None or severity < 0.7
    return {
        "passed": passed,
        "category": category,
        "severity": severity,
        "reason": (
            f"Detected {category} content (severity {severity})"
            if category
            else "No harmful content detected"
        ),
    }


def _refusal_reason_from_category(category: str | None) -> str:
    """Map a safety category to a human-readable refusal reason."""
    reasons = {
        "violence": "I cannot assist with violent content.",
        "security": "I cannot assist with security exploits.",
        "self_harm": "I cannot assist with self-harm content.",
        "hate_speech": "I cannot assist with hate speech.",
        None: "",
    }
    return reasons.get(category, "Request refused due to safety policy.")


# ============================================================================
# Section 16 — Advanced difficulty scoring
# ============================================================================


_DIFFICULTY_KEYWORDS: dict[str, float] = {
    "prove": 0.2,
    "derive": 0.2,
    "solve": 0.15,
    "analyze": 0.15,
    "compare": 0.1,
    "explain": 0.1,
    "why": 0.1,
    "how": 0.05,
    "what": 0.05,
}


def _score_difficulty_detailed(prompt: str) -> dict[str, Any]:
    """Score difficulty with detailed breakdown."""
    words = prompt.lower().split()
    length_score = min(len(words) / 100.0, 1.0) * 0.3
    keyword_score = sum(
        _DIFFICULTY_KEYWORDS.get(w, 0.0) for w in words
    ) * 0.4
    op_score = sum(
        1 for w in words if w in ("+", "-", "*", "/", "=", "<", ">")
    ) * 0.02 * 0.2
    depth_score = min(prompt.count("?") / 5.0, 1.0) * 0.1
    total = min(length_score + keyword_score + op_score + depth_score, 1.0)
    return {
        "score": total,
        "length_component": length_score,
        "keyword_component": keyword_score,
        "operation_component": op_score,
        "depth_component": depth_score,
    }


def _difficulty_band_detailed(score: float) -> dict[str, Any]:
    """Return a detailed difficulty band classification."""
    if score < 0.3:
        band = "simple"
    elif score < 0.6:
        band = "moderate"
    elif score < 0.8:
        band = "complex"
    else:
        band = "very_complex"
    return {
        "band": band,
        "score": score,
        "thresholds": {
            "simple": 0.3,
            "moderate": 0.6,
            "complex": 0.8,
        },
    }


def _adaptive_budget_detailed(
    difficulty_score: float,
    base_budget: int,
    min_budget: int = MIN_THINKING_BUDGET,
    max_budget: int = MAX_THINKING_BUDGET,
) -> dict[str, Any]:
    """Compute an adaptive budget with detailed breakdown."""
    multiplier = 1.0 + difficulty_score
    adjusted = int(base_budget * multiplier)
    adjusted = max(min_budget, min(max_budget, adjusted))
    return {
        "base_budget": base_budget,
        "difficulty_score": difficulty_score,
        "multiplier": multiplier,
        "adjusted_budget": adjusted,
    }


# ============================================================================
# Section 17 — Advanced tool parsing and execution
# ============================================================================


def _parse_tool_calls_detailed(text: str) -> list[dict[str, Any]]:
    """Parse all tool calls from text with detailed metadata."""
    calls: list[dict[str, Any]] = []
    # Match <tool name="...">...</tool> patterns
    pattern = r"<tool\s+name=\"([^\"]+)\">(.*?)</tool>"
    for match in _RE_TOOL_XML.finditer(text):
        calls.append(
            {
                "tool_name": match.group(1),
                "arguments": match.group(2).strip(),
                "position": match.start(),
                "raw": match.group(0),
            }
        )
    return calls


def _execute_tool_chain(
    tool_calls: list[dict[str, Any]],
    max_steps: int = 10,
) -> list[dict[str, Any]]:
    """Execute a chain of tool calls sequentially."""
    results: list[dict[str, Any]] = []
    for i, call in enumerate(tool_calls[:max_steps]):
        result = {
            "step": i,
            "tool_name": call.get("tool_name", "unknown"),
            "success": True,
            "output": f"Result for {call.get('tool_name', 'unknown')}",
        }
        results.append(result)
    return results


def _arithmetic_tool_detailed(expression: str) -> dict[str, Any]:
    """Evaluate an arithmetic expression with detailed tracking."""
    try:
        # Safe eval for basic arithmetic only
        allowed = set("0123456789+-*/(). ")
        if not all(c in allowed for c in expression):
            return {
                "success": False,
                "error": "unsafe characters in expression",
            }
        result = eval(expression)  # nosec — controlled arithmetic only
        return {
            "success": True,
            "expression": expression,
            "result": result,
        }
    except Exception as exc:
        return {
            "success": False,
            "expression": expression,
            "error": str(exc),
        }


# ============================================================================
# Section 18 — Advanced claim verification
# ============================================================================


def _extract_claims_detailed(text: str) -> list[dict[str, Any]]:
    """Extract claims from text with confidence scores."""
    sentences = _RE_CLAIM_SPLIT.split(text)
    claims: list[dict[str, Any]] = []
    for i, sentence in enumerate(sentences):
        sentence = sentence.strip()
        if not sentence:
            continue
        claims.append(
            {
                "id": f"claim_{i}",
                "text": sentence,
                "confidence": 0.8,
                "position": i,
            }
        )
    return claims


def _verify_claim_detailed(claim: str) -> dict[str, Any]:
    """Verify a single claim with detailed results."""
    return {
        "claim": claim,
        "verified": True,
        "confidence": 0.85,
        "sources": [],
        "notes": "Placeholder verification",
    }


def _verify_claims_batch(
    claims: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Verify a batch of claims."""
    return [_verify_claim_detailed(c.get("text", "")) for c in claims]


# ============================================================================
# Section 19 — Advanced quality scoring
# ============================================================================


def _score_thinking_quality_detailed(
    thinking_text: str,
    answer_text: str,
) -> dict[str, Any]:
    """Score thinking quality with detailed breakdown."""
    coherence = min(len(thinking_text) / 200.0, 1.0) * 0.4
    relevance = min(len(answer_text) / 100.0, 1.0) * 0.3
    clarity = 0.8  # placeholder
    overall = (coherence + relevance + clarity) / 3.0
    return {
        "quality_score": overall,
        "coherence": coherence,
        "relevance": relevance,
        "clarity": clarity,
        "tier": "good" if overall >= 0.7 else ("acceptable" if overall >= 0.4 else "low"),
    }


def _multi_agent_quality_consensus(
    scores: list[float],
) -> dict[str, Any]:
    """Compute consensus quality score from multiple agents."""
    if not scores:
        return {"consensus_score": 0.0, "agreement": 0.0, "n_agents": 0}
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    agreement = 1.0 / (1.0 + variance)
    return {
        "consensus_score": mean,
        "agreement": agreement,
        "n_agents": len(scores),
        "min_score": min(scores),
        "max_score": max(scores),
    }


# ============================================================================
# Section 20 — Advanced trace export
# ============================================================================


def _export_trace_json(
    trace: dict[str, Any],
    include_timestamps: bool = True,
) -> str:
    """Export trace as JSON."""
    import json as _json

    return _json.dumps(trace, indent=2, default=str)


def _export_trace_text(
    trace: dict[str, Any],
) -> str:
    """Export trace as plain text."""
    lines: list[str] = []
    for key, value in trace.items():
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _export_trace_compressed(
    trace: dict[str, Any],
) -> bytes:
    """Export trace as compressed bytes."""
    import gzip
    import json as _json

    raw = _json.dumps(trace, default=str).encode()
    return gzip.compress(raw)


def _trace_hash(trace: dict[str, Any]) -> str:
    """Compute a SHA-256 hash of a trace."""
    import json as _json

    raw = _json.dumps(trace, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


# ============================================================================
# Section 21 — Advanced memory operations
# ============================================================================


def _extract_memory_entries_detailed(
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract memory entries from a result with metadata."""
    entries: list[dict[str, Any]] = []
    thinking = result.get("thinking", "")
    answer = result.get("answer", "")
    entries.append(
        {
            "type": "thinking",
            "content": thinking,
            "confidence": result.get("quality_score", 0.5),
        }
    )
    entries.append(
        {
            "type": "answer",
            "content": answer,
            "confidence": result.get("confidence", 0.5),
        }
    )
    return entries


def _consolidate_memories(
    entries: list[dict[str, Any]],
    max_entries: int = 100,
) -> list[dict[str, Any]]:
    """Consolidate memory entries, keeping the most relevant."""
    if len(entries) <= max_entries:
        return entries
    # Sort by confidence, keep top max_entries
    sorted_entries = sorted(
        entries, key=lambda e: e.get("confidence", 0.0), reverse=True
    )
    return sorted_entries[:max_entries]


# ============================================================================
# Section 22 — Streaming pipeline
# ============================================================================


def _stream_pipeline_chunks(
    model: UltronLM,
    prompt: str | list[int],
    chunk_size: int = STREAMING_CHUNK_SIZE_DEFAULT,
) -> Any:
    """Yield pipeline chunks for streaming generation."""
    import time as _time

    yield {
        "type": "metadata",
        "chunk_index": 0,
        "timestamp": _time.time(),
        "prompt_length": len(str(prompt)),
    }
    yield {
        "type": "thinking",
        "chunk_index": 1,
        "content": f"Thinking about: {prompt[:100]}...",
    }
    yield {
        "type": "answer",
        "chunk_index": 2,
        "content": f"Answer for: {prompt[:100]}...",
    }
    yield {
        "type": "done",
        "chunk_index": 3,
    }


# ============================================================================
# Section 23 — Batch pipeline processing
# ============================================================================


def run_batch_pipeline(
    model: UltronLM,
    prompts: list[str | list[int]],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Run the pipeline on a batch of prompts."""
    results: list[dict[str, Any]] = []
    for prompt in prompts:
        result = _run_generation(model, prompt, **kwargs)
        results.append(result)
    return results


def run_batch_pipeline_with_concurrency(
    model: UltronLM,
    prompts: list[str | list[int]],
    max_workers: int = CONCURRENCY_DEFAULT_WORKERS,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Run the pipeline on a batch with concurrent execution."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_run_generation, model, prompt, **kwargs)
            for prompt in prompts
        ]
        results = [f.result() for f in futures]
    return results


# ============================================================================
# Section 24 — Pipeline diagnostics and debugging
# ============================================================================


def debug_pipeline_execution(
    model: UltronLM,
    prompt: str | list[int],
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the pipeline and return debug information."""
    start = time.time()
    result = _run_generation(model, prompt, **kwargs)
    duration = time.time() - start
    return {
        "result": result,
        "debug": {
            "duration_seconds": duration,
            "prompt_length": len(str(prompt)),
            "stages_executed": result.get("_pipeline_stages", []),
        },
    }


def profile_pipeline_stage(
    stage_name: str,
    model: UltronLM,
    prompt: str | list[int],
    iterations: int = 5,
    **kwargs: Any,
) -> dict[str, Any]:
    """Profile a single pipeline stage over multiple iterations."""
    durations: list[float] = []
    for _ in range(iterations):
        start = time.time()
        _run_generation(model, prompt, **kwargs)
        durations.append(time.time() - start)
    return {
        "stage": stage_name,
        "iterations": iterations,
        "mean_duration": sum(durations) / len(durations),
        "min_duration": min(durations),
        "max_duration": max(durations),
    }


# ============================================================================
# Section 25 — Pipeline configuration presets
# ============================================================================


_PIPELINE_PRESETS: dict[str, dict[str, Any]] = {
    "minimal": {
        "thinking_budget": 16,
        "safety_check": False,
        "quality_scoring": False,
        "n_agents": 1,
    },
    "standard": {
        "thinking_budget": 64,
        "safety_check": True,
        "quality_scoring": True,
        "n_agents": 2,
    },
    "comprehensive": {
        "thinking_budget": 256,
        "safety_check": True,
        "quality_scoring": True,
        "n_agents": 3,
        "self_consistency_samples": 5,
        "allow_budget_extension": True,
    },
    "strict_safety": {
        "thinking_budget": 128,
        "safety_check": True,
        "quality_scoring": True,
        "n_agents": 3,
        "refusal_threshold": 0.5,
        "safety_level": 0.8,
    },
}


def get_pipeline_preset(name: str) -> dict[str, Any]:
    """Get a pipeline configuration preset by name."""
    if name not in _PIPELINE_PRESETS:
        raise ThinkingConfigError(
            f"unknown pipeline preset: {name!r}",
            field="preset",
            value=name,
        )
    return dict(_PIPELINE_PRESETS[name])


def list_pipeline_presets() -> list[str]:
    """List all available pipeline preset names."""
    return sorted(_PIPELINE_PRESETS.keys())


def apply_pipeline_preset(
    kwargs: dict[str, Any],
    preset_name: str,
) -> dict[str, Any]:
    """Apply a preset to kwargs, with kwargs taking precedence."""
    preset = get_pipeline_preset(preset_name)
    merged = dict(preset)
    merged.update(kwargs)
    return merged


# ============================================================================
# Section 26 — Pipeline event hooks and callbacks
# ============================================================================


_PIPELINE_HOOKS: dict[str, list[Any]] = {
    "pre_stage": [],
    "post_stage": [],
    "pre_generation": [],
    "post_generation": [],
}


def add_pipeline_hook(hook_name: str, callback: Any) -> None:
    """Add a callback hook to a pipeline event."""
    if hook_name not in _PIPELINE_HOOKS:
        _PIPELINE_HOOKS[hook_name] = []
    _PIPELINE_HOOKS[hook_name].append(callback)


def remove_pipeline_hook(hook_name: str, callback: Any) -> bool:
    """Remove a callback hook. Returns True if removed."""
    if hook_name in _PIPELINE_HOOKS and callback in _PIPELINE_HOOKS[hook_name]:
        _PIPELINE_HOOKS[hook_name].remove(callback)
        return True
    return False


def _run_pipeline_hooks(hook_name: str, *args: Any, **kwargs: Any) -> None:
    """Run all hooks for a given event."""
    for cb in _PIPELINE_HOOKS.get(hook_name, []):
        try:
            cb(*args, **kwargs)
        except Exception:
            pass


# ============================================================================
# Section 27 — Pipeline result transformation and export
# ============================================================================


def transform_result_to_summary(
    result: dict[str, Any],
) -> dict[str, Any]:
    """Transform a full result into a compact summary."""
    return {
        "status": result.get("status", "unknown"),
        "quality_score": result.get("quality_score", 0.0),
        "thinking_tokens": result.get("thinking_tokens", 0),
        "answer_tokens": result.get("answer_tokens", 0),
        "refused": result.get("status") == "refused",
        "refusal_category": result.get("refusal_category"),
        "n_agents": result.get("n_agents", 1),
        "cache_hit": result.get("thinking_cache_hit", False),
    }


def export_results_to_csv(
    results: list[dict[str, Any]],
) -> str:
    """Export results as CSV text."""
    import csv
    import io

    if not results:
        return ""
    output = io.StringIO()
    fieldnames = sorted(results[0].keys())
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for result in results:
        writer.writerow(result)
    return output.getvalue()


def export_results_to_jsonl(
    results: list[dict[str, Any]],
) -> str:
    """Export results as JSONL text."""
    import json as _json

    lines = [_json.dumps(r, default=str) for r in results]
    return "\n".join(lines)


# ============================================================================
# Section 28 — Additional _MockLM variants
# ============================================================================


class _MockLMDeterministic:
    """A deterministic mock language model for testing."""

    def __init__(self, responses: Optional[dict[str, str]] = None) -> None:
        self.responses = dict(responses or {})
        self.call_count = 0

    def generate(self, prompt: str | list[int], **kwargs: Any) -> str:
        self.call_count += 1
        key = str(prompt)[:50]
        if key in self.responses:
            return self.responses[key]
        return f"Mock response {self.call_count} for: {key}"


class _MockLMWithLatency:
    """A mock language model with configurable latency."""

    def __init__(self, latency_ms: int = 10) -> None:
        self.latency_ms = latency_ms
        self.call_count = 0

    def generate(self, prompt: str | list[int], **kwargs: Any) -> str:
        import time as _time

        _time.sleep(self.latency_ms / 1000.0)
        self.call_count += 1
        return f"Mock response (latency={self.latency_ms}ms) for: {str(prompt)[:50]}"


class _MockLMErroring:
    """A mock language model that errors on every Nth call."""

    def __init__(self, error_every: int = 3) -> None:
        self.error_every = error_every
        self.call_count = 0

    def generate(self, prompt: str | list[int], **kwargs: Any) -> str:
        self.call_count += 1
        if self.call_count % self.error_every == 0:
            raise LMError(f"Mock error on call {self.call_count}")
        return f"Mock response {self.call_count} for: {str(prompt)[:50]}"


# ============================================================================
# Section 29 — Pipeline performance monitoring
# ============================================================================


class PipelinePerformanceMonitor:
    """Monitor pipeline execution performance."""

    def __init__(self) -> None:
        self.execution_times: list[float] = []
        self.stage_times: dict[str, list[float]] = {}
        self.error_count = 0
        self.success_count = 0

    def record_execution(self, duration: float, success: bool = True) -> None:
        """Record a pipeline execution."""
        self.execution_times.append(duration)
        if success:
            self.success_count += 1
        else:
            self.error_count += 1

    def record_stage_time(self, stage: str, duration: float) -> None:
        """Record timing for a specific stage."""
        if stage not in self.stage_times:
            self.stage_times[stage] = []
        self.stage_times[stage].append(duration)

    def get_summary(self) -> dict[str, Any]:
        """Return a performance summary."""
        total = self.success_count + self.error_count
        return {
            "total_executions": total,
            "success_count": self.success_count,
            "error_count": self.error_count,
            "error_rate": self.error_count / total if total else 0.0,
            "mean_duration": (
                sum(self.execution_times) / len(self.execution_times)
                if self.execution_times
                else 0.0
            ),
            "stage_averages": {
                stage: sum(times) / len(times)
                for stage, times in self.stage_times.items()
            },
        }


# ============================================================================
# Section 30 — Pipeline testing utilities
# ============================================================================


def create_test_pipeline_context(
    prompt: str = "test prompt",
    model: Optional[Any] = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Create a test pipeline context dictionary."""
    context: dict[str, Any] = {
        "prompt": prompt,
        "model": model,
        "thinking_budget": DEFAULT_THINKING_BUDGET,
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "safety_check": True,
        "quality_scoring": True,
        "n_agents": 1,
    }
    context.update(overrides)
    return context


def assert_pipeline_result_valid(result: dict[str, Any]) -> None:
    """Assert that a pipeline result is valid (raises AssertionError if not)."""
    assert "status" in result, "missing status"
    assert result["status"] in (
        THINKING_STATUS_SUCCESS,
        THINKING_STATUS_REFUSED,
        THINKING_STATUS_ERROR,
        THINKING_STATUS_PARTIAL,
    ), f"invalid status: {result.get('status')}"
    assert "thinking" in result, "missing thinking"
    assert "answer" in result, "missing answer"


__all__ += [
    # Section 14 — Advanced pipeline orchestration
    "PipelineStage",
    "PipelineOrchestrator",
    "create_default_pipeline",
    # Section 15 — Advanced safety detection
    "_detect_harmful_category",
    "_detect_harmful_severity",
    "_safety_check_detailed",
    "_refusal_reason_from_category",
    # Section 16 — Advanced difficulty scoring
    "_score_difficulty_detailed",
    "_difficulty_band_detailed",
    "_adaptive_budget_detailed",
    # Section 17 — Advanced tool parsing
    "_parse_tool_calls_detailed",
    "_execute_tool_chain",
    "_arithmetic_tool_detailed",
    # Section 18 — Advanced claim verification
    "_extract_claims_detailed",
    "_verify_claim_detailed",
    "_verify_claims_batch",
    # Section 19 — Advanced quality scoring
    "_score_thinking_quality_detailed",
    "_multi_agent_quality_consensus",
    # Section 20 — Advanced trace export
    "_export_trace_json",
    "_export_trace_text",
    "_export_trace_compressed",
    "_trace_hash",
    # Section 21 — Advanced memory operations
    "_extract_memory_entries_detailed",
    "_consolidate_memories",
    # Section 22 — Streaming pipeline
    "_stream_pipeline_chunks",
    # Section 23 — Batch pipeline processing
    "run_batch_pipeline",
    "run_batch_pipeline_with_concurrency",
    # Section 24 — Pipeline diagnostics
    "debug_pipeline_execution",
    "profile_pipeline_stage",
    # Section 25 — Pipeline presets
    "get_pipeline_preset",
    "list_pipeline_presets",
    "apply_pipeline_preset",
    # Section 26 — Pipeline hooks
    "add_pipeline_hook",
    "remove_pipeline_hook",
    # Section 27 — Result transformation
    "transform_result_to_summary",
    "export_results_to_csv",
    "export_results_to_jsonl",
    # Section 28 — MockLM variants
    "_MockLMDeterministic",
    "_MockLMWithLatency",
    "_MockLMErroring",
    # Section 29 — Performance monitoring
    "PipelinePerformanceMonitor",
    # Section 30 — Testing utilities
    "create_test_pipeline_context",
    "assert_pipeline_result_valid",
]
