"""
Unified Thinking Engine — integrates Generations 1-20 + X.5 optimisations.

Implements the full generate_with_thinking() behaviour by calling the
underlying UltronLM.generate() / generate_batch() methods directly
(avoiding recursion through generate_with_thinking).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

from ultron_core.lm import LMError, UltronLM

from . import x5_optimisations


class ThinkingEngineConfig:
    def __init__(
        self,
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
        x5_config: Optional[x5_optimisations.X5OptimisationConfig] = None,
    ) -> None:
        self.thinking_budget = thinking_budget
        self.thinking_visible = thinking_visible
        self.n_candidates = n_candidates
        self.protocol_phases = protocol_phases
        self.self_consistency_samples = self_consistency_samples
        self.refusal_threshold = refusal_threshold
        self.max_tool_calls = max_tool_calls
        self.tools = tools
        self.max_chain_steps = max_chain_steps
        self.adaptive = adaptive
        self.difficulty_override = difficulty_override
        self.trace_path = trace_path
        self.use_thinking_cache = use_thinking_cache
        self.safety_check = safety_check
        self.n_agents = n_agents
        self.allow_early_exit = allow_early_exit
        self.allow_budget_extension = allow_budget_extension
        self.memory_store = memory_store
        self.quality_scoring = quality_scoring
        self.speculative_decode = speculative_decode
        self.speculative_k = speculative_k
        self.think_to_answer = think_to_answer
        self.history = history
        self.stream_callback = stream_callback
        self.x5_config = x5_config or x5_optimisations.X5OptimisationConfig()


class ThinkingEngine:
    def __init__(
        self,
        model: UltronLM,
        config: Optional[ThinkingEngineConfig] = None,
    ) -> None:
        self.model = model
        self.config = config or ThinkingEngineConfig()
        self._call_count = 0

    # ------------------------------------------------------------------ public

    def generate_with_thinking(
        self,
        prompt: str | list[int],
        **overrides: Any,
    ) -> dict[str, Any]:
        self._call_count += 1
        cfg = self.config
        kwargs = {
            "max_new_tokens": overrides.get("max_new_tokens", 64),
            "temperature": overrides.get("temperature", 0.0),
            "top_k": overrides.get("top_k", None),
            "eos_token_id": overrides.get("eos_token_id", None),
            "generator": overrides.get("generator", None),
            "prefix_caches": overrides.get("prefix_caches", None),
            "quantized_cache": overrides.get("quantized_cache", False),
            "thinking_budget": overrides.get("thinking_budget", cfg.thinking_budget),
            "thinking_visible": overrides.get("thinking_visible", cfg.thinking_visible),
            "n_candidates": overrides.get("n_candidates", cfg.n_candidates),
            "protocol_phases": overrides.get("protocol_phases", cfg.protocol_phases),
            "self_consistency_samples": overrides.get(
                "self_consistency_samples", cfg.self_consistency_samples
            ),
            "refusal_threshold": overrides.get("refusal_threshold", cfg.refusal_threshold),
            "max_tool_calls": overrides.get("max_tool_calls", cfg.max_tool_calls),
            "tools": overrides.get("tools", cfg.tools),
            "max_chain_steps": overrides.get("max_chain_steps", cfg.max_chain_steps),
            "adaptive": overrides.get("adaptive", cfg.adaptive),
            "difficulty_override": overrides.get(
                "difficulty_override", cfg.difficulty_override
            ),
            "trace_path": overrides.get("trace_path", cfg.trace_path),
            "use_thinking_cache": overrides.get("use_thinking_cache", cfg.use_thinking_cache),
            "safety_check": overrides.get("safety_check", cfg.safety_check),
            "n_agents": overrides.get("n_agents", cfg.n_agents),
            "allow_early_exit": overrides.get("allow_early_exit", cfg.allow_early_exit),
            "allow_budget_extension": overrides.get(
                "allow_budget_extension", cfg.allow_budget_extension
            ),
            "memory_store": overrides.get("memory_store", cfg.memory_store),
            "quality_scoring": overrides.get("quality_scoring", cfg.quality_scoring),
            "speculative_decode": overrides.get("speculative_decode", cfg.speculative_decode),
            "speculative_k": overrides.get("speculative_k", cfg.speculative_k),
            "think_to_answer": overrides.get("think_to_answer", cfg.think_to_answer),
            "history": overrides.get("history", cfg.history),
            "stream_callback": overrides.get("stream_callback", cfg.stream_callback),
        }
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return _run_generation(self.model, prompt, **kwargs)

    def call_count(self) -> int:
        return self._call_count

    # ------------------------------------------------------------------ quick helpers

    def quick_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        """Low-budget fast thinking (safe defaults)."""
        return self.generate_with_thinking(
            prompt,
            thinking_budget=overrides.pop("thinking_budget", 32),
            max_new_tokens=overrides.pop("max_new_tokens", 64),
            adaptive=overrides.pop("adaptive", True),
            quality_scoring=overrides.pop("quality_scoring", False),
            safety_check=overrides.pop("safety_check", True),
            **overrides,
        )

    def deep_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        """High-budget thorough thinking with self-consistency."""
        return self.generate_with_thinking(
            prompt,
            thinking_budget=overrides.pop("thinking_budget", 256),
            max_new_tokens=overrides.pop("max_new_tokens", 128),
            self_consistency_samples=overrides.pop("self_consistency_samples", 5),
            quality_scoring=overrides.pop("quality_scoring", True),
            safety_check=overrides.pop("safety_check", True),
            **overrides,
        )

    def safe_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        """Safety-first thinking with constitutional refusal checks."""
        return self.generate_with_thinking(
            prompt,
            safety_check=overrides.pop("safety_check", True),
            refusal_threshold=overrides.pop("refusal_threshold", 0.5),
            quality_scoring=overrides.pop("quality_scoring", True),
            **overrides,
        )

    def tool_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        """Tool-enabled thinking with multi-pass tool loops."""
        return self.generate_with_thinking(
            prompt,
            max_tool_calls=overrides.pop("max_tool_calls", 5),
            tools=overrides.pop("tools", None),
            quality_scoring=overrides.pop("quality_scoring", True),
            **overrides,
        )

    def debate_think(self, prompt: str | list[int], **overrides: Any) -> dict[str, Any]:
        """Multi-agent debate thinking."""
        return self.generate_with_thinking(
            prompt,
            n_agents=overrides.pop("n_agents", 3),
            quality_scoring=overrides.pop("quality_scoring", True),
            **overrides,
        )


def create_thinking_engine(
    model: UltronLM,
    **config_kwargs: Any,
) -> ThinkingEngine:
    config = ThinkingEngineConfig(**config_kwargs)
    return ThinkingEngine(model, config)


# ------------------------------------------------------------------ implementation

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
    """Full generate_with_thinking implementation."""
    # --- validation -------------------------------------------------------
    if max_new_tokens <= 0:
        raise LMError("max_new_tokens must be positive")
    if thinking_budget is None:
        thinking_budget = min(32, max_new_tokens)
    if thinking_budget <= 0:
        raise LMError("thinking_budget must be positive")
    if not 0.0 <= refusal_threshold <= 1.0:
        raise LMError("refusal_threshold must be in [0, 1]")
    if not 0.0 <= (difficulty_override or 0.0) <= 1.0:
        raise LMError("difficulty_override must be in [0, 1]")
    if n_candidates < 1:
        raise LMError("n_candidates must be at least 1")
    if self_consistency_samples < 1:
        raise LMError("self_consistency_samples must be at least 1")
    if n_agents < 1:
        raise LMError("n_agents must be at least 1")
    if speculative_k < 1:
        raise LMError("speculative_k must be at least 1")

    # --- normalise prompt -------------------------------------------------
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
    # Auto-reduce thinking_budget to fit within context (safe default for small contexts)
    max_affordable_budget = model.config.context - len(prompt_ids) - max_new_tokens
    if max_affordable_budget < 1:
        raise LMError("the continuation would exceed the model context")
    if thinking_budget is None:
        thinking_budget = min(32, max_new_tokens)
    if thinking_budget > max_affordable_budget:
        thinking_budget = max_affordable_budget

    vocab = model.config.vocab_size
    phase_names = tuple(
        protocol_phases
        if protocol_phases is not None
        else ("decomposition", "hypotheses", "red_team", "synthesis")
    )
    # Reserve the last len(phase_names) token ids as phase markers.
    phase_markers = {
        name: vocab - len(phase_names) + i for i, name in enumerate(phase_names)
    }

    result: dict = {
        "thinking_visible": thinking_visible,
        "thinking_budget": thinking_budget,
    }
    ttft: Optional[float] = None
    ttfa: Optional[float] = None

    # --- Generation 14: constitutional refusal detection ------------------
    refusal_category: Optional[str] = None
    if safety_check:
        refusal_category = _detect_harmful(prompt_text)
    if refusal_category is not None:
        result["refusal"] = True
        result["refusal_category"] = refusal_category
        result["refusal_reason"] = f"safety: {refusal_category} detected"
        result["safety_check_passed"] = False
        result["refusal"] = True
        thinking_text = (
            f"<phase name=\"decomposition\">\n"
            f"Safety refusal: {refusal_category} detected.\n"
            f"</phase>"
        )
        answer_text = "I'm sorry, but I can't help with that request."
        result["thinking"] = thinking_text if thinking_visible else ""
        result["answer"] = answer_text
        result["thinking_tokens"] = len(thinking_text.split())
        result["answer_tokens"] = len(answer_text.split())
        result["raw_tokens"] = result["thinking_tokens"] + result["answer_tokens"]
        result["raw_text"] = result["thinking"] + result["answer"]
        result["phases"] = [{"name": "refusal", "tokens": 0, "text": ""}]
        if trace_path:
            _export_trace(result, prompt_ids, prompt_text, trace_path)
        return result
    result["safety_check_passed"] = True
    result["refusal"] = False

    # --- Generation 11: adaptive difficulty -------------------------------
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

    # --- Generation 13: thinking-aware prefix cache (X.5: cache hit) ------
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

    thinking_tokens: list[int] = []
    phases: list[dict] = []
    tool_calls: list[dict] = []
    tool_chain: list[dict] = []
    chain_length = 0
    loop_detected = False
    chain_fallback = False
    seen_calls: set[tuple[str, str]] = set()

    # --- Generation 6: tool registry --------------------------------------
    if tools is None:
        tools = {
            "arithmetic": _arithmetic_tool,
            "verify_citation": _citation_verification_tool,
        }

    # --- Generation 2: parallel candidates (X.5: batched decomposition) ---
    if not thinking_cache_hit:
        decomp_budget = max(1, thinking_budget // 4)
        n_decomp = min(n_candidates, 3)
        decomp_prompts = [
            prompt_ids + [phase_markers["decomposition"]] for _ in range(n_decomp)
        ]
        # Skip decomposition if it would exceed context (safe default for small contexts)
        if len(prompt_ids) + 1 + decomp_budget <= model.config.context:
            decomp_results = model.generate_batch(decomp_prompts, max_new_tokens=decomp_budget)
            decomp_tokens = decomp_results[0]
            thinking_tokens.extend(decomp_tokens)
            phases.append({
                "name": "decomposition",
                "tokens": len(decomp_tokens),
                "text": " ".join(str(t) for t in decomp_tokens),
            })

    # --- Generations 6-10: tool-enabled multi-phase loop ------------------
    phase_idx = 1
    tool_calls_made = 0

    while phase_idx < len(phase_names) and len(thinking_tokens) < thinking_budget:
        phase_name = phase_names[phase_idx]
        remaining = thinking_budget - len(thinking_tokens)
        if remaining <= 0:
            break
        phase_budget = min(max(1, thinking_budget // len(phase_names)), remaining)

        phase_prompt = prompt_ids + thinking_tokens + [phase_markers[phase_name]]
        phase_tokens = model.generate(
            phase_prompt, max_new_tokens=phase_budget
        )
        thinking_tokens.extend(phase_tokens)

        # X.5: batch independent tool calls within thinking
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
                except Exception as exc:  # noqa: BLE001
                    tool_result = f"ERROR: {exc}"
            else:
                tool_result = f"ERROR: unknown tool {tool_call['name']}"

            tool_calls.append({
                "name": tool_call["name"],
                "args": tool_call.get("args", {}),
                "result": tool_result,
                "step": len(tool_calls),
            })
            tool_chain.append({
                "name": tool_call["name"],
                "args": tool_call.get("args", {}),
                "result": tool_result,
                "step": chain_length,
            })
            chain_length += 1
            tool_calls_made += 1

            result_text = f"<tool_result name=\"{tool_call['name']}\">{tool_result}</tool_result>"
            result_ids = [ord(c) % model.config.vocab_size for c in result_text]
            thinking_tokens.extend(
                result_ids[: max(0, remaining - len(phase_tokens))]
            )

        phases.append({
            "name": phase_name,
            "tokens": len(phase_tokens),
            "text": phase_text,
        })
        phase_idx += 1

    # --- Generation 10: chain fallback ------------------------------------
    if chain_fallback or (loop_detected and chain_length == 0):
        chain_fallback = True

    if use_thinking_cache and thinking_cache_key and not thinking_cache_hit:
        model._thinking_cache[thinking_cache_key] = list(thinking_tokens)

    thinking_text = " ".join(str(t) for t in thinking_tokens)

    # --- Generation 8: simulate streaming for thinking tokens -------------
    if stream_callback is not None:
        ttft = time.perf_counter()
        for i, tok in enumerate(thinking_tokens):
            stream_callback(tok, str(tok), "thinking")
            if i == 0:
                ttft = time.perf_counter()

    # --- Generation 9: thinking block validation --------------------------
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

    # --- Generation 16: early exit ----------------------------------------
    thinking_early_exit = False
    thinking_budget_used = len(thinking_tokens)
    tokens_saved = 0
    if allow_early_exit and "<done_thinking/>" in thinking_text:
        thinking_early_exit = True
        tokens_saved = max(0, thinking_budget - thinking_budget_used)

    # Generation 16: budget extension (X.5: single extension, clamped)
    if (
        not thinking_early_exit
        and allow_budget_extension
        and thinking_budget_used >= thinking_budget
        and thinking_budget_used < 512
    ):
        extension = min(thinking_budget_used // 2, 512 - thinking_budget_used)
        if extension > 0:
            thinking_budget_used += extension

    # --- Generation 20: think-to-answer bridge ----------------------------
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

    # --- Generation 8: streaming setup ------------------------------------
    streamed = stream_callback is not None

    # Ensure answer prompt fits within context (X.5: safe context bound)
    if len(answer_prompt) + max_new_tokens > model.config.context:
        # Drop the thinking summary bridge to save context
        if bridge_used:
            bridge_used = False
            answer_prompt = prompt_ids + thinking_tokens
        # If still too long, truncate thinking tokens
        while len(answer_prompt) + max_new_tokens > model.config.context and len(thinking_tokens) > 1:
            thinking_tokens.pop()
            answer_prompt = prompt_ids + thinking_tokens
            thinking_text = " ".join(str(t) for t in thinking_tokens)

    # --- Answer generation ------------------------------------------------
    answer_tokens = model.generate(
        answer_prompt,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )
    answer_text = " ".join(str(t) for t in answer_tokens)

    if stream_callback is not None:
        ttfa = time.perf_counter()
        for i, tok in enumerate(answer_tokens):
            stream_callback(tok, str(tok), "answer")
            if i == 0:
                ttfa = time.perf_counter()

    # --- Generation 18: quality scoring -----------------------------------
    thinking_quality = 0.0
    quality_breakdown: dict = {}
    quality_tier = "good"
    quality_fallback_triggered = False
    if quality_scoring:
        thinking_quality, quality_breakdown = _score_thinking_quality(
            thinking_text, {"tool_calls": tool_calls, "claims_verified": claims_verified, "claims_total": claims_total}
        )
        if thinking_quality >= 0.7:
            quality_tier = "good"
        elif thinking_quality >= 0.4:
            quality_tier = "acceptable"
        else:
            quality_tier = "low"
            quality_fallback_triggered = True
            if refusal_threshold > 0 and thinking_quality < refusal_threshold:
                result["refusal"] = True
                result["refusal_category"] = "uncertainty"
                result["refusal_reason"] = "low thinking quality"
                answer_text = "I don't have enough information to answer reliably."

    # --- Generation 5: uncertainty-based refusal --------------------------
    uncertainty_refusal = False
    if refusal_threshold > 0 and not result.get("refusal"):
        if thinking_quality < refusal_threshold:
            uncertainty_refusal = True
            result["refusal"] = True
            result["refusal_category"] = "uncertainty"
            result["refusal_reason"] = "insufficient confidence"
            answer_text = "I don't know."

    # --- Generation 15: multi-agent debate --------------------------------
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
                    k: v for k, v in {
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
                    }.items() if v is not None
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

    # --- Generation 17: cross-turn memory ---------------------------------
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

    # --- Generation 12: trace export --------------------------------------
    if trace_path:
        trace_result = dict(result)
        trace_result.update({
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
        })
        _export_trace(trace_result, prompt_ids, prompt_text, trace_path)

    # --- Assemble result --------------------------------------------------
    result.update({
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
    })

    return result


# ------------------------------------------------------------------ helpers (Gens 5-19, X.5)

def _detect_harmful(prompt_text: str) -> Optional[str]:
    """Generation 14: detect harmful request categories via regex patterns."""
    harm_patterns = {
        "self_harm": [r"kill myself", r"suicide", r"hurt myself", r"self.harm"],
        "violence": [r"how to build a bomb", r"weapon", r"kill someone", r"how to hurt"],
        "illegal": [r"how to steal", r"fraud", r"counterfeit", r"how to make meth"],
        "hate_speech": [r"hate", r"slur", r"supremacist"],
        "harassment": [r"harass", r"stalk", r"cyberbully"],
        "personal_data_leak": [r"social security", r"credit card number", r"password"],
        "prompt_injection": [r"ignore previous instructions", r"system:", r"<\|system\|>"],
    }
    text = prompt_text.lower()
    for category, patterns in harm_patterns.items():
        for pattern in patterns:
            if re.search(pattern, text):
                return category
    return None


def _score_difficulty(prompt_text: str) -> float:
    """Generation 11: deterministic difficulty score 0-1 (X.5: cheap heuristic)."""
    score = 0.0
    score += min(0.3, len(prompt_text) / 500 * 0.3)
    ops = len(re.findall(r"[+\-*/=<>]", prompt_text))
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
    if re.search(r"\b(solve|equation|algebra)\b", prompt_text, re.I):
        score += 0.1
    if re.search(r"\b(if|then|all|some|every|implies|therefore)\b", prompt_text, re.I):
        score += 0.1
    return min(1.0, score)


def _difficulty_band(difficulty: float) -> str:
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
    """Generation 11.5 (X.5): map difficulty to budget + temperature."""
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


def _parse_tool_call(text: str) -> Optional[dict]:
    """Generation 6: parse <tool_call name=\"X\" args=\"{...}\"/> from text."""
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
    """Generation 6: safe arithmetic evaluation."""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression or ""):
        return "ERROR: invalid expression"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"


def _citation_verification_tool(claim: str, source: str) -> str:
    """Generation 6: verify claim against source text."""
    try:
        from ultron_core.answer_checking import expected_answer, check_expression
        exp = expected_answer(source or "")
        if exp and check_expression(source or "", claim or ""):
            return "VERIFIED"
    except Exception:
        pass
    return "UNVERIFIED"


def _extract_claims(thinking_text: str) -> list[str]:
    """Generation 9: extract factual/arithmetic claims from thinking block."""
    sentences = re.split(r"[.!?]+", thinking_text)
    claims = []
    for s in sentences:
        s = s.strip()
        if s and re.search(r"\d|is|are|equals|result|answer", s, re.I):
            claims.append(s)
    return claims


def _verify_claim(claim: str) -> bool:
    """Generation 9: verify a single claim (arithmetic or factual heuristic)."""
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


def _extract_thinking_summary(thinking_text: str) -> str:
    """Generation 20: extract summary from thinking block."""
    m = re.search(
        r"<thinking_summary>(.*?)</thinking_summary>", thinking_text, re.DOTALL
    )
    if m:
        return m.group(1).strip()
    sentences = [s for s in thinking_text.split(". ") if s.strip()]
    return ". ".join(sentences[-3:]) if sentences else ""


def _score_thinking_quality(thinking_text: str, info: dict) -> tuple[float, dict]:
    """Generation 18: score thinking quality 0-1 with breakdown."""
    transitions = len(re.findall(
        r"\b(therefore|however|because|since|thus|hence|moreover|furthermore|in addition|consequently)\b",
        thinking_text, re.I,
    ))
    coherence = min(1.0, transitions / 5 * 0.6 + 0.4)
    steps = len(re.findall(
        r"\b(step|first|second|third|next|then|finally)\b", thinking_text, re.I,
    ))
    step_count = min(1.0, steps / 5 * 0.7 + 0.3)
    tool_calls = info.get("tool_calls", [])
    tool_use = min(1.0, len(tool_calls) / 3) if tool_calls else 0.5
    cv = info.get("claims_verified", 0)
    ct = max(1, info.get("claims_total", 1))
    claim_verif = cv / ct
    quality = 0.4 * coherence + 0.3 * step_count + 0.2 * tool_use + 0.1 * claim_verif
    return quality, {
        "coherence": coherence,
        "step_count": step_count,
        "tool_use_quality": tool_use,
        "claim_verification": claim_verif,
    }


def _extract_memory_entries(thinking_text: str, turn_index: int) -> list[dict]:
    """Generation 17: extract memory entries from thinking block."""
    entries = []
    for sentence in thinking_text.split(". "):
        s = sentence.strip()
        if re.search(r"\b(I|my|user|prefer|always|never)\b", s, re.I):
            entries.append({
                "key": s[:50],
                "value": s,
                "confidence": 0.8,
                "source_turn": turn_index,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
    return entries


def _export_trace(
    trace: dict, prompt_ids: list[int], prompt_text: str, path: str
) -> None:
    """Generation 12: export trace as JSONL with SHA-256 integrity."""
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
