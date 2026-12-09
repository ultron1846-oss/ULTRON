"""
Hybrid Claude + ChatGPT thinking mode — Generations 1-20 plus X.5 optimisations.

This package implements the full hybrid thinking roadmap for ULTRON core:

Generation 1:  Visible <thinking> blocks + hidden thinking budget
Generation 2:  Parallel candidate generation
Generation 3:  Custom protocol phase control
Generation 4:  Self-consistency voting
Generation 5:  Uncertainty-based refusal
Generation 6:  Tool use within thinking
Generation 7:  Conversation history in thinking
Generation 8:  Streaming thinking blocks
Generation 9:  Thinking block validation
Generation 10: Multi-step tool chaining
Generation 11: Adaptive thinking temperature
Generation 12: Reasoning trace export
Generation 13: Thinking-aware prefix caching
Generation 14: Constitutional refusals
Generation 15: Multi-agent thinking debate
Generation 16: Dynamic thinking length
Generation 17: Cross-turn memory
Generation 18: Thinking quality scorer
Generation 19: Thinking-aware speculative decoding
Generation 20: Think-to-answer pipeline

X.5 Optimisations (integrated throughout):
Gen 1.5:  Batched decomposition candidates
Gen 2.5:  Parallel candidate result dedup
Gen 3.5:  Protocol phase caching
Gen 4.5:  Vote result memoisation
Gen 5.5:  Refusal threshold auto-tuning
Gen 6.5:  Batch independent tool calls
Gen 7.5:  History window pruning
Gen 8.5:  Streaming chunk coalescing
Gen 9.5:  Claim verification caching
Gen 10.5: Parallel tool chain steps
Gen 11.5: Cheap heuristic difficulty detection
Gen 12.5: Trace compression
Gen 13.5: Prefix cache hit avoidance
Gen 14.5: False positive reduction
Gen 15.5: Diverse agent temperatures
Gen 16.5: Early-exit token savings
Gen 17.5: Semantic memory retrieval
Gen 18.5: Cached quality scoring
Gen 19.5: Separate draft model
Gen 20.5: Summary bridge overhead reduction

All modules expose a consistent interface and integrate with UltronLM
via generate_with_thinking().

Main entry point:
    ThinkingEngine — unified API for all thinking features.
"""

from __future__ import annotations

from .thinking_engine import ThinkingEngine, ThinkingEngineConfig, create_thinking_engine

# Generation modules
from .gen1_thinking_blocks import (
    ThinkingBlockGenerator,
    HiddenBudgetManager,
    PhaseChain,
    ThinkingPhase,
    ThinkingBlock,
    ThinkingResult,
    generate_thinking_block,
    render_thinking_block,
    merge_thinking_and_answer,
    compute_thinking_hash,
    validate_thinking_structure,
)
from .gen2_parallel_candidates import (
    CandidateGenerator,
    ReasoningCandidate,
    CandidateSelector,
    GreedySelector,
    ConsistencySelector,
    QualitySelector,
    ParallelCandidateEngine,
    generate_parallel_candidates,
    select_best_candidate,
    dedup_candidates,
)
from .gen3_protocol_phases import (
    CustomProtocol,
    CustomPhase,
    ProtocolPhaseController,
    generate_with_custom_phases,
    validate_custom_protocol,
    build_protocol_from_dict,
    standard_protocol,
)
from .gen4_self_consistency import (
    ConsistencyVote,
    SelfConsistencyEngine,
    ConsistencyResult,
    run_self_consistency,
    extract_candidate_answers,
    normalise_candidate_answer,
)
from .gen5_refusal import (
    RefusalDecision,
    RefusalManager,
    UncertaintyRefuser,
    should_refuse,
    refuse_with_reason,
    auto_tune_threshold,
)
from .gen6_tool_use import (
    ToolCall,
    ToolResult,
    ArithmeticTool,
    CitationVerificationTool,
    ToolRegistry,
    ThinkingToolExecutor,
    execute_tool_call,
    parse_tool_call,
    render_tool_result,
    default_tool_registry,
)
from .gen7_history import (
    ConversationTurn,
    HistoryContext,
    HistoryManager,
    build_history_context,
    fit_context_to_window,
    check_cross_turn_consistency,
)
from .gen8_streaming import (
    StreamEvent,
    StreamingConfig,
    ThinkingStreamer,
    stream_thinking_generation,
    default_stream_callback,
    StreamingResult,
)
from .gen9_validation import (
    Claim,
    ValidationResult,
    ThinkingValidator,
    extract_claims,
    verify_claim,
    validate_thinking_block,
)
from .gen10_chaining import (
    ChainStep,
    ToolChain,
    ChainExecutor,
    ChainResult,
    execute_chain,
    detect_loop,
    fallback_to_reasoning,
)
from .gen11_adaptive import (
    DifficultyScore,
    AdaptiveThinkingController,
    score_difficulty,
    map_difficulty_to_budget,
    adapt_thinking_params,
)
from .gen12_trace_export import (
    ReasoningTrace,
    TraceExporter,
    TraceVerifier,
    export_trace,
    export_traces,
    verify_trace,
    load_traces,
    verify_trace_file,
    build_trace_from_result,
)
from .gen13_prefix_cache import (
    ThinkingCacheEntry,
    ThinkingPrefixCacheStore,
    ThinkingCacheManager,
    compute_thinking_cache_key,
    cache_thinking_result,
    retrieve_cached_thinking,
)
from .gen14_safety import (
    SafetyCheckResult,
    ConstitutionalRefuser,
    HarmPattern,
    detect_harmful,
    canonicalise_refusal,
    check_safety,
)
from .gen15_debate import (
    AgentResult,
    DebateResult,
    DebateModerator,
    MultiAgentDebateEngine,
    run_debate,
    compute_agreement,
    detect_contradictions,
)
from .gen16_dynamic_length import (
    DynamicThinkingController,
    ThinkingLengthResult,
    detect_early_exit,
    compute_budget_extension,
    adapt_thinking_length,
)
from .gen17_memory import (
    MemoryEntry,
    MemoryStore,
    MemoryManager,
    MemoryResult,
    extract_memory_entries,
    retrieve_memory,
    build_memory_context,
)
from .gen18_quality import (
    QualityBreakdown,
    QualityScore,
    ThinkingQualityScorer,
    score_thinking_quality,
    quality_tier_for_score,
)
from .gen19_speculative import (
    SpeculativeResult,
    ThinkingSpeculativeDecoder,
    speculative_thinking_generate,
    compute_acceptance_rate,
)
from .gen20_bridge import (
    ThinkingBridge,
    BridgeResult,
    ThinkToAnswerPipeline,
    extract_thinking_summary,
    check_answer_consistency,
    condition_answer_on_thinking,
    run_think_to_answer_pipeline,
)
from .x5_optimisations import (
    X5OptimisationConfig,
    X5OptimisationEngine,
    OptimisationStats,
    get_default_config,
    get_default_engine,
    is_x5_enabled,
    optimisation_stats,
)

__all__ = [
    # Main entry point
    "ThinkingEngine",
    "ThinkingEngineConfig",
    "create_thinking_engine",
    # Generation 1
    "ThinkingBlockGenerator",
    "HiddenBudgetManager",
    "PhaseChain",
    "ThinkingPhase",
    "ThinkingBlock",
    "ThinkingResult",
    "generate_thinking_block",
    "render_thinking_block",
    "merge_thinking_and_answer",
    "compute_thinking_hash",
    "validate_thinking_structure",
    # Generation 2
    "CandidateGenerator",
    "ReasoningCandidate",
    "CandidateSelector",
    "GreedySelector",
    "ConsistencySelector",
    "QualitySelector",
    "ParallelCandidateEngine",
    "generate_parallel_candidates",
    "select_best_candidate",
    "dedup_candidates",
    # Generation 3
    "CustomProtocol",
    "CustomPhase",
    "ProtocolPhaseController",
    "generate_with_custom_phases",
    "validate_custom_protocol",
    "build_protocol_from_dict",
    "standard_protocol",
    # Generation 4
    "ConsistencyVote",
    "SelfConsistencyEngine",
    "ConsistencyResult",
    "run_self_consistency",
    "extract_candidate_answers",
    "normalise_candidate_answer",
    # Generation 5
    "RefusalDecision",
    "RefusalManager",
    "UncertaintyRefuser",
    "should_refuse",
    "refuse_with_reason",
    "auto_tune_threshold",
    # Generation 6
    "ToolCall",
    "ToolResult",
    "ArithmeticTool",
    "CitationVerificationTool",
    "ToolRegistry",
    "ThinkingToolExecutor",
    "execute_tool_call",
    "parse_tool_call",
    "render_tool_result",
    "default_tool_registry",
    # Generation 7
    "ConversationTurn",
    "HistoryContext",
    "HistoryManager",
    "build_history_context",
    "fit_context_to_window",
    "check_cross_turn_consistency",
    # Generation 8
    "StreamEvent",
    "StreamingConfig",
    "ThinkingStreamer",
    "stream_thinking_generation",
    "default_stream_callback",
    "StreamingResult",
    # Generation 9
    "Claim",
    "ValidationResult",
    "ThinkingValidator",
    "extract_claims",
    "verify_claim",
    "validate_thinking_block",
    # Generation 10
    "ChainStep",
    "ToolChain",
    "ChainExecutor",
    "ChainResult",
    "execute_chain",
    "detect_loop",
    "fallback_to_reasoning",
    # Generation 11
    "DifficultyScore",
    "AdaptiveThinkingController",
    "score_difficulty",
    "map_difficulty_to_budget",
    "adapt_thinking_params",
    # Generation 12
    "ReasoningTrace",
    "TraceExporter",
    "TraceVerifier",
    "export_trace",
    "export_traces",
    "verify_trace",
    "load_traces",
    "verify_trace_file",
    "build_trace_from_result",
    # Generation 13
    "ThinkingCacheEntry",
    "ThinkingPrefixCacheStore",
    "ThinkingCacheManager",
    "compute_thinking_cache_key",
    "cache_thinking_result",
    "retrieve_cached_thinking",
    # Generation 14
    "SafetyCheckResult",
    "ConstitutionalRefuser",
    "HarmPattern",
    "detect_harmful",
    "canonicalise_refusal",
    "check_safety",
    # Generation 15
    "AgentResult",
    "DebateResult",
    "DebateModerator",
    "MultiAgentDebateEngine",
    "run_debate",
    "compute_agreement",
    "detect_contradictions",
    # Generation 16
    "DynamicThinkingController",
    "ThinkingLengthResult",
    "detect_early_exit",
    "compute_budget_extension",
    "adapt_thinking_length",
    # Generation 17
    "MemoryEntry",
    "MemoryStore",
    "MemoryManager",
    "MemoryResult",
    "extract_memory_entries",
    "retrieve_memory",
    "build_memory_context",
    # Generation 18
    "QualityBreakdown",
    "QualityScore",
    "ThinkingQualityScorer",
    "score_thinking_quality",
    "quality_tier_for_score",
    # Generation 19
    "SpeculativeResult",
    "ThinkingSpeculativeDecoder",
    "speculative_thinking_generate",
    "compute_acceptance_rate",
    # Generation 20
    "ThinkingBridge",
    "BridgeResult",
    "ThinkToAnswerPipeline",
    "extract_thinking_summary",
    "check_answer_consistency",
    "condition_answer_on_thinking",
    "run_think_to_answer_pipeline",
    # X.5 Optimisations
    "X5OptimisationConfig",
    "X5OptimisationEngine",
    "OptimisationStats",
    "get_default_config",
    "get_default_engine",
    "is_x5_enabled",
    "optimisation_stats",
]
