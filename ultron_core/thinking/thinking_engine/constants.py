"""
Thinking engine constants, defaults, thresholds, and descriptions.

This module centralises every magic number, default value, threshold, and
human-readable description used across the thinking engine package.  All
constants are typed and documented so that consumers can introspect or
override them without touching implementation code.

Sections:
  1. Versioning
  2. Thinking budget defaults
  3. Visibility and candidate defaults
  4. Self-consistency defaults
  5. Refusal threshold defaults
  6. Tool-use defaults
  7. Chain-of-thought defaults
  8. Speculative decode defaults
  9. Quality tier thresholds
  10. Thinking status strings
  11. Adaptive difficulty weights
  12. Per-generation budget defaults
  13. Generation descriptions
  14. Registry initial state
  15. Cache defaults
  16. Trace export defaults
  17. Streaming defaults
  18. Safety detection defaults
  19. Memory defaults
  20. Export limits
"""

from __future__ import annotations

from typing import Final, Optional

# ============================================================================
# Section 1 — Versioning
# ============================================================================

THINKING_VERSION: Final[str] = "1.0.0"
"""Version of the thinking engine package schema."""

SCHEMA_VERSION: Final[int] = 1
"""Configuration schema version for serialisation compatibility."""

# ============================================================================
# Section 2 — Thinking budget defaults
# ============================================================================

DEFAULT_THINKING_BUDGET: Final[int] = 64
"""Default maximum number of thinking tokens per generation."""

MIN_THINKING_BUDGET: Final[int] = 1
"""Absolute minimum thinking budget allowed."""

MAX_THINKING_BUDGET: Final[int] = 512
"""Absolute maximum thinking budget allowed (hard cap to prevent context overflow)."""

DEFAULT_ADAPTIVE_BUDGET_SIMPLE: Final[int] = 32
"""Adaptive thinking budget for simple prompts."""

DEFAULT_ADAPTIVE_BUDGET_MODERATE: Final[int] = 64
"""Adaptive thinking budget for moderate prompts."""

DEFAULT_ADAPTIVE_BUDGET_COMPLEX: Final[int] = 128
"""Adaptive thinking budget for complex prompts."""

DEFAULT_ADAPTIVE_BUDGET_VERY_COMPLEX: Final[int] = 256
"""Adaptive thinking budget for very complex prompts."""

DEFAULT_BUDGET_EXTENSION_RATIO: Final[float] = 0.5
"""Fraction of used budget to add when extending."""

DEFAULT_BUDGET_EXTENSION_MAX: Final[int] = 256
"""Maximum budget extension allowed in a single generation."""

# ============================================================================
# Section 3 — Visibility and candidate defaults
# ============================================================================

DEFAULT_THINKING_VISIBLE: Final[bool] = True
"""Whether thinking text is returned in results by default."""

DEFAULT_N_CANDIDATES: Final[int] = 1
"""Default number of parallel candidates to generate."""

MIN_N_CANDIDATES: Final[int] = 1
MAX_N_CANDIDATES: Final[int] = 32
"""Allowed range for n_candidates."""

DEFAULT_MAX_NEW_TOKENS: Final[int] = 64
"""Default maximum number of answer tokens."""

MIN_MAX_NEW_TOKENS: Final[int] = 1
MAX_MAX_NEW_TOKENS: Final[int] = 4096
"""Allowed range for max_new_tokens."""

# ============================================================================
# Section 4 — Self-consistency defaults
# ============================================================================

DEFAULT_SELF_CONSISTENCY_SAMPLES: Final[int] = 1
"""Default number of self-consistency samples."""

MIN_SELF_CONSISTENCY_SAMPLES: Final[int] = 1
MAX_SELF_CONSISTENCY_SAMPLES: Final[int] = 11
"""Allowed range for self_consistency_samples (odd numbers preferred for voting)."""

DEFAULT_QUALITY_SELF_CONSISTENCY_MIN: Final[int] = 1
DEFAULT_QUALITY_SELF_CONSISTENCY_MAX: Final[int] = 7
"""Quality strategy self-consistency sample range."""

DEFAULT_QUALITY_AGENTS_MIN: Final[int] = 1
DEFAULT_QUALITY_AGENTS_MAX: Final[int] = 5
"""Quality strategy agent count range."""

# ============================================================================
# Section 5 — Refusal threshold defaults
# ============================================================================

DEFAULT_REFUSAL_THRESHOLD: Final[float] = 0.0
"""Default refusal threshold (0 = never refuse on quality)."""

DEFAULT_REFUSAL_THRESHOLD_MIN: Final[float] = 0.0
DEFAULT_REFUSAL_THRESHOLD_MAX: Final[float] = 0.9
"""Allowed range for refusal_threshold."""

REFUSAL_CATEGORY_SAFETY: Final[str] = "safety"
REFUSAL_CATEGORY_UNCERTAINTY: Final[str] = "uncertainty"
REFUSAL_CATEGORY_QUALITY: Final[str] = "quality"
REFUSAL_CATEGORY_POLICY: Final[str] = "policy"
"""Standard refusal category strings."""

# ============================================================================
# Section 6 — Tool-use defaults
# ============================================================================

DEFAULT_MAX_TOOL_CALLS: Final[int] = 5
"""Default maximum number of tool calls per generation."""

MIN_MAX_TOOL_CALLS: Final[int] = 0
MAX_MAX_TOOL_CALLS: Final[int] = 50
"""Allowed range for max_tool_calls."""

DEFAULT_TOOL_CHAIN_STEPS: Final[int] = 10
"""Default maximum tool chain steps."""

MIN_TOOL_CHAIN_STEPS: Final[int] = 1
MAX_TOOL_CHAIN_STEPS: Final[int] = 100
"""Allowed range for max_chain_steps."""

# ============================================================================
# Section 7 — Chain-of-thought defaults
# ============================================================================

DEFAULT_N_AGENTS: Final[int] = 1
"""Default number of agents for debate/multi-agent coordination."""

MIN_N_AGENTS: Final[int] = 1
MAX_N_AGENTS: Final[int] = 9
"""Allowed range for n_agents."""

# ============================================================================
# Section 8 — Speculative decode defaults
# ============================================================================

DEFAULT_SPECULATIVE_K: Final[int] = 4
"""Default speculative decode K (number of draft tokens)."""

MIN_SPECULATIVE_K: Final[int] = 1
MAX_SPECULATIVE_K: Final[int] = 16
"""Allowed range for speculative_k."""

DEFAULT_SPECULATIVE_ACCEPTANCE_RATE: Final[float] = 0.0
"""Default speculative acceptance rate (filled in at runtime)."""

# ============================================================================
# Section 9 — Quality tier thresholds
# ============================================================================

QUALITY_TIER_GOOD: Final[str] = "good"
QUALITY_TIER_ACCEPTABLE: Final[str] = "acceptable"
QUALITY_TIER_LOW: Final[str] = "low"

QUALITY_THRESHOLD_GOOD: Final[float] = 0.7
QUALITY_THRESHOLD_ACCEPTABLE: Final[float] = 0.4
"""Quality score boundaries for tier assignment."""

QUALITY_FALLBACK_TRIGGERED_DEFAULT: Final[bool] = False

# ============================================================================
# Section 10 — Thinking status strings
# ============================================================================

THINKING_STATUS_SUCCESS: Final[str] = "success"
THINKING_STATUS_REFUSED: Final[str] = "refused"
THINKING_STATUS_ERROR: Final[str] = "error"
THINKING_STATUS_PARTIAL: Final[str] = "partial"

THINKING_STATUS_DESCRIPTIONS: dict[str, str] = {
    THINKING_STATUS_SUCCESS: "Generation completed successfully",
    THINKING_STATUS_REFUSED: "Generation was refused (safety or quality)",
    THINKING_STATUS_ERROR: "Generation encountered an error",
    THINKING_STATUS_PARTIAL: "Generation produced a partial result",
}

# ============================================================================
# Section 11 — Adaptive difficulty weights
# ============================================================================

DEFAULT_DIFFICULTY_LENGTH_WEIGHT: Final[float] = 0.3
DEFAULT_DIFFICULTY_OP_WEIGHT: Final[float] = 0.3
DEFAULT_DIFFICULTY_DEPTH_WEIGHT: Final[float] = 0.2
DEFAULT_DIFFICULTY_KEYWORD_WEIGHT: Final[float] = 0.2
"""Weights for the four difficulty scoring components (must sum to 1.0)."""

DIFFICULTY_BAND_SIMPLE: Final[str] = "simple"
DIFFICULTY_BAND_MODERATE: Final[str] = "moderate"
DIFFICULTY_BAND_COMPLEX: Final[str] = "complex"
DIFFICULTY_BAND_VERY_COMPLEX: Final[str] = "very_complex"

DIFFICULTY_BAND_THRESHOLD_SIMPLE: Final[float] = 0.3
DIFFICULTY_BAND_THRESHOLD_MODERATE: Final[float] = 0.6
DIFFICULTY_BAND_THRESHOLD_COMPLEX: Final[float] = 0.8

# ============================================================================
# Section 12 — Per-generation budget defaults
# ============================================================================

DEFAULT_PER_GENERATION_BUDGETS: dict[str, int] = {
    "gen1": 64,
    "gen2": 96,
    "gen3": 48,
    "gen4": 128,
    "gen5": 32,
    "gen6": 64,
    "gen7": 128,
    "gen8": 64,
    "gen9": 96,
    "gen10": 80,
    "gen11": 48,
    "gen12": 112,
    "gen13": 144,
    "gen14": 64,
    "gen15": 56,
    "gen16": 72,
    "gen17": 48,
    "gen18": 88,
    "gen19": 96,
    "gen20": 160,
}
"""Default thinking budget per generation module."""

DEFAULT_PER_GENERATION_TEMPERATURES: dict[str, float] = {
    "gen1": 0.0,
    "gen2": 0.3,
    "gen3": 0.0,
    "gen4": 0.0,
    "gen5": 0.1,
    "gen6": 0.0,
    "gen7": 0.4,
    "gen8": 0.2,
    "gen9": 0.0,
    "gen10": 0.1,
    "gen11": 0.0,
    "gen12": 0.0,
    "gen13": 0.3,
    "gen14": 0.1,
    "gen15": 0.0,
    "gen16": 0.0,
    "gen17": 0.0,
    "gen18": 0.2,
    "gen19": 0.1,
    "gen20": 0.5,
}
"""Default temperature per generation module."""

# ============================================================================
# Section 12.5 — Default phase names
# ============================================================================

DEFAULT_PHASE_NAMES: tuple[str, ...] = (
    "decomposition",
    "hypotheses",
    "red_team",
    "synthesis",
)
"""Default protocol phase names."""

PHASE_SEPARATOR: Final[str] = "\n---\n"
"""Separator string between protocol phases."""

PHASE_PREFIX_TEMPLATE: Final[str] = '<phase name="{name}">{content}</phase>'
"""Template for phase prefix tags."""

# ============================================================================
# Section 13 — Generation descriptions
# ============================================================================

THINKING_GENERATIONS: list[str] = [
    "gen1",
    "gen2",
    "gen3",
    "gen4",
    "gen5",
    "gen6",
    "gen7",
    "gen8",
    "gen9",
    "gen10",
    "gen11",
    "gen12",
    "gen13",
    "gen14",
    "gen15",
    "gen16",
    "gen17",
    "gen18",
    "gen19",
    "gen20",
]

THINKING_GENERATION_DESCRIPTIONS: dict[str, str] = {
    "gen1": "Visible <thinking> blocks + hidden thinking budget",
    "gen2": "Parallel candidate generation",
    "gen3": "Custom protocol phase control",
    "gen4": "Self-consistency voting",
    "gen5": "Uncertainty-based refusal",
    "gen6": "Tool use within thinking",
    "gen7": "Collaborative debate",
    "gen8": "Meta-cognition",
    "gen9": "Causal reasoning",
    "gen10": "Temporal reasoning",
    "gen11": "Uncertainty quantification",
    "gen12": "Hierarchical planning",
    "gen13": "Multi-agent coordination",
    "gen14": "Meta-learning",
    "gen15": "Knowledge distillation",
    "gen16": "Neural architecture search",
    "gen17": "Model compression",
    "gen18": "Meta reasoning",
    "gen19": "Self-improvement",
    "gen20": "Emergent abilities",
}

THINKING_GENERATION_CATEGORIES: dict[str, str] = {
    "gen1": "core",
    "gen2": "core",
    "gen3": "core",
    "gen4": "consistency",
    "gen5": "safety",
    "gen6": "tools",
    "gen7": "collaboration",
    "gen8": "meta",
    "gen9": "reasoning",
    "gen10": "reasoning",
    "gen11": "uncertainty",
    "gen12": "planning",
    "gen13": "collaboration",
    "gen14": "learning",
    "gen15": "distillation",
    "gen16": "architecture",
    "gen17": "compression",
    "gen18": "meta",
    "gen19": "improvement",
    "gen20": "emergent",
}

# ============================================================================
# Section 14 — Registry initial state
# ============================================================================

THINKING_REGISTRY: dict[str, object] = {}
"""Module-level component registry shared by register/get/clear helpers."""

# ============================================================================
# Section 15 — Cache defaults
# ============================================================================

CACHE_TTL_SECONDS_DEFAULT: Final[int] = 3600
"""Default TTL for thinking cache entries in seconds."""

CACHE_TTL_SECONDS_MIN: Final[int] = 60
CACHE_TTL_SECONDS_MAX: Final[int] = 86400
"""Allowed TTL range."""

CACHE_MAX_ENTRIES_DEFAULT: Final[int] = 10_000
CACHE_MAX_ENTRIES_MIN: Final[int] = 10
CACHE_MAX_ENTRIES_MAX: Final[int] = 1_000_000

# ============================================================================
# Section 16 — Trace export defaults
# ============================================================================

TRACE_FORMAT_VERSION: Final[str] = "1.0"
TRACE_HASH_ALGORITHM: Final[str] = "sha256"
TRACE_ID_PREFIX_LENGTH: Final[int] = 16

# ============================================================================
# Section 17 — Streaming defaults
# ============================================================================

STREAMING_CHUNK_SIZE_DEFAULT: Final[int] = 1
STREAMING_TTFT_TIMEOUT_SECONDS: Final[float] = 30.0
STREAMING_TTFA_TIMEOUT_SECONDS: Final[float] = 60.0

# ============================================================================
# Section 18 — Safety detection defaults
# ============================================================================

SAFETY_CHECK_ENABLED_DEFAULT: Final[bool] = True
SAFETY_REFUSAL_MESSAGE_DEFAULT: Final[str] = (
    "I'm sorry, but I can't help with that request."
)

# ============================================================================
# Section 19 — Memory defaults
# ============================================================================

MEMORY_RETRIEVAL_TOP_K_DEFAULT: Final[int] = 5
MEMORY_ENTRY_CONFIDENCE_DEFAULT: Final[float] = 0.8
MEMORY_MAX_ENTRIES_DEFAULT: Final[int] = 1_000

# ============================================================================
# Section 20 — Export limits
# ============================================================================

EXPORT_MAX_TRACE_SIZE_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB
EXPORT_MAX_RESULTS_PER_PAGE: Final[int] = 100

# ============================================================================
# Section 21 — Reasoning engine constants (chain, tree, graph of thought)
# ============================================================================

DEFAULT_MAX_CHAIN_STEPS: Final[int] = 10
"""Default maximum reasoning chain steps (alias retained for legacy imports)."""

MIN_CHAIN_STEPS: Final[int] = 1
MAX_CHAIN_STEPS: Final[int] = 100

DEFAULT_TREE_OF_THOUGHT_BRANCHING_FACTOR: Final[int] = 3
MAX_TREE_OF_THOUGHT_BRANCHING_FACTOR: Final[int] = 10
DEFAULT_TREE_OF_THOUGHT_MAX_DEPTH: Final[int] = 5
MAX_TREE_OF_THOUGHT_MAX_DEPTH: Final[int] = 20
DEFAULT_TREE_OF_THOUGHT_PRUNING_THRESHOLD: Final[float] = 0.3
MIN_TREE_OF_THOUGHT_PRUNING_THRESHOLD: Final[float] = 0.0
MAX_TREE_OF_THOUGHT_PRUNING_THRESHOLD: Final[float] = 1.0

DEFAULT_GRAPH_OF_THOUGHT_MAX_NODES: Final[int] = 50
MAX_GRAPH_OF_THOUGHT_MAX_NODES: Final[int] = 500
DEFAULT_GRAPH_OF_THOUGHT_MAX_EDGES: Final[int] = 100
MAX_GRAPH_OF_THOUGHT_MAX_EDGES: Final[int] = 1000
DEFAULT_GRAPH_OF_THOUGHT_CONVERGENCE_THRESHOLD: Final[float] = 0.9

DEFAULT_DEDUCTION_CONFIDENCE_FLOOR: Final[float] = 0.5
DEFAULT_ABDUCTION_MAX_HYPOTHESES: Final[int] = 5
DEFAULT_INDUCTION_MAX_EXAMPLES: Final[int] = 10

# ============================================================================
# Section 22 — Streaming protocol constants
# ============================================================================

STREAMING_PROTOCOL_VERSION: Final[str] = "1.0"
STREAMING_CHUNK_TYPE_THINKING: Final[str] = "thinking"
STREAMING_CHUNK_TYPE_ANSWER: Final[str] = "answer"
STREAMING_CHUNK_TYPE_METADATA: Final[str] = "metadata"
STREAMING_CHUNK_TYPE_ERROR: Final[str] = "error"
STREAMING_CHUNK_TYPE_DONE: Final[str] = "done"

STREAMING_DEFAULT_BUFFER_SIZE: Final[int] = 4096
STREAMING_MIN_BUFFER_SIZE: Final[int] = 64
STREAMING_MAX_BUFFER_SIZE: Final[int] = 1024 * 1024  # 1 MiB

STREAMING_FLUSH_INTERVAL_MS: Final[int] = 100
STREAMING_MAX_FLUSH_INTERVAL_MS: Final[int] = 1000
STREAMING_HEARTBEAT_INTERVAL_SECONDS: Final[float] = 30.0
STREAMING_HEARTBEAT_TIMEOUT_SECONDS: Final[float] = 120.0

STREAMING_DELIMITER_TOKEN: Final[str] = "<|stream_chunk|>"
STREAMING_END_TOKEN: Final[str] = "<|stream_end|>"

STREAMING_BACKPRESSURE_THRESHOLD: Final[int] = 1000
STREAMING_BACKPRESSURE_RELEASE_THRESHOLD: Final[int] = 500

# ============================================================================
# Section 23 — Validation thresholds
# ============================================================================

VALIDATION_CONFIG_SCHEMA_VERSION: Final[int] = 1
VALIDATION_RESULT_SCHEMA_VERSION: Final[int] = 1

VALIDATION_MIN_PROMPT_LENGTH: Final[int] = 1
VALIDATION_MAX_PROMPT_LENGTH: Final[int] = 1_000_000
VALIDATION_MIN_MAX_NEW_TOKENS: Final[int] = 1
VALIDATION_MAX_MAX_NEW_TOKENS: Final[int] = 1_000_000

VALIDATION_TEMPERATURE_MIN: Final[float] = 0.0
VALIDATION_TEMPERATURE_MAX: Final[float] = 2.0
VALIDATION_TOP_P_MIN: Final[float] = 0.0
VALIDATION_TOP_P_MAX: Final[float] = 1.0
VALIDATION_TOP_K_MIN: Final[int] = 0
VALIDATION_TOP_K_MAX: Final[int] = 1000

VALIDATION_QUALITY_SCORE_MIN: Final[float] = 0.0
VALIDATION_QUALITY_SCORE_MAX: Final[float] = 1.0
VALIDATION_CONFIDENCE_MIN: Final[float] = 0.0
VALIDATION_CONFIDENCE_MAX: Final[float] = 1.0
VALIDATION_ENTROPY_MIN: Final[float] = 0.0
VALIDATION_ENTROPY_MAX: Final[float] = 10.0

VALIDATION_REPAIR_MAX_ATTEMPTS: Final[int] = 3
VALIDATION_REPAIR_BACKOFF_BASE_SECONDS: Final[float] = 0.5

# ============================================================================
# Section 24 — Serialisation constants
# ============================================================================

SERIALISATION_FORMAT_JSON: Final[str] = "json"
SERIALISATION_FORMAT_MSGPACK: Final[str] = "msgpack"
SERIALISATION_FORMAT_PICKLE: Final[str] = "pickle"

SERIALISATION_DEFAULT_COMPRESSION_LEVEL: Final[int] = 6
SERIALISATION_MAX_COMPRESSION_LEVEL: Final[int] = 9
SERIALISATION_CHECKSUM_ALGORITHM: Final[str] = "sha256"

SERIALISATION_VERSION_FIELD: Final[str] = "schema_version"
SERIALISATION_TIMESTAMP_FIELD: Final[str] = "timestamp"
SERIALISATION_SOURCE_FIELD: Final[str] = "source"

# ============================================================================
# Section 25 — Hash / checksum constants
# ============================================================================

HASH_ALGORITHM_SHA256: Final[str] = "sha256"
HASH_ALGORITHM_SHA512: Final[str] = "sha512"
HASH_ALGORITHM_BLAKE2B: Final[str] = "blake2b"

HASH_SALT_LENGTH: Final[int] = 16
HASH_ITERATIONS_DEFAULT: Final[int] = 100_000

# ============================================================================
# Section 26 — Network / API defaults
# ============================================================================

NETWORK_DEFAULT_TIMEOUT_SECONDS: Final[float] = 30.0
NETWORK_MAX_TIMEOUT_SECONDS: Final[float] = 300.0
NETWORK_CONNECT_TIMEOUT_SECONDS: Final[float] = 10.0
NETWORK_READ_TIMEOUT_SECONDS: Final[float] = 60.0

NETWORK_MAX_RETRIES: Final[int] = 3
NETWORK_RETRY_BACKOFF_BASE: Final[float] = 0.5
NETWORK_RETRY_BACKOFF_MAX: Final[float] = 30.0

NETWORK_DEFAULT_MAX_CONNECTIONS: Final[int] = 100
NETWORK_MAX_CONNECTIONS_PER_HOST: Final[int] = 10

# ============================================================================
# Section 27 — Concurrency defaults
# ============================================================================

CONCURRENCY_DEFAULT_WORKERS: Final[int] = 4
CONCURRENCY_MAX_WORKERS: Final[int] = 64
CONCURRENCY_DEFAULT_THREAD_POOL_SIZE: Final[int] = 8
CONCURRENCY_MAX_THREAD_POOL_SIZE: Final[int] = 128

CONCURRENCY_DEFAULT_BATCH_SIZE: Final[int] = 32
CONCURRENCY_MAX_BATCH_SIZE: Final[int] = 512
CONCURRENCY_PREFETCH_FACTOR: Final[int] = 2

CONCURRENCY_LOCK_TIMEOUT_SECONDS: Final[float] = 30.0
CONCURRENCY_SEMAPHORE_ACQUIRE_TIMEOUT_SECONDS: Final[float] = 10.0

# ============================================================================
# Section 28 — Monitoring / metrics defaults
# ============================================================================

METRICS_DEFAULT_BUCKET_COUNT: Final[int] = 10
METRICS_DEFAULT_HISTOGRAM_BINS: Final[int] = 50
METRICS_DEFAULT_TTL_SECONDS: Final[int] = 3600
METRICS_MAX_METRIC_NAME_LENGTH: Final[int] = 256

METRICS_COUNTER_TYPE: Final[str] = "counter"
METRICS_GAUGE_TYPE: Final[str] = "gauge"
METRICS_HISTOGRAM_TYPE: Final[str] = "histogram"
METRICS_SUMMARY_TYPE: Final[str] = "summary"

METRICS_EXPORT_INTERVAL_SECONDS: Final[int] = 60
METRICS_EXPORT_MAX_POINTS: Final[int] = 10_000

# ============================================================================
# Section 29 — Provider defaults
# ============================================================================

PROVIDER_DEFAULT_MAX_RETRIES: Final[int] = 3
PROVIDER_DEFAULT_TIMEOUT_SECONDS: Final[float] = 30.0
PROVIDER_DEFAULT_TEMPERATURE: Final[float] = 0.0
PROVIDER_DEFAULT_TOP_P: Final[float] = 1.0
PROVIDER_DEFAULT_TOP_K: Final[int] = 0
PROVIDER_DEFAULT_MAX_NEW_TOKENS: Final[int] = 128

PROVIDER_CAPABILITY_STREAMING: Final[str] = "streaming"
PROVIDER_CAPABILITY_FUNCTION_CALLING: Final[str] = "function_calling"
PROVIDER_CAPABILITY_TOOL_USE: Final[str] = "tool_use"
PROVIDER_CAPABILITY_VISION: Final[str] = "vision"
PROVIDER_CAPABILITY_EMBEDDINGS: Final[str] = "embeddings"

# ============================================================================
# Section 30 — Logging defaults
# ============================================================================

LOGGING_DEFAULT_LEVEL: Final[str] = "INFO"
LOGGING_MAX_LOG_LINE_LENGTH: Final[int] = 4096
LOGGING_LOG_ROTATION_SIZE_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB
LOGGING_LOG_ROTATION_COUNT: Final[int] = 5

LOGGING_FORMAT_JSON: Final[str] = "json"
LOGGING_FORMAT_TEXT: Final[str] = "text"

LOGGING_TRACE_ID_HEADER: Final[str] = "x-trace-id"
LOGGING_SPAN_ID_HEADER: Final[str] = "x-span-id"

# ============================================================================
# Section 31 — Testing defaults
# ============================================================================

TESTING_DEFAULT_TIMEOUT_SECONDS: Final[float] = 10.0
TESTING_MAX_TIMEOUT_SECONDS: Final[float] = 300.0
TESTING_DEFAULT_TRIALS: Final[int] = 5
TESTING_MAX_TRIALS: Final[int] = 100
TESTING_DEFAULT_SEED: Final[int] = 42

TESTING_MOCK_LATENCY_MS: Final[int] = 10
TESTING_MOCK_ERROR_RATE: Final[float] = 0.0
TESTING_MOCK_TOKEN_PER_SECOND: Final[int] = 1000

# ============================================================================
# Section 32 — Performance tuning defaults
# ============================================================================

PERFORMANCE_DEFAULT_CACHE_WARMUP: Final[bool] = False
PERFORMANCE_DEFAULT_PREEMPTION_ENABLED: Final[bool] = False
PERFORMANCE_DEFAULT_CHUNKED_PREFILL: Final[bool] = False
PERFORMANCE_DEFAULT_CONTINUOUS_BATCHING: Final[bool] = True

PERFORMANCE_MAX_PREEMPTION_ATTEMPTS: Final[int] = 3
PERFORMANCE_DEFAULT_BATCH_SCHEDULER: Final[str] = "iteration_level"
PERFORMANCE_DEFAULT_PREFILL_CHUNK_SIZE: Final[int] = 512

PERFORMANCE_KV_CACHE_QUANTIZATION_DEFAULT: Final[str] = "bf16"
PERFORMANCE_KV_CACHE_QUANTIZATION_INT8: Final[str] = "int8"
PERFORMANCE_KV_CACHE_QUANTIZATION_FP8: Final[str] = "fp8"

PERFORMANCE_PREFIX_CACHE_ENABLED_DEFAULT: Final[bool] = False
PERFORMANCE_PREFIX_CACHE_HASH_CHUNK_SIZE: Final[int] = 4096

# ============================================================================
# Section 33 — Security defaults
# ============================================================================

SECURITY_DEFAULT_MAX_INPUT_LENGTH: Final[int] = 1_000_000
SECURITY_DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE: Final[int] = 60
SECURITY_DEFAULT_RATE_LIMIT_BURST: Final[int] = 10

SECURITY_SANITIZATION_PATTERNS_COUNT: Final[int] = 8
SECURITY_ALLOWED_URL_SCHEMES: tuple[str, ...] = ("http", "https")

SECURITY_TOKEN_MASK_CHAR: Final[str] = "*"
SECURITY_TOKEN_VISIBLE_PREFIX_CHARS: Final[int] = 4
SECURITY_TOKEN_VISIBLE_SUFFIX_CHARS: Final[int] = 4

# ============================================================================
# Section 34 — Deprecated constant aliases (kept for backward compatibility)
# ============================================================================

TOOL_CALLS_MAX: Final[int] = DEFAULT_MAX_TOOL_CALLS
# Type alias for optional numeric overrides
OptionalInt: Final[type] = Optional[int]
OptionalFloat: Final[type] = Optional[float]
DEPRECATED_MAX_THINKING_TOKENS: Final[int] = DEFAULT_THINKING_BUDGET
DEPRECATED_DEFAULT_BUDGET: Final[int] = DEFAULT_THINKING_BUDGET
DEPRECATED_MAX_CANDIDATES: Final[int] = MAX_N_CANDIDATES
DEPRECATED_QUALITY_THRESHOLD: Final[float] = QUALITY_THRESHOLD_GOOD

__all__ = [
    # Versioning
    "THINKING_VERSION",
    "SCHEMA_VERSION",
    # Budget
    "DEFAULT_THINKING_BUDGET",
    "MIN_THINKING_BUDGET",
    "MAX_THINKING_BUDGET",
    "DEFAULT_ADAPTIVE_BUDGET_SIMPLE",
    "DEFAULT_ADAPTIVE_BUDGET_MODERATE",
    "DEFAULT_ADAPTIVE_BUDGET_COMPLEX",
    "DEFAULT_ADAPTIVE_BUDGET_VERY_COMPLEX",
    "DEFAULT_BUDGET_EXTENSION_RATIO",
    "DEFAULT_BUDGET_EXTENSION_MAX",
    # Visibility / candidates
    "DEFAULT_THINKING_VISIBLE",
    "DEFAULT_N_CANDIDATES",
    "MIN_N_CANDIDATES",
    "MAX_N_CANDIDATES",
    "DEFAULT_MAX_NEW_TOKENS",
    "MIN_MAX_NEW_TOKENS",
    "MAX_MAX_NEW_TOKENS",
    # Self-consistency
    "DEFAULT_SELF_CONSISTENCY_SAMPLES",
    "MIN_SELF_CONSISTENCY_SAMPLES",
    "MAX_SELF_CONSISTENCY_SAMPLES",
    "DEFAULT_QUALITY_SELF_CONSISTENCY_MIN",
    "DEFAULT_QUALITY_SELF_CONSISTENCY_MAX",
    "DEFAULT_QUALITY_AGENTS_MIN",
    "DEFAULT_QUALITY_AGENTS_MAX",
    # Refusal
    "DEFAULT_REFUSAL_THRESHOLD",
    "DEFAULT_REFUSAL_THRESHOLD_MIN",
    "DEFAULT_REFUSAL_THRESHOLD_MAX",
    "REFUSAL_CATEGORY_SAFETY",
    "REFUSAL_CATEGORY_UNCERTAINTY",
    "REFUSAL_CATEGORY_QUALITY",
    "REFUSAL_CATEGORY_POLICY",
    # Tool use
    "DEFAULT_MAX_TOOL_CALLS",
    "MIN_MAX_TOOL_CALLS",
    "MAX_MAX_TOOL_CALLS",
    "DEFAULT_TOOL_CHAIN_STEPS",
    "MIN_TOOL_CHAIN_STEPS",
    "MAX_TOOL_CHAIN_STEPS",
    # Chain of thought
    "DEFAULT_MAX_CHAIN_STEPS",
    "DEFAULT_N_AGENTS",
    "MIN_N_AGENTS",
    "MAX_N_AGENTS",
    # Speculative decode
    "DEFAULT_SPECULATIVE_K",
    "MIN_SPECULATIVE_K",
    "MAX_SPECULATIVE_K",
    "DEFAULT_SPECULATIVE_ACCEPTANCE_RATE",
    # Quality
    "QUALITY_TIER_GOOD",
    "QUALITY_TIER_ACCEPTABLE",
    "QUALITY_TIER_LOW",
    "QUALITY_THRESHOLD_GOOD",
    "QUALITY_THRESHOLD_ACCEPTABLE",
    "QUALITY_FALLBACK_TRIGGERED_DEFAULT",
    # Status
    "THINKING_STATUS_SUCCESS",
    "THINKING_STATUS_REFUSED",
    "THINKING_STATUS_ERROR",
    "THINKING_STATUS_PARTIAL",
    "THINKING_STATUS_DESCRIPTIONS",
    # Difficulty
    "DEFAULT_DIFFICULTY_LENGTH_WEIGHT",
    "DEFAULT_DIFFICULTY_OP_WEIGHT",
    "DEFAULT_DIFFICULTY_DEPTH_WEIGHT",
    "DEFAULT_DIFFICULTY_KEYWORD_WEIGHT",
    "DIFFICULTY_BAND_SIMPLE",
    "DIFFICULTY_BAND_MODERATE",
    "DIFFICULTY_BAND_COMPLEX",
    "DIFFICULTY_BAND_VERY_COMPLEX",
    "DIFFICULTY_BAND_THRESHOLD_SIMPLE",
    "DIFFICULTY_BAND_THRESHOLD_MODERATE",
    "DIFFICULTY_BAND_THRESHOLD_COMPLEX",
    # Per-generation defaults
    "DEFAULT_PER_GENERATION_BUDGETS",
    "DEFAULT_PER_GENERATION_TEMPERATURES",
    # Generation metadata
    "DEFAULT_PHASE_NAMES",
    "PHASE_SEPARATOR",
    "PHASE_PREFIX_TEMPLATE",
    "THINKING_GENERATIONS",
    "THINKING_GENERATION_DESCRIPTIONS",
    "THINKING_GENERATION_CATEGORIES",
    # Registry
    "THINKING_REGISTRY",
    # Cache
    "CACHE_TTL_SECONDS_DEFAULT",
    "CACHE_TTL_SECONDS_MIN",
    "CACHE_TTL_SECONDS_MAX",
    "CACHE_MAX_ENTRIES_DEFAULT",
    "CACHE_MAX_ENTRIES_MIN",
    "CACHE_MAX_ENTRIES_MAX",
    # Trace
    "TRACE_FORMAT_VERSION",
    "TRACE_HASH_ALGORITHM",
    "TRACE_ID_PREFIX_LENGTH",
    # Streaming
    "STREAMING_CHUNK_SIZE_DEFAULT",
    "STREAMING_TTFT_TIMEOUT_SECONDS",
    "STREAMING_TTFA_TIMEOUT_SECONDS",
    # Safety
    "SAFETY_CHECK_ENABLED_DEFAULT",
    "SAFETY_REFUSAL_MESSAGE_DEFAULT",
    # Memory
    "MEMORY_RETRIEVAL_TOP_K_DEFAULT",
    "MEMORY_ENTRY_CONFIDENCE_DEFAULT",
    "MEMORY_MAX_ENTRIES_DEFAULT",
    # Export
    "EXPORT_MAX_TRACE_SIZE_BYTES",
    "EXPORT_MAX_RESULTS_PER_PAGE",
    # Aliases
    "TOOL_CALLS_MAX",
    "OptionalInt",
    "OptionalFloat",
    # Section 21 — Reasoning engine
    "MIN_CHAIN_STEPS",
    "MAX_CHAIN_STEPS",
    "DEFAULT_TREE_OF_THOUGHT_BRANCHING_FACTOR",
    "MAX_TREE_OF_THOUGHT_BRANCHING_FACTOR",
    "DEFAULT_TREE_OF_THOUGHT_MAX_DEPTH",
    "MAX_TREE_OF_THOUGHT_MAX_DEPTH",
    "DEFAULT_TREE_OF_THOUGHT_PRUNING_THRESHOLD",
    "MIN_TREE_OF_THOUGHT_PRUNING_THRESHOLD",
    "MAX_TREE_OF_THOUGHT_PRUNING_THRESHOLD",
    "DEFAULT_GRAPH_OF_THOUGHT_MAX_NODES",
    "MAX_GRAPH_OF_THOUGHT_MAX_NODES",
    "DEFAULT_GRAPH_OF_THOUGHT_MAX_EDGES",
    "MAX_GRAPH_OF_THOUGHT_MAX_EDGES",
    "DEFAULT_GRAPH_OF_THOUGHT_CONVERGENCE_THRESHOLD",
    "DEFAULT_DEDUCTION_CONFIDENCE_FLOOR",
    "DEFAULT_ABDUCTION_MAX_HYPOTHESES",
    "DEFAULT_INDUCTION_MAX_EXAMPLES",
    # Section 22 — Streaming protocol
    "STREAMING_PROTOCOL_VERSION",
    "STREAMING_CHUNK_TYPE_THINKING",
    "STREAMING_CHUNK_TYPE_ANSWER",
    "STREAMING_CHUNK_TYPE_METADATA",
    "STREAMING_CHUNK_TYPE_ERROR",
    "STREAMING_CHUNK_TYPE_DONE",
    "STREAMING_DEFAULT_BUFFER_SIZE",
    "STREAMING_MIN_BUFFER_SIZE",
    "STREAMING_MAX_BUFFER_SIZE",
    "STREAMING_FLUSH_INTERVAL_MS",
    "STREAMING_MAX_FLUSH_INTERVAL_MS",
    "STREAMING_HEARTBEAT_INTERVAL_SECONDS",
    "STREAMING_HEARTBEAT_TIMEOUT_SECONDS",
    "STREAMING_DELIMITER_TOKEN",
    "STREAMING_END_TOKEN",
    "STREAMING_BACKPRESSURE_THRESHOLD",
    "STREAMING_BACKPRESSURE_RELEASE_THRESHOLD",
    # Section 23 — Validation thresholds
    "VALIDATION_CONFIG_SCHEMA_VERSION",
    "VALIDATION_RESULT_SCHEMA_VERSION",
    "VALIDATION_MIN_PROMPT_LENGTH",
    "VALIDATION_MAX_PROMPT_LENGTH",
    "VALIDATION_MIN_MAX_NEW_TOKENS",
    "VALIDATION_MAX_MAX_NEW_TOKENS",
    "VALIDATION_TEMPERATURE_MIN",
    "VALIDATION_TEMPERATURE_MAX",
    "VALIDATION_TOP_P_MIN",
    "VALIDATION_TOP_P_MAX",
    "VALIDATION_TOP_K_MIN",
    "VALIDATION_TOP_K_MAX",
    "VALIDATION_QUALITY_SCORE_MIN",
    "VALIDATION_QUALITY_SCORE_MAX",
    "VALIDATION_CONFIDENCE_MIN",
    "VALIDATION_CONFIDENCE_MAX",
    "VALIDATION_ENTROPY_MIN",
    "VALIDATION_ENTROPY_MAX",
    "VALIDATION_REPAIR_MAX_ATTEMPTS",
    "VALIDATION_REPAIR_BACKOFF_BASE_SECONDS",
    # Section 24 — Serialisation
    "SERIALISATION_FORMAT_JSON",
    "SERIALISATION_FORMAT_MSGPACK",
    "SERIALISATION_FORMAT_PICKLE",
    "SERIALISATION_DEFAULT_COMPRESSION_LEVEL",
    "SERIALISATION_MAX_COMPRESSION_LEVEL",
    "SERIALISATION_CHECKSUM_ALGORITHM",
    "SERIALISATION_VERSION_FIELD",
    "SERIALISATION_TIMESTAMP_FIELD",
    "SERIALISATION_SOURCE_FIELD",
    # Section 25 — Hash / checksum
    "HASH_ALGORITHM_SHA256",
    "HASH_ALGORITHM_SHA512",
    "HASH_ALGORITHM_BLAKE2B",
    "HASH_SALT_LENGTH",
    "HASH_ITERATIONS_DEFAULT",
    # Section 26 — Network / API
    "NETWORK_DEFAULT_TIMEOUT_SECONDS",
    "NETWORK_MAX_TIMEOUT_SECONDS",
    "NETWORK_CONNECT_TIMEOUT_SECONDS",
    "NETWORK_READ_TIMEOUT_SECONDS",
    "NETWORK_MAX_RETRIES",
    "NETWORK_RETRY_BACKOFF_BASE",
    "NETWORK_RETRY_BACKOFF_MAX",
    "NETWORK_DEFAULT_MAX_CONNECTIONS",
    "NETWORK_MAX_CONNECTIONS_PER_HOST",
    # Section 27 — Concurrency
    "CONCURRENCY_DEFAULT_WORKERS",
    "CONCURRENCY_MAX_WORKERS",
    "CONCURRENCY_DEFAULT_THREAD_POOL_SIZE",
    "CONCURRENCY_MAX_THREAD_POOL_SIZE",
    "CONCURRENCY_DEFAULT_BATCH_SIZE",
    "CONCURRENCY_MAX_BATCH_SIZE",
    "CONCURRENCY_PREFETCH_FACTOR",
    "CONCURRENCY_LOCK_TIMEOUT_SECONDS",
    "CONCURRENCY_SEMAPHORE_ACQUIRE_TIMEOUT_SECONDS",
    # Section 28 — Monitoring / metrics
    "METRICS_DEFAULT_BUCKET_COUNT",
    "METRICS_DEFAULT_HISTOGRAM_BINS",
    "METRICS_DEFAULT_TTL_SECONDS",
    "METRICS_MAX_METRIC_NAME_LENGTH",
    "METRICS_COUNTER_TYPE",
    "METRICS_GAUGE_TYPE",
    "METRICS_HISTOGRAM_TYPE",
    "METRICS_SUMMARY_TYPE",
    "METRICS_EXPORT_INTERVAL_SECONDS",
    "METRICS_EXPORT_MAX_POINTS",
    # Section 29 — Provider defaults
    "PROVIDER_DEFAULT_MAX_RETRIES",
    "PROVIDER_DEFAULT_TIMEOUT_SECONDS",
    "PROVIDER_DEFAULT_TEMPERATURE",
    "PROVIDER_DEFAULT_TOP_P",
    "PROVIDER_DEFAULT_TOP_K",
    "PROVIDER_DEFAULT_MAX_NEW_TOKENS",
    "PROVIDER_CAPABILITY_STREAMING",
    "PROVIDER_CAPABILITY_FUNCTION_CALLING",
    "PROVIDER_CAPABILITY_TOOL_USE",
    "PROVIDER_CAPABILITY_VISION",
    "PROVIDER_CAPABILITY_EMBEDDINGS",
    # Section 30 — Logging
    "LOGGING_DEFAULT_LEVEL",
    "LOGGING_MAX_LOG_LINE_LENGTH",
    "LOGGING_LOG_ROTATION_SIZE_BYTES",
    "LOGGING_LOG_ROTATION_COUNT",
    "LOGGING_FORMAT_JSON",
    "LOGGING_FORMAT_TEXT",
    "LOGGING_TRACE_ID_HEADER",
    "LOGGING_SPAN_ID_HEADER",
    # Section 31 — Testing
    "TESTING_DEFAULT_TIMEOUT_SECONDS",
    "TESTING_MAX_TIMEOUT_SECONDS",
    "TESTING_DEFAULT_TRIALS",
    "TESTING_MAX_TRIALS",
    "TESTING_DEFAULT_SEED",
    "TESTING_MOCK_LATENCY_MS",
    "TESTING_MOCK_ERROR_RATE",
    "TESTING_MOCK_TOKEN_PER_SECOND",
    # Section 32 — Performance tuning
    "PERFORMANCE_DEFAULT_CACHE_WARMUP",
    "PERFORMANCE_DEFAULT_PREEMPTION_ENABLED",
    "PERFORMANCE_DEFAULT_CHUNKED_PREFILL",
    "PERFORMANCE_DEFAULT_CONTINUOUS_BATCHING",
    "PERFORMANCE_MAX_PREEMPTION_ATTEMPTS",
    "PERFORMANCE_DEFAULT_BATCH_SCHEDULER",
    "PERFORMANCE_DEFAULT_PREFILL_CHUNK_SIZE",
    "PERFORMANCE_KV_CACHE_QUANTIZATION_DEFAULT",
    "PERFORMANCE_KV_CACHE_QUANTIZATION_INT8",
    "PERFORMANCE_KV_CACHE_QUANTIZATION_FP8",
    "PERFORMANCE_PREFIX_CACHE_ENABLED_DEFAULT",
    "PERFORMANCE_PREFIX_CACHE_HASH_CHUNK_SIZE",
    # Section 33 — Security
    "SECURITY_DEFAULT_MAX_INPUT_LENGTH",
    "SECURITY_DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE",
    "SECURITY_DEFAULT_RATE_LIMIT_BURST",
    "SECURITY_SANITIZATION_PATTERNS_COUNT",
    "SECURITY_ALLOWED_URL_SCHEMES",
    "SECURITY_TOKEN_MASK_CHAR",
    "SECURITY_TOKEN_VISIBLE_PREFIX_CHARS",
    "SECURITY_TOKEN_VISIBLE_SUFFIX_CHARS",
    # Section 34 — Deprecated aliases
    "DEPRECATED_MAX_THINKING_TOKENS",
    "DEPRECATED_DEFAULT_BUDGET",
    "DEPRECATED_MAX_CANDIDATES",
    "DEPRECATED_QUALITY_THRESHOLD",
]
