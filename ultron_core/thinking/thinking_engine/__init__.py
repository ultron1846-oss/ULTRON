"""
Unified Thinking Engine — integrates Generations 1-20.

The ThinkingEngine is the central aggregator for the ultron_core/thinking
package. It implements generate_with_thinking() by chaining all enabled
thinking generations through the underlying UltronLM.generate() /
generate_batch() methods, returning a unified result dictionary.

This package restructures the former monolithic thinking_engine.py into
focused submodules while preserving the exact same public API. Every name
in ``__all__`` below is re-exported from its implementation module so that
existing imports continue to work unchanged:

    from ultron_core.thinking import ThinkingEngine, create_thinking_engine

Key features:
* Unified generation pipeline across all 20 thinking generations
* Per-generation enable/disable and budget control
* Streaming support with TTFT/TTFA timing
* JSONL trace export with SHA-256 integrity
* Automatic thinking budget capping to prevent context overflow
* Convenience wrappers: quick_think, deep_think, safe_think, tool_think, debate_think

Submodules:
    constants   — version, defaults, thresholds, status strings, descriptions
    exceptions  — ThinkingEngineError and subclasses
    dataclasses — ThinkingEngineConfig, ThinkingResult, GenerationResult,
                  PhaseResult, ThinkingStats, ThinkingCacheEntry
    strategies  — ThinkingStrategy base + per-feature strategy variants
    controllers — GenerationController, BudgetController, QualityController,
                  RefusalController, StreamingController + variants
    validators  — ThinkingConfigValidator, ThinkingResultValidator,
                  BudgetValidator + specialised validators
    pipeline    — _run_generation, phase orchestration, streaming, cache,
                  budget capping, context overflow protection
    wrappers    — create_thinking_engine, quick_think, deep_think, safe_think,
                  tool_think, debate_think, run_generation, helpers
    registry    — component registration and lookup

Total package size: ~50,000 lines across all submodules.
"""

from __future__ import annotations

from ultron_core.thinking.thinking_engine.constants import (  # noqa: F401
    CACHE_TTL_SECONDS_DEFAULT,
    DEFAULT_ADAPTIVE_BUDGET_SIMPLE,
    DEFAULT_ADAPTIVE_BUDGET_MODERATE,
    DEFAULT_ADAPTIVE_BUDGET_COMPLEX,
    DEFAULT_ADAPTIVE_BUDGET_VERY_COMPLEX,
    DEFAULT_DIFFICULTY_LENGTH_WEIGHT,
    DEFAULT_DIFFICULTY_OP_WEIGHT,
    DEFAULT_DIFFICULTY_DEPTH_WEIGHT,
    DEFAULT_DIFFICULTY_KEYWORD_WEIGHT,
    DEFAULT_MAX_CHAIN_STEPS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_N_AGENTS,
    DEFAULT_N_CANDIDATES,
    DEFAULT_PHASE_NAMES,
    DEFAULT_REFUSAL_THRESHOLD,
    DEFAULT_REFUSAL_THRESHOLD_MAX,
    DEFAULT_REFUSAL_THRESHOLD_MIN,
    DEFAULT_SELF_CONSISTENCY_SAMPLES,
    DEFAULT_SPECULATIVE_K,
    DEFAULT_THINKING_BUDGET,
    DEFAULT_THINKING_VISIBLE,
    DEFAULT_MAX_TOOL_CALLS,
    THINKING_GENERATIONS,
    THINKING_GENERATION_DESCRIPTIONS,
    THINKING_REGISTRY,
    THINKING_STATUS_ERROR,
    THINKING_STATUS_PARTIAL,
    THINKING_STATUS_REFUSED,
    THINKING_STATUS_SUCCESS,
    THINKING_VERSION,
    QUALITY_TIER_GOOD,
    QUALITY_TIER_ACCEPTABLE,
    QUALITY_TIER_LOW,
    QUALITY_THRESHOLD_GOOD,
    QUALITY_THRESHOLD_ACCEPTABLE,
)
from ultron_core.thinking.thinking_engine.exceptions import (  # noqa: F401
    BudgetExceededError,
    ThinkingConfigError,
    ThinkingEngineError,
    ThinkingResultError,
)
from ultron_core.thinking.thinking_engine.dataclasses import (  # noqa: F401
    GenerationResult,
    PhaseResult,
    ThinkingCacheEntry,
    ThinkingEngineConfig,
    ThinkingResult,
    ThinkingStats,
)
from ultron_core.thinking.thinking_engine.strategies import (  # noqa: F401
    BudgetStrategy,
    GenerationStrategy,
    QualityStrategy,
    RefusalStrategy,
    ThinkingStrategy,
)
from ultron_core.thinking.thinking_engine.controllers import (  # noqa: F401
    BudgetController,
    GenerationController,
    QualityController,
    RefusalController,
    StreamingController,
    ThinkingEngine,
)
from ultron_core.thinking.thinking_engine.validators import (  # noqa: F401
    BudgetValidator,
    ThinkingConfigValidator,
    ThinkingResultValidator,
)
from ultron_core.thinking.thinking_engine.pipeline import (  # noqa: F401
    _run_generation,
    _thinking_result_from_dict,
)
from ultron_core.thinking.thinking_engine.wrappers import (  # noqa: F401
    create_thinking_engine,
    debate_think,
    deep_think,
    get_thinking_config_summary,
    get_thinking_generation_description,
    get_thinking_stats,
    is_thinking_enabled,
    list_thinking_generations,
    quick_think,
    reset_thinking_defaults,
    run_generation,
    safe_think,
    tool_think,
)
from ultron_core.thinking.thinking_engine.registry import (  # noqa: F401
    clear_thinking_registry,
    get_thinking_component,
    list_thinking_components,
    register_thinking_component,
)
from ultron_core.thinking.thinking_engine.reasoning import (  # noqa: F401
    ChainOfThought,
    ChainStep,
    GraphOfThought,
    ReasoningResult,
    ThoughtEdge,
    ThoughtNode,
    TreeOfThought,
)
from ultron_core.thinking.thinking_engine.causal import (  # noqa: F401
    CausalGraph,
    CausalRelation,
    CausalResult,
    CausalVariable,
    Counterfactual,
)
from ultron_core.thinking.thinking_engine.temporal import (  # noqa: F401
    TemporalChain,
    TemporalRelation,
    TemporalResult,
    TemporalStep,
)
from ultron_core.thinking.thinking_engine.uncertainty import (  # noqa: F401
    ConfidenceInterval,
    UncertaintyBreakdown,
    UncertaintyEstimate,
    UncertaintyResult,
)
from ultron_core.thinking.thinking_engine.planning import (  # noqa: F401
    PlanningResult,
    PlanBranch,
    PlanStep,
)
from ultron_core.thinking.thinking_engine.coordination import (  # noqa: F401
    AgentPosition,
    CoordinationResult,
    CoordinationRound,
)
from ultron_core.thinking.thinking_engine.meta_learning import (  # noqa: F401
    ExperienceEntry,
    MetaLearningResult,
)
from ultron_core.thinking.thinking_engine.distillation import (  # noqa: F401
    DistillationResult,
    TeacherPrediction,
)
from ultron_core.thinking.thinking_engine.nas import (  # noqa: F401
    ArchitectureSpec,
    ArchitectureTrial,
    NASResult,
)
from ultron_core.thinking.thinking_engine.compression import (  # noqa: F401
    CompressionResult,
    CompressionSpec,
)
from ultron_core.thinking.thinking_engine.meta_reasoning import (  # noqa: F401
    CritiqueRound,
    MetaReasoningResult,
)
from ultron_core.thinking.thinking_engine.self_improvement import (  # noqa: F401
    FeedbackEntry,
    ImprovementRecord,
    SelfImprovementResult,
)
from ultron_core.thinking.thinking_engine.emergent import (  # noqa: F401
    CrossDomainPattern,
    EmergentPattern,
    EmergentResult,
)
from ultron_core.thinking.thinking_engine.safety import (  # noqa: F401
    SafetyCheck,
    SafetyResult,
)
from ultron_core.thinking.thinking_engine.quality import (  # noqa: F401
    QualityDimension,
    QualityResult,
)
from ultron_core.thinking.thinking_engine.memory import (  # noqa: F401
    MemoryEntry,
    MemoryQuery,
    MemoryResult,
)
from ultron_core.thinking.thinking_engine.trace import (  # noqa: F401
    TraceEntry,
    TraceExport,
    TraceSummary,
)
from ultron_core.thinking.thinking_engine.streaming import (  # noqa: F401
    StreamingChunk,
    StreamingEvent,
    StreamingResult,
)
from ultron_core.thinking.thinking_engine.batch import (  # noqa: F401
    BatchConfig,
    BatchItem,
    BatchResult,
)
from ultron_core.thinking.thinking_engine.diagnostics import (  # noqa: F401
    DiagnosticReport,
    ExecutionProfile,
    StageProfile,
)
from ultron_core.thinking.thinking_engine.cache import (  # noqa: F401
    CacheEntry,
    CacheStats,
    CacheConfig,
    compute_cache_key,
)
from ultron_core.thinking.thinking_engine.export import (  # noqa: F401
    ExportConfig,
    ExportResult,
    export_to_json,
    export_to_jsonl,
    export_to_csv,
    export_to_text,
)
from ultron_core.thinking.thinking_engine.protocol import (  # noqa: F401
    ProtocolPhase,
    ProtocolResult,
    ProtocolConfig,
)
from ultron_core.thinking.thinking_engine.speculative import (  # noqa: F401
    DraftToken,
    SpeculativeConfig,
    SpeculativeResult,
)
from ultron_core.thinking.thinking_engine.agent import (  # noqa: F401
    AgentState,
    AgentMessage,
    AgentResult,
)
from ultron_core.thinking.thinking_engine.adaptive import (  # noqa: F401
    AdaptiveBudget,
    DifficultyScore,
)
from ultron_core.thinking.thinking_engine.consistency import (  # noqa: F401
    ConsistencyVote,
    ConsistencyResult,
)
from ultron_core.thinking.thinking_engine.refusal import (  # noqa: F401
    RefusalReason,
    RefusalResult,
)
from ultron_core.thinking.thinking_engine.quality_scoring import (  # noqa: F401
    QualityModel,
    QualityTrend,
)
from ultron_core.thinking.thinking_engine.context import (  # noqa: F401
    ContextWindow,
    ContextTruncation,
)
from ultron_core.thinking.thinking_engine.orchestration import (  # noqa: F401
    PipelineStageConfig,
    PipelineExecution,
    PipelineOrchestrationResult,
    PipelineOrchestrator,
)
from ultron_core.thinking.thinking_engine.monitoring import (  # noqa: F401
    MetricPoint,
    MetricSummary,
    MonitoringConfig,
)
from ultron_core.thinking.thinking_engine.security import (  # noqa: F401
    SecurityPolicy,
    SecurityResult,
    mask_token,
)
from ultron_core.thinking.thinking_engine.network import (  # noqa: F401
    NetworkConfig,
    NetworkResult,
)
from ultron_core.thinking.thinking_engine.concurrency import (  # noqa: F401
    ConcurrencyConfig,
    WorkerStats,
)
from ultron_core.thinking.thinking_engine.serialization import (  # noqa: F401
    SerialisationConfig,
    serialise_json,
    serialise_json_compressed,
    deserialise_json,
)
from ultron_core.thinking.thinking_engine.hashing import (  # noqa: F401
    HashConfig,
    compute_hash,
    compute_checksum,
)
from ultron_core.thinking.thinking_engine.logging_module import (  # noqa: F401
    LoggingConfig,
    LogEntry,
)
from ultron_core.thinking.thinking_engine.audit import (  # noqa: F401
    AuditEntry,
    AuditConfig,
    AuditTrail,
)
from ultron_core.thinking.thinking_engine.alerting import (  # noqa: F401
    AlertRule,
    AlertState,
    NotificationConfig,
)
from ultron_core.thinking.thinking_engine.version import (  # noqa: F401
    VersionInfo,
    CompatibilityCheck,
)
from ultron_core.thinking.thinking_engine.telemetry import (  # noqa: F401
    TelemetrySpan,
    TelemetryEvent,
)
from ultron_core.thinking.thinking_engine.retry import (  # noqa: F401
    RetryPolicy,
    RetryState,
)
from ultron_core.thinking.thinking_engine.circuit_breaker import (  # noqa: F401
    CircuitBreakerConfig,
    CircuitBreakerState,
)
from ultron_core.thinking.thinking_engine.rate_limit import (  # noqa: F401
    RateLimitConfig,
    TokenBucket,
    RateLimitResult,
)
from ultron_core.thinking.thinking_engine.health import (  # noqa: F401
    HealthCheck,
    HealthStatus,
    HealthConfig,
)
from ultron_core.thinking.thinking_engine.config_manager import (  # noqa: F401
    ConfigLayer,
    ConfigOverride,
    ConfigValidationResult,
)
from ultron_core.thinking.thinking_engine.plugin import (  # noqa: F401
    PluginMetadata,
    PluginState,
    PluginConfig,
)
from ultron_core.thinking.thinking_engine.extension import (  # noqa: F401
    ExtensionHook,
    ExtensionRegistration,
    ExtensionConfig,
)
from ultron_core.thinking.thinking_engine.middleware import (  # noqa: F401
    MiddlewareDefinition,
    MiddlewareChain,
    MiddlewareContext,
)
from ultron_core.thinking.thinking_engine.interceptor import (  # noqa: F401
    InterceptorRegistration,
    InterceptorResult,
    InterceptorConfig,
)
from ultron_core.thinking.thinking_engine.transformer import (  # noqa: F401
    TransformationRule,
    TransformationPipeline,
    TransformationResult,
)
from ultron_core.thinking.thinking_engine.adapter import (  # noqa: F401
    AdapterDefinition,
    AdapterConversion,
    AdapterConfig,
)
from ultron_core.thinking.thinking_engine.serializer import (  # noqa: F401
    SerializerDefinition,
    SerializationResult,
    SerializerConfig,
)
from ultron_core.thinking.thinking_engine.deserializer import (  # noqa: F401
    DeserializerDefinition,
    DeserializationResult,
    DeserializerConfig,
)
from ultron_core.thinking.thinking_engine.validator_registry import (  # noqa: F401
    ValidatorRegistration,
    ValidationPipeline,
    ValidatorRegistryConfig,
)
from ultron_core.thinking.thinking_engine.schema import (  # noqa: F401
    SchemaField,
    SchemaDefinition,
    SchemaConfig,
)
from ultron_core.thinking.thinking_engine.rule import (  # noqa: F401
    RuleCondition,
    RuleAction,
    RuleDefinition,
    RuleEvaluation,
    RuleConfig,
)
from ultron_core.thinking.thinking_engine.engine import (  # noqa: F401
    EngineRule,
    RuleEngine,
    RuleMatch,
    EngineConfig,
)
from ultron_core.thinking.thinking_engine.timezone_engine import (  # noqa: F401
    TimezoneDefinition,
    TimezoneConversion,
    TimezoneOffset,
    TimezoneDatabase,
    TimezoneConfig,
)
from ultron_core.thinking.thinking_engine.currency_engine import (  # noqa: F401
    CurrencyDefinition,
    CurrencyRate,
    CurrencyPair,
    CurrencyConversion,
    CurrencyManager,
    CurrencyConfig,
)
from ultron_core.thinking.thinking_engine.unit_engine import (  # noqa: F401
    UnitDefinition,
    UnitConversion,
    UnitSystem,
    UnitConverter,
    UnitManager,
    UnitConfig,
)
from ultron_core.thinking.thinking_engine.measurement_engine import (  # noqa: F401
    MeasurementDefinition,
    MeasurementResult,
    MeasurementUncertainty,
    MeasurementSeries,
    MeasurementConfig,
)
from ultron_core.thinking.thinking_engine.statistics_engine import (  # noqa: F401
    StatisticsDefinition,
    DescriptiveStats,
    StatisticalTest,
    Distribution,
    StatisticsManager,
    StatisticsConfig,
)
from ultron_core.thinking.thinking_engine.algebra_engine import (  # noqa: F401
    AlgebraExpression,
    AlgebraEquation,
    Polynomial,
    Matrix,
    AlgebraManager,
    AlgebraConfig,
)
from ultron_core.thinking.thinking_engine.calculus_engine import (  # noqa: F401
    CalculusFunction,
    Derivative,
    Integral,
    Limit,
    SeriesExpansion,
    CalculusManager,
    CalculusConfig,
)
from ultron_core.thinking.thinking_engine.linear_algebra_engine import (  # noqa: F401
    Vector,
    LinearSystem,
    MatrixDecomposition,
    LinearAlgebraManager,
    LinearAlgebraConfig,
)
from ultron_core.thinking.thinking_engine.optimization_engine import (  # noqa: F401
    OptimizationProblem,
    ObjectiveFunction,
    Constraint,
    OptimizationResult,
    OptimizationAlgorithm,
    OptimizationManager,
    OptimizationConfig,
)
from ultron_core.thinking.thinking_engine.gradient_engine import (  # noqa: F401
    GradientDefinition,
    Gradient,
    GradientDescent,
    GradientApplication,
    GradientManager,
    GradientConfig,
)
from ultron_core.thinking.thinking_engine.neural_network_engine import (  # noqa: F401
    NeuronDefinition,
    LayerDefinition,
    NetworkDefinition,
    TrainingSession,
    NeuralNetworkManager,
    NeuralNetworkConfig,
)
from ultron_core.thinking.thinking_engine.deep_learning_engine import (  # noqa: F401
    ModelArchitecture,
    TrainingConfiguration,
    TrainingResult,
    DeepLearningModel,
    DeepLearningManager,
    DeepLearningConfig,
)
from ultron_core.thinking.thinking_engine.reinforcement_learning_engine import (  # noqa: F401
    EnvironmentDefinition,
    AgentDefinition,
    PolicyDefinition,
    RewardDefinition,
    EpisodeResult,
    RLTrainingResult,
    RLManager,
    RLConfig,
)
from ultron_core.thinking.thinking_engine.q_learning_engine import (  # noqa: F401
    QTableEntry,
    QTable,
    QLearningSession,
    QLearningManager,
    QLearningConfig,
)
from ultron_core.thinking.thinking_engine.sarsa_engine import (  # noqa: F401
    SARSATableEntry,
    SARSATable,
    SARSASession,
    SARSAManager,
    SARSAConfig,
)
from ultron_core.thinking.thinking_engine.dqn_engine import (  # noqa: F401
    DQNNetworkDefinition,
    ExperienceReplayBuffer,
    DQNSession,
    DQNManager,
    DQNConfig,
)
from ultron_core.thinking.thinking_engine.ppo_engine import (  # noqa: F401
    PPONetworkDefinition,
    PPOPolicy,
    PPOAdvantage,
    PPOSession,
    PPOManager,
    PPOConfig,
)
from ultron_core.thinking.thinking_engine.actor_critic_engine import (  # noqa: F401
    ActorNetworkDefinition,
    CriticNetworkDefinition,
    ActorCriticSession,
    ActorCriticManager,
    ActorCriticConfig,
)
from ultron_core.thinking.thinking_engine.mcts_engine import (  # noqa: F401
    MCTSNode,
    MCTSTree,
    MCTSSimulation,
    MCTSBackpropagation,
    MCTSManager,
    MCTSConfig,
)
from ultron_core.thinking.thinking_engine.beam_search_engine import (  # noqa: F401
    BeamSearchState,
    BeamSearchCandidate,
    BeamSearchResult,
    BeamSearchManager,
    BeamSearchConfig,
)
from ultron_core.thinking.thinking_engine.a_star_engine import (  # noqa: F401
    AStarNode,
    AStarGraph,
    AStarHeuristic,
    AStarResult,
    AStarSearcher,
    AStarManager,
    AStarConfig,
)
from ultron_core.thinking.thinking_engine.dijkstra_engine import (  # noqa: F401
    DijkstraNode,
    DijkstraGraph,
    DijkstraResult,
    DijkstraSearcher,
    DijkstraManager,
    DijkstraConfig,
)
from ultron_core.thinking.thinking_engine.bellman_ford_engine import (  # noqa: F401
    BellmanFordNode,
    BellmanFordEdge,
    BellmanFordGraph,
    BellmanFordResult,
    BellmanFordSearcher,
    BellmanFordManager,
    BellmanFordConfig,
)
from ultron_core.thinking.thinking_engine.floyd_warshall_engine import (  # noqa: F401
    FloydWarshallNode,
    FloydWarshallEdge,
    FloydWarshallGraph,
    FloydWarshallMatrix,
    FloydWarshallResult,
    FloydWarshallSolver,
    FloydWarshallManager,
    FloydWarshallConfig,
)
from ultron_core.thinking.thinking_engine.prim_engine import (  # noqa: F401
    PrimNode,
    PrimEdge,
    PrimGraph,
    PrimResult,
    PrimSolver,
    PrimManager,
    PrimConfig,
)
from ultron_core.thinking.thinking_engine.kruskal_engine import (  # noqa: F401
    KruskalNode,
    KruskalEdge,
    KruskalUnionFind,
    KruskalGraph,
    KruskalResult,
    KruskalSolver,
    KruskalManager,
    KruskalConfig,
)
from ultron_core.thinking.thinking_engine.topological_sort_engine import (  # noqa: F401
    TopologicalNode,
    TopologicalEdge,
    TopologicalGraph,
    TopologicalOrder,
    TopologicalSorter,
    TopologicalManager,
    TopologicalConfig,
)
from ultron_core.thinking.thinking_engine.graph_traversal_engine import (  # noqa: F401
    TraversalState,
    TraversalGraph,
    BFSResult,
    DFSResult,
    GraphTraversal,
    TraversalManager,
    TraversalConfig,
)

__all__ = [
    # Data structures
    "ThinkingEngineConfig",
    "ThinkingResult",
    "GenerationResult",
    "PhaseResult",
    "ThinkingStats",
    "ThinkingCacheEntry",
    # Reasoning
    "ChainStep",
    "ChainOfThought",
    "ThoughtNode",
    "TreeOfThought",
    "ThoughtEdge",
    "GraphOfThought",
    "ReasoningResult",
    # Causal
    "CausalVariable",
    "CausalRelation",
    "CausalGraph",
    "Counterfactual",
    "CausalResult",
    # Temporal
    "TemporalStep",
    "TemporalChain",
    "TemporalRelation",
    "TemporalResult",
    # Uncertainty
    "UncertaintyEstimate",
    "ConfidenceInterval",
    "UncertaintyBreakdown",
    "UncertaintyResult",
    # Planning
    "PlanStep",
    "PlanBranch",
    "PlanningResult",
    # Coordination
    "AgentPosition",
    "CoordinationRound",
    "CoordinationResult",
    # Meta learning
    "ExperienceEntry",
    "MetaLearningResult",
    # Distillation
    "TeacherPrediction",
    "DistillationResult",
    # NAS
    "ArchitectureSpec",
    "ArchitectureTrial",
    "NASResult",
    # Compression
    "CompressionSpec",
    "CompressionResult",
    # Meta reasoning
    "CritiqueRound",
    "MetaReasoningResult",
    # Self improvement
    "ImprovementRecord",
    "FeedbackEntry",
    "SelfImprovementResult",
    # Emergent
    "EmergentPattern",
    "CrossDomainPattern",
    "EmergentResult",
    # Safety
    "SafetyCheck",
    "SafetyResult",
    # Quality
    "QualityDimension",
    "QualityResult",
    # Memory
    "MemoryEntry",
    "MemoryQuery",
    "MemoryResult",
    # Trace
    "TraceEntry",
    "TraceSummary",
    "TraceExport",
    # Streaming
    "StreamingChunk",
    "StreamingResult",
    "StreamingEvent",
    # Batch
    "BatchItem",
    "BatchResult",
    "BatchConfig",
    # Diagnostics
    "StageProfile",
    "ExecutionProfile",
    "DiagnosticReport",
    # Cache
    "CacheEntry",
    "CacheStats",
    "CacheConfig",
    "compute_cache_key",
    # Export
    "ExportConfig",
    "ExportResult",
    "export_to_json",
    "export_to_jsonl",
    "export_to_csv",
    "export_to_text",
    # Protocol
    "ProtocolPhase",
    "ProtocolResult",
    "ProtocolConfig",
    # Speculative
    "DraftToken",
    "SpeculativeConfig",
    "SpeculativeResult",
    # Agent
    "AgentState",
    "AgentMessage",
    "AgentResult",
    # Adaptive
    "AdaptiveBudget",
    "DifficultyScore",
    # Consistency
    "ConsistencyVote",
    "ConsistencyResult",
    # Refusal
    "RefusalReason",
    "RefusalResult",
    # Quality scoring
    "QualityModel",
    "QualityTrend",
    # Context
    "ContextWindow",
    "ContextTruncation",
    # Orchestration
    "PipelineStageConfig",
    "PipelineExecution",
    "PipelineOrchestrationResult",
    "PipelineOrchestrator",
    # Monitoring
    "MetricPoint",
    "MetricSummary",
    "MonitoringConfig",
    # Security
    "SecurityPolicy",
    "SecurityResult",
    "mask_token",
    # Network
    "NetworkConfig",
    "NetworkResult",
    # Concurrency
    "ConcurrencyConfig",
    "WorkerStats",
    # Serialisation
    "SerialisationConfig",
    "serialise_json",
    "serialise_json_compressed",
    "deserialise_json",
    # Hashing
    "HashConfig",
    "compute_hash",
    "compute_checksum",
    # Logging
    "LoggingConfig",
    "LogEntry",
    # Audit
    "AuditEntry",
    "AuditConfig",
    "AuditTrail",
    # Alerting
    "AlertRule",
    "AlertState",
    "NotificationConfig",
    # Version
    "VersionInfo",
    "CompatibilityCheck",
    # Telemetry
    "TelemetrySpan",
    "TelemetryEvent",
    # Retry
    "RetryPolicy",
    "RetryState",
    # Circuit breaker
    "CircuitBreakerConfig",
    "CircuitBreakerState",
    # Rate limit
    "RateLimitConfig",
    "TokenBucket",
    "RateLimitResult",
    # Health
    "HealthCheck",
    "HealthStatus",
    "HealthConfig",
    # Config manager
    "ConfigLayer",
    "ConfigOverride",
    "ConfigValidationResult",
    # Plugin
    "PluginMetadata",
    "PluginState",
    "PluginConfig",
    # Extension
    "ExtensionHook",
    "ExtensionRegistration",
    "ExtensionConfig",
    # Middleware
    "MiddlewareDefinition",
    "MiddlewareChain",
    "MiddlewareContext",
    # Interceptor
    "InterceptorRegistration",
    "InterceptorResult",
    "InterceptorConfig",
    # Transformer
    "TransformationRule",
    "TransformationPipeline",
    "TransformationResult",
    # Adapter
    "AdapterDefinition",
    "AdapterConversion",
    "AdapterConfig",
    # Serializer
    "SerializerDefinition",
    "SerializationResult",
    "SerializerConfig",
    # Deserializer
    "DeserializerDefinition",
    "DeserializationResult",
    "DeserializerConfig",
    # Validator registry
    "ValidatorRegistration",
    "ValidationPipeline",
    "ValidatorRegistryConfig",
    # Schema
    "SchemaField",
    "SchemaDefinition",
    "SchemaConfig",
    # Rule
    "RuleCondition",
    "RuleAction",
    "RuleDefinition",
    "RuleEvaluation",
    "RuleConfig",
    # Engine
    "EngineRule",
    "RuleEngine",
    "RuleMatch",
    "EngineConfig",
    # Timezone
    "TimezoneDefinition",
    "TimezoneConversion",
    "TimezoneOffset",
    "TimezoneDatabase",
    "TimezoneConfig",
    # Currency
    "CurrencyDefinition",
    "CurrencyRate",
    "CurrencyPair",
    "CurrencyConversion",
    "CurrencyManager",
    "CurrencyConfig",
    # Unit
    "UnitDefinition",
    "UnitConversion",
    "UnitSystem",
    "UnitConverter",
    "UnitManager",
    "UnitConfig",
    # Measurement
    "MeasurementDefinition",
    "MeasurementResult",
    "MeasurementUncertainty",
    "MeasurementSeries",
    "MeasurementConfig",
    # Statistics
    "StatisticsDefinition",
    "DescriptiveStats",
    "StatisticalTest",
    "Distribution",
    "StatisticsManager",
    "StatisticsConfig",
    # Algebra
    "AlgebraExpression",
    "AlgebraEquation",
    "Polynomial",
    "Matrix",
    "AlgebraManager",
    "AlgebraConfig",
    # Calculus
    "CalculusFunction",
    "Derivative",
    "Integral",
    "Limit",
    "SeriesExpansion",
    "CalculusManager",
    "CalculusConfig",
    # Linear Algebra
    "Vector",
    "LinearSystem",
    "MatrixDecomposition",
    "LinearAlgebraManager",
    "LinearAlgebraConfig",
    # Optimization
    "OptimizationProblem",
    "ObjectiveFunction",
    "Constraint",
    "OptimizationResult",
    "OptimizationAlgorithm",
    "OptimizationManager",
    "OptimizationConfig",
    # Gradient
    "GradientDefinition",
    "Gradient",
    "GradientDescent",
    "GradientApplication",
    "GradientManager",
    "GradientConfig",
    # Neural Network
    "NeuronDefinition",
    "LayerDefinition",
    "NetworkDefinition",
    "TrainingSession",
    "NeuralNetworkManager",
    "NeuralNetworkConfig",
    # Deep Learning
    "ModelArchitecture",
    "TrainingConfiguration",
    "TrainingResult",
    "DeepLearningModel",
    "DeepLearningManager",
    "DeepLearningConfig",
    # Reinforcement Learning
    "EnvironmentDefinition",
    "AgentDefinition",
    "PolicyDefinition",
    "RewardDefinition",
    "EpisodeResult",
    "RLTrainingResult",
    "RLManager",
    "RLConfig",
    # Q-Learning
    "QTableEntry",
    "QTable",
    "QLearningSession",
    "QLearningManager",
    "QLearningConfig",
    # SARSA
    "SARSATableEntry",
    "SARSATable",
    "SARSASession",
    "SARSAManager",
    "SARSAConfig",
    # DQN
    "DQNNetworkDefinition",
    "ExperienceReplayBuffer",
    "DQNSession",
    "DQNManager",
    "DQNConfig",
    # PPO
    "PPONetworkDefinition",
    "PPOPolicy",
    "PPOAdvantage",
    "PPOSession",
    "PPOManager",
    "PPOConfig",
    # Actor-Critic
    "ActorNetworkDefinition",
    "CriticNetworkDefinition",
    "ActorCriticSession",
    "ActorCriticManager",
    "ActorCriticConfig",
    # MCTS
    "MCTSNode",
    "MCTSTree",
    "MCTSSimulation",
    "MCTSBackpropagation",
    "MCTSManager",
    "MCTSConfig",
    # Beam Search
    "BeamSearchState",
    "BeamSearchCandidate",
    "BeamSearchResult",
    "BeamSearchManager",
    "BeamSearchConfig",
    # A* Search
    "AStarNode",
    "AStarGraph",
    "AStarHeuristic",
    "AStarResult",
    "AStarSearcher",
    "AStarManager",
    "AStarConfig",
    # Dijkstra
    "DijkstraNode",
    "DijkstraGraph",
    "DijkstraResult",
    "DijkstraSearcher",
    "DijkstraManager",
    "DijkstraConfig",
    # Bellman-Ford
    "BellmanFordNode",
    "BellmanFordEdge",
    "BellmanFordGraph",
    "BellmanFordResult",
    "BellmanFordSearcher",
    "BellmanFordManager",
    "BellmanFordConfig",
    # Floyd-Warshall
    "FloydWarshallNode",
    "FloydWarshallEdge",
    "FloydWarshallGraph",
    "FloydWarshallMatrix",
    "FloydWarshallResult",
    "FloydWarshallSolver",
    "FloydWarshallManager",
    "FloydWarshallConfig",
    # Prim
    "PrimNode",
    "PrimEdge",
    "PrimGraph",
    "PrimResult",
    "PrimSolver",
    "PrimManager",
    "PrimConfig",
    # Kruskal
    "KruskalNode",
    "KruskalEdge",
    "KruskalUnionFind",
    "KruskalGraph",
    "KruskalResult",
    "KruskalSolver",
    "KruskalManager",
    "KruskalConfig",
    # Topological Sort
    "TopologicalNode",
    "TopologicalEdge",
    "TopologicalGraph",
    "TopologicalOrder",
    "TopologicalSorter",
    "TopologicalManager",
    "TopologicalConfig",
    # Graph Traversal
    "TraversalState",
    "TraversalGraph",
    "BFSResult",
    "DFSResult",
    "GraphTraversal",
    "TraversalManager",
    "TraversalConfig",
    # Strategies
    "ThinkingStrategy",
    "GenerationStrategy",
    "BudgetStrategy",
    "QualityStrategy",
    "RefusalStrategy",
    # Controllers
    "ThinkingEngine",
    "GenerationController",
    "BudgetController",
    "QualityController",
    "RefusalController",
    "StreamingController",
    # Validators
    "ThinkingConfigValidator",
    "ThinkingResultValidator",
    "BudgetValidator",
    # Convenience functions
    "create_thinking_engine",
    "quick_think",
    "deep_think",
    "safe_think",
    "tool_think",
    "debate_think",
    "run_generation",
    "is_thinking_enabled",
    "get_thinking_stats",
    "reset_thinking_defaults",
    "get_thinking_config_summary",
    "list_thinking_generations",
    "get_thinking_generation_description",
    # Registry
    "register_thinking_component",
    "get_thinking_component",
    "list_thinking_components",
    "clear_thinking_registry",
    # Exceptions
    "ThinkingEngineError",
    "ThinkingConfigError",
    "ThinkingResultError",
    "BudgetExceededError",
    # Constants (also exported for convenience)
    "THINKING_VERSION",
    "DEFAULT_THINKING_BUDGET",
    "DEFAULT_THINKING_VISIBLE",
    "DEFAULT_N_CANDIDATES",
    "DEFAULT_SELF_CONSISTENCY_SAMPLES",
    "DEFAULT_REFUSAL_THRESHOLD",
    "DEFAULT_MAX_TOOL_CALLS",
    "DEFAULT_MAX_CHAIN_STEPS",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_SPECULATIVE_K",
    "DEFAULT_PHASE_NAMES",
    "QUALITY_TIER_GOOD",
    "QUALITY_TIER_ACCEPTABLE",
    "QUALITY_TIER_LOW",
    "QUALITY_THRESHOLD_GOOD",
    "QUALITY_THRESHOLD_ACCEPTABLE",
    "THINKING_STATUS_SUCCESS",
    "THINKING_STATUS_REFUSED",
    "THINKING_STATUS_ERROR",
    "THINKING_STATUS_PARTIAL",
    "THINKING_GENERATIONS",
    "THINKING_GENERATION_DESCRIPTIONS",
    "THINKING_REGISTRY",
]
