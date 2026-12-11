"""
Hybrid Claude + ChatGPT thinking mode — Generations 1-20.

This package implements the full hybrid thinking roadmap for ULTRON core:

Generation 1:  Visible <thinking> blocks + hidden thinking budget
Generation 2:  Parallel candidate generation
Generation 3:  Custom protocol phase control
Generation 4:  Self-consistency voting
Generation 5:  Uncertainty-based refusal
Generation 6:  Tool use within thinking
Generation 7:  Collaborative debate
Generation 8:  Meta-cognition
Generation 9:  Causal reasoning
Generation 10: Temporal reasoning
Generation 11: Uncertainty quantification
Generation 12: Hierarchical planning
Generation 13: Multi-agent coordination
Generation 14: Meta-learning
Generation 15: Knowledge distillation
Generation 16: Neural architecture search
Generation 17: Model compression
Generation 18: Meta reasoning
Generation 19: Self-improvement
Generation 20: Emergent abilities

All modules expose a consistent interface and integrate with UltronLM
via generate_with_thinking().

Main entry point:
    ThinkingEngine — unified API for all thinking features.
"""

from __future__ import annotations

from ultron_core.thinking.thinking_engine import (
    ThinkingEngineConfig,
    ThinkingResult,
    GenerationResult,
    PhaseResult,
    ThinkingStats,
    ThinkingCacheEntry,
    ChainStep,
    ChainOfThought
)

from ultron_core.thinking.thinking_engine import (
    ThoughtNode,
    TreeOfThought,
    ThoughtEdge,
    GraphOfThought,
    ReasoningResult,
    CausalVariable,
    CausalRelation,
    CausalGraph
)

from ultron_core.thinking.thinking_engine import (
    Counterfactual,
    CausalResult,
    TemporalStep,
    TemporalChain,
    TemporalRelation,
    TemporalResult,
    UncertaintyEstimate,
    ConfidenceInterval
)

from ultron_core.thinking.thinking_engine import (
    UncertaintyBreakdown,
    UncertaintyResult,
    PlanStep,
    PlanBranch,
    PlanningResult,
    AgentPosition,
    CoordinationRound,
    CoordinationResult
)

from ultron_core.thinking.thinking_engine import (
    ExperienceEntry,
    MetaLearningResult,
    TeacherPrediction,
    DistillationResult,
    ArchitectureSpec,
    ArchitectureTrial,
    NASResult,
    CompressionSpec
)

from ultron_core.thinking.thinking_engine import (
    CompressionResult,
    CritiqueRound,
    MetaReasoningResult,
    ImprovementRecord,
    FeedbackEntry,
    SelfImprovementResult,
    EmergentPattern,
    CrossDomainPattern
)

from ultron_core.thinking.thinking_engine import (
    EmergentResult,
    SafetyCheck,
    SafetyResult,
    QualityDimension,
    QualityResult,
    MemoryEntry,
    MemoryQuery,
    MemoryResult
)

from ultron_core.thinking.thinking_engine import (
    TraceEntry,
    TraceSummary,
    TraceExport,
    StreamingChunk,
    StreamingResult,
    StreamingEvent,
    BatchItem,
    BatchResult
)

from ultron_core.thinking.thinking_engine import (
    BatchConfig,
    StageProfile,
    ExecutionProfile,
    DiagnosticReport,
    CacheEntry,
    CacheStats,
    CacheConfig,
    compute_cache_key
)

from ultron_core.thinking.thinking_engine import (
    ExportConfig,
    ExportResult,
    export_to_json,
    export_to_jsonl,
    export_to_csv,
    export_to_text,
    ProtocolPhase,
    ProtocolResult
)

from ultron_core.thinking.thinking_engine import (
    ProtocolConfig,
    DraftToken,
    SpeculativeConfig,
    SpeculativeResult,
    AgentState,
    AgentMessage,
    AgentResult,
    AdaptiveBudget
)

from ultron_core.thinking.thinking_engine import (
    DifficultyScore,
    ConsistencyVote,
    ConsistencyResult,
    RefusalReason,
    RefusalResult,
    QualityModel,
    QualityTrend,
    ContextWindow
)

from ultron_core.thinking.thinking_engine import (
    ContextTruncation,
    PipelineStageConfig,
    PipelineExecution,
    PipelineOrchestrationResult,
    PipelineOrchestrator,
    MetricPoint,
    MetricSummary,
    MonitoringConfig
)

from ultron_core.thinking.thinking_engine import (
    SecurityPolicy,
    SecurityResult,
    mask_token,
    NetworkConfig,
    NetworkResult,
    ConcurrencyConfig,
    WorkerStats,
    SerialisationConfig
)

from ultron_core.thinking.thinking_engine import (
    serialise_json,
    serialise_json_compressed,
    deserialise_json,
    HashConfig,
    compute_hash,
    compute_checksum,
    LoggingConfig,
    LogEntry
)

from ultron_core.thinking.thinking_engine import (
    AuditEntry,
    AuditConfig,
    AuditTrail,
    AlertRule,
    AlertState,
    NotificationConfig,
    VersionInfo,
    CompatibilityCheck
)

from ultron_core.thinking.thinking_engine import (
    TelemetrySpan,
    TelemetryEvent,
    RetryPolicy,
    RetryState,
    CircuitBreakerConfig,
    CircuitBreakerState,
    RateLimitConfig,
    TokenBucket
)

from ultron_core.thinking.thinking_engine import (
    RateLimitResult,
    HealthCheck,
    HealthStatus,
    HealthConfig,
    ConfigLayer,
    ConfigOverride,
    ConfigValidationResult,
    PluginMetadata
)

from ultron_core.thinking.thinking_engine import (
    PluginState,
    PluginConfig,
    ExtensionHook,
    ExtensionRegistration,
    ExtensionConfig,
    MiddlewareDefinition,
    MiddlewareChain,
    MiddlewareContext
)

from ultron_core.thinking.thinking_engine import (
    InterceptorRegistration,
    InterceptorResult,
    InterceptorConfig,
    TransformationRule,
    TransformationPipeline,
    TransformationResult,
    AdapterDefinition,
    AdapterConversion
)

from ultron_core.thinking.thinking_engine import (
    AdapterConfig,
    SerializerDefinition,
    SerializationResult,
    SerializerConfig,
    DeserializerDefinition,
    DeserializationResult,
    DeserializerConfig,
    ValidatorRegistration
)

from ultron_core.thinking.thinking_engine import (
    ValidationPipeline,
    ValidatorRegistryConfig,
    SchemaField,
    SchemaDefinition,
    SchemaConfig,
    RuleCondition,
    RuleAction,
    RuleDefinition
)

from ultron_core.thinking.thinking_engine import (
    RuleEvaluation,
    RuleConfig,
    EngineRule,
    RuleEngine,
    RuleMatch,
    EngineConfig,
    TimezoneDefinition,
    TimezoneConversion
)

from ultron_core.thinking.thinking_engine import (
    TimezoneOffset,
    TimezoneDatabase,
    TimezoneConfig,
    CurrencyDefinition,
    CurrencyRate,
    CurrencyPair,
    CurrencyConversion,
    CurrencyManager
)

from ultron_core.thinking.thinking_engine import (
    CurrencyConfig,
    UnitDefinition,
    UnitConversion,
    UnitSystem,
    UnitConverter,
    UnitManager,
    UnitConfig,
    MeasurementDefinition
)

from ultron_core.thinking.thinking_engine import (
    MeasurementResult,
    MeasurementUncertainty,
    MeasurementSeries,
    MeasurementConfig,
    StatisticsDefinition,
    DescriptiveStats,
    StatisticalTest,
    Distribution
)

from ultron_core.thinking.thinking_engine import (
    StatisticsManager,
    StatisticsConfig,
    AlgebraExpression,
    AlgebraEquation,
    Polynomial,
    Matrix,
    AlgebraManager,
    AlgebraConfig
)

from ultron_core.thinking.thinking_engine import (
    CalculusFunction,
    Derivative,
    Integral,
    Limit,
    SeriesExpansion,
    CalculusManager,
    CalculusConfig,
    Vector
)

from ultron_core.thinking.thinking_engine import (
    LinearSystem,
    MatrixDecomposition,
    LinearAlgebraManager,
    LinearAlgebraConfig,
    OptimizationProblem,
    ObjectiveFunction,
    Constraint,
    OptimizationResult
)

from ultron_core.thinking.thinking_engine import (
    OptimizationAlgorithm,
    OptimizationManager,
    OptimizationConfig,
    GradientDefinition,
    Gradient,
    GradientDescent,
    GradientApplication,
    GradientManager
)

from ultron_core.thinking.thinking_engine import (
    GradientConfig,
    NeuronDefinition,
    LayerDefinition,
    NetworkDefinition,
    TrainingSession,
    NeuralNetworkManager,
    NeuralNetworkConfig,
    ModelArchitecture
)

from ultron_core.thinking.thinking_engine import (
    TrainingConfiguration,
    TrainingResult,
    DeepLearningModel,
    DeepLearningManager,
    DeepLearningConfig,
    EnvironmentDefinition,
    AgentDefinition,
    PolicyDefinition
)

from ultron_core.thinking.thinking_engine import (
    RewardDefinition,
    EpisodeResult,
    RLTrainingResult,
    RLManager,
    RLConfig,
    QTableEntry,
    QTable,
    QLearningSession
)

from ultron_core.thinking.thinking_engine import (
    QLearningManager,
    QLearningConfig,
    SARSATableEntry,
    SARSATable,
    SARSASession,
    SARSAManager,
    SARSAConfig,
    DQNNetworkDefinition
)

from ultron_core.thinking.thinking_engine import (
    ExperienceReplayBuffer,
    DQNSession,
    DQNManager,
    DQNConfig,
    PPONetworkDefinition,
    PPOPolicy,
    PPOAdvantage,
    PPOSession
)

from ultron_core.thinking.thinking_engine import (
    PPOManager,
    PPOConfig,
    ActorNetworkDefinition,
    CriticNetworkDefinition,
    ActorCriticSession,
    ActorCriticManager,
    ActorCriticConfig,
    MCTSNode
)

from ultron_core.thinking.thinking_engine import (
    MCTSTree,
    MCTSSimulation,
    MCTSBackpropagation,
    MCTSManager,
    MCTSConfig,
    BeamSearchState,
    BeamSearchCandidate,
    BeamSearchResult
)

from ultron_core.thinking.thinking_engine import (
    BeamSearchManager,
    BeamSearchConfig,
    AStarNode,
    AStarGraph,
    AStarHeuristic,
    AStarResult,
    AStarSearcher,
    AStarManager
)

from ultron_core.thinking.thinking_engine import (
    AStarConfig,
    DijkstraNode,
    DijkstraGraph,
    DijkstraResult,
    DijkstraSearcher,
    DijkstraManager,
    DijkstraConfig,
    BellmanFordNode
)

from ultron_core.thinking.thinking_engine import (
    BellmanFordEdge,
    BellmanFordGraph,
    BellmanFordResult,
    BellmanFordSearcher,
    BellmanFordManager,
    BellmanFordConfig,
    FloydWarshallNode,
    FloydWarshallEdge
)

from ultron_core.thinking.thinking_engine import (
    FloydWarshallGraph,
    FloydWarshallMatrix,
    FloydWarshallResult,
    FloydWarshallSolver,
    FloydWarshallManager,
    FloydWarshallConfig,
    PrimNode,
    PrimEdge
)

from ultron_core.thinking.thinking_engine import (
    PrimGraph,
    PrimResult,
    PrimSolver,
    PrimManager,
    PrimConfig,
    KruskalNode,
    KruskalEdge,
    KruskalUnionFind
)

from ultron_core.thinking.thinking_engine import (
    KruskalGraph,
    KruskalResult,
    KruskalSolver,
    KruskalManager,
    KruskalConfig,
    TopologicalNode,
    TopologicalEdge,
    TopologicalGraph
)

from ultron_core.thinking.thinking_engine import (
    TopologicalOrder,
    TopologicalSorter,
    TopologicalManager,
    TopologicalConfig,
    TraversalState,
    TraversalGraph,
    BFSResult,
    DFSResult
)

from ultron_core.thinking.thinking_engine import (
    GraphTraversal,
    TraversalManager,
    TraversalConfig,
    ThinkingStrategy,
    GenerationStrategy,
    BudgetStrategy,
    QualityStrategy,
    RefusalStrategy
)

from ultron_core.thinking.thinking_engine import (
    ThinkingEngine,
    GenerationController,
    BudgetController,
    QualityController,
    RefusalController,
    StreamingController,
    ThinkingConfigValidator,
    ThinkingResultValidator
)

from ultron_core.thinking.thinking_engine import (
    BudgetValidator,
    create_thinking_engine,
    quick_think,
    deep_think,
    safe_think,
    tool_think,
    debate_think,
    run_generation
)

from ultron_core.thinking.thinking_engine import (
    is_thinking_enabled,
    get_thinking_stats,
    reset_thinking_defaults,
    get_thinking_config_summary,
    list_thinking_generations,
    get_thinking_generation_description,
    register_thinking_component,
    get_thinking_component
)

from ultron_core.thinking.thinking_engine import (
    list_thinking_components,
    clear_thinking_registry,
    ThinkingEngineError,
    ThinkingConfigError,
    ThinkingResultError,
    BudgetExceededError,
    THINKING_VERSION,
    DEFAULT_THINKING_BUDGET
)

from ultron_core.thinking.thinking_engine import (
    DEFAULT_THINKING_VISIBLE,
    DEFAULT_N_CANDIDATES,
    DEFAULT_SELF_CONSISTENCY_SAMPLES,
    DEFAULT_REFUSAL_THRESHOLD,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_CHAIN_STEPS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SPECULATIVE_K
)

from ultron_core.thinking.thinking_engine import (
    DEFAULT_PHASE_NAMES,
    QUALITY_TIER_GOOD,
    QUALITY_TIER_ACCEPTABLE,
    QUALITY_TIER_LOW,
    QUALITY_THRESHOLD_GOOD,
    QUALITY_THRESHOLD_ACCEPTABLE,
    THINKING_STATUS_SUCCESS,
    THINKING_STATUS_REFUSED
)

from ultron_core.thinking.thinking_engine import (
    THINKING_STATUS_ERROR,
    THINKING_STATUS_PARTIAL,
    THINKING_GENERATIONS,
    THINKING_GENERATION_DESCRIPTIONS,
    THINKING_REGISTRY
)

_keep_alive = (
    ThinkingEngineConfig,
    ThinkingResult,
    GenerationResult,
    PhaseResult,
    ThinkingStats,
    ThinkingCacheEntry,
    ChainStep,
    ChainOfThought,
    ThoughtNode,
    TreeOfThought,
    ThoughtEdge,
    GraphOfThought,
    ReasoningResult,
    CausalVariable,
    CausalRelation,
    CausalGraph,
    Counterfactual,
    CausalResult,
    TemporalStep,
    TemporalChain,
    TemporalRelation,
    TemporalResult,
    UncertaintyEstimate,
    ConfidenceInterval,
    UncertaintyBreakdown,
    UncertaintyResult,
    PlanStep,
    PlanBranch,
    PlanningResult,
    AgentPosition,
    CoordinationRound,
    CoordinationResult,
    ExperienceEntry,
    MetaLearningResult,
    TeacherPrediction,
    DistillationResult,
    ArchitectureSpec,
    ArchitectureTrial,
    NASResult,
    CompressionSpec,
    CompressionResult,
    CritiqueRound,
    MetaReasoningResult,
    ImprovementRecord,
    FeedbackEntry,
    SelfImprovementResult,
    EmergentPattern,
    CrossDomainPattern,
    EmergentResult,
    SafetyCheck,
    SafetyResult,
    QualityDimension,
    QualityResult,
    MemoryEntry,
    MemoryQuery,
    MemoryResult,
    TraceEntry,
    TraceSummary,
    TraceExport,
    StreamingChunk,
    StreamingResult,
    StreamingEvent,
    BatchItem,
    BatchResult,
    BatchConfig,
    StageProfile,
    ExecutionProfile,
    DiagnosticReport,
    CacheEntry,
    CacheStats,
    CacheConfig,
    compute_cache_key,
    ExportConfig,
    ExportResult,
    export_to_json,
    export_to_jsonl,
    export_to_csv,
    export_to_text,
    ProtocolPhase,
    ProtocolResult,
    ProtocolConfig,
    DraftToken,
    SpeculativeConfig,
    SpeculativeResult,
    AgentState,
    AgentMessage,
    AgentResult,
    AdaptiveBudget,
    DifficultyScore,
    ConsistencyVote,
    ConsistencyResult,
    RefusalReason,
    RefusalResult,
    QualityModel,
    QualityTrend,
    ContextWindow,
    ContextTruncation,
    PipelineStageConfig,
    PipelineExecution,
    PipelineOrchestrationResult,
    PipelineOrchestrator,
    MetricPoint,
    MetricSummary,
    MonitoringConfig,
    SecurityPolicy,
    SecurityResult,
    mask_token,
    NetworkConfig,
    NetworkResult,
    ConcurrencyConfig,
    WorkerStats,
    SerialisationConfig,
    serialise_json,
    serialise_json_compressed,
    deserialise_json,
    HashConfig,
    compute_hash,
    compute_checksum,
    LoggingConfig,
    LogEntry,
    AuditEntry,
    AuditConfig,
    AuditTrail,
    AlertRule,
    AlertState,
    NotificationConfig,
    VersionInfo,
    CompatibilityCheck,
    TelemetrySpan,
    TelemetryEvent,
    RetryPolicy,
    RetryState,
    CircuitBreakerConfig,
    CircuitBreakerState,
    RateLimitConfig,
    TokenBucket,
    RateLimitResult,
    HealthCheck,
    HealthStatus,
    HealthConfig,
    ConfigLayer,
    ConfigOverride,
    ConfigValidationResult,
    PluginMetadata,
    PluginState,
    PluginConfig,
    ExtensionHook,
    ExtensionRegistration,
    ExtensionConfig,
    MiddlewareDefinition,
    MiddlewareChain,
    MiddlewareContext,
    InterceptorRegistration,
    InterceptorResult,
    InterceptorConfig,
    TransformationRule,
    TransformationPipeline,
    TransformationResult,
    AdapterDefinition,
    AdapterConversion,
    AdapterConfig,
    SerializerDefinition,
    SerializationResult,
    SerializerConfig,
    DeserializerDefinition,
    DeserializationResult,
    DeserializerConfig,
    ValidatorRegistration,
    ValidationPipeline,
    ValidatorRegistryConfig,
    SchemaField,
    SchemaDefinition,
    SchemaConfig,
    RuleCondition,
    RuleAction,
    RuleDefinition,
    RuleEvaluation,
    RuleConfig,
    EngineRule,
    RuleEngine,
    RuleMatch,
    EngineConfig,
    TimezoneDefinition,
    TimezoneConversion,
    TimezoneOffset,
    TimezoneDatabase,
    TimezoneConfig,
    CurrencyDefinition,
    CurrencyRate,
    CurrencyPair,
    CurrencyConversion,
    CurrencyManager,
    CurrencyConfig,
    UnitDefinition,
    UnitConversion,
    UnitSystem,
    UnitConverter,
    UnitManager,
    UnitConfig,
    MeasurementDefinition,
    MeasurementResult,
    MeasurementUncertainty,
    MeasurementSeries,
    MeasurementConfig,
    StatisticsDefinition,
    DescriptiveStats,
    StatisticalTest,
    Distribution,
    StatisticsManager,
    StatisticsConfig,
    AlgebraExpression,
    AlgebraEquation,
    Polynomial,
    Matrix,
    AlgebraManager,
    AlgebraConfig,
    CalculusFunction,
    Derivative,
    Integral,
    Limit,
    SeriesExpansion,
    CalculusManager,
    CalculusConfig,
    Vector,
    LinearSystem,
    MatrixDecomposition,
    LinearAlgebraManager,
    LinearAlgebraConfig,
    OptimizationProblem,
    ObjectiveFunction,
    Constraint,
    OptimizationResult,
    OptimizationAlgorithm,
    OptimizationManager,
    OptimizationConfig,
    GradientDefinition,
    Gradient,
    GradientDescent,
    GradientApplication,
    GradientManager,
    GradientConfig,
    NeuronDefinition,
    LayerDefinition,
    NetworkDefinition,
    TrainingSession,
    NeuralNetworkManager,
    NeuralNetworkConfig,
    ModelArchitecture,
    TrainingConfiguration,
    TrainingResult,
    DeepLearningModel,
    DeepLearningManager,
    DeepLearningConfig,
    EnvironmentDefinition,
    AgentDefinition,
    PolicyDefinition,
    RewardDefinition,
    EpisodeResult,
    RLTrainingResult,
    RLManager,
    RLConfig,
    QTableEntry,
    QTable,
    QLearningSession,
    QLearningManager,
    QLearningConfig,
    SARSATableEntry,
    SARSATable,
    SARSASession,
    SARSAManager,
    SARSAConfig,
    DQNNetworkDefinition,
    ExperienceReplayBuffer,
    DQNSession,
    DQNManager,
    DQNConfig,
    PPONetworkDefinition,
    PPOPolicy,
    PPOAdvantage,
    PPOSession,
    PPOManager,
    PPOConfig,
    ActorNetworkDefinition,
    CriticNetworkDefinition,
    ActorCriticSession,
    ActorCriticManager,
    ActorCriticConfig,
    MCTSNode,
    MCTSTree,
    MCTSSimulation,
    MCTSBackpropagation,
    MCTSManager,
    MCTSConfig,
    BeamSearchState,
    BeamSearchCandidate,
    BeamSearchResult,
    BeamSearchManager,
    BeamSearchConfig,
    AStarNode,
    AStarGraph,
    AStarHeuristic,
    AStarResult,
    AStarSearcher,
    AStarManager,
    AStarConfig,
    DijkstraNode,
    DijkstraGraph,
    DijkstraResult,
    DijkstraSearcher,
    DijkstraManager,
    DijkstraConfig,
    BellmanFordNode,
    BellmanFordEdge,
    BellmanFordGraph,
    BellmanFordResult,
    BellmanFordSearcher,
    BellmanFordManager,
    BellmanFordConfig,
    FloydWarshallNode,
    FloydWarshallEdge,
    FloydWarshallGraph,
    FloydWarshallMatrix,
    FloydWarshallResult,
    FloydWarshallSolver,
    FloydWarshallManager,
    FloydWarshallConfig,
    PrimNode,
    PrimEdge,
    PrimGraph,
    PrimResult,
    PrimSolver,
    PrimManager,
    PrimConfig,
    KruskalNode,
    KruskalEdge,
    KruskalUnionFind,
    KruskalGraph,
    KruskalResult,
    KruskalSolver,
    KruskalManager,
    KruskalConfig,
    TopologicalNode,
    TopologicalEdge,
    TopologicalGraph,
    TopologicalOrder,
    TopologicalSorter,
    TopologicalManager,
    TopologicalConfig,
    TraversalState,
    TraversalGraph,
    BFSResult,
    DFSResult,
    GraphTraversal,
    TraversalManager,
    TraversalConfig,
    ThinkingStrategy,
    GenerationStrategy,
    BudgetStrategy,
    QualityStrategy,
    RefusalStrategy,
    ThinkingEngine,
    GenerationController,
    BudgetController,
    QualityController,
    RefusalController,
    StreamingController,
    ThinkingConfigValidator,
    ThinkingResultValidator,
    BudgetValidator,
    create_thinking_engine,
    quick_think,
    deep_think,
    safe_think,
    tool_think,
    debate_think,
    run_generation,
    is_thinking_enabled,
    get_thinking_stats,
    reset_thinking_defaults,
    get_thinking_config_summary,
    list_thinking_generations,
    get_thinking_generation_description,
    register_thinking_component,
    get_thinking_component,
    list_thinking_components,
    clear_thinking_registry,
    ThinkingEngineError,
    ThinkingConfigError,
    ThinkingResultError,
    BudgetExceededError,
    THINKING_VERSION,
    DEFAULT_THINKING_BUDGET,
    DEFAULT_THINKING_VISIBLE,
    DEFAULT_N_CANDIDATES,
    DEFAULT_SELF_CONSISTENCY_SAMPLES,
    DEFAULT_REFUSAL_THRESHOLD,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_CHAIN_STEPS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SPECULATIVE_K,
    DEFAULT_PHASE_NAMES,
    QUALITY_TIER_GOOD,
    QUALITY_TIER_ACCEPTABLE,
    QUALITY_TIER_LOW,
    QUALITY_THRESHOLD_GOOD,
    QUALITY_THRESHOLD_ACCEPTABLE,
    THINKING_STATUS_SUCCESS,
    THINKING_STATUS_REFUSED,
    THINKING_STATUS_ERROR,
    THINKING_STATUS_PARTIAL,
    THINKING_GENERATIONS,
    THINKING_GENERATION_DESCRIPTIONS,
    THINKING_REGISTRY
)
del _keep_alive

# Generation modules — lazily imported via __getattr__ below for speed.
# Each gen module defines __all__, so "import *" pulls in exactly its public API.
_gen_modules = [
    "gen1_thinking_blocks",
    "gen2_parallel_candidates",
    "gen3_protocol_phases",
    "gen4_self_consistency",
    "gen5_refusal",
    "gen6_tool_use",
    "gen7_collaborative_debate",
    "gen8_meta_cognition",
    "gen9_causal_reasoning",
    "gen10_temporal_reasoning",
    "gen11_uncertainty_quantification",
    "gen12_hierarchical_planning",
    "gen13_multi_agent_coordination",
    "gen14_meta_learning",
    "gen15_knowledge_distillation",
    "gen16_neural_architecture_search",
    "gen17_model_compression",
    "gen18_meta_reasoning",
    "gen19_self_improvement",
    "gen20_emergent_abilities",
]

# Cache of lazily loaded gen module public names.
_lazy_gen_all: dict[str, list[str]] = {}
_lazy_gen_loaded: set[str] = set()


def _load_gen_module(name: str):
    """Lazily import a generation module and cache its public names."""
    if name in _lazy_gen_loaded:
        return
    import importlib

    _mod = importlib.import_module(f".{name}", package=__name__)
    _lazy_gen_all[name] = list(getattr(_mod, "__all__", []))
    # Re-export public names into this module's namespace.
    for _n in _lazy_gen_all[name]:
        globals()[_n] = getattr(_mod, _n)
    _lazy_gen_loaded.add(name)


def __getattr__(name: str):
    """Lazy loader for generation module public names."""
    for _mod_name in _gen_modules:
        if name in _lazy_gen_all.get(_mod_name, []):
            _load_gen_module(_mod_name)
            return globals()[name]
    # Not found yet — try loading remaining gen modules.
    for _mod_name in _gen_modules:
        if _mod_name not in _lazy_gen_loaded:
            _load_gen_module(_mod_name)
    if name in globals():
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Build __all__ — read each gen module's __all__ without triggering a full
# import of the heavy gen16/gen19 modules.  We import only to read __all__,
# which is fast compared to loading torch-dependent code.
_all_names: set[str] = {
    # Main entry point
    "ThinkingEngine",
    "ThinkingEngineConfig",
    "create_thinking_engine",
    # Default constants
    "DEFAULT_N_CANDIDATES",
    "DEFAULT_MAX_TOOL_CALLS",
    "DEFAULT_MAX_CHAIN_STEPS",
    "DEFAULT_MAX_NEW_TOKENS",
    # Version / status constants
    "THINKING_VERSION",
    "THINKING_STATUS_SUCCESS",
    "THINKING_STATUS_PARTIAL",
    "THINKING_STATUS_REFUSED",
    "THINKING_STATUS_ERROR",
    # Quality tiers
    "QUALITY_TIER_LOW",
    "QUALITY_TIER_ACCEPTABLE",
    "QUALITY_TIER_GOOD",
    # Sampling defaults
    "DEFAULT_SELF_CONSISTENCY_SAMPLES",
    "DEFAULT_SPECULATIVE_K",
}

import importlib  # noqa: E402

for _mod_name in _gen_modules:
    _mod = importlib.import_module(f".{_mod_name}", package=__name__)
    for _name in getattr(_mod, "__all__", []):
        _all_names.add(_name)

__all__: list[str] = sorted(_all_names)
