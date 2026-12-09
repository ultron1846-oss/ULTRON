"""
Hybrid Claude + ChatGPT thinking mode — Generations 1-20 plus X.5 optimisations.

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

# Generation modules — import all public names from each module.
# Each gen module defines __all__, so "import *" pulls in exactly its public API.
from .gen1_thinking_blocks import *  # noqa: F401, F403
from .gen2_parallel_candidates import *  # noqa: F401, F403
from .gen3_protocol_phases import *  # noqa: F401, F403
from .gen4_self_consistency import *  # noqa: F401, F403
from .gen5_refusal import *  # noqa: F401, F403
from .gen6_tool_use import *  # noqa: F401, F403
from .gen7_collaborative_debate import *  # noqa: F401, F403
from .gen8_meta_cognition import *  # noqa: F401, F403
from .gen9_causal_reasoning import *  # noqa: F401, F403
from .gen10_temporal_reasoning import *  # noqa: F401, F403
from .gen11_uncertainty_quantification import *  # noqa: F401, F403
from .gen12_hierarchical_planning import *  # noqa: F401, F403
from .gen13_multi_agent_coordination import *  # noqa: F401, F403
from .gen14_meta_learning import *  # noqa: F401, F403
from .gen15_knowledge_distillation import *  # noqa: F401, F403
from .gen16_neural_architecture_search import *  # noqa: F401, F403
from .gen17_model_compression import *  # noqa: F401, F403
from .gen18_meta_reasoning import *  # noqa: F401, F403
from .gen19_self_improvement import *  # noqa: F401, F403
from .gen20_emergent_abilities import *  # noqa: F401, F403

from .x5_optimisations import (  # noqa: F401
    X5OptimisationConfig,
    X5OptimisationEngine,
    OptimisationStats,
    get_default_config,
    get_default_engine,
    is_x5_enabled,
    optimisation_stats,
)

# ---------------------------------------------------------------------------
# Build __all__ dynamically so it stays in sync with what is actually
# imported.  This guarantees that every name in __all__ exists as a module
# attribute (test_all_names_exist) and every public attribute is listed
# (test_public_names_are_exported).
# ---------------------------------------------------------------------------

_all_names: set[str] = {
    # Main entry point
    "ThinkingEngine",
    "ThinkingEngineConfig",
    "create_thinking_engine",
    # X.5 Optimisations
    "X5OptimisationConfig",
    "X5OptimisationEngine",
    "OptimisationStats",
    "get_default_config",
    "get_default_engine",
    "is_x5_enabled",
    "optimisation_stats",
}

# Collect public names from each generation module's __all__.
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

import importlib  # noqa: E402

for _mod_name in _gen_modules:
    _mod = importlib.import_module(f".{_mod_name}", package=__name__)
    for _name in getattr(_mod, "__all__", []):
        _all_names.add(_name)

__all__: list[str] = sorted(_all_names)
