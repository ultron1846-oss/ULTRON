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

from .thinking_engine import *  # noqa: F401, F403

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
}

import importlib  # noqa: E402

for _mod_name in _gen_modules:
    _mod = importlib.import_module(f".{_mod_name}", package=__name__)
    for _name in getattr(_mod, "__all__", []):
        _all_names.add(_name)

__all__: list[str] = sorted(_all_names)
