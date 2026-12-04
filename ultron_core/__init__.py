"""ULTRON original mathematical reasoning core prototype.

Public names are resolved lazily on first attribute access (PEP 562) so that
importing this package or any of its non-model submodules — evaluation
infrastructure, exact rational tooling, curriculum data, agent tools — does
not require PyTorch. Names backed by torch-dependent modules (``NeuroSparseModel``,
the inference engine, ...) still raise the original ``ImportError`` when
accessed without torch installed; nothing is faked or silently skipped.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_MODULES = {
    "NeuroSparseConfig": "config",
    "count_parameters": "config",
    "count_total_parameters": "config",
    "NeuroSparseModel": "model",
    "Expr": "math_ir",
    "ExprKind": "math_ir",
    "FormulaCandidate": "math_ir",
    "VerificationStatus": "math_ir",
    "MathTokenizer": "math_tokenizer",
    "MathVocabulary": "math_tokenizer",
    "MathExample": "data_generation",
    "generate_examples": "data_generation",
    "MathParser": "math_parser",
    "MathParseError": "math_parser",
    "parse_math": "math_parser",
    "simplify": "symbolic",
    "Polynomial": "polynomial",
    "PolynomialError": "polynomial",
    "PolynomialLimits": "polynomial",
    "RationalFunction": "rational",
    "RationalExpressionError": "rational",
    "RationalDomainError": "rational",
    "RealAlgebraicNumber": "algebraic",
    "resultant_polynomial": "algebraic_arithmetic",
    "PolynomialIdentityResult": "polynomial_verifier",
    "verify_polynomial_identity": "polynomial_verifier",
    "validate_polynomial_identity_certificate": "polynomial_verifier",
    "RationalIdentityResult": "rational_verifier",
    "verify_rational_identity": "rational_verifier",
    "validate_rational_identity_certificate": "rational_verifier",
    "CognitiveBehaviorProfile": "cognitive_profile",
    "CognitiveMode": "cognitive_profile",
    "DEFAULT_COGNITIVE_PROFILE": "cognitive_profile",
    "run_math_solver": "math_solver_tool",
    "solve_linear": "math_solver_tool",
    "MATH_SOLVER_TOOL": "agent_tools",
    "KNOWLEDGE_SEARCH_TOOL": "agent_tools",
    "get_tool_specs": "agent_tools",
    "execute_tool": "agent_tools",
    "load_knowledge_bank": "knowledge_bank",
    "search_knowledge": "knowledge_bank",
    "Problem": "problem",
    "ProblemVerifier": "problem",
    "CoreExactVerifier": "problem",
    "ReplayGeneratorVerifier": "problem",
    "MathTaskRecord": "task_schema",
    "VerificationReceipt": "task_schema",
    "SamplingParams": "sampling",
    "Sampler": "sampling",
    "ULTRONInferenceEngine": "inference",
    "load_inference_engine": "inference",
    "load_compressed_inference_engine": "inference",
    # Submodule names themselves, so ``ultron_core.model`` keeps working.
    "config": "config",
    "model": "model",
    "math_ir": "math_ir",
    "math_tokenizer": "math_tokenizer",
    "data_generation": "data_generation",
    "math_parser": "math_parser",
    "symbolic": "symbolic",
    "polynomial": "polynomial",
    "rational": "rational",
    "algebraic": "algebraic",
    "algebraic_arithmetic": "algebraic_arithmetic",
    "polynomial_verifier": "polynomial_verifier",
    "rational_verifier": "rational_verifier",
    "cognitive_profile": "cognitive_profile",
    "math_solver_tool": "math_solver_tool",
    "agent_tools": "agent_tools",
    "knowledge_bank": "knowledge_bank",
    "problem": "problem",
    "task_schema": "task_schema",
    "inference": "inference",
    "sampling": "sampling",
    "self_consistency": "self_consistency",
}

__all__ = [
    "NeuroSparseConfig", "count_parameters", "count_total_parameters", "NeuroSparseModel", "Expr", "ExprKind", "FormulaCandidate", "VerificationStatus", "MathTokenizer", "MathVocabulary", "MathExample", "generate_examples", "MathParser", "MathParseError", "parse_math", "simplify", "Polynomial", "PolynomialError", "PolynomialLimits", "RationalFunction", "RationalExpressionError", "RationalDomainError", "RealAlgebraicNumber", "resultant_polynomial", "PolynomialIdentityResult", "verify_polynomial_identity", "validate_polynomial_identity_certificate", "RationalIdentityResult", "verify_rational_identity", "validate_rational_identity_certificate", "run_math_solver", "solve_linear", "MATH_SOLVER_TOOL", "KNOWLEDGE_SEARCH_TOOL", "get_tool_specs", "execute_tool", "load_knowledge_bank", "search_knowledge", "CognitiveBehaviorProfile", "CognitiveMode", "DEFAULT_COGNITIVE_PROFILE", "Problem", "ProblemVerifier", "CoreExactVerifier", "ReplayGeneratorVerifier", "MathTaskRecord", "VerificationReceipt", "ULTRONInferenceEngine", "load_inference_engine", "load_compressed_inference_engine", "SamplingParams", "Sampler",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{module_name}", __name__)
    value = module if name == module_name else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_MODULES))
