# Stage C — bounded multi-step trace verification

**Status:** a deterministic exact-rational trace verifier, not a general multi-step reasoning model or benchmark result.

The verifier in `ultron_core/stage_c_steps.py` accepts a sequence of named arithmetic steps. Each step's expression may reference only earlier, successfully verified values. It checks the claimed intermediate result and the final expression against an independently supplied exact answer.

The evaluator uses a restricted Python AST whitelist for integer/decimal literals, names, unary signs and the four rational arithmetic operators. It does not use `eval`, execute arbitrary code, call a model, or create data.

Numeric literals are read from the original expression source with `ast.get_source_segment` and parsed by the shared bounded exact-rational parser (`ultron_core/exact_rational.py`), so decimal and scientific notation stay exact instead of round-tripping through binary floats. A prior implementation that converted the AST float back into a string rounded `9007199254740993.0` and underflowed `1e-400` to zero; both are now exact, and inputs that exceed an explicit budget fail closed rather than being approximated.

## Explicit budgets

| Budget | Limit |
| --- | --- |
| Expression source length (per step and final) | 512 characters |
| AST nodes per expression | 128 |
| Trace steps | 256 |
| Numeric literal token | 128 characters |
| Rational text (shared, `exact_rational`) | 2,048 characters |
| Decimal exponent magnitude (shared) | 1,024 |
| Reduced numerator/denominator (shared) | 4,096 bits each |

This is a narrow benchmark component for arithmetic chains. It does not solve natural-language word problems, validate semantic decomposition, prove algebraic transformations outside the supported arithmetic, or establish competition-math ability. Stage C remains unpassed until frozen, held-out multi-step tasks and matched baseline results demonstrate improvement.
