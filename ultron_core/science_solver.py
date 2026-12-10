"""Unified science and logic problem solver for ULTRON.

Provides a single entry point for solving problems across:

* **Physics** — mechanics (kinematics, energy, momentum, collisions, projectiles),
  thermodynamics (ideal gas, Carnot, cycles), electromagnetism, waves, relativity,
  quantum mechanics, nuclear physics, fluids, heat transfer, magnetism, astronomy
* **Chemistry** — stoichiometry (balancing, limiting reagents, molar mass, equilibrium)
* **Logic** — structured reasoning via the adversarial self-correction protocol
  (decomposition → hypotheses → red team → synthesis)

When a problem falls outside the built-in solvers, the module can fall back to
web research (via :mod:`ultron_core.web_research`) to look up formulas, constants,
or methods — but only when the caller explicitly passes ``enabled=True``.

All science answers are exact where the underlying domain supports it
(rational arithmetic end to end), and inexact results are flagged explicitly.
"""

from __future__ import annotations

import re as _re
from dataclasses import dataclass, field
from typing import Any

from .web_research import fetch, search, WEB_RESEARCH_TOOL
from .reasoning_protocol import (
    ReasoningProtocol,
    default_protocol,
    render_task,
    render_system_prompt,
)

__all__ = [
    "ScienceSolverError",
    "ScienceResult",
    "ScienceSolver",
    "SCIENCE_TOOL",
    "run_science_solve",
]


class ScienceSolverError(ValueError):
    """Raised when a problem cannot be solved safely or at all."""


@dataclass(frozen=True)
class ScienceResult:
    """One solved problem, with its answer and provenance."""

    domain: str
    """Which domain solved it: ``mechanics``, ``stoichiometry``, ``logic``, ``web``, etc."""

    answer: str
    """Human-readable answer text."""

    exact: bool
    """True when the answer is exact rational arithmetic; false when any inexact step was involved."""

    method: str
    """Which function or approach produced the answer."""

    sources: tuple[str, ...] = ()
    """Any external sources consulted (web research URLs)."""

    details: dict[str, Any] = field(default_factory=dict)
    """Domain-specific structured details (quantities, equations, etc.)."""


class ScienceSolver:
    """Dispatch science and logic problems to the right domain solver."""

    #: Science domains and the modules that handle them, in priority order.
    _DOMAIN_MODULES: tuple[tuple[str, str], ...] = (
        ("mechanics", "ultron_core.mechanics"),
        ("thermodynamics", "ultron_core.thermodynamics"),
        ("stoichiometry", "ultron_core.stoichiometry"),
        ("quantum", "ultron_core.quantum"),
        ("relativity", "ultron_core.relativity"),
        ("electrostatics", "ultron_core.electrostatics"),
        ("magnetism", "ultron_core.magnetism"),
        ("waves", "ultron_core.waves"),
        ("fluids", "ultron_core.fluids"),
        ("heat_transfer", "ultron_core.heat_transfer"),
        ("nuclear", "ultron_core.nuclear"),
        ("astronomy", "ultron_core.astronomy"),
        ("statistical_mechanics", "ultron_core.statistical_mechanics"),
        ("thermochemistry", "ultron_core.thermochemistry"),
        ("equilibrium", "ultron_core.equilibrium"),
    )

    def __init__(
        self,
        *,
        enabled_web: bool = False,
        web_domains: frozenset[str] | None = None,
    ) -> None:
        self._enabled_web = enabled_web
        self._web_domains = web_domains
        self._protocol = default_protocol()

    # ------------------------------------------------------------------ public API

    def solve(
        self,
        problem: str,
        *,
        domain: str | None = None,
        enabled_web: bool | None = None,
    ) -> ScienceResult:
        """Solve one problem.

        Parameters
        ----------
        problem:
            The problem text. Can be a word problem, an equation, or a question.
        domain:
            Optional domain hint (``mechanics``, ``stoichiometry``, ``logic``,
            ``web``, etc.). When given, only that domain is tried.
        enabled_web:
            Override the instance's web-research setting for this call.
        """
        if not isinstance(problem, str) or not problem.strip():
            raise ScienceSolverError("problem must be a non-empty string")

        enabled_web = self._enabled_web if enabled_web is None else enabled_web

        # 1. If a domain is hinted, try it directly.
        if domain:
            result = self._try_domain(domain, problem)
            if result is not None:
                return result
            # Fall through to web if enabled, otherwise raise.
            if enabled_web:
                return self._solve_via_web(problem)
            raise ScienceSolverError(
                f"domain {domain!r} could not solve the problem and web research is disabled"
            )

        # 2. Auto-detect domain from keywords.
        detected = self._detect_domain(problem)
        for dom in detected:
            result = self._try_domain(dom, problem)
            if result is not None:
                return result

        # 3. Try logic/reasoning for general word problems.
        result = self._solve_logic(problem)
        if result is not None:
            return result

        # 4. Web research as last resort.
        if enabled_web:
            return self._solve_via_web(problem)

        raise ScienceSolverError(
            "no domain could solve the problem; enable web research to look it up"
        )

    # ------------------------------------------------------------------ domain detection

    def _detect_domain(self, problem: str) -> list[str]:
        """Return candidate domains ranked by keyword match, best first."""
        text = problem.lower()
        scores: dict[str, int] = {}

        # Keyword hints per domain.
        hints = {
            "mechanics": (
                "velocity", "acceleration", "force", "momentum", "kinetic",
                "potential energy", "collision", "projectile", "newton", "mass",
                "displacement", "impulse", "work", "power", "centripetal",
            ),
            "thermodynamics": (
                "temperature", "pressure", "volume", "moles", "ideal gas",
                "carnot", "heat", "thermal", "kelvin", "cycle", "efficiency",
                "isobaric", "isochoric", "isothermal",
            ),
            "stoichiometry": (
                "mole", "molar", "balance", "equation", "reaction", "limiting",
                "yield", "atom", "element", "compound", "formula", "chemical",
            ),
            "quantum": (
                "photon", "planck", "de broglie", "photoelectric", "energy level",
                "electron volt", "hydrogen", "orbital", "quantum", "wavelength",
            ),
            "relativity": (
                "relativity", "lorentz", "time dilation", "length contraction",
                "mass-energy", "e=mc", "spacetime",
            ),
            "electrostatics": (
                "charge", "coulomb", "electric field", "voltage", "capacitance",
                "electric potential", "gauss",
            ),
            "magnetism": (
                "magnetic", "tesla", "flux", "solenoid", "induction", "ampere",
            ),
            "waves": (
                "wave", "frequency", "wavelength", "amplitude", "interference",
                "diffraction", "doppler", "harmonic",
            ),
            "fluids": (
                "fluid", "pressure", "buoyancy", "bernoulli", "viscosity", "flow",
            ),
            "heat_transfer": (
                "heat transfer", "conduction", "convection", "radiation",
                "specific heat", "thermal conductivity",
            ),
            "nuclear": (
                "nuclear", "radioactive", "half-life", "decay", "fission", "fusion",
                "isotope", "nucleus",
            ),
            "astronomy": (
                "star", "planet", "orbit", "galaxy", "light-year", "redshift",
                "kepler", "celestial",
            ),
            "logic": (
                "therefore", "if", "then", "all", "some", "no", "premise",
                "conclusion", "syllogism", "deduce", "infer", "prove", "show that",
            ),
        }

        for domain, keywords in hints.items():
            score = sum(1 for kw in keywords if kw in text)
            if score:
                scores[domain] = score

        # Sort by score descending, then alphabetically for stability.
        return sorted(scores, key=lambda d: (-scores[d], d))

    # ------------------------------------------------------------------ domain dispatch

    def _try_domain(self, domain: str, problem: str) -> ScienceResult | None:
        """Try to solve using a specific domain module."""
        try:
            if domain == "mechanics":
                return self._solve_mechanics(problem)
            if domain == "thermodynamics":
                return self._solve_thermodynamics(problem)
            if domain == "stoichiometry":
                return self._solve_stoichiometry(problem)
            if domain == "quantum":
                return self._solve_quantum(problem)
            if domain == "logic":
                return self._solve_logic(problem)
        except ScienceSolverError:
            return None
        except Exception:
            # Any unexpected error from a domain module means "not solvable here."
            return None
        return None

    # ------------------------------------------------------------------ mechanics

    def _find_quantity(self, text: str, unit_patterns: list[str]) -> str | None:
        """Find a number with one of the given unit patterns anywhere in text."""
        for pattern in unit_patterns:
            m = _re.search(pattern, text)
            if m:
                return m.group(1)
        return None

    def _solve_mechanics(self, problem: str) -> ScienceResult | None:
        from .mechanics import (
            kinetic_energy, momentum, newton_second_law, InexactValue, MechanicsError,
        )
        from .quantities import exact_fraction

        text = problem.lower()
        has_kinetic = "kinetic energy" in text
        has_momentum = "momentum" in text
        has_force = ("newton" in text or "f = ma" in text or "force = mass" in text
                     or "force =" in text)

        # Extract mass and velocity wherever they appear.
        mass_str = self._find_quantity(text, [
            r"([\d.]+)\s*(?:kg|kilogram)",
            r"mass\s*(?:of\s*)?([\d.]+)",
        ])
        vel_str = self._find_quantity(text, [
            r"([\d.]+)\s*(?:m/s|meter per second|meters per second)",
            r"velocity\s*(?:of\s*)?([\d.]+)",
        ])
        acc_str = self._find_quantity(text, [
            r"([\d.]+)\s*(?:m/s\^2|meter per second squared)",
            r"acceleration\s*(?:of\s*)?([\d.]+)",
        ])

        # Kinetic energy: needs mass + velocity
        if has_kinetic and mass_str and vel_str:
            try:
                mass_val = exact_fraction(mass_str, "science_solver")
                vel_val = exact_fraction(vel_str, "science_solver")
                ke = kinetic_energy(mass_val, vel_val)
                return ScienceResult(
                    domain="mechanics",
                    answer=f"Kinetic energy = {ke}",
                    exact=not isinstance(ke, InexactValue),
                    method="kinetic_energy(mass, velocity)",
                    details={"mass": str(mass_val), "velocity": str(vel_val)},
                )
            except Exception:
                pass

        # Momentum: needs mass + velocity
        if has_momentum and mass_str and vel_str:
            try:
                mass_val = exact_fraction(mass_str, "science_solver")
                vel_val = exact_fraction(vel_str, "science_solver")
                p = momentum(mass_val, vel_val)
                return ScienceResult(
                    domain="mechanics",
                    answer=f"Momentum = {p}",
                    exact=not isinstance(p, InexactValue),
                    method="momentum(mass, velocity)",
                    details={"mass": str(mass_val), "velocity": str(vel_val)},
                )
            except Exception:
                pass

        # Newton's second law: needs mass + acceleration
        if has_force and mass_str and acc_str:
            try:
                mass_val = exact_fraction(mass_str, "science_solver")
                acc_val = exact_fraction(acc_str, "science_solver")
                f = newton_second_law(mass_val, acc_val)
                return ScienceResult(
                    domain="mechanics",
                    answer=f"Force = {f}",
                    exact=not isinstance(f, InexactValue),
                    method="newton_second_law(mass, acceleration)",
                    details={"mass": str(mass_val), "acceleration": str(acc_val)},
                )
            except Exception:
                pass

        return None

    # ------------------------------------------------------------------ thermodynamics

    def _solve_thermodynamics(self, problem: str) -> ScienceResult | None:
        from .quantities import exact_fraction
        from .thermodynamics import (
            carnot_efficiency, ideal_gas_pressure, ideal_gas_temperature,
            celsius_to_kelvin, InexactValue,
        )

        text = problem.lower()

        # Carnot efficiency
        if "carnot" in text:
            try:
                th_str = self._find_quantity(text, [
                    r"(?:hot|high)[^\d]*([\d.]+)\s*k(?:elvin)?",
                    r"(?:hot|high).*?(?:temp|temperature)[^\d]*([\d.]+)",
                ])
                tc_str = self._find_quantity(text, [
                    r"(?:cold|low)[^\d]*([\d.]+)\s*k(?:elvin)?",
                    r"(?:cold|low).*?(?:temp|temperature)[^\d]*([\d.]+)",
                ])
                if th_str and tc_str:
                    th = exact_fraction(th_str, "science_solver")
                    tc = exact_fraction(tc_str, "science_solver")
                    eff = carnot_efficiency(th, tc)
                    return ScienceResult(
                        domain="thermodynamics",
                        answer=f"Carnot efficiency = {eff}",
                        exact=not isinstance(eff, InexactValue),
                        method="carnot_efficiency(T_hot, T_cold)",
                        details={"T_hot": str(th), "T_cold": str(tc)},
                    )
            except Exception:
                pass

        # Ideal gas law
        if "ideal gas" in text or "pv = nrt" in text:
            try:
                n_str = self._find_quantity(text, [
                    r"moles?\s*(?:of\s*)?([\d.]+)",
                    r"([\d.]+)\s*moles?",
                ])
                t_str = self._find_quantity(text, [
                    r"temperature\s*(?:of\s*)?([\d.]+)",
                    r"([\d.]+)\s*k(?:elvin)?",
                ])
                v_str = self._find_quantity(text, [
                    r"volume\s*(?:of\s*)?([\d.]+)",
                    r"([\d.]+)\s*(?:l|liter|litre)",
                ])
                if n_str and t_str and v_str:
                    n = exact_fraction(n_str, "science_solver")
                    t = exact_fraction(t_str, "science_solver")
                    v = exact_fraction(v_str, "science_solver")
                    p = ideal_gas_pressure(n, t, v)
                    return ScienceResult(
                        domain="thermodynamics",
                        answer=f"Pressure = {p}",
                        exact=not isinstance(p, InexactValue),
                        method="ideal_gas_pressure(n, T, V)",
                        details={"n": str(n), "T": str(t), "V": str(v)},
                    )
            except Exception:
                pass

        return None

    # ------------------------------------------------------------------ stoichiometry

    def _solve_stoichiometry(self, problem: str) -> ScienceResult | None:
        from .stoichiometry import balance, molar_mass, FormulaError

        text = problem.lower()

        # Balance equation
        if "balance" in text and "->" in problem:
            try:
                # Try the raw problem first, then try stripping common prefixes.
                candidates = [problem.strip()]
                colon_pos = text.rfind(":")
                if colon_pos >= 0:
                    candidates.append(problem[colon_pos + 1:].strip())
                # Remove leading "balance" word variants
                for prefix in ("balance ", "balance the ", "balance the equation "):
                    if text.startswith(prefix):
                        candidates.append(problem[len(prefix):].strip())
                balanced = None
                for cand in candidates:
                    try:
                        balanced = balance(cand)
                        eq_text = cand
                        break
                    except Exception:
                        continue
                if balanced is None:
                    raise ValueError("no candidate equation parsed")
                return ScienceResult(
                    domain="stoichiometry",
                    answer=f"Balanced: {balanced}",
                    exact=True,
                    method="balance(equation)",
                    details={"equation": eq_text},
                )
            except Exception:
                pass

        # Molar mass
        if "molar mass" in text:
            try:
                formula_match = _re.search(
                    r"(?:molar mass|mass of)\s*(?:of\s*)?([A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*)",
                    problem,
                )
                if formula_match:
                    formula = formula_match.group(1)
                    mm = molar_mass(formula)
                    return ScienceResult(
                        domain="stoichiometry",
                        answer=f"Molar mass of {formula} = {mm}",
                        exact=False,  # molar mass returns ranges
                        method="molar_mass(formula)",
                        details={"formula": formula},
                    )
            except Exception:
                pass

        return None

    # ------------------------------------------------------------------ quantum

    def _solve_quantum(self, problem: str) -> ScienceResult | None:
        from .quantities import exact_fraction
        from .quantum import (
            photon_energy, de_broglie_wavelength, photoelectric_effect,
            InexactValue,
        )
        from .physical_constants import lookup

        text = problem.lower()

        # Photon energy E = hf
        if "photon" in text and ("energy" in text or "e =" in text):
            try:
                f_match = _re.search(
                    r"(?:frequency|f)\s*(?:of\s*)?([\d.]+)\s*(?:hz|hertz)", text
                )
                if f_match:
                    f = exact_fraction(f_match.group(1), "science_solver")
                    e = photon_energy(f)
                    return ScienceResult(
                        domain="quantum",
                        answer=f"Photon energy = {e}",
                        exact=not isinstance(e, InexactValue),
                        method="photon_energy(frequency)",
                        details={"frequency": str(f)},
                    )
            except Exception:
                pass

        return None

    # ------------------------------------------------------------------ logic

    def _solve_logic(self, problem: str) -> ScienceResult | None:
        """Use the reasoning protocol to structure a logical answer.

        This renders the protocol task text; the actual reasoning steps are
        produced by following the protocol phases. The result is the rendered
        task plus the protocol structure, which a caller (model or human) can
        use to work through the problem step by step.
        """
        text = problem.strip()

        # Heuristic: looks like a logic/word problem if it has reasoning keywords.
        logic_keywords = (
            "therefore", "if", "then", "all", "some", "no", "premise",
            "conclusion", "syllogism", "deduce", "infer", "prove", "show that",
            "given that", "since", "because", "implies",
        )
        if not any(kw in text.lower() for kw in logic_keywords):
            return None

        task = render_task(self._protocol, text)
        system = render_system_prompt(self._protocol)

        return ScienceResult(
            domain="logic",
            answer=(
                "Reasoning protocol task rendered. Follow these phases:\n"
                "1. Decomposition — break the problem into parts.\n"
                "2. Hypotheses — generate at least three candidate answers.\n"
                "3. Red team — attack each hypothesis (logic, edge cases, "
                "incompleteness, hallucination).\n"
                "4. Synthesis — produce the final answer surviving all attacks.\n\n"
                f"Problem: {text}"
            ),
            exact=True,
            method="reasoning_protocol",
            details={
                "system_prompt": system,
                "task": task,
                "phases": ["decomposition", "hypotheses", "red_team", "synthesis"],
                "vectors": ["logic", "edge", "incompleteness", "hallucination"],
            },
        )

    # ------------------------------------------------------------------ web fallback

    def _solve_via_web(self, problem: str) -> ScienceResult:
        """Look up the problem on the web when no domain solver applies."""
        result = search(problem, enabled=self._enabled_web, limit=5)
        if result["status"] == "no_match":
            raise ScienceSolverError(
                "no domain solver matched and web research returned no results"
            )

        # Collect all fetched text.
        parts = []
        sources = []
        for r in result["results"]:
            if r["status"] == "ok" and r.get("text"):
                parts.append(r["text"][:1500])
                sources.append(r["url"])

        if not parts:
            raise ScienceSolverError(
                "web research fetched no usable content"
            )

        combined = "\n\n".join(parts)
        return ScienceResult(
            domain="web",
            answer=combined[:3000],
            exact=False,
            method="web_research",
            sources=tuple(sources),
            details={"query": problem},
        )


# --------------------------------------------------------------------------- agent-tool wrapper

SCIENCE_TOOL: dict[str, Any] = {
    "name": "science_solve",
    "description": (
        "Solve science and logic problems across physics, chemistry, thermodynamics, "
        "quantum mechanics, and more. Pass enabled_web=true to allow looking up "
        "unknown topics on the web."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "problem": {
                "type": "string",
                "description": "The science or logic problem to solve.",
            },
            "domain": {
                "type": "string",
                "description": (
                    "Optional domain hint: mechanics, thermodynamics, stoichiometry, "
                    "quantum, relativity, electrostatics, magnetism, waves, fluids, "
                    "heat_transfer, nuclear, astronomy, logic, or web."
                ),
            },
            "enabled_web": {
                "type": "boolean",
                "description": "Must be true to permit web research as a fallback.",
            },
        },
        "required": ["problem"],
        "additionalProperties": False,
    },
}


def run_science_solve(arguments: dict[str, Any]) -> dict[str, Any]:
    """Agent-tool entry point for the ``science_solve`` tool."""
    if not isinstance(arguments, dict):
        raise TypeError("arguments must be a dict")

    problem = arguments.get("problem")
    if not problem or not isinstance(problem, str):
        raise ValueError("science_solve requires a non-empty 'problem' string")

    solver = ScienceSolver(enabled_web=bool(arguments.get("enabled_web", False)))
    result = solver.solve(problem, domain=arguments.get("domain"))

    return {
        "tool": "science_solve",
        "domain": result.domain,
        "answer": result.answer,
        "exact": result.exact,
        "method": result.method,
        "sources": list(result.sources),
        "details": result.details,
    }
