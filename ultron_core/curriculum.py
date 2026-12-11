"""The subject taxonomy: what the core is supposed to learn, and how each part
of it can be checked.

A model learns from targets. A target is only trustworthy if something can check
it, and the honest fact about a 93-topic curriculum is that the topics are not
equally checkable. Four distinct situations, and collapsing them is how a project
ends up claiming to teach organic chemistry because it generated some strings:

``recomputed``
    An independent algorithm in this repository can recompute the answer from
    the question and compare. Arithmetic, number theory, exact linear algebra,
    finite group theory, combinatorics, probability over the rationals.

``reference``
    The answer can be checked against a reference implementation or a stated
    numerical tolerance, but not re-derived symbolically at this scale.
    Numerical analysis, most of physics, statistics.

``sourced``
    Nothing here can recompute the answer, and at this scale nothing plausibly
    will. Cell biology, organic chemistry mechanisms, most of the life sciences.
    The only honest contract is provenance: where the statement came from and who
    reviewed it. Data in this tier must never be labelled ``recomputed``.

``none``
    No target format is defined yet. This is the truthful status of most of the
    list today, and the taxonomy says so per topic rather than aggregating it into
    an impressive-sounding total.

What this module is for
-----------------------

It is the single place where "can ULTRON learn topic X?" has an answer you can
audit. Each topic records its domain, its prerequisites (so a curriculum can be
ordered without teaching topology before set theory), its verification tier, and
the generator topics in ``tools/math_generators`` that actually cover it - if any.
Every generator topic named here is validated against the real registries by
``tools/topic_coverage.py``, so a claim of coverage that is not backed by code
fails the check rather than flattering the report.

The prerequisite graph must be acyclic, which is not a formality: a cycle would
mean a curriculum order does not exist, and finding that out at generation time
is worse than finding it out here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterator

__all__ = [
    "iter_topics",
    "CurriculumError",
    "Topic",
    "VerificationTier",
    "TIERS",
    "TOPIC_MODULES",
    "TOPICS",
    "DOMAINS",
    "topic",
    "topological_order",
    "prerequisites_of",
    "dependents_of",
    "by_domain",
    "by_tier",
    "validate",
    "summary",
]

#: The domains a topic can belong to.
DOMAINS = (
    "mathematics",
    "computer_science",
    "physics",
    "chemistry",
    "biology",
    "earth_science",
    "astronomy",
)

#: Verification tiers, strongest first.
TIERS = ("recomputed", "reference", "sourced", "none")


class CurriculumError(ValueError):
    """Raised when the taxonomy is internally inconsistent."""


@dataclass(frozen=True)
class Topic:
    """One subject on the curriculum.

    ``generators`` names topics in the grade-band registries that produce data
    for this subject. An empty tuple means no generator exists, which is a fact
    about the repository rather than a criticism of the subject.
    """

    name: str
    domain: str
    prerequisites: tuple[str, ...] = ()
    tier: str = "none"
    generators: tuple[str, ...] = ()
    note: str = ""
    modules: tuple[str, ...] = ()
    tags: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise CurriculumError("a topic needs a name")
        if self.domain not in DOMAINS:
            raise CurriculumError(f"{self.name}: unknown domain {self.domain!r}")
        if self.tier not in TIERS:
            raise CurriculumError(f"{self.name}: unknown verification tier {self.tier!r}")
        if not isinstance(self.prerequisites, tuple):
            raise TypeError(f"{self.name}: prerequisites must be a tuple")
        if self.name in self.prerequisites:
            raise CurriculumError(f"{self.name}: a topic cannot require itself")
        if not isinstance(self.generators, tuple):
            raise TypeError(f"{self.name}: generators must be a tuple")
        if not isinstance(self.modules, tuple):
            raise TypeError(f"{self.name}: modules must be a tuple")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "domain": self.domain,
            "prerequisites": list(self.prerequisites),
            "tier": self.tier,
            "generators": list(self.generators),
            "modules": list(self.modules),
            "note": self.note,
            "tags": list(self.tags),
        }


VerificationTier = str


def _t(name, domain, prereqs=(), tier="none", generators=(), note="", modules=()) -> Topic:
    return Topic(name=name, domain=domain, prerequisites=tuple(prereqs), tier=tier,
                 generators=tuple(generators), note=note, modules=tuple(modules))


#: The curriculum, in the order it was specified. Prerequisites reference other
#: topics by name; the graph is validated on import.
TOPICS: tuple[Topic, ...] = (
    # -- foundations ------------------------------------------------------- #
    _t("Arithmetic", "mathematics", (), "recomputed",
       ("counting", "addition", "subtraction", "multiplication", "division",
        "order_of_operations", "integers", "place_value", "fractions_basics",
        "decimal_operations", "fraction_operations", "percentages", "ratios"),
       "column_arithmetic replays every carry; the rest are single-step"),

    _t("Number Theory", "mathematics", ("Arithmetic",), "recomputed",
       ("number_theory", "Chinese_remainder_theorem"),
       "number_theory: deterministic primality, Pollard rho, CRT, totient"),

    _t("Set Theory", "mathematics", (), "recomputed", ("sets_and_functions",),
       "finite sets are computable; the axiom of choice is not, and its data is sourced"),

    _t("Mathematical Logic", "mathematics", ("Set Theory",), "recomputed",
       ("propositional_logic", "predicate_logic", "proof_logic", "mathematical_induction",
        "mathematical_logic_advanced"),
       "truth tables and finite proof checks; general proof search is not attempted"),

    # -- algebra ----------------------------------------------------------- #
    _t("Algebra", "mathematics", ("Arithmetic",), "recomputed",
       ("linear_equations", "quadratic_equations", "polynomial_operations",
        "polynomial_factoring", "systems_of_equations", "inequalities", "exponents",
        "logarithms", "functions", "sequences_series"),
       "closed forms over the rationals; radicals only where they are rational"),

    _t("Linear Algebra", "mathematics", ("Algebra",), "recomputed",
       ("vectors_and_vector_spaces", "subspaces_and_span", "linear_independence",
        "basis_and_dimension", "eigenvalues_and_eigenvectors", "diagonalization"),
       "exact_linear_algebra: rref, rank, determinant, inverse, solve, nullspace"),

    _t("Abstract Algebra", "mathematics", ("Algebra", "Number Theory"), "reference",
       ("groups_and_subgroups", "group_homomorphisms"),
       "finite structures are enumerable; the general theory is proof-level"),

    _t("Group Theory", "mathematics", ("Abstract Algebra",), "reference",
       ("cyclic_groups", "permutation_groups", "cosets_and_Lagrange_theorem",
        "normal_subgroups_and_quotients"),
       "permutation groups and small orders can be checked by closure enumeration"),

    _t("Ring Theory", "mathematics", ("Group Theory",), "reference", ("polynomial_rings",),
       "polynomial rings are generated; Z/nZ arithmetic is exact in number_theory"),

    _t("Field Theory", "mathematics", ("Ring Theory",), "reference", ("fields_and_extensions",),
       "finite fields are computable; characteristic-zero theory is proof-level"),

    # -- geometry ---------------------------------------------------------- #
    _t("Geometry", "mathematics", ("Arithmetic",), "recomputed",
       ("basic_geometry", "triangle_geometry", "coordinate_geometry",
        "perimeter_and_area", "angles"),
       "coordinate geometry is exact over the rationals"),

    _t("Trigonometry", "mathematics", ("Geometry",), "reference", ("trigonometry",),
       "exact only at special angles; general values need pi and are not exact"),

    _t("Differential Geometry", "mathematics", ("Multivariable Calculus", "Linear Algebra"),
       "reference", ("differential_geometry_curves",),
       "curvature of polynomial curves is symbolic; manifolds are proof-level"),

    _t("Algebraic Geometry", "mathematics", ("Field Theory", "Ring Theory"), "reference", (),
       "Groebner bases are computable for small ideals; the theory is research level"),

    _t("Topology", "mathematics", ("Set Theory",), "reference", ("topological_spaces", "complex_topology", "fundamental_group_intro",
        "covering_spaces_intro"),
       "finite spaces and Euler characteristic are computable; general invariants are not"),

    _t("Knot Theory", "mathematics", ("Topology", "Group Theory"), "reference", (),
       "small-knot invariants need published tables; nothing recomputable yet"),

    _t("Fractals", "mathematics", ("Geometry", "Calculus"), "recomputed", (),
       "iteration is exact over the rationals; dimension is numeric"),

    # -- analysis ---------------------------------------------------------- #
    _t("Calculus", "mathematics", ("Algebra", "Trigonometry"), "recomputed",
       ("limits", "derivatives", "definite_integrals", "sequences_series"),
       "symbolic differentiation and a class of exact integrals"),

    _t("Multivariable Calculus", "mathematics", ("Calculus", "Linear Algebra"), "recomputed",
       ("diagonal_linear_change_of_variables_rectangles",
        "flat_rectangular_surface_area_integrals",
        "constant_vector_field_segment_line_integrals", "greens_theorem_rectangles",
        "divergence_theorem_axis_aligned_boxes", "divergence_theorem",
        "affine_transport_first_order_PDEs"),
       "line, surface and volume integrals over polynomial fields"),

    _t("Differential Equations", "mathematics", ("Calculus",), "reference",
       ("exact_first_order_ODEs", "separable_first_order_ODEs",
        "linear_first_order_variable_coefficient_ODEs", "second_order_linear_ODEs",
        "ODE_numerical_methods"),
       "solvable classes are exact; the rest are checked numerically"),

    _t("Real Analysis", "mathematics", ("Calculus", "Set Theory"), "sourced", (),
       "epsilon-delta proofs are not machine-checkable here; would need a proof assistant"),

    _t("Complex Analysis", "mathematics", ("Real Analysis", "Calculus"), "reference",
       ("complex_number_arithmetic", "complex_numbers", "complex_Taylor_series",
        "contour_integrals", "Cauchy_integral_formula"),
       "contour integrals over polynomials are exact; residues beyond that are not"),

    _t("Functional Analysis", "mathematics", ("Real Analysis", "Linear Algebra"), "sourced", (),
       "infinite-dimensional theory is proof-level; no data contract defined"),

    _t("Fourier Analysis", "mathematics", ("Calculus", "Linear Algebra"), "reference", (),
       "exact for finite trigonometric sums; transforms are checked numerically"),

    # -- discrete ---------------------------------------------------------- #
    _t("Combinatorics", "mathematics", ("Arithmetic",), "recomputed",
       ("combinatorics", "permutations_and_combinations", "extremal_combinatorics"),
       "counting is exact integer arithmetic"),

    _t("Graph Theory", "mathematics", ("Combinatorics",), "recomputed",
       ("graph_theory_basics",),
       "finite graphs are enumerable; properties checked by exhaustive search"),

    _t("Probability", "mathematics", ("Combinatorics", "Set Theory"), "recomputed",
       ("probability", "probability_spaces", "simple_probability", "conditional_probability",
        "binomial_distribution_exact_probabilities", "random_variables"),
       "finite sample spaces give exact rational probabilities"),

    _t("Statistics", "mathematics", ("Probability",), "reference",
       ("statistics", "statistics_basics", "descriptive_statistics"),
       "moments and exact sample statistics are rational; inference is numeric"),

    _t("Dynamical Systems", "mathematics", ("Differential Equations",), "reference", (),
       "iteration is exact; stability and attraction are numeric"),

    _t("Chaos Theory", "mathematics", ("Dynamical Systems",), "reference", (),
       "Lyapunov exponents are floating-point estimates by nature"),

    _t("Game Theory", "mathematics", ("Probability", "Optimization"), "recomputed", (),
       "game_theory.py: saddle points by maximin/minimax, mixed values by exact "
       "support enumeration, and every equilibrium re-checked against all strategies"),

    _t("Optimization", "mathematics", ("Linear Algebra", "Calculus"), "reference",
       ("unconstrained_optimization", "network_optimization", "linear_programming"),
       "linear programs are exact; nonlinear problems are checked numerically"),

    _t("Numerical Analysis", "mathematics", ("Calculus", "Linear Algebra"), "reference", (),
       "reference implementations with stated tolerances, never exact claims"),

    _t("Information Theory", "mathematics", ("Probability",), "recomputed", (),
       "information_theory.py: Huffman lengths, Kraft sums and expected code length "
       "are exact; entropy keeps its exact value when it is rational"),

    _t("Cryptography", "mathematics", ("Number Theory", "Information Theory"), "recomputed",
       ("cryptography_math_foundations",),
       "modular arithmetic is exact; security claims are not testable here"),

    # -- physics ----------------------------------------------------------- #
    _t("Classical Mechanics", "physics", ("Calculus", "Differential Equations"),
       "recomputed", ("mechanics",),
       "mechanics.py: exact rational kinematics, energy, momentum and collisions, "
       "with dimensions enforced by units.py and floats refused"),

    _t("Thermodynamics", "physics", ("Calculus",), "recomputed", ("thermodynamics",),
       "state equations are exact; real-gas behaviour is empirical"),

    _t("Electromagnetism", "physics", ("Multivariable Calculus", "Differential Equations"),
       "recomputed", ("circuits",),
       "circuits.py solves DC meshes in exact rationals and its generator checks "
       "KCL and KVL; field integrals over simple geometries are exact, general "
       "fields are numeric"),

    _t("Optics", "physics", ("Electromagnetism",), "recomputed", ("waves",),
       "waves.py: critical-angle sines and lens imaging are exact; wave optics is "
       "numeric and the generator therefore asks only for sines"),

    _t("Acoustics", "physics", ("Classical Mechanics",), "reference", (),
       "waves.py: harmonics, beats and Doppler shifts are exact ratios"),

    _t("Fluid Dynamics", "physics", ("Multivariable Calculus", "Differential Equations"),
       "recomputed", ("fluids",),
       "fluids.py: continuity, incompressible Bernoulli and buoyancy are exact and "
       "the generator checks them against conservation laws; viscous and turbulent "
       "flow remain closed-form-only or empirical"),

    _t("Relativity", "physics", ("Classical Mechanics", "Electromagnetism"), "recomputed",
       ("relativity",),
       "Lorentz algebra is exact; general relativity is numeric"),

    _t("Quantum Mechanics", "physics", ("Linear Algebra", "Differential Equations"),
       "recomputed", ("quantum",),
       "quantum.py: photon energies, thresholds and hydrogen wavelengths are exact "
       "because h is exact by definition; the generator stays in electron volts so "
       "the answers are small rationals"),

    _t("Particle Physics", "physics", ("Quantum Mechanics", "Relativity"), "sourced", (),
       "the data is measured, not computed; provenance is the only contract"),

    _t("Nuclear Physics", "physics", ("Quantum Mechanics",), "reference", (),
       "nuclear.py: whole half-lives and Q-values are exact; anything exponential "
       "or involving a cube root is reported as inexact, and nuclear models are "
       "empirical"),

    _t("Astrophysics", "physics", ("Classical Mechanics", "Thermodynamics"), "reference", (),
       "astronomy.py: Kepler ratios, parallax distances and the synodic period are "
       "exact; periods, escape speeds and magnitudes are not"),

    _t("Cosmology", "physics", ("Relativity", "Astrophysics"), "sourced", (),
       "observational parameters carry published uncertainties"),

    _t("Atomic Structure", "physics", ("Quantum Mechanics", "Electromagnetism"), "reference",
       (),
       "electrostatics.py: Coulomb and Gauss arithmetic is exact given the measured "
       "eps0; hydrogen-like spectra are exact, many-electron systems are numeric"),

    # -- chemistry --------------------------------------------------------- #
    _t("Chemical Bonding", "chemistry", ("Atomic Structure",), "sourced", (),
       "qualitative model; no recomputable answer format"),

    _t("Stoichiometry", "chemistry", ("Arithmetic",), "recomputed",
       ("stoichiometry",),
       "mole arithmetic is exact rational arithmetic - the most tractable chemistry topic"),

    _t("Organic Chemistry", "chemistry", ("Chemical Bonding",), "sourced", (),
       "reaction prediction is not computable at this scale"),

    _t("Inorganic Chemistry", "chemistry", ("Chemical Bonding",), "sourced", (), ""),

    _t("Physical Chemistry", "chemistry", ("Thermodynamics", "Quantum Mechanics"),
       "reference", (),
       "thermodynamics.py and equilibrium.py: gas laws, K, Ksp and dilution are "
       "exact; pH and pKa are logarithms and are reported as inexact"),

    _t("Analytical Chemistry", "chemistry", ("Stoichiometry",), "reference", (),
       "titration arithmetic is exact; instrument interpretation is not"),

    _t("Biochemistry", "chemistry", ("Organic Chemistry",), "sourced", (), ""),

    _t("Electrochemistry", "chemistry", ("Physical Chemistry", "Electromagnetism"),
       "reference", (),
       "cell arithmetic is exact at stated conditions; the Nernst logarithm is "
       "inexact, and half-cell potentials are measured data"),

    _t("Thermochemistry", "chemistry", ("Thermodynamics", "Stoichiometry"), "reference",
       (), "thermochemistry.py: Hess's law over sourced formation enthalpies; the "
       "arithmetic is exact, the data is a published table"),

    # -- life sciences ----------------------------------------------------- #
    _t("Cell Biology", "biology", ("Biochemistry",), "sourced", (), ""),
    _t("Genetics", "biology", ("Molecular Biology",), "recomputed",
       ("genetics",),
       "genetics.py: crosses, dominance and Hardy-Weinberg are exact rational "
       "probability; linkage, penetrance and epistasis are deliberately absent"),
    _t("Molecular Biology", "biology", ("Biochemistry",), "sourced", (), ""),
    _t("Evolution", "biology", ("Genetics",), "reference", (),
       "population-genetic models are computable; the historical record is not"),
    _t("Microbiology", "biology", ("Cell Biology",), "sourced", (), ""),
    _t("Botany", "biology", ("Cell Biology", "Evolution"), "sourced", (), ""),
    _t("Zoology", "biology", ("Cell Biology", "Evolution"), "sourced", (), ""),
    _t("Ecology", "biology", ("Zoology", "Botany"), "reference", (),
       "population models are computable"),
    _t("Anatomy", "biology", ("Cell Biology",), "sourced", (), ""),
    _t("Physiology", "biology", ("Anatomy",), "sourced", (), ""),
    _t("Neuroscience", "biology", ("Physiology",), "sourced", (), ""),
    _t("Immunology", "biology", ("Cell Biology",), "sourced", (), ""),
    _t("Epidemiology", "biology", ("Statistics", "Microbiology"), "reference", (),
       "compartmental models are computable; parameter estimates are sourced"),

    # -- earth and space --------------------------------------------------- #
    _t("Geology", "earth_science", ("Arithmetic",), "sourced", (), ""),
    _t("Mineralogy", "earth_science", ("Geology",), "sourced", (), ""),
    _t("Seismology", "earth_science", ("Geology", "Classical Mechanics"), "reference", (), ""),
    _t("Volcanology", "earth_science", ("Geology", "Thermodynamics"), "sourced", (), ""),
    _t("Meteorology", "earth_science", ("Thermodynamics", "Fluid Dynamics"), "reference", (), ""),
    _t("Climatology", "earth_science", ("Meteorology",), "sourced", (),
       "climate projections are model output, not verified answers"),
    _t("Oceanography", "earth_science", ("Fluid Dynamics", "Geology"), "reference", (), ""),
    _t("Hydrology", "earth_science", ("Fluid Dynamics", "Geology"), "reference", (), ""),
    _t("Astronomy", "astronomy", ("Classical Mechanics",), "reference", (), ""),
    _t("Planetary Science", "astronomy", ("Astronomy", "Geology"), "sourced", (), ""),
    _t("Astrobiology", "astronomy", ("Astrophysics", "Biochemistry"), "sourced", (),
       "a field with no confirmed instances; every claim is sourced or speculative"),

    # -- computing --------------------------------------------------------- #
    _t("Algorithms", "computer_science", ("Arithmetic",), "recomputed", (),
       "an algorithm is verified by running it against a specification"),
    _t("Data Structures", "computer_science", ("Algorithms",), "recomputed", (),
       "invariants are checkable by exhaustive small-case testing"),
    _t("Automata Theory", "computer_science", ("Set Theory", "Mathematical Logic"),
       "recomputed", (),
       "automata.py: simulation, subset construction, minimisation by partition "
       "refinement, and equivalence by product construction - all decidable"),
    _t("Artificial Intelligence", "computer_science", ("Algorithms", "Probability"),
       "reference", (), "search and planning are checkable; learned behaviour is not"),
    _t("Machine Learning", "computer_science",
       ("Artificial Intelligence", "Statistics", "Optimization"), "reference", (),
       "a trained model is evaluable, not verifiable"),
    _t("Neural Networks", "computer_science", ("Machine Learning", "Linear Algebra"),
       "reference", (), "this is what ultron_core.model is"),
    _t("Computer Vision", "computer_science", ("Signal Processing", "Machine Learning"),
       "reference", (), ""),
    _t("Signal Processing", "computer_science", ("Fourier Analysis",), "reference", (),
       "no generator for transforms yet"),
    _t("Control Theory", "computer_science", ("Differential Equations", "Linear Algebra"),
       "reference", (), "linear systems are exact; stability margins are numeric"),
    _t("Materials Science", "physics", ("Thermodynamics", "Quantum Mechanics"),
       "sourced", (), ""),
    _t("Biophysics", "physics", ("Physiology", "Classical Mechanics"), "reference", (), ""),
    _t("Geophysics", "earth_science", ("Seismology", "Classical Mechanics"), "reference", (), ""),
)

#: Which module in ``ultron_core`` actually checks this topic, where one does.
#: A topic absent from this map has no checker - the tier describes what *could*
#: be checked, not what has been. ``tools/topic_coverage.py`` verifies every name
#: here is a real module and that it ships in the single-file bundle.
TOPIC_MODULES: dict[str, tuple[str, ...]] = {
    "Arithmetic": ("column_arithmetic", "exact_rational", "algebraic_arithmetic"),
    "Number Theory": ("number_theory", "squarefree", "algebraic"),
    "Mathematical Logic": ("formal_proof",),
    "Algebra": ("polynomial", "polynomial_verifier", "math_solver_tool"),
    "Linear Algebra": ("exact_linear_algebra",),
    "Calculus": ("symbolic", "math_ir"),
    "Set Theory": ("set_theory",),
    "Geometry": ("geometry",),
    "Combinatorics": ("combinatorics",),
    "Graph Theory": ("graph_theory",),
    "Cryptography": ("number_theory", "information_theory"),
    "Probability": ("exact_rational",),
    "Statistics": ("exact_rational",),
    "Information Theory": ("information_theory",),
    "Game Theory": ("game_theory", "exact_rational"),
    "Automata Theory": ("automata",),
    "Genetics": ("genetics",),
    "Thermochemistry": ("thermochemistry",),
    "Algorithms": ("math_solver_tool",),
    "Stoichiometry": ("stoichiometry",),
    "Classical Mechanics": ("mechanics", "units", "physical_constants"),
    "Thermodynamics": ("thermodynamics", "statistical_mechanics", "units",
                       "physical_constants"),
    "Electromagnetism": ("circuits", "electrostatics", "magnetism", "units"),
    "Quantum Mechanics": ("quantum",),
    "Relativity": ("relativity",),
    "Fluid Dynamics": ("fluids",),
    "Astrophysics": ("astronomy", "relativity", "quantum"),
    "Nuclear Physics": ("nuclear",),
    "Optics": ("waves",),
    "Acoustics": ("waves",),
    "Atomic Structure": ("electrostatics", "quantum"),
    "Physical Chemistry": ("thermodynamics", "equilibrium"),
    "Analytical Chemistry": ("stoichiometry", "equilibrium"),
    "Electrochemistry": ("electrostatics", "equilibrium"),
    "Meteorology": ("heat_transfer", "thermodynamics"),
    "Geology": ("fluids",),
}

TOPICS = tuple(
    replace(entry, modules=TOPIC_MODULES[entry.name])
    if entry.name in TOPIC_MODULES
    else entry
    for entry in TOPICS
)

_BY_NAME = {entry.name: entry for entry in TOPICS}


def topic(name: str) -> Topic:
    """Look a topic up by name, case-insensitively."""
    if not isinstance(name, str):
        raise TypeError("topic name must be a string")
    if name in _BY_NAME:
        return _BY_NAME[name]
    lowered = name.casefold()
    for key, entry in _BY_NAME.items():
        if key.casefold() == lowered:
            return entry
    raise CurriculumError(f"unknown topic {name!r}")


def validate() -> None:
    """Check the taxonomy against itself. Raises on the first inconsistency.

    Duplicate names, unknown prerequisites, and cycles are all fatal: a cycle
    means no teaching order exists, and a curriculum without an order is not a
    curriculum.
    """
    seen: set[str] = set()
    for entry in TOPICS:
        key = entry.name.casefold()
        if key in seen:
            raise CurriculumError(f"duplicate topic {entry.name!r}")
        seen.add(key)
        for prerequisite in entry.prerequisites:
            if prerequisite.casefold() not in seen and prerequisite not in _BY_NAME:
                raise CurriculumError(
                    f"{entry.name} requires {prerequisite!r}, which is not a topic"
                )
    # Depth-first cycle detection over the name graph.
    state: dict[str, int] = {}

    def visit(name: str, path: tuple[str, ...]) -> None:
        marker = state.get(name, 0)
        if marker == 1:
            cycle = " -> ".join(path + (name,))
            raise CurriculumError(f"prerequisite cycle: {cycle}")
        if marker == 2:
            return
        state[name] = 1
        for prerequisite in topic(name).prerequisites:
            visit(prerequisite, path + (name,))
        state[name] = 2

    for entry in TOPICS:
        visit(entry.name, ())


def topological_order() -> tuple[str, ...]:
    """Topics ordered so every prerequisite precedes its dependents.

    Ties break on the declared order rather than alphabetically, which keeps a
    teaching sequence close to the intended one instead of scattering it.
    """
    validate()
    order: list[str] = []
    placed: set[str] = set()
    remaining = list(TOPICS)
    while remaining:
        progressed = False
        for entry in list(remaining):
            if all(prerequisite in placed for prerequisite in entry.prerequisites):
                order.append(entry.name)
                placed.add(entry.name)
                remaining.remove(entry)
                progressed = True
        if not progressed:  # pragma: no cover - validate() already rejects cycles
            raise CurriculumError("no valid ordering exists")
    return tuple(order)


def prerequisites_of(name: str, *, transitive: bool = False) -> tuple[str, ...]:
    """Direct (or all transitive) prerequisites of a topic."""
    entry = topic(name)
    if not transitive:
        return entry.prerequisites
    collected: list[str] = []
    stack = list(entry.prerequisites)
    while stack:
        current = stack.pop()
        if current in collected:
            continue
        collected.append(current)
        stack.extend(topic(current).prerequisites)
    return tuple(collected)


def dependents_of(name: str, *, transitive: bool = False) -> tuple[str, ...]:
    """Topics that (directly or transitively) require this one."""
    target = topic(name).name
    direct = tuple(
        entry.name for entry in TOPICS if target in entry.prerequisites
    )
    if not transitive:
        return direct
    collected: set[str] = set()
    stack = list(direct)
    while stack:
        current = stack.pop()
        if current in collected:
            continue
        collected.add(current)
        stack.extend(
            entry.name for entry in TOPICS if current in entry.prerequisites
        )
    return tuple(entry.name for entry in TOPICS if entry.name in collected)


def by_domain(domain: str) -> tuple[Topic, ...]:
    if domain not in DOMAINS:
        raise CurriculumError(f"unknown domain {domain!r}")
    return tuple(entry for entry in TOPICS if entry.domain == domain)


def by_tier(tier: str) -> tuple[Topic, ...]:
    if tier not in TIERS:
        raise CurriculumError(f"unknown tier {tier!r}")
    return tuple(entry for entry in TOPICS if entry.tier == tier)


def summary() -> dict:
    """Counts by domain and tier - the number a report should quote, and no more."""
    validate()
    tiers = {tier: 0 for tier in TIERS}
    domains = {domain: 0 for domain in DOMAINS}
    generated = 0
    checked = 0
    for entry in TOPICS:
        tiers[entry.tier] += 1
        domains[entry.domain] += 1
        if entry.generators:
            generated += 1
        if entry.modules:
            checked += 1
    return {
        "topic_count": len(TOPICS),
        "by_domain": domains,
        "by_tier": tiers,
        "topics_with_generators": generated,
        "topics_without_generators": len(TOPICS) - generated,
        "topics_with_checkers": checked,
        "claim": "a generator produces data; a checker validates answers. A topic "
                 "can have a checker and still produce no training data, and that "
                 "distinction is the difference between a library and a curriculum",
    }


def iter_topics() -> Iterator[Topic]:
    return iter(TOPICS)


validate()
