"""16-topic Mathematics word-problem solver/verifier and 56-topic STEM router.

Prioritizes all 16 Mathematics branches requested by the user with exact deterministic
SymPy/Python solvers (working completely offline with zero weight downloads), and wraps
any loaded pretrained LLM backend (``NativePretrainedBackend`` or ``OllamaClient``) for
open-ended Mathematics, Science (20 topics), and Technology (20 topics) word problems.

Fail-closed rule: deterministic solvers only report ``verified=True`` when the problem
structure is parsed unambiguously and solved exactly; free-form LLM completions are
marked ``verified=False`` unless independently verified by SymPy.
"""

from __future__ import annotations

import heapq
import math
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Protocol, Sequence

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor as _convert_xor,
    implicit_multiplication_application as _implicit_mul,
    parse_expr as _parse_expr,
    standard_transformations as _standard_transformations,
)

from .pretrained import (
    DEFAULT_PRESET as _DEFAULT_PRESET,
    DEFAULT_STEM_PRESET as _DEFAULT_STEM_PRESET,
    format_chat_prompt,
)

MAX_QUESTION_CHARS = 2000

MATH_TOPICS: tuple[str, ...] = (
    "arithmetic",
    "algebra",
    "geometry",
    "trigonometry",
    "calculus",
    "linear_algebra",
    "number_theory",
    "combinatorics",
    "topology",
    "logic_and_set_theory",
    "differential_equations",
    "probability_and_statistics",
    "graph_theory",
    "optimization",
    "numerical_analysis",
    "cryptography",
)

SCIENCE_TOPICS: tuple[str, ...] = (
    "classical_mechanics",
    "thermodynamics",
    "electromagnetism",
    "optics",
    "quantum_mechanics",
    "relativity",
    "organic_and_inorganic_chemistry",
    "physical_and_analytical_chemistry",
    "biochemistry",
    "materials_science",
    "cell_and_molecular_biology",
    "genetics",
    "microbiology",
    "anatomy_and_physiology",
    "evolution",
    "ecology",
    "geology",
    "meteorology_and_climate_science",
    "oceanography",
    "astronomy_and_astrophysics",
)

TECH_TOPICS: tuple[str, ...] = (
    "programming",
    "algorithms_and_data_structures",
    "operating_systems",
    "databases",
    "computer_networks",
    "cybersecurity",
    "software_engineering",
    "web_and_mobile_development",
    "cloud_computing",
    "data_science_and_analytics",
    "artificial_intelligence",
    "machine_learning_and_deep_learning",
    "computer_vision",
    "natural_language_processing",
    "electronics_and_semiconductors",
    "embedded_systems",
    "robotics_and_automation",
    "telecommunications",
    "biotechnology",
    "nanotechnology",
)

STEM_TOPICS: tuple[str, ...] = MATH_TOPICS + SCIENCE_TOPICS + TECH_TOPICS

_TOPIC_KEYWORDS: dict[str, tuple[str, tuple[str, ...]]] = {
    # Mathematics (16)
    "cryptography": ("mathematics", ("rsa", "caesar", "cipher", "diffie-hellman", "diffie hellman", "encrypt", "decrypt", "private key", "public key")),
    "topology": ("mathematics", ("euler characteristic", "polyhedron", "genus", "homeomorph", "topolog", "orientable surface", "manhattan distance", "taxicab", "faces", "vertices and")),
    "graph_theory": ("mathematics", ("graph", "complete graph", "bipartite", "handshaking", "shortest path", "dijkstra", "spanning tree", "tree with", "degree", "adjacent")),
    "differential_equations": ("mathematics", ("dy/dx", "y''", "y'", "differential equation", "ode", "half-life", "half life", "decays exponentially", "grows exponentially", "doubling time")),
    "numerical_analysis": ("mathematics", ("newton-raphson", "newton's method", "trapezoidal", "simpson", "relative error", "percent error", "bisection", "numerical")),
    "optimization": ("mathematics", ("minimize", "minimise", "maximize", "maximise", "minimum value", "maximum value", "vertex of", "optimal")),
    "linear_algebra": ("mathematics", ("determinant", "matrix", "eigenvalue", "eigenvector", "dot product", "cross product", "trace of", "vector")),
    "calculus": ("mathematics", ("derivative", "differentiate", "integral", "integrate", "limit of", "lim ", "d/dx", "tangent slope")),
    "trigonometry": ("mathematics", ("sin(", "cos(", "tan(", "sine", "cosine", "tangent", "radian", "degrees to radians", "radians to degrees", "angle of elevation", "ladder", "law of cosines")),
    "combinatorics": ("mathematics", ("factorial", "choose", "combination", "permutation", "arrange", "handshakes", "ways to select", "ways to pick", "committees")),
    "number_theory": ("mathematics", ("gcd", "greatest common divisor", "lcm", "least common multiple", "prime factor", "is prime", "mod ", "modulo", "remainder when", "totient", "modular inverse")),
    "logic_and_set_theory": ("mathematics", ("power set", "subset", "union", "intersection", "set a", "both", "neither", "truth value", "propositional", "venn", "cardinality")),
    "probability_and_statistics": ("mathematics", ("probability", "mean of", "average of", "median", "variance", "standard deviation", "binomial", "bayes", "dice", "die", "coin", "marble", "urn")),
    "geometry": ("mathematics", ("area", "perimeter", "circumference", "volume", "surface area", "hypotenuse", "pythagor", "triangle", "circle", "rectangle", "cylinder", "sphere", "cone", "cube", "trapezoid", "radius")),
    "algebra": ("mathematics", ("solve for", "equation", "quadratic", "roots of", "system of", "two numbers", "consecutive", "linear")),
    "arithmetic": ("mathematics", ("speed", "distance", "km", "miles", "discount", "percent", "%", "tax", "ratio", "total cost", "altogether", "left", "what is", "calculate", "compute")),
    # Science (20)
    "classical_mechanics": ("science", ("kinetic energy", "potential energy", "newton", "momentum", "acceleration", "friction", "mechanics", "velocity", "projectile", "torque")),
    "thermodynamics": ("science", ("entropy", "enthalpy", "carnot", "ideal gas", "thermodynamic", "heat engine", "specific heat", "kelvin")),
    "electromagnetism": ("science", ("coulomb", "magnetic field", "faraday", "maxwell", "electric field", "capacitance", "inductance", "voltage", "ohm", "current")),
    "optics": ("science", ("snell", "refraction", "diffraction", "focal length", "lens", "mirror", "wavelength", "optics")),
    "quantum_mechanics": ("science", ("schrodinger", "heisenberg", "planck", "photon", "wavefunction", "quantum", "de broglie", "spin")),
    "relativity": ("science", ("lorentz", "time dilation", "length contraction", "relativity", "e=mc", "spacetime", "schwarzschild")),
    "organic_and_inorganic_chemistry": ("science", ("alkane", "alkene", "benzene", "oxidation state", "coordination complex", "organic chemistry", "inorganic")),
    "physical_and_analytical_chemistry": ("science", ("molarity", "titration", "ph ", "spectroscopy", "rate constant", "arrhenius", "equilibrium constant", "chromatography")),
    "biochemistry": ("science", ("enzyme", "michaelis", "atp", "glycolysis", "amino acid", "protein folding", "biochemistry", "lipid")),
    "materials_science": ("science", ("crystal lattice", "young's modulus", "stress-strain", "alloy", "polymer", "ceramic", "materials science")),
    "cell_and_molecular_biology": ("science", ("mitochondria", "ribosome", "transcription", "translation", "mitosis", "meiosis", "cell membrane", "mrna")),
    "genetics": ("science", ("allele", "punnett", "genotype", "phenotype", "hardy-weinberg", "mendel", "chromosome", "mutation", "dna")),
    "microbiology": ("science", ("bacteria", "virus", "pathogen", "antibiotic", "gram-positive", "microbiology", "phage")),
    "anatomy_and_physiology": ("science", ("cardiac", "neuron", "nephron", "alveoli", "homeostasis", "anatomy", "physiology", "blood pressure")),
    "evolution": ("science", ("natural selection", "phylogen", "speciation", "genetic drift", "evolution", "adaptation")),
    "ecology": ("science", ("ecosystem", "trophic", "carrying capacity", "biome", "food web", "ecology", "biodiversity")),
    "geology": ("science", ("tectonic", "igneous", "sedimentary", "metamorphic", "earthquake", "mineral", "geology", "magma")),
    "meteorology_and_climate_science": ("science", ("greenhouse", "atmosphere", "coriolis", "barometric", "climate", "meteorology", "weather", "precipitation")),
    "oceanography": ("science", ("salinity", "thermohaline", "tide", "ocean current", "oceanography", "bathymetry")),
    "astronomy_and_astrophysics": ("science", ("parsec", "redshift", "hubble", "exoplanet", "supernova", "kepler", "black hole", "star", "astrophysics", "astronomy")),
    # Technology (20)
    "programming": ("technology", ("python", "javascript", "compiler", "recursion", "syntax", "type system", "programming", "halting problem")),
    "algorithms_and_data_structures": ("technology", ("big-o", "binary search", "hash table", "quicksort", "mergesort", "dynamic programming", "heap", "linked list", "algorithm")),
    "operating_systems": ("technology", ("deadlock", "virtual memory", "paging", "process scheduling", "mutex", "semaphore", "kernel", "operating system")),
    "databases": ("technology", ("sql", "b-tree", "acid", "normalization", "index", "transaction", "relational database", "nosql")),
    "computer_networks": ("technology", ("tcp", "udp", "http", "dns", "routing", "subnet", "osi", "bandwidth", "latency", "computer network", "packet")),
    "cybersecurity": ("technology", ("xss", "sql injection", "csrf", "firewall", "zero-day", "authentication", "cybersecurity", "tls", "malware")),
    "software_engineering": ("technology", ("ci/cd", "unit test", "refactor", "design pattern", "version control", "microservice", "software engineering")),
    "web_and_mobile_development": ("technology", ("html", "css", "dom", "react", "responsive", "android", "ios", "rest api", "web development")),
    "cloud_computing": ("technology", ("kubernetes", "docker", "serverless", "load balancer", "aws", "cloud computing", "autoscaling")),
    "data_science_and_analytics": ("technology", ("dataframe", "etl", "a/b test", "feature engineering", "data pipeline", "data science", "dashboard")),
    "artificial_intelligence": ("technology", ("a* search", "minimax", "markov decision", "reinforcement learning", "artificial intelligence", "knowledge graph")),
    "machine_learning_and_deep_learning": ("technology", ("backpropagation", "gradient descent", "transformer", "attention", "overfitting", "neural network", "loss function", "deep learning")),
    "computer_vision": ("technology", ("convolution", "object detection", "image segmentation", "yolo", "opencv", "computer vision", "pixel")),
    "natural_language_processing": ("technology", ("tokenization", "embedding", "bm25", "named entity", "bleu", "perplexity", "natural language processing", "nlp")),
    "electronics_and_semiconductors": ("technology", ("mosfet", "transistor", "diode", "op-amp", "semiconductor", "bandgap", "pcb", "cmos")),
    "embedded_systems": ("technology", ("microcontroller", "fpga", "interrupt", "rtos", "i2c", "spi", "uart", "firmware", "embedded")),
    "robotics_and_automation": ("technology", ("kinematics", "pid controller", "slam", "actuator", "servo", "robotics", "lidar")),
    "telecommunications": ("technology", ("shannon", "modulation", "qam", "ofdm", "5g", "antenna", "signal-to-noise", "telecommunications")),
    "biotechnology": ("technology", ("crispr", "pcr", "recombinant", "bioreactor", "sequencing", "biotechnology", "monoclonal")),
    "nanotechnology": ("technology", ("nanoparticle", "carbon nanotube", "graphene", "quantum dot", "nanometer", "nanotechnology", "lithography")),
}

_SYMPY_TRANSFORMS = _standard_transformations + (
    _implicit_mul,
    _convert_xor,
)
_SYMPY_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
    "Function": sp.Function,
}
_SYMPY_LOCALS: dict[str, Any] = {
    "x": sp.Symbol("x"),
    "y": sp.Symbol("y"),
    "t": sp.Symbol("t"),
    "n": sp.Symbol("n"),
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "ln": sp.log,
    "log": sp.log,
    "abs": sp.Abs,
    "oo": sp.oo,
}

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_INT_RE = re.compile(r"-?\d+")


class TextGenerationBackend(Protocol):
    name: str

    def generate_text(self, prompt: str, *, max_new_tokens: int = 512) -> str: ...


@dataclass(frozen=True)
class TopicClassification:
    domain: str
    topic: str
    confidence: float
    matched_keywords: tuple[str, ...]


@dataclass(frozen=True)
class MathSolution:
    solved: bool
    status: str  # "verified_exact" | "model_answer" | "needs_weights" | "invalid_input"
    domain: str
    topic: str
    answer: str | None
    steps: tuple[str, ...]
    method: str
    verified: bool
    model_used: str | None = None
    raw_response: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_topic(question: str) -> TopicClassification:
    """Classify a question across the 16 Mathematics, 20 Science, and 20 Technology topics."""
    low = " " + re.sub(r"\s+", " ", question.lower()).strip() + " "
    best_topic = "arithmetic"
    best_domain = "mathematics"
    best_hits: list[str] = []
    best_score = 0

    for topic, (domain, keywords) in _TOPIC_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in low]
        if not hits:
            continue
        score = sum(2 if " " in kw or len(kw) >= 7 else 1 for kw in hits)
        if score > best_score:
            best_score = score
            best_topic = topic
            best_domain = domain
            best_hits = hits

    confidence = min(1.0, 0.25 * best_score) if best_score > 0 else 0.1
    return TopicClassification(
        domain=best_domain,
        topic=best_topic,
        confidence=round(confidence, 3),
        matched_keywords=tuple(best_hits),
    )


def _safe_sympy(expr_text: str) -> sp.Expr:
    cleaned = expr_text.strip().rstrip(".,?!;:")
    if not cleaned or len(cleaned) > 200:
        raise ValueError("expression empty or too long")
    if re.search(r"__|import|lambda|eval|exec|open|class|\[", cleaned):
        raise ValueError("unsafe token in expression")
    cleaned = cleaned.replace("−", "-").replace("×", "*").replace("÷", "/")
    cleaned = cleaned.replace("π", "pi").replace("^", "**")
    return _parse_expr(cleaned, local_dict=_SYMPY_LOCALS, transformations=_SYMPY_TRANSFORMS, global_dict=_SYMPY_GLOBALS)


def _fmt_number(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Fraction):
        return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    if isinstance(value, sp.Basic):
        simp = sp.simplify(value)
        if simp.is_Integer:
            return str(int(simp))
        if simp.is_Rational:
            return f"{simp.p}/{simp.q}"
        return str(simp)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float")
        if abs(value - round(value)) <= 1e-10:
            return str(int(round(value)))
        return f"{value:.6g}"
    return str(value)


def _nums(text: str) -> list[float]:
    return [float(m) for m in _NUM_RE.findall(text)]


def _ints(text: str) -> list[int]:
    return [int(m) for m in _INT_RE.findall(text)]


def _frac(raw: str) -> Fraction:
    cleaned = raw.strip()
    if len(cleaned) > 32:
        raise ValueError("number token too long")
    return Fraction(cleaned)


def _ok(topic: str, answer: str, steps: Sequence[str], method: str) -> MathSolution:
    return MathSolution(
        solved=True,
        status="verified_exact",
        domain="mathematics",
        topic=topic,
        answer=answer,
        steps=tuple(steps),
        method=method,
        verified=True,
    )


# ---------------------------------------------------------------------------
# Topic-specific exact deterministic solvers (all 16 Mathematics branches)
# ---------------------------------------------------------------------------

def _solve_cryptography(q: str, low: str) -> MathSolution | None:
    if "caesar" in low:
        m_text = re.search(r"['\"]([A-Za-z ]+)['\"]", q)
        m_shift = re.search(r"shift\s+(?:of\s+)?(-?\d+)", low)
        if m_text and m_shift:
            src = m_text.group(1)
            shift = int(m_shift.group(1))
            if "decrypt" in low or "decode" in low:
                shift = -shift
            out_chars: list[str] = []
            for ch in src:
                if "A" <= ch <= "Z":
                    out_chars.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
                elif "a" <= ch <= "z":
                    out_chars.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
                else:
                    out_chars.append(ch)
            res = "".join(out_chars)
            return _ok("cryptography", res, [f"Apply Caesar shift {shift} mod 26 to {src!r} -> {res!r}"], "caesar_cipher")

    if "diffie" in low:
        mp = re.search(r"p\s*=\s*(\d+)", low)
        mg = re.search(r"g\s*=\s*(\d+)", low)
        ma = re.search(r"a\s*=\s*(\d+)", low)
        mb = re.search(r"b\s*=\s*(\d+)", low)
        if mp and mg and ma and mb:
            p, g, a, b = int(mp.group(1)), int(mg.group(1)), int(ma.group(1)), int(mb.group(1))
            if p <= 1:
                return None
            pub_a = pow(g, a, p)
            shared = pow(pub_a, b, p)
            return _ok(
                "cryptography",
                str(shared),
                [f"A = {g}^{a} mod {p} = {pub_a}", f"shared = {pub_a}^{b} mod {p} = {shared}"],
                "diffie_hellman",
            )

    if "rsa" in low:
        mp = re.search(r"p\s*=\s*(\d+)", low)
        mq = re.search(r"q\s*=\s*(\d+)", low)
        me = re.search(r"e\s*=\s*(\d+)", low)
        mm = re.search(r"m\s*=\s*(\d+)", low)
        mc = re.search(r"c\s*=\s*(\d+)", low)
        mn = re.search(r"n\s*=\s*(\d+)", low)
        md = re.search(r"d\s*=\s*(\d+)", low)
        if mp and mq and me and ("private" in low or " d" in low):
            p, qv, e = int(mp.group(1)), int(mq.group(1)), int(me.group(1))
            phi = (p - 1) * (qv - 1)
            if math.gcd(e, phi) != 1:
                return None
            d = pow(e, -1, phi)
            return _ok(
                "cryptography",
                str(d),
                [f"n = {p}*{qv} = {p*qv}, phi(n) = ({p}-1)*({qv}-1) = {phi}", f"d = {e}^(-1) mod {phi} = {d}"],
                "rsa_private_key",
            )
        if mm and me and (mn or (mp and mq)) and "encrypt" in low:
            m, e = int(mm.group(1)), int(me.group(1))
            n = int(mn.group(1)) if mn else int(mp.group(1)) * int(mq.group(1))
            if n <= 1:
                return None
            c = pow(m, e, n)
            return _ok("cryptography", str(c), [f"c = {m}^{e} mod {n} = {c}"], "rsa_encrypt")
        if mc and md and (mn or (mp and mq)) and "decrypt" in low:
            c, d = int(mc.group(1)), int(md.group(1))
            n = int(mn.group(1)) if mn else int(mp.group(1)) * int(mq.group(1))
            if n <= 1:
                return None
            m = pow(c, d, n)
            return _ok("cryptography", str(m), [f"m = {c}^{d} mod {n} = {m}"], "rsa_decrypt")
    return None


def _solve_topology(q: str, low: str) -> MathSolution | None:
    mv = re.search(r"(\d+)\s+vertices", low) or re.search(r"\bv\s*=\s*(\d+)", low)
    me = re.search(r"(\d+)\s+edges", low) or re.search(r"\be\s*=\s*(\d+)", low)
    mf = re.search(r"(\d+)\s+faces", low) or re.search(r"\bf\s*=\s*(\d+)", low)

    if "genus" in low:
        mc = re.search(r"euler characteristic(?:\s+of|\s+is|\s*=)?\s*(-?\d+)", low)
        chi: int | None = int(mc.group(1)) if mc else None
        if chi is None and mv and me and mf:
            chi = int(mv.group(1)) - int(me.group(1)) + int(mf.group(1))
        if chi is not None and (2 - chi) % 2 == 0 and (2 - chi) >= 0:
            g = (2 - chi) // 2
            return _ok("topology", str(g), [f"chi = {chi}", f"g = (2 - chi)/2 = (2 - {chi})/2 = {g}"], "surface_genus")

    if "euler characteristic" in low and mv and me and mf:
        v, e, f = int(mv.group(1)), int(me.group(1)), int(mf.group(1))
        chi = v - e + f
        return _ok("topology", str(chi), [f"chi = V - E + F = {v} - {e} + {f} = {chi}"], "euler_characteristic")

    if "polyhedron" in low:
        if mv and me and not mf and "faces" in low:
            v, e = int(mv.group(1)), int(me.group(1))
            f = 2 - v + e
            return _ok("topology", str(f), [f"V - E + F = 2 => F = 2 - {v} + {e} = {f}"], "euler_polyhedron_faces")
        if mv and mf and not me and "edges" in low:
            v, f = int(mv.group(1)), int(mf.group(1))
            e = v + f - 2
            return _ok("topology", str(e), [f"V - E + F = 2 => E = {v} + {f} - 2 = {e}"], "euler_polyhedron_edges")
        if me and mf and not mv and "vertices" in low:
            e, f = int(me.group(1)), int(mf.group(1))
            v = 2 + e - f
            return _ok("topology", str(v), [f"V - E + F = 2 => V = 2 + {e} - {f} = {v}"], "euler_polyhedron_vertices")

    if "manhattan" in low or "taxicab" in low:
        pts = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", q)
        if len(pts) == 2:
            x1, y1 = _frac(pts[0][0]), _frac(pts[0][1])
            x2, y2 = _frac(pts[1][0]), _frac(pts[1][1])
            d = abs(x1 - x2) + abs(y1 - y2)
            return _ok("topology", _fmt_number(d), [f"d_1 = |{x1}-{x2}| + |{y1}-{y2}| = {_fmt_number(d)}"], "taxicab_metric")
    return None


def _solve_graph_theory(q: str, low: str) -> MathSolution | None:
    if "shortest path" in low:
        edges = re.findall(r"\(\s*([A-Za-z0-9]+)\s*,\s*([A-Za-z0-9]+)\s*,\s*(\d+(?:\.\d+)?)\s*\)", q)
        m_se = re.search(r"from\s+([A-Za-z0-9]+)\s+to\s+([A-Za-z0-9]+)", q, flags=re.IGNORECASE)
        if edges and m_se:
            start, goal = m_se.group(1).upper(), m_se.group(2).upper()
            directed = "directed" in low and "undirected" not in low
            adj: dict[str, list[tuple[str, Fraction]]] = {}
            for u, v, w_s in edges:
                u, v, w = u.upper(), v.upper(), _frac(w_s)
                adj.setdefault(u, []).append((v, w))
                if not directed:
                    adj.setdefault(v, []).append((u, w))
            dist: dict[str, Fraction] = {start: Fraction(0)}
            heap: list[tuple[Fraction, str]] = [(Fraction(0), start)]
            while heap:
                cur_d, node = heapq.heappop(heap)
                if cur_d > dist.get(node, cur_d):
                    continue
                if node == goal:
                    return _ok("graph_theory", _fmt_number(cur_d), [f"Dijkstra shortest distance {start}->{goal} = {_fmt_number(cur_d)}"], "dijkstra")
                for nxt, w in adj.get(node, ()):
                    cand = cur_d + w
                    if nxt not in dist or cand < dist[nxt]:
                        dist[nxt] = cand
                        heapq.heappush(heap, (cand, nxt))
            return None

    if "complete bipartite" in low:
        m = re.search(r"k_?\{?\s*(\d+)\s*,\s*(\d+)\s*\}?", low)
        nums = [int(m.group(1)), int(m.group(2))] if m else _ints(low)
        if len(nums) >= 2 and "edge" in low:
            ans = nums[0] * nums[1]
            return _ok("graph_theory", str(ans), [f"|E(K_{{{nums[0]},{nums[1]}}})| = {nums[0]}*{nums[1]} = {ans}"], "complete_bipartite_edges")

    if "complete graph" in low and "edge" in low:
        ns = _ints(low)
        if ns and ns[0] >= 1:
            n = ns[0]
            ans = n * (n - 1) // 2
            return _ok("graph_theory", str(ans), [f"|E(K_{n})| = {n}*({n}-1)/2 = {ans}"], "complete_graph_edges")

    if "tree" in low and "edge" in low:
        mv = re.search(r"(\d+)\s+(?:vertices|nodes)", low)
        if mv:
            n = int(mv.group(1))
            if n >= 1:
                return _ok("graph_theory", str(n - 1), [f"A tree on {n} vertices has n - 1 = {n - 1} edges"], "tree_edges")

    if ("handshaking" in low or "sum of degrees" in low or "degrees" in low) and "edge" in low:
        m_deg = re.search(r"\[([0-9,\s]+)\]", q)
        if m_deg:
            degs = [int(x) for x in re.findall(r"\d+", m_deg.group(1))]
            total = sum(degs)
            if total % 2 == 0:
                e = total // 2
                return _ok("graph_theory", str(e), [f"sum(degrees) = {total} = 2E => E = {e}"], "handshaking_edges")
        mv = re.search(r"(\d+)\s+(?:vertices|nodes).*?degree\s+(\d+)", low)
        if mv:
            v, d = int(mv.group(1)), int(mv.group(2))
            if (v * d) % 2 == 0:
                e = (v * d) // 2
                return _ok("graph_theory", str(e), [f"Regular graph: 2E = {v}*{d} = {v*d} => E = {e}"], "handshaking_regular")
        me = re.search(r"(\d+)\s+edges", low)
        if me and "sum" in low:
            e = int(me.group(1))
            return _ok("graph_theory", str(2 * e), [f"By handshaking lemma, sum(deg) = 2E = 2*{e} = {2*e}"], "handshaking_sum")
    return None


def _solve_differential_equations(q: str, low: str) -> MathSolution | None:
    if "half-life" in low or "half life" in low:
        m_init = re.search(r"(\d+(?:\.\d+)?)\s*(?:g|grams|mg|kg)", low)
        m_hl = re.search(r"half[- ]life(?:\s+of|\s+is)?\s*(\d+(?:\.\d+)?)\s*(?:years|days|hours|minutes|seconds)?", low)
        m_time = re.search(r"after\s+(\d+(?:\.\d+)?)\s*(?:years|days|hours|minutes|seconds)?", low)
        if m_init and m_hl and m_time:
            n0 = _frac(m_init.group(1))
            hl = _frac(m_hl.group(1))
            t = _frac(m_time.group(1))
            if hl <= 0:
                return None
            ratio = t / hl
            if ratio.denominator == 1 and ratio.numerator >= 0:
                rem = n0 / (2 ** ratio.numerator)
                return _ok(
                    "differential_equations",
                    _fmt_number(rem),
                    [f"n = {t}/{hl} = {ratio.numerator} half-lives", f"N(t) = {n0} * (1/2)^{ratio.numerator} = {_fmt_number(rem)}"],
                    "exponential_half_life",
                )
            rem_f = float(n0) * (0.5 ** float(ratio))
            return _ok("differential_equations", _fmt_number(rem_f), [f"N(t) = {n0} * (1/2)^({t}/{hl}) = {_fmt_number(rem_f)}"], "exponential_half_life")

    if "doubles every" in low or "doubling time" in low:
        m_init = re.search(r"(?:starts?\s+with|initial(?:ly)?(?:\s+has)?)\s+(\d+(?:\.\d+)?)", low)
        m_dt = re.search(r"(?:doubles every|doubling time(?:\s+of|\s+is)?)\s+(\d+(?:\.\d+)?)", low)
        m_time = re.search(r"after\s+(\d+(?:\.\d+)?)", low)
        if m_init and m_dt and m_time:
            n0, dt, t = _frac(m_init.group(1)), _frac(m_dt.group(1)), _frac(m_time.group(1))
            if dt <= 0:
                return None
            ratio = t / dt
            if ratio.denominator == 1 and ratio.numerator >= 0:
                ans = n0 * (2 ** ratio.numerator)
                return _ok("differential_equations", _fmt_number(ans), [f"N(t) = {n0} * 2^{ratio.numerator} = {_fmt_number(ans)}"], "exponential_doubling")

    m_ode = re.search(r"dy/dx\s*=\s*([^,;]+?)(?:\s+with\s+y\((\-?\d+(?:\.\d+)?)\)\s*=\s*(\-?\d+(?:\.\d+)?))?(?:\s+find\s+y\((\-?\d+(?:\.\d+)?)\))?(?:[.?]|$)", q, flags=re.IGNORECASE)
    if m_ode:
        rhs_s, x0_s, y0_s, xe_s = m_ode.group(1), m_ode.group(2), m_ode.group(3), m_ode.group(4)
        try:
            x = sp.Symbol("x")
            yf = sp.Function("y")
            rhs = _safe_sympy(rhs_s).subs(sp.Symbol("y"), yf(x))
            ics = {yf(_safe_sympy(x0_s)): _safe_sympy(y0_s)} if (x0_s and y0_s) else None
            sol = sp.dsolve(sp.Eq(sp.diff(yf(x), x), rhs), yf(x), ics=ics)
            rhs_sol = sp.simplify(sol.rhs)
            if xe_s:
                val = sp.simplify(rhs_sol.subs(x, _safe_sympy(xe_s)))
                return _ok("differential_equations", _fmt_number(val), [f"y(x) = {rhs_sol}", f"y({xe_s}) = {_fmt_number(val)}"], "sympy_dsolve_ivp")
            return _ok("differential_equations", str(rhs_sol), [f"Solved dy/dx = {rhs_s} -> y(x) = {rhs_sol}"], "sympy_dsolve")
        except Exception:
            return None
    return None


def _solve_numerical_analysis(q: str, low: str) -> MathSolution | None:
    if "relative error" in low or "percent error" in low:
        m_approx = re.search(r"(?:approx(?:imation|imate)?|measured)\s+(?:value\s+)?(?:is\s+|of\s+)?(-?\d+(?:\.\d+)?)", low)
        m_exact = re.search(r"(?:true|exact|actual)\s+(?:value\s+)?(?:is\s+|of\s+)?(-?\d+(?:\.\d+)?)", low)
        if m_approx and m_exact:
            approx, exact = _frac(m_approx.group(1)), _frac(m_exact.group(1))
            if exact == 0:
                return None
            rel = abs(approx - exact) / abs(exact)
            if "percent" in low:
                pct = rel * 100
                return _ok("numerical_analysis", f"{_fmt_number(pct)}%", [f"|{approx} - {exact}| / |{exact}| * 100% = {_fmt_number(pct)}%"], "percent_error")
            return _ok("numerical_analysis", _fmt_number(rel), [f"|{approx} - {exact}| / |{exact}| = {_fmt_number(rel)}"], "relative_error")

    if "newton" in low:
        m_fn = re.search(r"f\(x\)\s*=\s*(.+?)(?:\s+with\b|\s+starting\b|\s+from\b|[,;]|$)", q, flags=re.IGNORECASE)
        m_x0 = re.search(r"x_?0\s*=\s*(-?\d+(?:\.\d+)?)", low)
        m_steps = re.search(r"(\d+)\s+(?:step|iteration)", low)
        if m_fn and m_x0:
            steps_n = int(m_steps.group(1)) if m_steps else 1
            if 1 <= steps_n <= 20:
                try:
                    x = sp.Symbol("x")
                    fx = _safe_sympy(m_fn.group(1))
                    dfx = sp.diff(fx, x)
                    cur = sp.Rational(m_x0.group(1))
                    trace: list[str] = [f"f(x) = {fx}, f'(x) = {dfx}, x_0 = {cur}"]
                    for k in range(1, steps_n + 1):
                        fv = fx.subs(x, cur)
                        dv = dfx.subs(x, cur)
                        if dv == 0:
                            return None
                        cur = sp.simplify(cur - fv / dv)
                        trace.append(f"x_{k} = {cur}")
                    return _ok("numerical_analysis", _fmt_number(cur), trace, "newton_raphson")
                except Exception:
                    return None

    if "trapezoidal" in low or "simpson" in low:
        m_fn = re.search(r"(?:of|for)\s+(?:f\(x\)\s*=\s*)?([0-9xX\^\*\+\-\/\.\s\(\)]+?)\s+from\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", q, flags=re.IGNORECASE)
        m_n = re.search(r"(?:n\s*=\s*|with\s+)(\d+)\s*(?:subintervals|intervals|panels)?", low)
        if m_fn and m_n:
            n = int(m_n.group(1))
            if 1 <= n <= 1000:
                try:
                    x = sp.Symbol("x")
                    fx = _safe_sympy(m_fn.group(1))
                    a = sp.Rational(m_fn.group(2))
                    b = sp.Rational(m_fn.group(3))
                    h = (b - a) / n
                    if "simpson" in low:
                        if n % 2 != 0:
                            return None
                        total = fx.subs(x, a) + fx.subs(x, b)
                        for i in range(1, n):
                            coef = 4 if i % 2 == 1 else 2
                            total += coef * fx.subs(x, a + i * h)
                        ans = sp.simplify(total * h / 3)
                        return _ok("numerical_analysis", _fmt_number(ans), [f"h = ({b}-{a})/{n} = {h}", f"Simpson S_{n} = {_fmt_number(ans)}"], "simpson_rule")
                    total = (fx.subs(x, a) + fx.subs(x, b)) / 2
                    for i in range(1, n):
                        total += fx.subs(x, a + i * h)
                    ans = sp.simplify(total * h)
                    return _ok("numerical_analysis", _fmt_number(ans), [f"h = ({b}-{a})/{n} = {h}", f"Trapezoidal T_{n} = {_fmt_number(ans)}"], "trapezoidal_rule")
                except Exception:
                    return None
    return None


def _solve_optimization(q: str, low: str) -> MathSolution | None:
    if any(k in low for k in ("minimum", "maximum", "minimize", "minimise", "maximize", "maximise")):
        m_fn = re.search(r"f\(x\)\s*=\s*([^,;?\.]+)", q, flags=re.IGNORECASE)
        if m_fn:
            try:
                x = sp.Symbol("x", real=True)
                fx = _safe_sympy(m_fn.group(1)).subs(sp.Symbol("x"), x)
                want_max = any(k in low for k in ("maximum", "maximize", "maximise"))
                m_iv = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", q)
                dfx = sp.diff(fx, x)
                crits = [c for c in sp.solve(sp.Eq(dfx, 0), x) if c.is_real]
                if m_iv:
                    a, b = sp.Rational(m_iv.group(1)), sp.Rational(m_iv.group(2))
                    candidates = [a, b] + [c for c in crits if a <= c <= b]
                else:
                    if not crits:
                        return None
                    d2 = sp.diff(dfx, x)
                    valid = []
                    for c in crits:
                        curv = d2.subs(x, c)
                        if (want_max and curv < 0) or ((not want_max) and curv > 0):
                            valid.append(c)
                    if not valid:
                        return None
                    candidates = valid
                scored = [(sp.simplify(fx.subs(x, c)), c) for c in candidates]
                best_val, best_x = (max if want_max else min)(scored, key=lambda pair: float(pair[0].evalf()))
                kind = "maximum" if want_max else "minimum"
                return _ok(
                    "optimization",
                    _fmt_number(best_val),
                    [f"f'(x) = {dfx} = 0 -> critical points {crits}", f"{kind} at x = {_fmt_number(best_x)}: f(x) = {_fmt_number(best_val)}"],
                    "calculus_optimization",
                )
            except Exception:
                return None

        # Classic rectangle fencing optimization: max area with perimeter P
        if "perimeter" in low and "rectangle" in low and "area" in low:
            ns = _nums(low)
            if ns and ns[0] > 0:
                p = _frac(str(ns[0]))
                side = p / 4
                area = side * side
                return _ok("optimization", _fmt_number(area), [f"Square side s = P/4 = {side}", f"Max area = s^2 = {_fmt_number(area)}"], "isoperimetric_rectangle")
    return None


def _parse_matrix(text: str) -> sp.Matrix | None:
    m = re.search(r"\[\s*(\[[^\]]+\](?:\s*,\s*\[[^\]]+\])+)\s*\]", text)
    if not m:
        return None
    row_strs = re.findall(r"\[([^\]]+)\]", m.group(1))
    rows: list[list[sp.Expr]] = []
    for rs in row_strs:
        elems = [sp.sympify(_frac(tok)) for tok in re.findall(r"-?\d+(?:\.\d+)?", rs)]
        if not elems:
            return None
        rows.append(elems)
    if len({len(r) for r in rows}) != 1:
        return None
    return sp.Matrix(rows)


def _solve_linear_algebra(q: str, low: str) -> MathSolution | None:
    mat = _parse_matrix(q)
    if mat is not None:
        if "determinant" in low and mat.rows == mat.cols:
            d = sp.simplify(mat.det())
            return _ok("linear_algebra", _fmt_number(d), [f"det({mat.tolist()}) = {_fmt_number(d)}"], "matrix_det")
        if "trace" in low and mat.rows == mat.cols:
            tr = sp.simplify(mat.trace())
            return _ok("linear_algebra", _fmt_number(tr), [f"trace({mat.tolist()}) = {_fmt_number(tr)}"], "matrix_trace")
        if "eigenvalue" in low and mat.rows == mat.cols and mat.rows <= 3:
            eigs = mat.eigenvals()
            flat = sorted(
                (val for val, mult in eigs.items() for _ in range(mult)),
                key=lambda v: float(sp.re(v).evalf()),
            )
            ans = ", ".join(_fmt_number(v) for v in flat)
            return _ok("linear_algebra", ans, [f"Eigenvalues of {mat.tolist()}: {ans}"], "matrix_eigenvalues")

    vecs = re.findall(r"[\(\[]\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+)\s*[\)\]]", q)
    if len(vecs) >= 2 and ("dot product" in low or "cross product" in low):
        v1 = [_frac(x) for x in vecs[0].split(",")]
        v2 = [_frac(x) for x in vecs[1].split(",")]
        if "dot product" in low and len(v1) == len(v2):
            dp = sum(a * b for a, b in zip(v1, v2))
            return _ok("linear_algebra", _fmt_number(dp), [f"{v1} . {v2} = {_fmt_number(dp)}"], "dot_product")
        if "cross product" in low and len(v1) == 3 and len(v2) == 3:
            c = (
                v1[1] * v2[2] - v1[2] * v2[1],
                v1[2] * v2[0] - v1[0] * v2[2],
                v1[0] * v2[1] - v1[1] * v2[0],
            )
            ans = f"({_fmt_number(c[0])}, {_fmt_number(c[1])}, {_fmt_number(c[2])})"
            return _ok("linear_algebra", ans, [f"v1 x v2 = {ans}"], "cross_product")
    return None


def _solve_calculus(q: str, low: str) -> MathSolution | None:
    x = sp.Symbol("x")
    m_def = re.search(r"(?:definite\s+)?integral\s+of\s+(.+?)\s+from\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", q, flags=re.IGNORECASE)
    if m_def:
        try:
            expr = _safe_sympy(m_def.group(1))
            a, b = _safe_sympy(m_def.group(2)), _safe_sympy(m_def.group(3))
            val = sp.simplify(sp.integrate(expr, (x, a, b)))
            return _ok("calculus", _fmt_number(val), [f"Integrate {expr} dx on [{a}, {b}] = {_fmt_number(val)}"], "definite_integral")
        except Exception:
            return None

    m_der_at = re.search(r"derivative\s+of\s+(?:f\(x\)\s*=\s*)?(.+?)\s+at\s+x\s*=\s*(-?\d+(?:\.\d+)?)", q, flags=re.IGNORECASE)
    if m_der_at:
        try:
            expr = _safe_sympy(m_der_at.group(1))
            pt = _safe_sympy(m_der_at.group(2))
            d = sp.diff(expr, x)
            val = sp.simplify(d.subs(x, pt))
            return _ok("calculus", _fmt_number(val), [f"d/dx({expr}) = {d}", f"At x = {pt}: {_fmt_number(val)}"], "derivative_at_point")
        except Exception:
            return None

    m_der = re.search(r"(?:derivative\s+of|differentiate)\s+(?:f\(x\)\s*=\s*)?([^?.]+)", q, flags=re.IGNORECASE)
    if m_der:
        try:
            expr = _safe_sympy(m_der.group(1))
            d = sp.expand(sp.diff(expr, x))
            return _ok("calculus", str(d), [f"d/dx({expr}) = {d}"], "derivative")
        except Exception:
            return None

    m_lim = re.search(r"limit\s+of\s+(.+?)\s+as\s+x\s+(?:approaches|->)\s*(-?\d+(?:\.\d+)?|oo|infinity)", q, flags=re.IGNORECASE)
    if m_lim:
        try:
            expr = _safe_sympy(m_lim.group(1))
            pt_s = "oo" if m_lim.group(2).lower() in ("oo", "infinity") else m_lim.group(2)
            val = sp.simplify(sp.limit(expr, x, _safe_sympy(pt_s)))
            return _ok("calculus", _fmt_number(val), [f"lim_(x->{pt_s}) ({expr}) = {_fmt_number(val)}"], "limit")
        except Exception:
            return None
    return None


def _solve_trigonometry(q: str, low: str) -> MathSolution | None:
    m_deg = re.search(r"convert\s+(-?\d+(?:\.\d+)?)\s*degrees?\s+to\s+radians?", low)
    if m_deg:
        deg = sp.Rational(m_deg.group(1))
        rad = sp.simplify(deg * sp.pi / 180)
        return _ok("trigonometry", str(rad), [f"{deg} * pi / 180 = {rad}"], "deg_to_rad")

    m_eval = re.search(r"\b(sin|cos|tan)\s*\(\s*(-?\d+(?:\.\d+)?)\s*(?:deg|degrees|°)\s*\)", low)
    if m_eval:
        fn, deg = m_eval.group(1), sp.Rational(m_eval.group(2))
        rad = deg * sp.pi / 180
        val = sp.simplify({"sin": sp.sin, "cos": sp.cos, "tan": sp.tan}[fn](rad))
        return _ok("trigonometry", str(val), [f"{fn}({deg} deg) = {fn}({rad}) = {val}"], "trig_exact")

    if "ladder" in low and ("angle" in low or "degrees" in low):
        m_len = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|\s)?(?:m|meter|meters|ft|feet)\s+ladder", low)
        m_ang = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?|°)", low)
        if m_len and m_ang:
            length = sp.Rational(m_len.group(1))
            ang = sp.Rational(m_ang.group(1))
            if "high" in low or "height" in low or "wall" in low:
                val = sp.simplify(length * sp.sin(ang * sp.pi / 180))
                return _ok("trigonometry", _fmt_number(val), [f"height = {length} * sin({ang} deg) = {_fmt_number(val)}"], "right_triangle_height")
            if "base" in low or "away" in low or "from the wall" in low:
                val = sp.simplify(length * sp.cos(ang * sp.pi / 180))
                return _ok("trigonometry", _fmt_number(val), [f"base = {length} * cos({ang} deg) = {_fmt_number(val)}"], "right_triangle_base")

    if "angle of elevation" in low:
        m_ang = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?|°)", low)
        m_dist = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|meters?|ft|feet)\s+away", low)
        if m_ang and m_dist:
            ang, dist = sp.Rational(m_ang.group(1)), sp.Rational(m_dist.group(1))
            val = sp.simplify(dist * sp.tan(ang * sp.pi / 180))
            return _ok("trigonometry", _fmt_number(val), [f"height = {dist} * tan({ang} deg) = {_fmt_number(val)}"], "elevation_height")

    if "law of cosines" in low:
        ma = re.search(r"\ba\s*=\s*(\d+(?:\.\d+)?)", low)
        mb = re.search(r"\bb\s*=\s*(\d+(?:\.\d+)?)", low)
        mc = re.search(r"\bc\s*=\s*(\d+(?:\.\d+)?)\s*(?:degrees?|°)", low)
        if ma and mb and mc:
            a, b, ang = sp.Rational(ma.group(1)), sp.Rational(mb.group(1)), sp.Rational(mc.group(1))
            c = sp.simplify(sp.sqrt(a**2 + b**2 - 2 * a * b * sp.cos(ang * sp.pi / 180)))
            return _ok("trigonometry", _fmt_number(c), [f"c = sqrt({a}^2 + {b}^2 - 2*{a}*{b}*cos({ang} deg)) = {_fmt_number(c)}"], "law_of_cosines")
    return None


def _solve_number_theory(q: str, low: str) -> MathSolution | None:
    if "gcd" in low or "greatest common divisor" in low:
        ns = [abs(x) for x in _ints(low)]
        if len(ns) >= 2:
            ans = math.gcd(*ns)
            return _ok("number_theory", str(ans), [f"gcd{tuple(ns)} = {ans}"], "gcd")

    if "lcm" in low or "least common multiple" in low:
        ns = [abs(x) for x in _ints(low)]
        if len(ns) >= 2 and all(x > 0 for x in ns):
            ans = math.lcm(*ns)
            return _ok("number_theory", str(ans), [f"lcm{tuple(ns)} = {ans}"], "lcm")

    if "modular inverse" in low:
        m = re.search(r"inverse\s+of\s+(\d+)\s+(?:mod|modulo)\s+(\d+)", low)
        if m:
            a, mod = int(m.group(1)), int(m.group(2))
            if mod > 1 and math.gcd(a, mod) == 1:
                inv = pow(a, -1, mod)
                return _ok("number_theory", str(inv), [f"{a} * {inv} = {a*inv} == 1 (mod {mod})"], "mod_inverse")

    if "totient" in low:
        ns = _ints(low)
        if ns and ns[0] >= 1:
            n = ns[0]
            ans = int(sp.totient(n))
            return _ok("number_theory", str(ans), [f"phi({n}) = {ans}"], "euler_totient")

    m_pow = re.search(r"(\d+)\s*\^\s*(\d+)\s*(?:mod|modulo)\s*(\d+)", low)
    if m_pow:
        a, b, mod = int(m_pow.group(1)), int(m_pow.group(2)), int(m_pow.group(3))
        if mod > 0:
            ans = pow(a, b, mod)
            return _ok("number_theory", str(ans), [f"{a}^{b} mod {mod} = {ans}"], "mod_pow")

    m_rem = re.search(r"remainder\s+when\s+(\d+)\s*\^\s*(\d+)\s+is\s+divided\s+by\s+(\d+)", low)
    if m_rem:
        a, b, mod = int(m_rem.group(1)), int(m_rem.group(2)), int(m_rem.group(3))
        if mod > 0:
            ans = pow(a, b, mod)
            return _ok("number_theory", str(ans), [f"{a}^{b} mod {mod} = {ans}"], "mod_pow")

    if "prime factor" in low:
        ns = _ints(low)
        if ns and 2 <= ns[0] <= 10**12:
            fac = sp.factorint(ns[0])
            ans = " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(fac.items()))
            return _ok("number_theory", ans, [f"{ns[0]} = {ans}"], "prime_factorization")
    return None


def _solve_combinatorics(q: str, low: str) -> MathSolution | None:
    if "handshake" in low:
        ns = _ints(low)
        if ns and ns[0] >= 2:
            n = ns[0]
            ans = math.comb(n, 2)
            return _ok("combinatorics", str(ans), [f"C({n}, 2) = {n}*({n}-1)/2 = {ans}"], "handshakes")

    m_c = re.search(r"\bc\(\s*(\d+)\s*,\s*(\d+)\s*\)", low) or re.search(r"(\d+)\s+choose\s+(\d+)", low)
    if m_c:
        n, k = int(m_c.group(1)), int(m_c.group(2))
        if 0 <= k <= n <= 1000:
            ans = math.comb(n, k)
            return _ok("combinatorics", str(ans), [f"C({n}, {k}) = {ans}"], "combination")

    if any(w in low for w in ("committee", "ways to choose", "ways to select", "ways to pick")):
        m = re.search(r"(?:choose|select|pick|committee\s+of)\s+(\d+).*?(?:from|out of|of)\s+(\d+)", low)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            if 0 <= k <= n <= 1000:
                ans = math.comb(n, k)
                return _ok("combinatorics", str(ans), [f"C({n}, {k}) = {n}!/({k}!*{n-k}!) = {ans}"], "combination_word")

    if "permutation" in low or "ways to arrange" in low or "in a row" in low:
        m_p = re.search(r"\bp\(\s*(\d+)\s*,\s*(\d+)\s*\)", low)
        if m_p:
            n, k = int(m_p.group(1)), int(m_p.group(2))
            if 0 <= k <= n <= 500:
                ans = math.perm(n, k)
                return _ok("combinatorics", str(ans), [f"P({n}, {k}) = {ans}"], "permutation")
        m_sub = re.search(r"arrange\s+(\d+).*?(?:from|out of)\s+(\d+)", low)
        if m_sub:
            k, n = int(m_sub.group(1)), int(m_sub.group(2))
            if 0 <= k <= n <= 500:
                ans = math.perm(n, k)
                return _ok("combinatorics", str(ans), [f"P({n}, {k}) = {ans}"], "permutation_word")
        ns = _ints(low)
        if len(ns) == 1 and 0 <= ns[0] <= 200:
            ans = math.factorial(ns[0])
            return _ok("combinatorics", str(ans), [f"{ns[0]}! = {ans}"], "factorial_arrange")

    m_f = re.search(r"(\d+)\s*!", low)
    if m_f and int(m_f.group(1)) <= 200:
        n = int(m_f.group(1))
        ans = math.factorial(n)
        return _ok("combinatorics", str(ans), [f"{n}! = {ans}"], "factorial")
    return None


def _solve_logic_and_set_theory(q: str, low: str) -> MathSolution | None:
    if "power set" in low:
        ns = _ints(low)
        if ns and 0 <= ns[0] <= 60:
            n = ns[0]
            ans = 2 ** n
            return _ok("logic_and_set_theory", str(ans), [f"|P(S)| = 2^{n} = {ans}"], "power_set_size")

    sets = re.findall(r"\{([0-9,\s]+)\}", q)
    if len(sets) >= 2:
        s1 = {int(x) for x in re.findall(r"\d+", sets[0])}
        s2 = {int(x) for x in re.findall(r"\d+", sets[1])}
        if "intersection" in low:
            res = sorted(s1 & s2)
            ans = str(len(res)) if ("how many" in low or "cardinality" in low or "size" in low) else "{" + ", ".join(map(str, res)) + "}"
            return _ok("logic_and_set_theory", ans, [f"A & B = {{{', '.join(map(str, res))}}}"], "set_intersection")
        if "union" in low:
            res = sorted(s1 | s2)
            ans = str(len(res)) if ("how many" in low or "cardinality" in low or "size" in low) else "{" + ", ".join(map(str, res)) + "}"
            return _ok("logic_and_set_theory", ans, [f"A | B = {{{', '.join(map(str, res))}}}"], "set_union")

    # Inclusion-exclusion word problem: |A|, |B|, |A cap B| -> |A cup B| (or neither out of total N)
    m_ie = re.search(r"(\d+)\s+study\s+\w+,\s*(\d+)\s+study\s+\w+,\s*and\s*(\d+)\s+study\s+both", low)
    if not m_ie:
        m_ie = re.search(r"\|a\|\s*=\s*(\d+).*?\|b\|\s*=\s*(\d+).*?both[^0-9]*(\d+)", low)
    if m_ie:
        a, b, both = int(m_ie.group(1)), int(m_ie.group(2)), int(m_ie.group(3))
        union = a + b - both
        m_tot = re.search(r"(?:class|group|survey)\s+of\s+(\d+)", low)
        if "neither" in low and m_tot:
            tot = int(m_tot.group(1))
            ans = tot - union
            return _ok("logic_and_set_theory", str(ans), [f"|A u B| = {a} + {b} - {both} = {union}", f"neither = {tot} - {union} = {ans}"], "inclusion_exclusion_neither")
        return _ok("logic_and_set_theory", str(union), [f"|A u B| = {a} + {b} - {both} = {union}"], "inclusion_exclusion")
    return None


def _solve_probability_and_statistics(q: str, low: str) -> MathSolution | None:
    m_list = re.search(r"\[([0-9.,\-\s]+)\]", q)
    if m_list:
        vals = [_frac(x) for x in _NUM_RE.findall(m_list.group(1))]
        if vals:
            if "mean" in low or "average" in low:
                mu = sum(vals, Fraction(0)) / len(vals)
                return _ok("probability_and_statistics", _fmt_number(mu), [f"sum = {sum(vals, Fraction(0))}, n = {len(vals)}, mean = {_fmt_number(mu)}"], "mean")
            if "median" in low:
                s = sorted(vals)
                mid = len(s) // 2
                med = s[mid] if len(s) % 2 == 1 else (s[mid - 1] + s[mid]) / 2
                return _ok("probability_and_statistics", _fmt_number(med), [f"sorted = {[str(v) for v in s]}, median = {_fmt_number(med)}"], "median")
            if "variance" in low:
                mu = sum(vals, Fraction(0)) / len(vals)
                denom = len(vals) - 1 if "sample" in low else len(vals)
                if denom <= 0:
                    return None
                var = sum((v - mu) ** 2 for v in vals) / denom
                return _ok("probability_and_statistics", _fmt_number(var), [f"mean = {_fmt_number(mu)}, variance = {_fmt_number(var)}"], "variance")

    if "fair coin" in low and ("head" in low or "tail" in low):
        m_n = re.search(r"(?:flipped|tossed)\s+(\d+)\s+times", low)
        m_k = re.search(r"exactly\s+(\d+)\s+(?:heads?|tails?)", low)
        if m_n and m_k:
            n, k = int(m_n.group(1)), int(m_k.group(1))
            if 0 <= k <= n <= 50:
                prob = Fraction(math.comb(n, k), 2 ** n)
                return _ok("probability_and_statistics", _fmt_number(prob), [f"P(X={k}) = C({n},{k}) / 2^{n} = {math.comb(n,k)}/{2**n} = {_fmt_number(prob)}"], "binomial_fair_coin")

    if ("marble" in low or "ball" in low) and "bag" in low and "probability" in low:
        colors = re.findall(r"(\d+)\s+(red|blue|green|yellow|white|black)\b", low)
        if colors:
            counts: dict[str, int] = {}
            for cnt, col in colors:
                counts[col] = counts.get(col, 0) + int(cnt)
            total = sum(counts.values())
            m_want = re.search(r"drawing\s+(?:a\s+)?(red|blue|green|yellow|white|black)\b", low)
            if m_want and total > 0 and m_want.group(1) in counts:
                col = m_want.group(1)
                prob = Fraction(counts[col], total)
                return _ok("probability_and_statistics", _fmt_number(prob), [f"P({col}) = {counts[col]}/{total} = {_fmt_number(prob)}"], "urn_single_draw")
    return None


def _solve_geometry(q: str, low: str) -> MathSolution | None:
    if "hypotenuse" in low:
        m = re.search(r"legs?\s+(?:of\s+|are\s+)?(\d+(?:\.\d+)?)\s*(?:[a-z]+\s*)?(?:and|,)\s*(\d+(?:\.\d+)?)", low)
        if m:
            a, b = sp.Rational(m.group(1)), sp.Rational(m.group(2))
            c = sp.simplify(sp.sqrt(a**2 + b**2))
            return _ok("geometry", _fmt_number(c), [f"c = sqrt({a}^2 + {b}^2) = sqrt({a**2 + b**2}) = {_fmt_number(c)}"], "pythagorean")

    if "cylinder" in low and "volume" in low:
        mr = re.search(r"radius\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)", low)
        mh = re.search(r"height\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)", low)
        if mr and mh:
            r, h = sp.Rational(mr.group(1)), sp.Rational(mh.group(1))
            vol = sp.simplify(sp.pi * r**2 * h)
            return _ok("geometry", str(vol), [f"V = pi * r^2 * h = pi * {r}^2 * {h} = {vol}"], "cylinder_volume")

    if "circle" in low:
        mr = re.search(r"radius\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)", low)
        if mr:
            r = sp.Rational(mr.group(1))
            if "area" in low:
                val = sp.simplify(sp.pi * r**2)
                return _ok("geometry", str(val), [f"A = pi * {r}^2 = {val}"], "circle_area")
            if "circumference" in low:
                val = sp.simplify(2 * sp.pi * r)
                return _ok("geometry", str(val), [f"C = 2 * pi * {r} = {val}"], "circle_circumference")

    if "triangle" in low and "area" in low:
        mb = re.search(r"base\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)", low)
        mh = re.search(r"height\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)", low)
        if mb and mh:
            b, h = _frac(mb.group(1)), _frac(mh.group(1))
            area = b * h / 2
            return _ok("geometry", _fmt_number(area), [f"A = (1/2) * {b} * {h} = {_fmt_number(area)}"], "triangle_area")

    if "rectangle" in low:
        ml = re.search(r"length\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)", low)
        mw = re.search(r"width\s+(?:of\s+|is\s+)?(\d+(?:\.\d+)?)", low)
        if ml and mw:
            lv, wv = _frac(ml.group(1)), _frac(mw.group(1))
            if "area" in low:
                return _ok("geometry", _fmt_number(lv * wv), [f"A = {lv} * {wv} = {_fmt_number(lv * wv)}"], "rectangle_area")
            if "perimeter" in low:
                return _ok("geometry", _fmt_number(2 * (lv + wv)), [f"P = 2 * ({lv} + {wv}) = {_fmt_number(2 * (lv + wv))}"], "rectangle_perimeter")
    return None


def _solve_algebra(q: str, low: str) -> MathSolution | None:
    m_sys = re.search(r"sum\s+of\s+two\s+numbers\s+is\s+(-?\d+(?:\.\d+)?)\s+and\s+(?:their\s+)?difference\s+is\s+(-?\d+(?:\.\d+)?)", low)
    if m_sys:
        s, d = _frac(m_sys.group(1)), _frac(m_sys.group(2))
        big, small = (s + d) / 2, (s - d) / 2
        if "larger" in low:
            return _ok("algebra", _fmt_number(big), [f"x = ({s}+{d})/2 = {_fmt_number(big)}"], "sum_diff_larger")
        if "smaller" in low:
            return _ok("algebra", _fmt_number(small), [f"y = ({s}-{d})/2 = {_fmt_number(small)}"], "sum_diff_smaller")
        ans = f"{_fmt_number(big)}, {_fmt_number(small)}"
        return _ok("algebra", ans, [f"x = ({s}+{d})/2 = {_fmt_number(big)}, y = ({s}-{d})/2 = {_fmt_number(small)}"], "sum_diff")

    m_2x2 = re.findall(r"([0-9a-zA-Z\+\-\*\s]+?)\s*=\s*(-?\d+(?:\.\d+)?)", q)
    if len(m_2x2) == 2 and "x" in low and "y" in low:
        try:
            x, y = sp.Symbol("x"), sp.Symbol("y")
            eq1 = sp.Eq(_safe_sympy(m_2x2[0][0]), _safe_sympy(m_2x2[0][1]))
            eq2 = sp.Eq(_safe_sympy(m_2x2[1][0]), _safe_sympy(m_2x2[1][1]))
            sol = sp.solve([eq1, eq2], [x, y], dict=True)
            if len(sol) == 1:
                xv, yv = sol[0][x], sol[0][y]
                if "find x" in low and "find y" not in low and "x and y" not in low:
                    return _ok("algebra", _fmt_number(xv), [f"x = {_fmt_number(xv)}, y = {_fmt_number(yv)}"], "linear_system_2x2")
                return _ok("algebra", f"x = {_fmt_number(xv)}, y = {_fmt_number(yv)}", [f"Solved system -> x = {_fmt_number(xv)}, y = {_fmt_number(yv)}"], "linear_system_2x2")
        except Exception:
            pass

    m_eq = re.search(r"(?:solve(?:\s+for\s+x)?|roots?\s+of)[:\s]+([^?.]+?=[^?.]+)", q, flags=re.IGNORECASE)
    if m_eq and "=" in m_eq.group(1):
        lhs_s, rhs_s = m_eq.group(1).split("=", 1)
        try:
            x = sp.Symbol("x")
            sols = sp.solve(sp.Eq(_safe_sympy(lhs_s), _safe_sympy(rhs_s)), x)
            if sols:
                if len(sols) == 1:
                    return _ok("algebra", _fmt_number(sols[0]), [f"{lhs_s.strip()} = {rhs_s.strip()} => x = {_fmt_number(sols[0])}"], "solve_equation")
                ordered = sorted(sols, key=lambda v: float(sp.re(v).evalf()))
                ans = ", ".join(_fmt_number(v) for v in ordered)
                return _ok("algebra", ans, [f"Solutions: {ans}"], "solve_polynomial")
        except Exception:
            return None
    return None


def _solve_arithmetic(q: str, low: str) -> MathSolution | None:
    # Speed = distance / time
    m_spd = re.search(r"travels?\s+(\d+(?:\.\d+)?)\s*(?:km|miles|m)\s+in\s+(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|seconds?|s|minutes?)", low)
    if m_spd and "speed" in low:
        dist, tm = _frac(m_spd.group(1)), _frac(m_spd.group(2))
        if tm == 0:
            return None
        spd = dist / tm
        return _ok("arithmetic", _fmt_number(spd), [f"speed = {dist} / {tm} = {_fmt_number(spd)}"], "rate_speed")

    # Percentage discount
    m_disc = re.search(r"\$?(\d+(?:\.\d+)?)\s+.*?(?:discounted|off)\s+by\s+(\d+(?:\.\d+)?)%", low)
    if not m_disc:
        m_disc = re.search(r"(\d+(?:\.\d+)?)%\s+discount\s+on\s+(?:a\s+)?\$?(\d+(?:\.\d+)?)", low)
        if m_disc:
            pct, price = _frac(m_disc.group(1)), _frac(m_disc.group(2))
            final = price * (1 - pct / 100)
            return _ok("arithmetic", _fmt_number(final), [f"discount = {price} * {pct}% = {_fmt_number(price * pct / 100)}", f"final = {price} - discount = {_fmt_number(final)}"], "percent_discount")
    else:
        price, pct = _frac(m_disc.group(1)), _frac(m_disc.group(2))
        final = price * (1 - pct / 100)
        return _ok("arithmetic", _fmt_number(final), [f"final = {price} * (1 - {pct}/100) = {_fmt_number(final)}"], "percent_discount")

    # Multi-item shopping word problem: "buys 4 notebooks at $3 each and 5 pens at $2 each"
    items = re.findall(r"(\d+)\s+[a-z]+\s+(?:at|for)\s+\$?(\d+(?:\.\d+)?)\s+each", low)
    if items and any(w in low for w in ("total", "altogether", "spend", "cost")):
        subtotal = sum(int(cnt) * _frac(price) for cnt, price in items)
        terms = " + ".join(f"{cnt}*{price}" for cnt, price in items)
        return _ok("arithmetic", _fmt_number(subtotal), [f"total = {terms} = {_fmt_number(subtotal)}"], "multi_item_cost")

    # Direct arithmetic question ("What is 12 * 15 + 7?")
    m_expr = re.search(r"^(?:what is|calculate|compute|evaluate)\s+([0-9\s\+\-\*\/\(\)\.\^]+?)\s*\??$", low.strip())
    if m_expr:
        try:
            val = sp.simplify(_safe_sympy(m_expr.group(1)))
            if val.is_number and val.is_finite:
                return _ok("arithmetic", _fmt_number(val), [f"{m_expr.group(1).strip()} = {_fmt_number(val)}"], "direct_arithmetic")
        except Exception:
            return None
    return None


_SOLVER_DISPATCH = (
    _solve_cryptography,
    _solve_topology,
    _solve_graph_theory,
    _solve_differential_equations,
    _solve_numerical_analysis,
    _solve_optimization,
    _solve_linear_algebra,
    _solve_calculus,
    _solve_trigonometry,
    _solve_combinatorics,
    _solve_number_theory,
    _solve_logic_and_set_theory,
    _solve_probability_and_statistics,
    _solve_geometry,
    _solve_algebra,
    _solve_arithmetic,
)


def solve_math_deterministic(question: str) -> MathSolution:
    """Attempt an exact, verified SymPy/Python solution across the 16 Mathematics topics."""
    if not isinstance(question, str) or not question.strip():
        return MathSolution(False, "invalid_input", "mathematics", "arithmetic", None, (), "none", False)
    if len(question) > MAX_QUESTION_CHARS:
        return MathSolution(False, "invalid_input", "mathematics", "arithmetic", None, (), "none", False)
    cls = classify_topic(question)
    low = re.sub(r"\s+", " ", question.lower()).strip()
    for solver in _SOLVER_DISPATCH:
        res = solver(question, low)
        if res is not None:
            return res
    return MathSolution(
        solved=False,
        status="needs_weights",
        domain=cls.domain,
        topic=cls.topic,
        answer=None,
        steps=(),
        method="unmatched_deterministic",
        verified=False,
    )


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last LaTeX ``\\boxed{...}`` (nested-brace safe) or ``answer: ...`` line."""
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx != -1:
        start = idx + len(marker)
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return text[start:pos - 1].strip()
    m = re.search(r"(?:final\s+)?answer\s*[:=]\s*([^\n.]+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


class MathWordProblemEngine:
    """Hybrid solver: exact verified math first, optional pretrained LLM for free-form STEM."""

    def __init__(self, backend: TextGenerationBackend | None = None, *, use_deterministic: bool = True):
        self.backend = backend
        self.use_deterministic = use_deterministic

    def answer(self, question: str, *, max_new_tokens: int = 512) -> MathSolution:
        if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION_CHARS:
            return MathSolution(False, "invalid_input", "mathematics", "arithmetic", None, (), "none", False)
        cls = classify_topic(question)
        if self.use_deterministic:
            det = solve_math_deterministic(question)
            if det.solved or det.status == "invalid_input":
                return det
            domain, topic = det.domain, det.topic
        else:
            domain, topic = cls.domain, cls.topic
        if self.backend is None:
            suggested = _DEFAULT_PRESET if domain == "mathematics" else _DEFAULT_STEM_PRESET
            hint = (
                f"No pretrained weights loaded for open-ended {domain}/{topic} phrasing. "
                f"Run `python3 tools/ask_ultron.py --download {suggested}` or pass `--ollama qwen3:1.7b`."
            )
            return MathSolution(
                solved=False,
                status="needs_weights",
                domain=domain,
                topic=topic,
                answer=None,
                steps=(hint,),
                method="deterministic_refusal",
                verified=False,
            )
        prompt = format_chat_prompt(question, domain=domain, topic=topic)
        raw = self.backend.generate_text(prompt, max_new_tokens=max_new_tokens)
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        out_topic = topic
        tir_answer: str | None = None
        tir_expr: str | None = None
        for line in lines:
            low_l = line.lower()
            if low_l.startswith("topic:"):
                cand = line.split(":", 1)[1].strip().lower()
                if cand in STEM_TOPICS:
                    out_topic = cand
            elif low_l.startswith("expr:") and tir_expr is None:
                tir_expr = line.split(":", 1)[1].strip()
        if tir_expr:
            from .math16_weights import bind_number_slots, evaluate_tir_expr, resolve_tir_slots
            _, slots = bind_number_slots(question)
            resolved_expr = resolve_tir_slots(tir_expr, slots) if slots else tir_expr
            tir_answer = evaluate_tir_expr(resolved_expr)
            if tir_answer is not None:
                tir_expr = f"{tir_expr} => {resolved_expr}" if resolved_expr != tir_expr else resolved_expr
        boxed = extract_boxed_answer(raw)
        if tir_answer is not None:
            extracted = tir_answer
            method = "pretrained_tir"
            step_lines = list(lines[:22])
            step_lines.append(f"tir_eval({tir_expr}) = {tir_answer}")
        elif tir_expr is not None and not boxed:
            # Fail closed on malformed/unsafe TIR expression instead of echoing broken syntax as an answer.
            extracted = ""
            method = "pretrained_tir_invalid"
            step_lines = list(lines[:22])
            step_lines.append(f"rejected invalid or unsafe TIR expression: {tir_expr}")
        else:
            extracted = boxed or (lines[-1] if lines else "")
            method = "pretrained_cot"
            step_lines = list(lines[:24])
        return MathSolution(
            solved=bool(extracted),
            status="model_answer" if extracted else ("invalid_model_expr" if tir_expr else "needs_weights"),
            domain=domain,
            topic=out_topic,
            answer=extracted or None,
            steps=tuple(step_lines),
            method=method,
            verified=False,
            model_used=self.backend.name,
            raw_response=raw,
        )


@dataclass(frozen=True)
class BenchmarkProblem:
    id: str
    topic: str
    prompt: str
    expected: str


MATH16_BENCHMARK_SUITE: tuple[BenchmarkProblem, ...] = (
    # 1. Arithmetic
    BenchmarkProblem("arith-1", "arithmetic", "A train travels 270 km in 3 hours. What is its average speed?", "90"),
    BenchmarkProblem("arith-2", "arithmetic", "A jacket has a 20% discount on $150. What is the sale price?", "120"),
    BenchmarkProblem("arith-3", "arithmetic", "Maya buys 4 notebooks at $3 each and 5 pens at $2 each. What is the total cost?", "22"),
    # 2. Algebra
    BenchmarkProblem("alg-1", "algebra", "Solve for x: 5*x - 7 = 28.", "7"),
    BenchmarkProblem("alg-2", "algebra", "Solve for x: x^2 - 5*x + 6 = 0.", "2, 3"),
    BenchmarkProblem("alg-3", "algebra", "The sum of two numbers is 42 and their difference is 10. What is the larger number?", "26"),
    # 3. Geometry
    BenchmarkProblem("geo-1", "geometry", "A right triangle has legs of 9 and 12. What is its hypotenuse?", "15"),
    BenchmarkProblem("geo-2", "geometry", "Find the volume of a cylinder with radius 3 and height 10.", "90*pi"),
    BenchmarkProblem("geo-3", "geometry", "A triangle has base 14 and height 9. What is its area?", "63"),
    # 4. Trigonometry
    BenchmarkProblem("trig-1", "trigonometry", "Convert 135 degrees to radians.", "3*pi/4"),
    BenchmarkProblem("trig-2", "trigonometry", "A 10 m ladder leans against a wall at an angle of 30 degrees with the ground. How high up the wall does it reach?", "5"),
    BenchmarkProblem("trig-3", "trigonometry", "Evaluate cos(60 degrees).", "1/2"),
    # 5. Calculus
    BenchmarkProblem("calc-1", "calculus", "Find the derivative of f(x) = 3*x^3 - 4*x + 7 at x = 2.", "32"),
    BenchmarkProblem("calc-2", "calculus", "Compute the definite integral of 3*x^2 from 0 to 4.", "64"),
    BenchmarkProblem("calc-3", "calculus", "Find the limit of (x^2 - 9)/(x - 3) as x approaches 3.", "6"),
    # 6. Linear Algebra
    BenchmarkProblem("la-1", "linear_algebra", "Find the determinant of the matrix [[4, 3], [2, 5]].", "14"),
    BenchmarkProblem("la-2", "linear_algebra", "Compute the dot product of (2, -3, 5) and (4, 1, -2).", "-5"),
    BenchmarkProblem("la-3", "linear_algebra", "Find the cross product of (1, 0, 0) and (0, 1, 0).", "(0, 0, 1)"),
    # 7. Number Theory
    BenchmarkProblem("nt-1", "number_theory", "What is the greatest common divisor of 84 and 126?", "42"),
    BenchmarkProblem("nt-2", "number_theory", "What is the modular inverse of 3 mod 11?", "4"),
    BenchmarkProblem("nt-3", "number_theory", "Compute Euler's totient of 36.", "12"),
    # 8. Combinatorics
    BenchmarkProblem("comb-1", "combinatorics", "How many ways to choose 3 students from 10 for a committee?", "120"),
    BenchmarkProblem("comb-2", "combinatorics", "At a party of 12 people, everyone shakes hands once with everyone else. How many handshakes occur?", "66"),
    BenchmarkProblem("comb-3", "combinatorics", "How many ways to arrange 3 books from 7 on a shelf?", "210"),
    # 9. Topology
    BenchmarkProblem("topo-1", "topology", "Find the Euler characteristic of a polyhedron with 8 vertices, 12 edges, and 6 faces.", "2"),
    BenchmarkProblem("topo-2", "topology", "A closed orientable surface has Euler characteristic -2. What is its genus?", "2"),
    BenchmarkProblem("topo-3", "topology", "A convex polyhedron has 20 vertices and 30 edges. How many faces does it have?", "12"),
    # 10. Logic & Set Theory
    BenchmarkProblem("logic-1", "logic_and_set_theory", "How many subsets are in the power set of a set with 6 elements?", "64"),
    BenchmarkProblem("logic-2", "logic_and_set_theory", "In a class of 40 students, 25 study math, 20 study physics, and 10 study both. How many study neither?", "5"),
    BenchmarkProblem("logic-3", "logic_and_set_theory", "Find the intersection of {1, 2, 3, 4, 5} and {3, 4, 5, 6, 7}.", "{3, 4, 5}"),
    # 11. Differential Equations
    BenchmarkProblem("ode-1", "differential_equations", "A radioactive sample of 80 grams has a half-life of 5 years. How many grams remain after 15 years?", "10"),
    BenchmarkProblem("ode-2", "differential_equations", "A bacteria colony starts with 50 cells and doubles every 2 hours. How many cells after 8 hours?", "800"),
    BenchmarkProblem("ode-3", "differential_equations", "Solve dy/dx = 2*x with y(0) = 5 find y(4).", "21"),
    # 12. Probability & Statistics
    BenchmarkProblem("prob-1", "probability_and_statistics", "Find the mean of [10, 20, 30, 40, 50].", "30"),
    BenchmarkProblem("prob-2", "probability_and_statistics", "A fair coin is flipped 4 times. What is the probability of getting exactly 2 heads?", "3/8"),
    BenchmarkProblem("prob-3", "probability_and_statistics", "A bag holds 3 red marbles and 5 blue marbles. What is the probability of drawing a red marble?", "3/8"),
    # 13. Graph Theory
    BenchmarkProblem("graph-1", "graph_theory", "How many edges does a complete graph on 9 vertices have?", "36"),
    BenchmarkProblem("graph-2", "graph_theory", "A tree has 15 vertices. How many edges does it have?", "14"),
    BenchmarkProblem("graph-3", "graph_theory", "Find the shortest path from A to D in undirected graph with edges (A,B,2), (B,C,3), (A,C,10), (C,D,1).", "6"),
    # 14. Optimization
    BenchmarkProblem("opt-1", "optimization", "Find the minimum value of f(x) = x^2 - 6*x + 13.", "4"),
    BenchmarkProblem("opt-2", "optimization", "Find the maximum value of f(x) = -2*x^2 + 8*x + 1.", "9"),
    BenchmarkProblem("opt-3", "optimization", "A rectangle has perimeter 40. What is its maximum possible area?", "100"),
    # 15. Numerical Analysis
    BenchmarkProblem("num-1", "numerical_analysis", "Using Newton's method on f(x) = x^2 - 2 with x_0 = 2, compute 1 step.", "3/2"),
    BenchmarkProblem("num-2", "numerical_analysis", "Approximate the integral of x^2 from 0 to 2 using the trapezoidal rule with n = 2 subintervals.", "3"),
    BenchmarkProblem("num-3", "numerical_analysis", "The measured value is 49 and the exact value is 50. What is the percent error?", "2%"),
    # 16. Cryptography
    BenchmarkProblem("crypto-1", "cryptography", "Encrypt 'HELLO' using a Caesar cipher with shift 3.", "KHOOR"),
    BenchmarkProblem("crypto-2", "cryptography", "In RSA with p = 3, q = 11, e = 7, find the private key d.", "3"),
    BenchmarkProblem("crypto-3", "cryptography", "In Diffie-Hellman with p = 23, g = 5, a = 6, b = 15, find the shared secret.", "2"),
)


def _answers_equivalent(actual: str | None, expected: str) -> bool:
    if actual is None:
        return False
    a, b = actual.strip(), expected.strip()
    if a == b:
        return True
    try:
        return bool(sp.simplify(_safe_sympy(a) - _safe_sympy(b)) == 0)
    except Exception:
        return False


def evaluate_math16_suite(engine: MathWordProblemEngine) -> dict[str, Any]:
    """Evaluate ``engine`` across all 48 curated word problems spanning all 16 Math topics."""
    rows: list[dict[str, Any]] = []
    per_topic: dict[str, dict[str, int]] = {}
    correct = 0
    verified = 0

    for item in MATH16_BENCHMARK_SUITE:
        sol = engine.answer(item.prompt)
        ok = _answers_equivalent(sol.answer, item.expected)
        if ok:
            correct += 1
        if sol.verified and ok:
            verified += 1
        bucket = per_topic.setdefault(item.topic, {"total": 0, "correct": 0, "verified": 0})
        bucket["total"] += 1
        bucket["correct"] += int(ok)
        bucket["verified"] += int(sol.verified and ok)
        rows.append({
            "id": item.id,
            "topic": item.topic,
            "expected": item.expected,
            "actual": sol.answer,
            "correct": ok,
            "verified": sol.verified,
            "method": sol.method,
        })

    total = len(MATH16_BENCHMARK_SUITE)
    topics_with_hits = sum(1 for b in per_topic.values() if b["correct"] == b["total"])
    return {
        "total": total,
        "correct": correct,
        "verified_count": verified,
        "accuracy": correct / total if total else 0.0,
        "verified_accuracy": verified / total if total else 0.0,
        "topics_total": len(MATH_TOPICS),
        "topics_covered": topics_with_hits,
        "stem_topics_registered": len(STEM_TOPICS),
        "per_topic": per_topic,
        "rows": rows,
    }


__all__ = [
    "BenchmarkProblem",
    "MATH16_BENCHMARK_SUITE",
    "MATH_TOPICS",
    "MAX_QUESTION_CHARS",
    "MathSolution",
    "MathWordProblemEngine",
    "SCIENCE_TOPICS",
    "STEM_TOPICS",
    "TECH_TOPICS",
    "TextGenerationBackend",
    "TopicClassification",
    "classify_topic",
    "evaluate_math16_suite",
    "extract_boxed_answer",
    "solve_math_deterministic",
]
