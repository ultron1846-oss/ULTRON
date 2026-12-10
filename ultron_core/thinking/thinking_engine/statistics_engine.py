"""
Statistics engine for the thinking engine.

Provides statistics definitions, statistical measures, statistical
tests, distributions, and statistics configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid
import math


@dataclass
class StatisticsDefinition:
    """A single statistics definition."""

    stats_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    data: list[float] = field(default_factory=list)
    computed: bool = False
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stats_id": self.stats_id,
            "name": self.name,
            "data": self.data,
            "computed": self.computed,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StatisticsDefinition":
        return cls(
            stats_id=data.get("stats_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            data=data.get("data", []),
            computed=data.get("computed", False),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StatisticsDefinition):
            return NotImplemented
        return self.stats_id == other.stats_id

    def __hash__(self) -> int:
        return hash(self.stats_id)

    def __str__(self) -> str:
        return f"StatisticsDefinition({self.name}, n={len(self.data)})"


@dataclass
class DescriptiveStats:
    """Descriptive statistics for a dataset."""

    stats_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    count: int = 0
    mean: float = 0.0
    median: float = 0.0
    mode: Optional[float] = None
    variance: float = 0.0
    standard_deviation: float = 0.0
    min_value: float = 0.0
    max_value: float = 0.0
    range: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    computed_at: str = ""

    def compute(self, data: list[float]) -> None:
        """Compute descriptive statistics from data."""
        self.data = list(data)
        self.count = len(data)
        if self.count == 0:
            return
        self.mean = sum(data) / self.count
        sorted_data = sorted(data)
        mid = self.count // 2
        if self.count % 2 == 0:
            self.median = (sorted_data[mid - 1] + sorted_data[mid]) / 2.0
        else:
            self.median = sorted_data[mid]
        self.min_value = min(data)
        self.max_value = max(data)
        self.range = self.max_value - self.min_value
        if self.count > 1:
            variance = sum((x - self.mean) ** 2 for x in data) / (self.count - 1)
            self.variance = variance
            self.standard_deviation = variance ** 0.5
        self.computed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.computed = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "stats_id": self.stats_id,
            "name": self.name,
            "count": self.count,
            "mean": self.mean,
            "median": self.median,
            "mode": self.mode,
            "variance": self.variance,
            "standard_deviation": self.standard_deviation,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "range": self.range,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "computed_at": self.computed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DescriptiveStats":
        return cls(
            stats_id=data.get("stats_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            count=data.get("count", 0),
            mean=data.get("mean", 0.0),
            median=data.get("median", 0.0),
            mode=data.get("mode"),
            variance=data.get("variance", 0.0),
            standard_deviation=data.get("standard_deviation", 0.0),
            min_value=data.get("min_value", 0.0),
            max_value=data.get("max_value", 0.0),
            range=data.get("range", 0.0),
            skewness=data.get("skewness", 0.0),
            kurtosis=data.get("kurtosis", 0.0),
            computed_at=data.get("computed_at", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DescriptiveStats):
            return NotImplemented
        return self.stats_id == other.stats_id

    def __hash__(self) -> int:
        return hash(self.stats_id)

    def __str__(self) -> str:
        return f"DescriptiveStats({self.name}, n={self.count}, mean={self.mean:.3f}, sd={self.standard_deviation:.3f})"


@dataclass
class StatisticalTest:
    """A statistical test definition."""

    test_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    test_type: str = "t_test"  # t_test, chi_square, anova, correlation
    statistic: float = 0.0
    p_value: float = 1.0
    significant: bool = False
    alpha: float = 0.05
    enabled: bool = True

    def is_significant(self) -> bool:
        """Check if the test result is significant."""
        return self.p_value < self.alpha

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_id": self.test_id,
            "name": self.name,
            "test_type": self.test_type,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "significant": self.significant,
            "alpha": self.alpha,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StatisticalTest":
        return cls(
            test_id=data.get("test_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            test_type=data.get("test_type", "t_test"),
            statistic=data.get("statistic", 0.0),
            p_value=data.get("p_value", 1.0),
            significant=data.get("significant", False),
            alpha=data.get("alpha", 0.05),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StatisticalTest):
            return NotImplemented
        return self.test_id == other.test_id

    def __hash__(self) -> int:
        return hash(self.test_id)

    def __str__(self) -> str:
        return f"StatisticalTest({self.name}, type={self.test_type}, p={self.p_value:.4f})"


@dataclass
class Distribution:
    """A probability distribution definition."""

    distribution_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    distribution_type: str = "normal"  # normal, uniform, exponential, poisson, binomial
    parameters: dict[str, float] = field(default_factory=dict)
    enabled: bool = True

    def pdf(self, x: float) -> float:
        """Probability density function."""
        if self.distribution_type == "normal":
            mu = self.parameters.get("mu", 0.0)
            sigma = self.parameters.get("sigma", 1.0)
            return (1.0 / (sigma * (2 * math.pi) ** 0.5)) * math.exp(-0.5 * ((x - mu) / sigma) ** 2)
        elif self.distribution_type == "uniform":
            a = self.parameters.get("a", 0.0)
            b = self.parameters.get("b", 1.0)
            if a <= x <= b:
                return 1.0 / (b - a)
            return 0.0
        elif self.distribution_type == "exponential":
            lam = self.parameters.get("lambda", 1.0)
            if x >= 0:
                return lam * math.exp(-lam * x)
            return 0.0
        return 0.0

    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        if self.distribution_type == "normal":
            mu = self.parameters.get("mu", 0.0)
            sigma = self.parameters.get("sigma", 1.0)
            return 0.5 * (1 + math.erf((x - mu) / (sigma * (2 ** 0.5))))
        elif self.distribution_type == "uniform":
            a = self.parameters.get("a", 0.0)
            b = self.parameters.get("b", 1.0)
            if x < a:
                return 0.0
            if x > b:
                return 1.0
            return (x - a) / (b - a)
        elif self.distribution_type == "exponential":
            lam = self.parameters.get("lambda", 1.0)
            if x >= 0:
                return 1 - math.exp(-lam * x)
            return 0.0
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "distribution_id": self.distribution_id,
            "name": self.name,
            "distribution_type": self.distribution_type,
            "parameters": self.parameters,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Distribution":
        return cls(
            distribution_id=data.get("distribution_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            distribution_type=data.get("distribution_type", "normal"),
            parameters=data.get("parameters", {}),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Distribution):
            return NotImplemented
        return self.distribution_id == other.distribution_id

    def __hash__(self) -> int:
        return hash(self.distribution_id)

    def __str__(self) -> str:
        return f"Distribution({self.name}, type={self.distribution_type})"


@dataclass
class StatisticsManager:
    """A manager of statistics, tests, and distributions."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    stats_definitions: dict[str, StatisticsDefinition] = field(default_factory=dict)
    descriptive_stats: dict[str, DescriptiveStats] = field(default_factory=dict)
    tests: dict[str, StatisticalTest] = field(default_factory=dict)
    distributions: dict[str, Distribution] = field(default_factory=dict)

    def add_stats_definition(self, stats_def: StatisticsDefinition) -> None:
        """Add a statistics definition."""
        self.stats_definitions[stats_def.stats_id] = stats_def

    def add_descriptive_stats(self, desc_stats: DescriptiveStats) -> None:
        """Add descriptive statistics."""
        self.descriptive_stats[desc_stats.stats_id] = desc_stats

    def add_test(self, test: StatisticalTest) -> None:
        """Add a statistical test."""
        self.tests[test.test_id] = test

    def add_distribution(self, distribution: Distribution) -> None:
        """Add a distribution."""
        self.distributions[distribution.distribution_id] = distribution

    def get_stats_definition(self, stats_id: str) -> Optional[StatisticsDefinition]:
        """Get a statistics definition by ID."""
        return self.stats_definitions.get(stats_id)

    def get_descriptive_stats(self, stats_id: str) -> Optional[DescriptiveStats]:
        """Get descriptive statistics by ID."""
        return self.descriptive_stats.get(stats_id)

    def get_test(self, test_id: str) -> Optional[StatisticalTest]:
        """Get a statistical test by ID."""
        return self.tests.get(test_id)

    def get_distribution(self, distribution_id: str) -> Optional[Distribution]:
        """Get a distribution by ID."""
        return self.distributions.get(distribution_id)

    def compute_stats(self, stats_id: str, data: list[float]) -> Optional[DescriptiveStats]:
        """Compute descriptive statistics for a given definition."""
        stats_def = self.stats_definitions.get(stats_id)
        if stats_def is None:
            return None
        desc = DescriptiveStats(name=stats_def.name)
        desc.compute(data)
        self.descriptive_stats[desc.stats_id] = desc
        return desc

    def stats_count(self) -> int:
        """Return the number of statistics definitions."""
        return len(self.stats_definitions)

    def test_count(self) -> int:
        """Return the number of tests."""
        return len(self.tests)

    def distribution_count(self) -> int:
        """Return the number of distributions."""
        return len(self.distributions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "stats_definitions": {sid: s.to_dict() for sid, s in self.stats_definitions.items()},
            "descriptive_stats": {sid: s.to_dict() for sid, s in self.descriptive_stats.items()},
            "tests": {tid: t.to_dict() for tid, t in self.tests.items()},
            "distributions": {did: d.to_dict() for did, d in self.distributions.items()},
            "stats_count": self.stats_count(),
            "test_count": self.test_count(),
            "distribution_count": self.distribution_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StatisticsManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            stats_definitions={sid: StatisticsDefinition.from_dict(s) for sid, s in data.get("stats_definitions", {}).items()},
            descriptive_stats={sid: DescriptiveStats.from_dict(s) for sid, s in data.get("descriptive_stats", {}).items()},
            tests={tid: StatisticalTest.from_dict(t) for tid, t in data.get("tests", {}).items()},
            distributions={did: Distribution.from_dict(d) for did, d in data.get("distributions", {}).items()},
        )

    def clone(self) -> "StatisticsManager":
        return StatisticsManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StatisticsManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"StatisticsManager({self.name}, stats={self.stats_count()}, tests={self.test_count()})"


@dataclass
class StatisticsConfig:
    """Statistics engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_alpha: float = 0.05
    max_data_points: int = 1_000_000
    enable_caching: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_alpha": self.default_alpha,
            "max_data_points": self.max_data_points,
            "enable_caching": self.enable_caching,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StatisticsConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_alpha=data.get("default_alpha", 0.05),
            max_data_points=data.get("max_data_points", 1_000_000),
            enable_caching=data.get("enable_caching", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StatisticsConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"StatisticsConfig({self.name}, alpha={self.default_alpha})"


__all__ = [
    "StatisticsDefinition",
    "DescriptiveStats",
    "StatisticalTest",
    "Distribution",
    "StatisticsManager",
    "StatisticsConfig",
]