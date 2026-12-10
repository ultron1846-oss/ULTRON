"""
Currency engine for the thinking engine.

Provides currency definitions, currency rates, currency conversions,
currency pairs, and currency configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class CurrencyDefinition:
    """A single currency definition."""

    currency_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    code: str = ""
    name: str = ""
    symbol: Optional[str] = None
    numeric_code: Optional[int] = None
    decimal_places: int = 2
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "currency_id": self.currency_id,
            "code": self.code,
            "name": self.name,
            "symbol": self.symbol,
            "numeric_code": self.numeric_code,
            "decimal_places": self.decimal_places,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurrencyDefinition":
        return cls(
            currency_id=data.get("currency_id", str(uuid.uuid4())[:16]),
            code=data.get("code", ""),
            name=data.get("name", ""),
            symbol=data.get("symbol"),
            numeric_code=data.get("numeric_code"),
            decimal_places=data.get("decimal_places", 2),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CurrencyDefinition):
            return NotImplemented
        return self.currency_id == other.currency_id

    def __hash__(self) -> int:
        return hash(self.currency_id)

    def __str__(self) -> str:
        return f"CurrencyDefinition({self.code}, {self.name}, symbol={self.symbol})"


@dataclass
class CurrencyRate:
    """A currency exchange rate."""

    rate_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    from_currency: str = ""
    to_currency: str = ""
    rate: float = 1.0
    timestamp: str = ""
    source: str = ""
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "rate_id": self.rate_id,
            "from_currency": self.from_currency,
            "to_currency": self.to_currency,
            "rate": self.rate,
            "timestamp": self.timestamp,
            "source": self.source,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurrencyRate":
        return cls(
            rate_id=data.get("rate_id", str(uuid.uuid4())[:16]),
            from_currency=data.get("from_currency", ""),
            to_currency=data.get("to_currency", ""),
            rate=data.get("rate", 1.0),
            timestamp=data.get("timestamp", ""),
            source=data.get("source", ""),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CurrencyRate):
            return NotImplemented
        return self.rate_id == other.rate_id

    def __hash__(self) -> int:
        return hash(self.rate_id)

    def __str__(self) -> str:
        return f"CurrencyRate({self.from_currency}->{self.to_currency}={self.rate})"


@dataclass
class CurrencyPair:
    """A currency pair definition."""

    pair_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    base_currency: str = ""
    quote_currency: str = ""
    pair_name: str = ""
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "base_currency": self.base_currency,
            "quote_currency": self.quote_currency,
            "pair_name": self.pair_name,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurrencyPair":
        return cls(
            pair_id=data.get("pair_id", str(uuid.uuid4())[:16]),
            base_currency=data.get("base_currency", ""),
            quote_currency=data.get("quote_currency", ""),
            pair_name=data.get("pair_name", ""),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CurrencyPair):
            return NotImplemented
        return self.pair_id == other.pair_id

    def __hash__(self) -> int:
        return hash(self.pair_id)

    def __str__(self) -> str:
        return f"CurrencyPair({self.base_currency}/{self.quote_currency})"


@dataclass
class CurrencyConversion:
    """A currency conversion record."""

    conversion_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    from_currency: str = ""
    to_currency: str = ""
    amount: float = 0.0
    rate: float = 1.0
    result: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversion_id": self.conversion_id,
            "from_currency": self.from_currency,
            "to_currency": self.to_currency,
            "amount": self.amount,
            "rate": self.rate,
            "result": self.result,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurrencyConversion":
        return cls(
            conversion_id=data.get("conversion_id", str(uuid.uuid4())[:16]),
            from_currency=data.get("from_currency", ""),
            to_currency=data.get("to_currency", ""),
            amount=data.get("amount", 0.0),
            rate=data.get("rate", 1.0),
            result=data.get("result", 0.0),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CurrencyConversion):
            return NotImplemented
        return self.conversion_id == other.conversion_id

    def __hash__(self) -> int:
        return hash(self.conversion_id)

    def __str__(self) -> str:
        return f"CurrencyConversion({self.amount} {self.from_currency}->{self.result} {self.to_currency})"


@dataclass
class CurrencyManager:
    """A manager of currencies and rates."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    currencies: dict[str, CurrencyDefinition] = field(default_factory=dict)
    rates: dict[str, CurrencyRate] = field(default_factory=dict)
    pairs: dict[str, CurrencyPair] = field(default_factory=dict)
    conversions: list[CurrencyConversion] = field(default_factory=list)

    def add_currency(self, currency: CurrencyDefinition) -> None:
        """Add a currency to the manager."""
        self.currencies[currency.currency_id] = currency

    def add_rate(self, rate: CurrencyRate) -> None:
        """Add a rate to the manager."""
        self.rates[rate.rate_id] = rate

    def add_pair(self, pair: CurrencyPair) -> None:
        """Add a pair to the manager."""
        self.pairs[pair.pair_id] = pair

    def get_currency(self, currency_id: str) -> Optional[CurrencyDefinition]:
        """Get a currency by ID."""
        return self.currencies.get(currency_id)

    def get_currency_by_code(self, code: str) -> Optional[CurrencyDefinition]:
        """Get a currency by code."""
        for c in self.currencies.values():
            if c.code == code:
                return c
        return None

    def get_rate(self, rate_id: str) -> Optional[CurrencyRate]:
        """Get a rate by ID."""
        return self.rates.get(rate_id)

    def convert(self, from_code: str, to_code: str, amount: float) -> Optional[float]:
        """Convert an amount from one currency to another."""
        from_curr = self.get_currency_by_code(from_code)
        to_curr = self.get_currency_by_code(to_code)
        if from_curr is None or to_curr is None:
            return None
        # Find rate
        rate = 1.0
        for r in self.rates.values():
            if r.from_currency == from_code and r.to_currency == to_code:
                rate = r.rate
                break
        result = amount * rate
        conversion = CurrencyConversion(
            from_currency=from_code,
            to_currency=to_code,
            amount=amount,
            rate=rate,
            result=result,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.conversions.append(conversion)
        return result

    def currency_count(self) -> int:
        """Return the number of currencies."""
        return len(self.currencies)

    def rate_count(self) -> int:
        """Return the number of rates."""
        return len(self.rates)

    def pair_count(self) -> int:
        """Return the number of pairs."""
        return len(self.pairs)

    def conversion_count(self) -> int:
        """Return the number of conversions."""
        return len(self.conversions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "currencies": {cid: c.to_dict() for cid, c in self.currencies.items()},
            "rates": {rid: r.to_dict() for rid, r in self.rates.items()},
            "pairs": {pid: p.to_dict() for pid, p in self.pairs.items()},
            "conversions": [c.to_dict() for c in self.conversions],
            "currency_count": self.currency_count(),
            "rate_count": self.rate_count(),
            "pair_count": self.pair_count(),
            "conversion_count": self.conversion_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurrencyManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            currencies={cid: CurrencyDefinition.from_dict(c) for cid, c in data.get("currencies", {}).items()},
            rates={rid: CurrencyRate.from_dict(r) for rid, r in data.get("rates", {}).items()},
            pairs={pid: CurrencyPair.from_dict(p) for pid, p in data.get("pairs", {}).items()},
            conversions=[CurrencyConversion.from_dict(c) for c in data.get("conversions", [])],
        )

    def clone(self) -> "CurrencyManager":
        return CurrencyManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CurrencyManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"CurrencyManager({self.name}, currencies={self.currency_count()}, rates={self.rate_count()})"


@dataclass
class CurrencyConfig:
    """Currency engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    default_currency: str = "USD"
    max_currencies: int = 200
    auto_update_rates: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "default_currency": self.default_currency,
            "max_currencies": self.max_currencies,
            "auto_update_rates": self.auto_update_rates,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurrencyConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            default_currency=data.get("default_currency", "USD"),
            max_currencies=data.get("max_currencies", 200),
            auto_update_rates=data.get("auto_update_rates", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CurrencyConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"CurrencyConfig({self.name}, default={self.default_currency})"


__all__ = [
    "CurrencyDefinition",
    "CurrencyRate",
    "CurrencyPair",
    "CurrencyConversion",
    "CurrencyManager",
    "CurrencyConfig",
]