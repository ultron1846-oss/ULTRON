"""
Color engine for the thinking engine.

Provides color definitions, color formats, color conversions, color
palettes, and color configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class ColorDefinition:
    """A single color definition."""

    color_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    hex_value: str = "#000000"
    rgb: tuple[int, int, int] = (0, 0, 0)
    rgba: tuple[int, int, int, int] = (0, 0, 0, 255)
    hsl: tuple[float, float, float] = (0.0, 0.0, 0.0)
    hsv: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cmyk: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    format: str = "hex"  # hex, rgb, rgba, hsl, hsv, cmyk
    enabled: bool = True
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "color_id": self.color_id,
            "name": self.name,
            "hex_value": self.hex_value,
            "rgb": self.rgb,
            "rgba": self.rgba,
            "hsl": self.hsl,
            "hsv": self.hsv,
            "cmyk": self.cmyk,
            "format": self.format,
            "enabled": self.enabled,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColorDefinition":
        return cls(
            color_id=data.get("color_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            hex_value=data.get("hex_value", "#000000"),
            rgb=tuple(data.get("rgb", [0, 0, 0])),
            rgba=tuple(data.get("rgba", [0, 0, 0, 255])),
            hsl=tuple(data.get("hsl", [0.0, 0.0, 0.0])),
            hsv=tuple(data.get("hsv", [0.0, 0.0, 0.0])),
            cmyk=tuple(data.get("cmyk", [0.0, 0.0, 0.0, 0.0])),
            format=data.get("format", "hex"),
            enabled=data.get("enabled", True),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ColorDefinition):
            return NotImplemented
        return self.color_id == other.color_id

    def __hash__(self) -> int:
        return hash(self.color_id)

    def __str__(self) -> str:
        return f"ColorDefinition({self.name}, {self.hex_value})"


@dataclass
class ColorConversion:
    """A color conversion record."""

    conversion_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    color_id: str = ""
    source_format: str = ""
    target_format: str = ""
    source_value: Any = None
    target_value: Any = None
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversion_id": self.conversion_id,
            "color_id": self.color_id,
            "source_format": self.source_format,
            "target_format": self.target_format,
            "source_value": str(self.source_value) if self.source_value is not None else None,
            "target_value": str(self.target_value) if self.target_value is not None else None,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColorConversion":
        return cls(
            conversion_id=data.get("conversion_id", str(uuid.uuid4())[:16]),
            color_id=data.get("color_id", ""),
            source_format=data.get("source_format", ""),
            target_format=data.get("target_format", ""),
            source_value=data.get("source_value"),
            target_value=data.get("target_value"),
            timestamp=data.get("timestamp", ""),
            success=data.get("success", True),
            error=data.get("error"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ColorConversion):
            return NotImplemented
        return self.conversion_id == other.conversion_id

    def __hash__(self) -> int:
        return hash(self.conversion_id)

    def __str__(self) -> str:
        return f"ColorConversion({self.source_format}->{self.target_format}, success={self.success})"


@dataclass
class ColorPalette:
    """A palette of colors."""

    palette_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    description: Optional[str] = None
    colors: list[ColorDefinition] = field(default_factory=list)
    max_colors: int = 100
    enabled: bool = True

    def add_color(self, color: ColorDefinition) -> None:
        """Add a color to the palette."""
        if len(self.colors) < self.max_colors:
            self.colors.append(color)

    def remove_color(self, color_id: str) -> bool:
        """Remove a color by ID. Returns True if removed."""
        for i, c in enumerate(self.colors):
            if c.color_id == color_id:
                del self.colors[i]
                return True
        return False

    def get_color(self, color_id: str) -> Optional[ColorDefinition]:
        """Get a color by ID."""
        for c in self.colors:
            if c.color_id == color_id:
                return c
        return None

    def get_color_by_name(self, name: str) -> Optional[ColorDefinition]:
        """Get a color by name."""
        for c in self.colors:
            if c.name == name:
                return c
        return None

    def color_count(self) -> int:
        """Return the number of colors."""
        return len(self.colors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "palette_id": self.palette_id,
            "name": self.name,
            "description": self.description,
            "colors": [c.to_dict() for c in self.colors],
            "max_colors": self.max_colors,
            "enabled": self.enabled,
            "color_count": self.color_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColorPalette":
        return cls(
            palette_id=data.get("palette_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            description=data.get("description"),
            colors=[ColorDefinition.from_dict(c) for c in data.get("colors", [])],
            max_colors=data.get("max_colors", 100),
            enabled=data.get("enabled", True),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ColorPalette):
            return NotImplemented
        return self.palette_id == other.palette_id

    def __hash__(self) -> int:
        return hash(self.palette_id)

    def __str__(self) -> str:
        return f"ColorPalette({self.name}, colors={self.color_count()})"


@dataclass
class ColorManager:
    """A manager of colors and palettes."""

    manager_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    colors: dict[str, ColorDefinition] = field(default_factory=dict)
    palettes: dict[str, ColorPalette] = field(default_factory=dict)
    conversions: list[ColorConversion] = field(default_factory=list)

    def add_color(self, color: ColorDefinition) -> None:
        """Add a color to the manager."""
        self.colors[color.color_id] = color

    def add_palette(self, palette: ColorPalette) -> None:
        """Add a palette to the manager."""
        self.palettes[palette.palette_id] = palette

    def get_color(self, color_id: str) -> Optional[ColorDefinition]:
        """Get a color by ID."""
        return self.colors.get(color_id)

    def get_palette(self, palette_id: str) -> Optional[ColorPalette]:
        """Get a palette by ID."""
        return self.palettes.get(palette_id)

    def convert(self, color_id: str, target_format: str) -> Optional[Any]:
        """Convert a color to a target format."""
        color = self.colors.get(color_id)
        if color is None:
            return None
        source_format = color.format
        result: Any
        if target_format == "hex":
            result = color.hex_value
        elif target_format == "rgb":
            result = color.rgb
        elif target_format == "rgba":
            result = color.rgba
        elif target_format == "hsl":
            result = color.hsl
        elif target_format == "hsv":
            result = color.hsv
        elif target_format == "cmyk":
            result = color.cmyk
        else:
            return None
        conversion = ColorConversion(
            color_id=color_id,
            source_format=source_format,
            target_format=target_format,
            source_value=getattr(color, source_format, None),
            target_value=result,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.conversions.append(conversion)
        return result

    def color_count(self) -> int:
        """Return the number of colors."""
        return len(self.colors)

    def palette_count(self) -> int:
        """Return the number of palettes."""
        return len(self.palettes)

    def conversion_count(self) -> int:
        """Return the number of conversions."""
        return len(self.conversions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager_id": self.manager_id,
            "name": self.name,
            "colors": {cid: c.to_dict() for cid, c in self.colors.items()},
            "palettes": {pid: p.to_dict() for pid, p in self.palettes.items()},
            "conversions": [c.to_dict() for c in self.conversions],
            "color_count": self.color_count(),
            "palette_count": self.palette_count(),
            "conversion_count": self.conversion_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColorManager":
        return cls(
            manager_id=data.get("manager_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            colors={cid: ColorDefinition.from_dict(c) for cid, c in data.get("colors", {}).items()},
            palettes={pid: ColorPalette.from_dict(p) for pid, p in data.get("palettes", {}).items()},
            conversions=[ColorConversion.from_dict(c) for c in data.get("conversions", [])],
        )

    def clone(self) -> "ColorManager":
        return ColorManager.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ColorManager):
            return NotImplemented
        return self.manager_id == other.manager_id

    def __hash__(self) -> int:
        return hash(self.manager_id)

    def __str__(self) -> str:
        return f"ColorManager({self.name}, colors={self.color_count()}, palettes={self.palette_count()})"


@dataclass
class ColorConfig:
    """Color engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_colors: int = 1000
    max_palettes: int = 100
    default_format: str = "hex"

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_colors": self.max_colors,
            "max_palettes": self.max_palettes,
            "default_format": self.default_format,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColorConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_colors=data.get("max_colors", 1000),
            max_palettes=data.get("max_palettes", 100),
            default_format=data.get("default_format", "hex"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ColorConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ColorConfig({self.name}, max_colors={self.max_colors})"


__all__ = [
    "ColorDefinition",
    "ColorConversion",
    "ColorPalette",
    "ColorManager",
    "ColorConfig",
]