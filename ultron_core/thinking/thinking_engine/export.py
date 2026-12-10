"""
Export system for the thinking engine.

Provides result export in multiple formats (JSON, JSONL, CSV), trace
export, configuration export, and batch export with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import csv
import io
import json


@dataclass
class ExportConfig:
    """Configuration for export operations."""

    format: str = "json"  # json, jsonl, csv, text
    include_metadata: bool = True
    include_trace: bool = False
    max_results: Optional[int] = None
    compress: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "include_metadata": self.include_metadata,
            "include_trace": self.include_trace,
            "max_results": self.max_results,
            "compress": self.compress,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExportConfig":
        return cls(
            format=data.get("format", "json"),
            include_metadata=data.get("include_metadata", True),
            include_trace=data.get("include_trace", False),
            max_results=data.get("max_results"),
            compress=data.get("compress", False),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExportConfig):
            return NotImplemented
        return self.format == other.format

    def __hash__(self) -> int:
        return hash(self.format)

    def __str__(self) -> str:
        return f"ExportConfig(format={self.format})"


@dataclass
class ExportResult:
    """Result of an export operation."""

    export_id: str = ""
    format: str = "json"
    content: str = ""
    size_bytes: int = 0
    record_count: int = 0
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_id": self.export_id,
            "format": self.format,
            "content": self.content,
            "size_bytes": self.size_bytes,
            "record_count": self.record_count,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExportResult":
        return cls(
            export_id=data.get("export_id", ""),
            format=data.get("format", "json"),
            content=data.get("content", ""),
            size_bytes=data.get("size_bytes", 0),
            record_count=data.get("record_count", 0),
            created_at=data.get("created_at", ""),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExportResult):
            return NotImplemented
        return self.export_id == other.export_id

    def __hash__(self) -> int:
        return hash(self.export_id)

    def __str__(self) -> str:
        return f"ExportResult(format={self.format}, records={self.record_count}, size={self.size_bytes})"


def export_to_json(data: Any, indent: int = 2) -> str:
    """Export data to JSON format."""
    return json.dumps(data, indent=indent, default=str)


def export_to_jsonl(records: list[dict[str, Any]]) -> str:
    """Export records to JSONL format."""
    lines = [json.dumps(r, default=str) for r in records]
    return "\n".join(lines)


def export_to_csv(records: list[dict[str, Any]]) -> str:
    """Export records to CSV format."""
    if not records:
        return ""
    output = io.StringIO()
    fieldnames = sorted(records[0].keys())
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for record in records:
        writer.writerow(record)
    return output.getvalue()


def export_to_text(records: list[dict[str, Any]]) -> str:
    """Export records to plain text format."""
    lines: list[str] = []
    for i, record in enumerate(records):
        lines.append(f"--- Record {i} ---")
        for key, value in record.items():
            lines.append(f"  {key}: {value}")
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "ExportConfig",
    "ExportResult",
    "export_to_json",
    "export_to_jsonl",
    "export_to_csv",
    "export_to_text",
]