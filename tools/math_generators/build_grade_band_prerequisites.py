"""Build and validate the combined grade-band prerequisite curriculum catalog.

This script only reads committed generator registries and curated prerequisite
JSON. It does not generate math examples, datasets, or training data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.curriculum_prerequisites import validate_prerequisite_data  # noqa: E402

REGISTRY_PATHS = (
    "tools/math_generators/grade1_4/registry.json",
    "tools/math_generators/grade5_8/registry.json",
    "tools/math_generators/grade8_12/registry.json",
)
CURRICULUM_PATH = ROOT / "tools/math_generators/grade_band_curriculum.json"
PREREQUISITES_PATH = ROOT / "tools/math_generators/grade_band_prerequisites.json"
EXPECTED_TOPIC_COUNT = 45


def build_grade_band_curriculum() -> dict:
    """Render a namespaced curriculum view from the three committed registries."""
    rows: list[dict] = []
    for relative_path in REGISTRY_PATHS:
        path = ROOT / relative_path
        try:
            registry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"grade-band registry is missing or malformed: {relative_path}") from exc
        batch = registry.get("batch")
        topics = registry.get("topics")
        if not isinstance(batch, str) or not isinstance(topics, list):
            raise ValueError(f"grade-band registry schema is invalid: {relative_path}")
        for item in topics:
            if not isinstance(item, dict):
                raise ValueError(f"registry topic must be an object: {relative_path}")
            catalog_id = item.get("catalog_id")
            topic = item.get("topic")
            grade_band = item.get("grade_band")
            if not all(isinstance(value, str) and value for value in (catalog_id, topic, grade_band)):
                raise ValueError(f"registry topic identifiers are invalid: {relative_path}")
            rows.append(
                {
                    "topic": catalog_id,
                    "field": grade_band,
                    "catalog_id": catalog_id,
                    "catalog_topic": topic,
                    "grade_band": grade_band,
                    "batch": batch,
                    "includes_word_problems": item.get("includes_word_problems") is True,
                    "source_registry": relative_path,
                }
            )

    rows.sort(key=lambda item: item["topic"])
    ids = [item["topic"] for item in rows]
    if len(ids) != EXPECTED_TOPIC_COUNT:
        raise ValueError(
            f"expected {EXPECTED_TOPIC_COUNT} grade-band generator topics, found {len(ids)}; "
            "review the prerequisite map before changing coverage"
        )
    if len(set(ids)) != len(ids):
        raise ValueError("grade-band registries contain duplicate catalog IDs")
    return {
        "schema_version": 1,
        "source_registry_paths": list(REGISTRY_PATHS),
        "source_topic_count": len(rows),
        "coverage_fields": sorted({item["field"] for item in rows}),
        "topics": rows,
    }


def render_json(value: dict) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def validate_committed_prerequisites(curriculum: dict) -> None:
    try:
        prerequisites = json.loads(PREREQUISITES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("grade-band prerequisite map is missing or malformed") from exc
    mapping = validate_prerequisite_data(prerequisites, curriculum)
    if mapping.mapped_topic_count != EXPECTED_TOPIC_COUNT:
        raise ValueError("grade-band prerequisite map does not cover all expected topics")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed curriculum rendering and prerequisite graph",
    )
    args = parser.parse_args()
    try:
        expected = build_grade_band_curriculum()
        rendered = render_json(expected)
        if args.check:
            if not CURRICULUM_PATH.exists() or CURRICULUM_PATH.read_text(encoding="utf-8") != rendered:
                raise ValueError("grade_band_curriculum.json is stale; regenerate and commit it")
        else:
            CURRICULUM_PATH.write_text(rendered, encoding="utf-8")
        validate_committed_prerequisites(expected)
    except (OSError, ValueError, TypeError) as exc:
        print(f"grade-band prerequisite validation failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Validated {expected['source_topic_count']} namespaced grade-band topics; "
        "prerequisite graph is complete and acyclic."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
