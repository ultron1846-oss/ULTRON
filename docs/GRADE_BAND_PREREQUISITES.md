# Grade-band prerequisite graph

The grade-band generator registries contain **45 generator topics** across three batches:

- Grade 1–4: 10 topics
- Grade 5–8: 13 topics
- Grade 8–12: 22 topics

This prerequisite graph covers all 45 current generator catalog entries. It does **not** cover every possible topic in the broader school curriculum, because the current grade-band registries only enumerate generator topics.

## Namespaced IDs

Prerequisite keys use the registry's `catalog_id`, such as `g1_2:counting` and `g8_9:linear_equations`. Namespacing is required because the same topic label (for example, `linear_equations`) appears in more than one grade band.

The committed `grade_band_curriculum.json` is a deterministic combined view of the three source registries. Regenerate it with:

```bash
python tools/math_generators/build_grade_band_prerequisites.py
```

Validate the generated catalog and curated graph without changing files:

```bash
python tools/math_generators/build_grade_band_prerequisites.py --check
```

## API

`load_grade_band_prerequisites()` loads the committed catalog and validates exact coverage, known edge endpoints, duplicate/self edges, and acyclicity. `prerequisites_for(topic)` returns direct prerequisites; `is_prerequisite(parent, topic)` checks a direct edge; `prerequisite_closure(topic)` returns transitive prerequisites in topological order.

## Scope and limitations

The 45 edges are a curated starting sequence, not an official or universal course order. The graph does not mark any topic independently validated, benchmarked, or mastered. It is a curriculum-control aid only; no training, data generation, or model evaluation is performed.

The next Phase 7 gate is to curate frozen transfer/evaluation sets with semantic near-duplicate review, then add topic-specific answer equivalence and proof-checker metrics.
