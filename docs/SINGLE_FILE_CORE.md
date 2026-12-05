# The single-file core

`ultron_core_ai.py` at the repository root is the whole ULTRON core AI in one
importable file — 8,211 lines generated from 32 modules of `ultron_core/`:

| what | modules |
|---|---|
| the model | `model`, `config`, `routing`, `memory`, `predictive` |
| tokenisation and sampling | `math_tokenizer`, `sampling`, `decoding` |
| training | `training`, `schedule`, `precision`, `data_state`, `resource_monitor`, `resumable_sampler` |
| persistence | `checkpoint`, `compress/*` (artifact, low-rank, quantisation, experts, report, pipeline) |
| inference | `inference` |
| data layer the inference path reaches | `problem`, `data_generation`, `dataset_math_validation`, `dataset_split_manifest`, `verified_dataset`, `indexed_verified_dataset`, `exact_rational`, `dataset_resource_limits` |

## It is generated, never edited

```python
from ultron_core_ai import NeuroSparseModel, NeuroSparseConfig
```

Rebuild with `python tools/build_single_file_ai.py`; verify with `--check`, which
CI runs on every pull request. A hand-edited bundle would drift from the package
it claims to contain, so the file carries a header saying not to.

The package remains the source of truth. This artefact exists so the core can be
handed over as one file — a notebook cell, a single-file upload, an environment
that accepts exactly one artefact.

## What the builder has to get right

Concatenating files turns out to be mostly exception handling:

* **Order is derived, not declared.** The first attempt listed `config` before
  `math_tokenizer`, which `config` imports from, and the bundle died with
  `NameError` on import. The builder now topologically sorts the import graph and
  fails loudly on a cycle.
* **Intra-package imports vanish.** Both spellings occur in the tree
  (`from .config import X` and `from ultron_core.config import X`), and both are
  dropped, because after concatenation the names are already in one namespace.
  Every dropped name is checked against the set the bundle defines, so an import
  of a module that was left out fails the build instead of failing at runtime.
* **Aliases need rebinding.** `from .sampling import entropy as
  distribution_entropy` loses the alias with the import; a token-level rewrite
  redirects every use to the real name.
* **Nested imports are replaced, not deleted.** An import inside a function or a
  `try:` may share a suite with other statements, so deleting its line can leave
  a dangling `try:` — it becomes `pass` instead, with newlines preserved so
  tracebacks still line up.
* **Collisions are refused or renamed.** Two modules defining one *public* name
  aborts the build, because that is a decision for a human. A private name
  defined twice (`_fraction_text`) is renamed per module, with each consumer
  redirected to the copy it actually imported. Identifiers inside f-strings are
  handled too: in Python 3.11 they are single STRING tokens, invisible to a
  NAME-only pass.

## Proof that it is the same program

`tests/python/test_single_file_ai.py` holds the artefact to behaviour, not
appearance:

* the same `NeuroSparseConfig` produces the same `to_dict()` and parameter count;
* a bundle model loaded with a package model's `state_dict` produces **bit-identical
  logits** on the same input;
* sampling probabilities agree exactly at several temperatures;
* the tokenizer round-trips the same text to the same IDs and the same vocabulary JSON;
* the committed file matches a fresh build (`--check`), so it cannot silently drift;
* a deliberately wrong declared order still builds correctly, and a deliberate
  public collision aborts with the offending name.

## What it is not

It is not a smaller model, a faster one, or a trained one. It is the same code
with the module boundaries removed. Including it in a training notebook changes
nothing about what the model can do.
