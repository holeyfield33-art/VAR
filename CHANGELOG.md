# Changelog

## v1.1.0 — `var_spectral` public import alias

- Distribution renamed to **`var-spectral`** (plain `var` on PyPI is an
  unrelated Value-at-Risk project). Added a `var_spectral` package that
  re-exports every public module of `var`, so downstream consumers —
  specifically unitarity-lab's `spectral` extra, which does
  `from var_spectral.detector import SpectralRuptureDetector` — resolve
  cleanly. Before this, that cross-repo import could never succeed.
- Both `import var` and `import var_spectral` work and refer to the same
  code (`var_spectral.detector is var.detector`). The CLI entry point and
  `python var/simulate.py` are unchanged.
- New `tests/test_var_spectral_alias.py` locks the alias to `var` (138/138
  `pytest` tests pass, was 132).

## v1.0.1 — Phase 1 checkpoint (stabilize)

- BUG-V1 verified fixed: `window=256` default, 132/132 `pytest` tests pass.
- Merkle chain verified: `python var/simulate.py --tamper` — chain valid
  `True` before tamper, `False` after.
- No code changes this phase; state confirmed stable and ready for
  unitarity-lab (Phase 2) to depend on.

Note: this repo's checkpoint is recorded here instead of as a pushed git
tag — this session's git proxy rejects tag-ref pushes (HTTP 403), so
`v1.0.1` is a checkpoint marker, not an actual git tag. Push
`git tag v1.0.1` from a local clone if a real tag is wanted.
