# Changelog

## v1.1.0 — Package rename and dependency-range fix

**Breaking: the import package is now `var_spectral`, not `var`.**

- Renamed the PyPI distribution `var` → `var-spectral` and the import package
  `var` → `var_spectral`. The old names collided with an unrelated project of
  the same name on PyPI ([ibaris/VaR](https://github.com/ibaris/VaR), portfolio
  Value-at-Risk), which also installs a top-level `var/` package. Consequences
  of the collision: `pip install var` fetched the wrong project entirely, and
  in an environment holding both, `from var.detector import ...` resolved to
  whichever was installed last. Downstream `unitarity-labs` could not declare
  the dependency at all.
- Added `var_spectral.compat`, which registers an `import var` alias at runtime
  for pre-1.1 call sites. It is deliberately *not* shipped as a `var/`
  directory in the wheel — doing so would reintroduce the collision — and it
  declines to alias (with a warning) if a different `var` is already present.
- Relaxed `numpy==2.4.4`, `scipy==1.17.1`, `matplotlib==3.10.8`,
  `pyyaml==6.0.3` to ranges (`numpy>=1.24,<3`, `scipy>=1.10`,
  `matplotlib>=3.7`, `pyyaml>=6.0`), and the `dev` extra likewise. The exact
  pins forced pip to uninstall and reinstall numpy inside hosted notebooks,
  which breaks the preinstalled torch compiled against the image's numpy —
  this was the direct cause of the Colab install failures. `numpy==2.4.4` was
  also already behind the current release.
- 132/132 tests pass against numpy 2.4.6 / scipy 1.17.1 / matplotlib 3.11.1,
  i.e. versions the old pins would have rejected.

## v1.0.1 — Phase 1 checkpoint (stabilize)

- BUG-V1 verified fixed: `window=256` default, 132/132 `pytest` tests pass.
- Merkle chain verified: `python -m var_spectral.simulate --tamper` — chain valid
  `True` before tamper, `False` after.
- No code changes this phase; state confirmed stable and ready for
  unitarity-lab (Phase 2) to depend on.

Note: this repo's checkpoint is recorded here instead of as a pushed git
tag — this session's git proxy rejects tag-ref pushes (HTTP 403), so
`v1.0.1` is a checkpoint marker, not an actual git tag. Push
`git tag v1.0.1` from a local clone if a real tag is wanted.
