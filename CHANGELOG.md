# Changelog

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
