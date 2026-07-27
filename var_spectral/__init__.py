"""``var_spectral`` — the public import name for VAR (Verified Anomaly Recognition).

VAR is distributed on PyPI as ``var-spectral`` because the plain ``var`` name is
already taken by an unrelated project. The original import package is ``var``;
this package re-exports its modules under the ``var_spectral`` name so downstream
consumers (e.g. unitarity-lab's ``spectral`` optional dependency, which does
``from var_spectral.detector import SpectralRuptureDetector``) resolve cleanly.

Both ``import var`` and ``import var_spectral`` work and refer to the same code —
``var_spectral.detector is var.detector``.
"""

from __future__ import annotations

import importlib
import sys

# Every public submodule VAR exposes. Registered in sys.modules under the
# var_spectral namespace so `import var_spectral.detector` (and `from
# var_spectral.detector import X`) resolve to the identical module object.
_PUBLIC_MODULES = (
    "spectral",
    "detector",
    "pll_monitor",
    "hybrid_scorer",
    "simulate",
)

for _name in _PUBLIC_MODULES:
    _mod = importlib.import_module(f"var.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _mod
    globals()[_name] = _mod

__all__ = list(_PUBLIC_MODULES)

del importlib, sys, _name, _mod
