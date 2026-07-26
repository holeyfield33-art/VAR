"""var_spectral.compat — opt-in ``import var`` alias for pre-1.1 code.

Background
----------
This project used to be distributed as ``var`` and imported as ``var``. Both
names collide with an unrelated, older project on PyPI (``var`` — portfolio
Value-at-Risk, https://github.com/ibaris/VaR), which also installs a top-level
``var/`` package. In a shared environment whichever one is installed last wins,
so ``from var.detector import SpectralRuptureDetector`` could fail — or worse,
silently resolve against the wrong project.

As of 1.1.0 the distribution is ``var-spectral`` and the import package is
``var_spectral``.

Why the alias is opt-in
-----------------------
Shipping a top-level ``var/`` shim inside the wheel would reintroduce the very
collision this rename exists to remove. So the alias is not installed on disk;
it is registered into :data:`sys.modules` only when you explicitly ask for it::

    import var_spectral.compat  # registers the `var` alias
    from var.detector import SpectralRuptureDetector  # legacy path, now works

New code should import ``var_spectral`` directly and skip this module
entirely.
"""

from __future__ import annotations

import importlib
import sys
import warnings

#: Submodules aliased alongside the top-level package.
_SUBMODULES = (
    "detector",
    "hybrid_scorer",
    "pll_monitor",
    "simulate",
    "spectral",
)


def install_alias(*, override: bool = False) -> bool:
    """Register ``var`` (and its submodules) as aliases of ``var_spectral``.

    Parameters
    ----------
    override:
        If a *different* ``var`` package is already importable, the alias is
        skipped and a warning is issued, because clobbering it would break
        whatever depends on it. Pass ``True`` to alias anyway.

    Returns
    -------
    bool
        ``True`` if the alias was installed, ``False`` if it was skipped.
    """
    root = importlib.import_module("var_spectral")

    existing = sys.modules.get("var")
    if existing is not None and existing is not root and not override:
        warnings.warn(
            "A different 'var' package is already imported "
            f"({getattr(existing, '__file__', '<unknown>')}); not aliasing. "
            "Import 'var_spectral' directly, or pass override=True.",
            RuntimeWarning,
            stacklevel=2,
        )
        return False

    if existing is None and not override:
        try:
            spec = importlib.util.find_spec("var")
        except (ImportError, ValueError):
            spec = None
        if spec is not None:
            warnings.warn(
                "A different 'var' package is installed "
                f"({spec.origin}); not aliasing. Import 'var_spectral' "
                "directly, or pass override=True.",
                RuntimeWarning,
                stacklevel=2,
            )
            return False

    sys.modules["var"] = root
    for name in _SUBMODULES:
        sys.modules[f"var.{name}"] = importlib.import_module(
            f"var_spectral.{name}"
        )

    warnings.warn(
        "Importing this project as 'var' is deprecated and will stop working "
        "in 2.0.0; import 'var_spectral' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return True


install_alias()
