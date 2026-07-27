"""The `var_spectral` public alias must expose the same modules as `var`.

unitarity-lab's `spectral` optional dependency imports `var_spectral.detector`;
if the alias drifts from `var`, that integration breaks silently — exactly the
kind of cross-repo packaging gap this test exists to catch.
"""

from __future__ import annotations

import importlib

import pytest

PUBLIC_MODULES = ["spectral", "detector", "pll_monitor", "hybrid_scorer", "simulate"]


@pytest.mark.parametrize("name", PUBLIC_MODULES)
def test_alias_is_same_module_object(name):
    canonical = importlib.import_module(f"var.{name}")
    aliased = importlib.import_module(f"var_spectral.{name}")
    assert aliased is canonical


def test_from_import_of_detector_works():
    from var_spectral.detector import SpectralRuptureDetector as Aliased
    from var.detector import SpectralRuptureDetector as Canonical

    assert Aliased is Canonical
