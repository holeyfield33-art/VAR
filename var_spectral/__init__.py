"""VAR – Verified Anomaly Recognition.

Rolling spectral invariants, PLL-style drift monitoring,
and hybrid anomaly scoring with Merkle-authenticated storage.

Naming
------
=================  ==================
GitHub repository  ``VAR``
PyPI distribution  ``var-spectral``
Python import      ``var_spectral``
=================  ==================

The distribution and import package were both named ``var`` before 1.1.0.
That collided with an unrelated project of the same name on PyPI, so
``pip install var`` fetched the wrong code. Legacy ``import var`` call sites
can be kept working with ``import var_spectral.compat`` — see
:mod:`var_spectral.compat`.
"""

__version__ = "1.1.0"

__all__ = ["__version__"]
