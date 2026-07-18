"""Calibrated healthy-baseline rupture detector on the spectral drift signal.

Motivation
----------
The PLL drift monitor (``pll_monitor.py``) projects the drift feature vector
onto a *phase angle* ``θ = atan2(a·f, b·f)``.  An angle is scale-invariant:
a coordinated magnitude spike in ``f`` (exactly what a covariance anomaly
produces) barely moves ``θ``, so the PLL state machine washes the anomaly
out.  In the end-to-end simulation this manifested as ``ruptures: 0`` on a
demonstrably-tampered stream — the PLL was decoration on top of the real
detector.

This module implements the detector that actually carries the signal: the
Wasserstein-2 spectral *drift* (``RollingW2SpectralMonitor.w2_drift``).  It
follows the same methodology as the README's measured benchmarks — establish
a healthy baseline, then flag departures from it — rather than an adaptive
rolling z-score, which re-baselines onto a sustained anomaly and erases it.

Why the ``warmup`` matters
--------------------------
The W2 drift is **only stationary once the sliding window is full**.  While
the ``RollingW2SpectralMonitor`` window is still filling, each appended
vector is a large fraction of the buffer, so consecutive spectra move a lot
and the drift is inflated (empirically ~3x the steady-state level at window
half-fill, decaying to ~1x once full).  Calibrating over that transient
learns an inflated median **and** an inflated spread, producing a threshold
that is far too high — which silently suppresses real, subtle anomalies at
steady state.

The detector therefore **skips the first ``warmup`` samples** before
collecting its baseline.  Callers should set ``warmup`` to at least the
spectral window size so calibration happens on the full-window regime;
``HybridAnomalyScorer`` does this automatically (``warmup = window``).

Method
------
1. **Warm up.**  Ignore the first ``warmup`` samples (window fill / drift
   transient).
2. **Calibrate.**  Collect the next ``calib_len`` samples and estimate a
   robust baseline: median and MAD (median absolute deviation).  Robust
   statistics stop a single glitch during calibration from inflating the
   threshold the way mean / σ would.
3. **Detect.**  A sample is *elevated* when
   ``w2 > median + rupture_sigma · (1.4826 · MAD)``.  A **rupture** fires
   once elevation has held for ``hysteresis`` consecutive samples; a
   **lock** fires when the signal returns below threshold and holds for
   ``hysteresis`` consecutive samples.

This requires ``warmup + calib_len`` samples of healthy operation before an
anomaly appears (the documented stationarity assumption made concrete).  If
the stream ends first the detector never leaves ``CALIBRATING``, emits no
events, and reports ``calibrated is False`` — a safe, silent no-op that a
caller can surface as a warning rather than a mis-calibrated threshold.
"""

from __future__ import annotations

import enum
import logging
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


class RuptureState(enum.Enum):
    CALIBRATING = "calibrating"
    CALM = "calm"
    RUPTURED = "ruptured"


@dataclass
class SpectralRuptureDetector:
    """Detect ruptures in a streaming scalar drift signal against a baseline.

    Parameters
    ----------
    warmup : int
        Leading samples excluded from calibration (the sliding window is
        still filling and the drift is a decaying transient).  Set this to
        at least the spectral window size.
    calib_len : int
        Number of post-warmup samples used to estimate the healthy baseline.
    rupture_sigma : float
        Threshold in robust-σ units (``1.4826 · MAD``) above the baseline
        median.
    hysteresis : int
        Consecutive samples a threshold crossing must hold before a
        rupture / lock event is committed.  Suppresses flapping.
    """

    warmup: int = 0
    calib_len: int = 100
    rupture_sigma: float = 6.0
    hysteresis: int = 3

    def __post_init__(self) -> None:
        if self.warmup < 0:
            raise ValueError("warmup must be >= 0")
        if self.calib_len < 2:
            raise ValueError("calib_len must be >= 2")
        if self.hysteresis < 1:
            raise ValueError("hysteresis must be >= 1")
        if self.rupture_sigma <= 0:
            raise ValueError("rupture_sigma must be > 0")

        self._calib_buf: deque[float] = deque()
        self.state: RuptureState = RuptureState.CALIBRATING
        self.threshold: Optional[float] = None
        self.baseline_median: Optional[float] = None
        self.baseline_scale: Optional[float] = None

        self._step: int = 0
        self._consec_above: int = 0
        self._consec_below: int = 0
        self.events: List[Tuple[int, str]] = []  # (step, "rupture"|"lock")

    # -------------------------------------------------------------------- #

    @property
    def calibrated(self) -> bool:
        """True once a finite baseline threshold has been established."""
        return (self.state is not RuptureState.CALIBRATING
                and self.threshold is not None
                and bool(np.isfinite(self.threshold)))

    @property
    def calib_end(self) -> int:
        """Step index at which calibration finalises."""
        return self.warmup + self.calib_len

    # -------------------------------------------------------------------- #

    def update(self, w2: float) -> Optional[str]:
        """Ingest one drift sample; return an event string or ``None``.

        Returns ``"rupture"`` or ``"lock"`` on the sample that commits a
        state transition, otherwise ``None``.
        """
        step = self._step
        self._step += 1

        if self.state is RuptureState.CALIBRATING:
            if step >= self.warmup:
                self._calib_buf.append(float(w2))
            if step + 1 >= self.calib_end:
                self._finalize_calibration()
            return None

        assert self.threshold is not None
        event: Optional[str] = None

        if w2 > self.threshold:
            self._consec_above += 1
            self._consec_below = 0
            if (self.state is RuptureState.CALM
                    and self._consec_above >= self.hysteresis):
                self.state = RuptureState.RUPTURED
                event = "rupture"
                self.events.append((step, event))
        else:
            self._consec_below += 1
            self._consec_above = 0
            if (self.state is RuptureState.RUPTURED
                    and self._consec_below >= self.hysteresis):
                self.state = RuptureState.CALM
                event = "lock"
                self.events.append((step, event))

        return event

    # -------------------------------------------------------------------- #

    def _finalize_calibration(self) -> None:
        arr = np.asarray(self._calib_buf, dtype=float)
        if arr.size < 2:
            # Not enough healthy samples to form a baseline: stay silent.
            log.warning("SpectralRuptureDetector: only %d calibration "
                        "sample(s); detector will not fire.", int(arr.size))
            self.baseline_median = float(arr.mean()) if arr.size else 0.0
            self.baseline_scale = 0.0
            self.threshold = float("inf")
        else:
            median = float(np.median(arr))
            mad = float(np.median(np.abs(arr - median)))
            scale = 1.4826 * mad
            if scale < 1e-12:
                # Degenerate MAD (near-constant baseline): fall back to std.
                scale = float(arr.std())
            self.baseline_median = median
            self.baseline_scale = scale
            if scale < 1e-12:
                # Perfectly constant baseline — never fire on equal values.
                self.threshold = float("inf")
            else:
                self.threshold = median + self.rupture_sigma * scale
        self.state = RuptureState.CALM

    # -------------------------------------------------------------------- #

    @property
    def n_ruptures(self) -> int:
        return sum(1 for _, kind in self.events if kind == "rupture")

    @property
    def n_locks(self) -> int:
        return sum(1 for _, kind in self.events if kind == "lock")
