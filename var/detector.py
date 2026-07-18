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

Method
------
1. **Calibration.**  Collect the W2 drift over the first ``calib_steps``
   samples (skipping the first ``calib_skip`` warm-up samples where the
   sliding window is still filling).  Estimate ``μ`` and ``σ`` of the healthy
   baseline.  This encodes the documented stationarity assumption: the
   opening segment of the stream is assumed representative of normal
   operation.
2. **Detection.**  After calibration, a sample is *elevated* when
   ``w2 > μ + rupture_sigma · σ``.  A **rupture** event fires once elevation
   has held for ``hysteresis`` consecutive samples (suppressing isolated
   blips); a **lock** event fires when the signal returns below threshold
   and stays there for ``hysteresis`` consecutive samples.

If the stream is shorter than ``calib_steps`` the detector never leaves the
``CALIBRATING`` state and emits no events — a safe, silent no-op rather than
firing on an un-calibrated threshold.
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


class RuptureState(enum.Enum):
    CALIBRATING = "calibrating"
    CALM = "calm"
    RUPTURED = "ruptured"


@dataclass
class SpectralRuptureDetector:
    """Detect ruptures in a streaming scalar drift signal against a baseline.

    Parameters
    ----------
    calib_steps : int
        Number of initial samples used to establish the healthy baseline.
    calib_skip : int
        Leading warm-up samples excluded from calibration (the sliding
        window is still filling and drift is transient).  Must be
        ``< calib_steps``.
    rupture_sigma : float
        Threshold in units of baseline σ above the baseline mean.
    hysteresis : int
        Consecutive samples a threshold crossing must hold before a
        rupture / lock event is committed.  Suppresses flapping.
    """

    calib_steps: int = 150
    calib_skip: int = 10
    rupture_sigma: float = 6.0
    hysteresis: int = 3

    def __post_init__(self) -> None:
        if self.calib_skip < 0:
            raise ValueError("calib_skip must be >= 0")
        if self.calib_steps <= self.calib_skip:
            raise ValueError("calib_steps must be greater than calib_skip")
        if self.hysteresis < 1:
            raise ValueError("hysteresis must be >= 1")
        if self.rupture_sigma <= 0:
            raise ValueError("rupture_sigma must be > 0")

        self._calib_buf: deque[float] = deque()
        self.state: RuptureState = RuptureState.CALIBRATING
        self.threshold: Optional[float] = None
        self.baseline_mean: Optional[float] = None
        self.baseline_std: Optional[float] = None

        self._step: int = 0
        self._consec_above: int = 0
        self._consec_below: int = 0
        self.events: List[Tuple[int, str]] = []  # (step, "rupture"|"lock")

    # -------------------------------------------------------------------- #

    def update(self, w2: float) -> Optional[str]:
        """Ingest one drift sample; return an event string or ``None``.

        Returns ``"rupture"`` or ``"lock"`` on the sample that commits a
        state transition, otherwise ``None``.
        """
        step = self._step
        self._step += 1

        if self.state is RuptureState.CALIBRATING:
            if step >= self.calib_skip:
                self._calib_buf.append(float(w2))
            if step + 1 >= self.calib_steps:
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
        if len(self._calib_buf) < 2:
            # Not enough healthy samples to form a baseline: stay silent.
            self.baseline_mean = float(np.mean(self._calib_buf)) if self._calib_buf else 0.0
            self.baseline_std = 0.0
            self.threshold = float("inf")
        else:
            arr = np.asarray(self._calib_buf, dtype=float)
            self.baseline_mean = float(arr.mean())
            self.baseline_std = float(arr.std())
            self.threshold = self.baseline_mean + self.rupture_sigma * self.baseline_std
        self.state = RuptureState.CALM

    # -------------------------------------------------------------------- #

    @property
    def n_ruptures(self) -> int:
        return sum(1 for _, kind in self.events if kind == "rupture")

    @property
    def n_locks(self) -> int:
        return sum(1 for _, kind in self.events if kind == "lock")
