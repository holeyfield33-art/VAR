"""Streaming PLL-style drift monitor with hashed phase projection.

Concept
-------
A hardware Phase-Locked Loop (PLL) tracks a reference signal by comparing
the *phase* of an incoming signal against a locally generated replica.
When the two diverge beyond a threshold the loop is "unlocked" and must
re-acquire.

We map this metaphor onto drift detection:

* **Phase** = a low-dimensional hash-projection of the rolling drift score
  vector, giving a scalar "phase angle" θ ∈ [0, 2π).
* **VCO (Voltage-Controlled Oscillator)** = an exponential moving average
  (EMA) of θ that represents the "expected" phase.
* **Phase error** = angular difference Δθ between observed and expected
  phase.
* **Loop filter** = rolling standard deviation of Δθ used to set adaptive
  thresholds.

States
------
The monitor has three states borrowed from PLL terminology:

* **LOCKED** – Δθ stays within τ_stable · σ(Δθ).  The system is stable.
* **CAPTURE** – Δθ exceeds τ_stable · σ but remains below τ_capture · σ.
  The system is drifting but may recover.
* **UNLOCKED** – Δθ exceeds τ_capture · σ.  Anomalous regime; requires
  attention or reset.

Hashed phase projection
-----------------------
Given a d-dimensional drift feature vector *f*, we compute:

    θ = atan2(a^T f,  b^T f)          (mod 2π)

where a, b are *fixed* random projections seeded deterministically so that
the projection is reproducible and tamper-evident (the seed is committed
into the Merkle chain of the spectral module).

Explicit feature vector (default 3-d)
--------------------------------------
The HybridAnomalyScorer feeds:

    f = [z(W2_drift),  z(Δh_short),  z(Δh_long)]

where z(·) is a rolling z-score.  This can be extended with additional
features (e.g., log(window_size), eigenvalue spread) without changing the
PLL internals.

Hysteresis & reset
------------------
To suppress noisy state flapping, a **hysteresis counter** is maintained:
the state only transitions after the new state condition holds for
``hysteresis_steps`` consecutive ticks (default 3).  On very large phase
jumps (Δθ > π), the VCO is reset to the observed phase to allow fast
re-acquisition, mirroring PLL cycle-slip recovery.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray


class PLLState(enum.Enum):
    LOCKED = "locked"
    CAPTURE = "capture"
    UNLOCKED = "unlocked"


@dataclass
class PLLReading:
    """One tick of the PLL drift monitor."""
    step: int
    phase_observed: float
    phase_expected: float
    phase_error: float
    sigma: float
    tau_stable_thresh: float
    tau_capture_thresh: float
    state: PLLState


class PLLDriftMonitor:
    """Streaming PLL-style drift monitor.

    Parameters
    ----------
    proj_dim : int
        Dimensionality of the drift feature fed into the monitor.
        Default feature vector: ``[z(W2_drift), z(Δh_short), z(Δh_long)]``.
    tau_stable : float
        Multiplier on σ for the locked→capture boundary (default 2.0).
    tau_capture : float
        Multiplier on σ for the capture→unlocked boundary (default 4.0).
    ema_alpha : float
        Smoothing factor for the VCO (expected phase EMA).
    sigma_window : int
        Rolling window length for σ(Δθ) estimation.
    hysteresis_steps : int
        Number of consecutive ticks a new state must hold before the
        transition is committed (default 3).  Suppresses flapping.
    seed : int
        Deterministic seed for hash projections.
    """

    def __init__(
        self,
        proj_dim: int,
        tau_stable: float = 2.0,
        tau_capture: float = 4.0,
        ema_alpha: float = 0.1,
        sigma_window: int = 64,
        hysteresis_steps: int = 3,
        seed: int = 42,
    ):
        self.tau_stable = tau_stable
        self.tau_capture = tau_capture
        self.ema_alpha = ema_alpha
        self.sigma_window = sigma_window
        self.hysteresis_steps = hysteresis_steps

        rng = np.random.default_rng(seed)
        self._proj_a: NDArray = rng.standard_normal(proj_dim)
        self._proj_b: NDArray = rng.standard_normal(proj_dim)

        self._phase_expected: float = 0.0
        self._error_buf: List[float] = []
        self._step: int = 0
        self.history: List[PLLReading] = []
        self.state: PLLState = PLLState.LOCKED

        # hysteresis bookkeeping
        self._pending_state: PLLState = PLLState.LOCKED
        self._pending_count: int = 0

    # -------------------------------------------------------------------- #

    def tick(self, drift_features: NDArray) -> PLLReading:
        """Ingest one drift-feature vector and return the PLL reading.

        Features are typically ``[z(W2), z(Δh_short), z(Δh_long)]`` but
        any dimensionality matching ``proj_dim`` is accepted.
        """
        theta = self._hash_phase(drift_features)
        error = self._angular_diff(theta, self._phase_expected)

        # cycle-slip reset: if phase jumps by more than π, snap VCO
        if abs(error) > np.pi * 0.95:
            self._phase_expected = theta
            error = 0.0
        else:
            # normal VCO tracking
            self._phase_expected += self.ema_alpha * error

        # rolling σ
        self._error_buf.append(error)
        if len(self._error_buf) > self.sigma_window:
            self._error_buf.pop(0)
        sigma = float(np.std(self._error_buf)) if len(self._error_buf) > 1 else 1e-6
        sigma = max(sigma, 1e-9)  # avoid zero division

        # adaptive thresholds
        t_stable = self.tau_stable * sigma
        t_capture = self.tau_capture * sigma

        # raw (instantaneous) state
        abs_err = abs(error)
        if abs_err <= t_stable:
            raw_state = PLLState.LOCKED
        elif abs_err <= t_capture:
            raw_state = PLLState.CAPTURE
        else:
            raw_state = PLLState.UNLOCKED

        # hysteresis: only commit transition after N consistent ticks
        if raw_state == self._pending_state:
            self._pending_count += 1
        else:
            self._pending_state = raw_state
            self._pending_count = 1

        if self._pending_count >= self.hysteresis_steps:
            self.state = self._pending_state

        reading = PLLReading(
            step=self._step,
            phase_observed=theta,
            phase_expected=self._phase_expected,
            phase_error=error,
            sigma=sigma,
            tau_stable_thresh=t_stable,
            tau_capture_thresh=t_capture,
            state=self.state,
        )
        self.history.append(reading)
        self._step += 1
        return reading

    # -------------------------------------------------------------------- #

    def _hash_phase(self, f: NDArray) -> float:
        """Deterministic phase projection θ ∈ (-π, π]."""
        return float(np.arctan2(self._proj_a @ f, self._proj_b @ f))

    @staticmethod
    def _angular_diff(a: float, b: float) -> float:
        """Signed angular difference wrapped to (-π, π]."""
        d = a - b
        return float((d + np.pi) % (2 * np.pi) - np.pi)

    # -------------------------------------------------------------------- #
    # convenience arrays

    @property
    def phase_errors(self) -> NDArray:
        return np.array([r.phase_error for r in self.history])

    @property
    def sigmas(self) -> NDArray:
        return np.array([r.sigma for r in self.history])

    @property
    def states(self) -> List[PLLState]:
        return [r.state for r in self.history]
