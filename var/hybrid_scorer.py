"""Hybrid anomaly scorer: heat-kernel drift + pole-based Wasserstein drift.

Components
----------
1. **Heat-kernel drift** – Given the eigenvalues λ_1 … λ_k of the
   windowed covariance, the heat-kernel signature at diffusion time *t* is

       h(t) = Σ_i  exp(-t λ_i)

   We keep *two* time-scales (short t_s and long t_l) and measure their
   rate of change as a drift signal.  Short-scale captures local spectral
   shifts; long-scale captures slow structural drift.

2. **Pole-based Wasserstein drift** – Treat eigenvalues as poles of a
   spectral transfer function.  The W2 distance between consecutive pole
   sets gives a geometry-aware anomaly signal.

3. **Fusion** – The three raw signals (short heat, long heat, W2 pole)
   are normalised to z-scores over a rolling window, then combined via an
   L2 norm to produce a single anomaly score.

Visualisation
-------------
The module exposes `plot_transitions()` which renders:
* Time series of individual drift components.
* Fused anomaly score with PLL state colour-coding (green = locked,
  yellow = capture, red = unlocked).
* Vertical markers for detected lock/rupture transitions.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from .spectral import RollingW2SpectralMonitor
from .pll_monitor import PLLDriftMonitor, PLLState
from .detector import SpectralRuptureDetector


# --------------------------------------------------------------------------- #
#  Heat-kernel signature helpers                                               #
# --------------------------------------------------------------------------- #

def heat_kernel_signature(eigenvalues: NDArray, t: float) -> float:
    """Σ exp(-t λ_i) for non-negative eigenvalues."""
    lam = np.clip(eigenvalues, 0, None)
    return float(np.sum(np.exp(-t * lam)))


# --------------------------------------------------------------------------- #
#  Hybrid anomaly scorer                                                       #
# --------------------------------------------------------------------------- #

class HybridAnomalyScorer:
    """Combine short/long heat-kernel drift with pole-based W2 drift.

    Parameters
    ----------
    dim : int
        Dimensionality of raw event vectors.
    window : int
        Spectral sliding-window size.
    k : int
        Number of top eigenvalues.
    t_short, t_long : float
        Diffusion times for the heat-kernel signature.
    tau_stable, tau_capture : float
        PLL adaptive threshold multipliers.
    z_window : int
        Window for z-score normalisation of drift components.
    rupture_sigma : float
        Threshold (in baseline σ) for the primary spectral rupture detector.
    rupture_hysteresis : int
        Consecutive elevated/settled samples required to commit a
        rupture / lock event.
    calib_len : int
        Number of post-warmup samples used to calibrate the healthy
        W2-drift baseline.
    warmup : int, optional
        Samples to skip before calibrating.  Defaults to ``window`` so the
        baseline is learned on the stationary, full-window drift regime
        rather than the inflated window-fill transient.  The stream must
        therefore stay healthy for at least ``warmup + calib_len`` samples
        before any anomaly (see ``var/detector.py``).

    Notes
    -----
    Ruptures and locks are driven by the calibrated **spectral** rupture
    detector on the W2 drift signal — the validated detector.  The PLL
    (``self.pll``) is retained as a *secondary, experimental* signal used
    only for state colouring in plots; its phase-angle projection is
    scale-invariant and does not reliably fire on magnitude anomalies
    (see ``var/detector.py``).
    """

    def __init__(
        self,
        dim: int,
        window: int = 128,
        k: int = 8,
        t_short: float = 0.1,
        t_long: float = 10.0,
        tau_stable: float = 2.0,
        tau_capture: float = 4.0,
        z_window: int = 64,
        rupture_sigma: float = 6.0,
        rupture_hysteresis: int = 3,
        calib_len: int = 100,
        warmup: Optional[int] = None,
    ):
        self.spectral = RollingW2SpectralMonitor(dim, window, k)
        # PLL takes 3-dim drift features: (Δh_short, Δh_long, w2)
        self.pll = PLLDriftMonitor(
            proj_dim=3,
            tau_stable=tau_stable,
            tau_capture=tau_capture,
        )
        # Primary detector: calibrated healthy-baseline on the W2 drift
        # signal.  Skip the window-fill transient (warmup defaults to the
        # spectral window) so the baseline reflects the stationary regime.
        self.rupture_detector = SpectralRuptureDetector(
            warmup=window if warmup is None else warmup,
            calib_len=calib_len,
            rupture_sigma=rupture_sigma,
            hysteresis=rupture_hysteresis,
        )
        self.t_short = t_short
        self.t_long = t_long
        self.z_window = z_window

        self._prev_h_short: Optional[float] = None
        self._prev_h_long: Optional[float] = None

        # rolling buffers for z-score
        self._buf_dh_short: List[float] = []
        self._buf_dh_long: List[float] = []
        self._buf_w2: List[float] = []

        # output accumulation
        self.dh_short_series: List[float] = []
        self.dh_long_series: List[float] = []
        self.w2_series: List[float] = []
        self.fused_scores: List[float] = []
        self.pll_states: List[PLLState] = []
        self.transitions: List[Tuple[int, str]] = []  # (step, "lock"|"rupture")

    # -------------------------------------------------------------------- #

    def score(self, x: NDArray) -> float:
        """Ingest one event vector and return fused anomaly score."""
        rec = self.spectral.append(x)

        # heat-kernel signatures
        h_short = heat_kernel_signature(rec.eigenvalues, self.t_short)
        h_long = heat_kernel_signature(rec.eigenvalues, self.t_long)

        # deltas
        dh_short = abs(h_short - self._prev_h_short) if self._prev_h_short is not None else 0.0
        dh_long = abs(h_long - self._prev_h_long) if self._prev_h_long is not None else 0.0
        self._prev_h_short = h_short
        self._prev_h_long = h_long

        w2 = rec.w2_drift

        # z-score normalisation
        self._buf_dh_short.append(dh_short)
        self._buf_dh_long.append(dh_long)
        self._buf_w2.append(w2)
        for buf in (self._buf_dh_short, self._buf_dh_long, self._buf_w2):
            if len(buf) > self.z_window:
                buf.pop(0)

        z_short = self._zscore(dh_short, self._buf_dh_short)
        z_long = self._zscore(dh_long, self._buf_dh_long)
        z_w2 = self._zscore(w2, self._buf_w2)

        fused = float(np.sqrt(z_short**2 + z_long**2 + z_w2**2))

        # PLL tick (secondary/experimental signal — used only for colouring)
        drift_feat = np.array([z_short, z_long, z_w2])
        reading = self.pll.tick(drift_feat)

        # Primary rupture detection: calibrated baseline on the raw W2 drift.
        step = len(self.fused_scores)
        event = self.rupture_detector.update(w2)
        if event is not None:
            self.transitions.append((step, event))

        # store
        self.dh_short_series.append(dh_short)
        self.dh_long_series.append(dh_long)
        self.w2_series.append(w2)
        self.fused_scores.append(fused)
        self.pll_states.append(reading.state)

        return fused

    # -------------------------------------------------------------------- #

    @staticmethod
    def _zscore(val: float, buf: List[float]) -> float:
        if len(buf) < 2:
            return 0.0
        mu = np.mean(buf)
        sd = np.std(buf)
        if sd < 1e-12:
            return 0.0
        return float((val - mu) / sd)

    # -------------------------------------------------------------------- #
    #  Plotting                                                             #
    # -------------------------------------------------------------------- #

    def plot_transitions(self, title: str = "Hybrid Anomaly Scorer",
                         save_path: Optional[str] = None):
        """Render multi-panel figure of drift components and PLL state."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        steps = np.arange(len(self.fused_scores))
        state_colors = {
            PLLState.LOCKED: "#2ecc71",
            PLLState.CAPTURE: "#f1c40f",
            PLLState.UNLOCKED: "#e74c3c",
        }

        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

        # panel 0 – short heat-kernel drift
        axes[0].plot(steps, self.dh_short_series, lw=0.8, color="steelblue")
        axes[0].set_ylabel("Δh_short")
        axes[0].set_title(title, fontsize=13)

        # panel 1 – long heat-kernel drift
        axes[1].plot(steps, self.dh_long_series, lw=0.8, color="darkorange")
        axes[1].set_ylabel("Δh_long")

        # panel 2 – W2 pole drift
        axes[2].plot(steps, self.w2_series, lw=0.8, color="purple")
        axes[2].set_ylabel("W2 drift")

        # panel 3 – fused anomaly with state colouring
        for i in range(len(steps)):
            c = state_colors[self.pll_states[i]]
            axes[3].bar(steps[i], self.fused_scores[i], width=1.0,
                        color=c, edgecolor="none")
        axes[3].set_ylabel("Fused score")
        axes[3].set_xlabel("Step")

        # transition markers
        for ax in axes:
            for t, kind in self.transitions:
                if kind == "rupture":
                    ax.axvline(t, color="red", ls="--", lw=0.7, alpha=0.7)
                else:
                    ax.axvline(t, color="green", ls=":", lw=0.7, alpha=0.7)

        legend_elems = [
            Patch(facecolor="#2ecc71", label="Locked"),
            Patch(facecolor="#f1c40f", label="Capture"),
            Patch(facecolor="#e74c3c", label="Unlocked"),
        ]
        axes[3].legend(handles=legend_elems, loc="upper right", fontsize=8)

        plt.tight_layout()
        if save_path:
            try:
                fig.savefig(save_path, dpi=150)
            except OSError as exc:
                import logging
                logging.getLogger(__name__).error(
                    "Failed to save figure: %s", exc)
        plt.close(fig)
        return fig
