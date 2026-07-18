"""Unit tests for the calibrated spectral rupture detector.

Covers:
- Calibration lifecycle (CALIBRATING -> CALM) and short-stream no-op.
- Threshold computation from the healthy baseline.
- Rupture / lock event emission with hysteresis.
- Constructor validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from var.detector import RuptureState, SpectralRuptureDetector


# ====================================================================== #
#  Constructor validation                                                 #
# ====================================================================== #

class TestConstructorValidation:
    def test_calib_steps_must_exceed_skip(self):
        with pytest.raises(ValueError):
            SpectralRuptureDetector(calib_steps=10, calib_skip=10)

    def test_negative_skip_rejected(self):
        with pytest.raises(ValueError):
            SpectralRuptureDetector(calib_skip=-1)

    def test_hysteresis_must_be_positive(self):
        with pytest.raises(ValueError):
            SpectralRuptureDetector(hysteresis=0)

    def test_sigma_must_be_positive(self):
        with pytest.raises(ValueError):
            SpectralRuptureDetector(rupture_sigma=0.0)


# ====================================================================== #
#  Calibration lifecycle                                                  #
# ====================================================================== #

class TestCalibration:
    def test_stays_calibrating_until_calib_steps(self):
        det = SpectralRuptureDetector(calib_steps=20, calib_skip=2)
        for _ in range(19):
            det.update(1.0)
        assert det.state is RuptureState.CALIBRATING
        det.update(1.0)  # 20th sample completes calibration
        assert det.state is RuptureState.CALM

    def test_threshold_from_baseline(self):
        det = SpectralRuptureDetector(calib_steps=52, calib_skip=2,
                                      rupture_sigma=4.0)
        rng = np.random.default_rng(0)
        vals = rng.normal(5.0, 2.0, size=52)
        for v in vals:
            det.update(v)
        # baseline computed over samples [calib_skip, calib_steps)
        base = vals[2:52]
        assert det.threshold == pytest.approx(base.mean() + 4.0 * base.std(),
                                              rel=1e-9)

    def test_short_stream_is_silent_noop(self):
        """Stream shorter than calib_steps never fires and never crashes."""
        det = SpectralRuptureDetector(calib_steps=150)
        for _ in range(40):
            assert det.update(999.0) is None  # huge values, but uncalibrated
        assert det.state is RuptureState.CALIBRATING
        assert det.n_ruptures == 0


# ====================================================================== #
#  Detection behaviour                                                    #
# ====================================================================== #

class TestDetection:
    def _calibrated(self, sigma=6.0, hyst=3):
        det = SpectralRuptureDetector(calib_steps=50, calib_skip=5,
                                      rupture_sigma=sigma, hysteresis=hyst)
        # calibrate on a quiet baseline of ~1.0
        rng = np.random.default_rng(1)
        for _ in range(50):
            det.update(1.0 + rng.normal(0, 0.01))
        assert det.state is RuptureState.CALM
        return det

    def test_quiet_signal_no_ruptures(self):
        det = self._calibrated()
        rng = np.random.default_rng(2)
        for _ in range(200):
            det.update(1.0 + rng.normal(0, 0.01))
        assert det.n_ruptures == 0

    def test_sustained_spike_fires_once(self):
        det = self._calibrated(hyst=3)
        # sustained elevation well above threshold
        events = [det.update(100.0) for _ in range(10)]
        assert events.count("rupture") == 1
        assert det.state is RuptureState.RUPTURED
        # the rupture commits on the 3rd consecutive elevated sample
        assert events[2] == "rupture"

    def test_isolated_blip_below_hysteresis_ignored(self):
        det = self._calibrated(hyst=3)
        # two elevated samples then back to calm — below hysteresis of 3
        det.update(100.0)
        det.update(100.0)
        det.update(1.0)
        assert det.n_ruptures == 0
        assert det.state is RuptureState.CALM

    def test_rupture_then_lock(self):
        det = self._calibrated(hyst=3)
        for _ in range(5):
            det.update(100.0)      # rupture
        assert det.state is RuptureState.RUPTURED
        events = [det.update(1.0) for _ in range(5)]  # settle -> lock
        assert events.count("lock") == 1
        assert det.state is RuptureState.CALM
        assert det.n_ruptures == 1 and det.n_locks == 1
