"""Unit tests for the calibrated spectral rupture detector.

Covers:
- Constructor validation.
- Warmup + calibration lifecycle (CALIBRATING -> CALM), short-stream no-op.
- Robust (median + MAD) threshold computation, incl. warmup exclusion.
- Rupture / lock event emission with hysteresis.
"""

from __future__ import annotations

import numpy as np
import pytest

from var_spectral.detector import RuptureState, SpectralRuptureDetector


# ====================================================================== #
#  Constructor validation                                                 #
# ====================================================================== #

class TestConstructorValidation:
    def test_negative_warmup_rejected(self):
        with pytest.raises(ValueError):
            SpectralRuptureDetector(warmup=-1)

    def test_calib_len_too_small_rejected(self):
        with pytest.raises(ValueError):
            SpectralRuptureDetector(calib_len=1)

    def test_hysteresis_must_be_positive(self):
        with pytest.raises(ValueError):
            SpectralRuptureDetector(hysteresis=0)

    def test_sigma_must_be_positive(self):
        with pytest.raises(ValueError):
            SpectralRuptureDetector(rupture_sigma=0.0)


# ====================================================================== #
#  Warmup + calibration lifecycle                                         #
# ====================================================================== #

class TestCalibration:
    def test_stays_calibrating_until_calib_end(self):
        det = SpectralRuptureDetector(warmup=5, calib_len=15)  # calib_end=20
        rng = np.random.default_rng(0)
        vals = 1.0 + rng.normal(0, 0.05, size=20)  # non-constant baseline
        for v in vals[:19]:
            det.update(v)
        assert det.state is RuptureState.CALIBRATING
        assert not det.calibrated
        det.update(vals[19])  # 20th sample completes calibration
        assert det.state is RuptureState.CALM
        assert det.calibrated

    def test_warmup_samples_excluded_from_baseline(self):
        """Values seen during warmup must not influence the threshold."""
        det = SpectralRuptureDetector(warmup=10, calib_len=50, rupture_sigma=6.0)
        # huge values during warmup — should be ignored
        for _ in range(10):
            det.update(1000.0)
        # calm, near-constant baseline afterwards
        rng = np.random.default_rng(0)
        for _ in range(50):
            det.update(2.0 + rng.normal(0, 0.001))
        assert det.calibrated
        assert det.baseline_median == pytest.approx(2.0, abs=0.05)
        # threshold reflects the quiet baseline, not the 1000.0 warmup spikes
        assert det.threshold < 10.0

    def test_robust_threshold_uses_median_and_mad(self):
        det = SpectralRuptureDetector(warmup=0, calib_len=100, rupture_sigma=4.0)
        rng = np.random.default_rng(1)
        vals = rng.normal(5.0, 2.0, size=100)
        for v in vals:
            det.update(v)
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        expected = med + 4.0 * 1.4826 * mad
        assert det.threshold == pytest.approx(expected, rel=1e-9)

    def test_short_stream_is_silent_noop(self):
        """Stream shorter than warmup+calib_len never fires and never crashes."""
        det = SpectralRuptureDetector(warmup=100, calib_len=100)  # needs 200
        for _ in range(40):
            assert det.update(999.0) is None
        assert det.state is RuptureState.CALIBRATING
        assert not det.calibrated
        assert det.n_ruptures == 0

    def test_constant_baseline_never_fires(self):
        """A perfectly constant baseline yields an infinite threshold."""
        det = SpectralRuptureDetector(warmup=0, calib_len=20)
        for _ in range(20):
            det.update(3.0)
        assert det.calibrated is False  # inf threshold -> not usefully calibrated
        assert det.threshold == float("inf")
        for _ in range(20):
            assert det.update(3.0) is None
        assert det.n_ruptures == 0


# ====================================================================== #
#  Detection behaviour                                                    #
# ====================================================================== #

class TestDetection:
    def _calibrated(self, sigma=6.0, hyst=3):
        det = SpectralRuptureDetector(warmup=5, calib_len=50,
                                      rupture_sigma=sigma, hysteresis=hyst)
        rng = np.random.default_rng(1)
        for _ in range(5):          # warmup
            det.update(1.0)
        for _ in range(50):         # calibrate on quiet ~1.0 baseline
            det.update(1.0 + rng.normal(0, 0.01))
        assert det.calibrated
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
        events = [det.update(100.0) for _ in range(10)]
        assert events.count("rupture") == 1
        assert det.state is RuptureState.RUPTURED
        assert events[2] == "rupture"  # commits on 3rd consecutive elevated

    def test_isolated_blip_below_hysteresis_ignored(self):
        det = self._calibrated(hyst=3)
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
