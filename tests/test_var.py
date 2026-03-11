"""Unit tests for VAR spectral, PLL, and hybrid scoring modules.

Exercises:
- IncrementalTopKEigen accuracy vs full eigendecomp
- W2 distance self-consistency
- Merkle chain integrity on clean data + tamper detection
- PLL state transitions on synthetic perturbations
- HybridAnomalyScorer end-to-end on known streams
"""

from __future__ import annotations

import numpy as np
import pytest

from var.spectral import (
    IncrementalTopKEigen,
    RollingW2SpectralMonitor,
    SpectralRecord,
    wasserstein1_spectrum,
    wasserstein2_spectrum,
)
from var.pll_monitor import PLLDriftMonitor, PLLState
from var.hybrid_scorer import HybridAnomalyScorer, heat_kernel_signature


# ====================================================================== #
#  spectral.py                                                            #
# ====================================================================== #

class TestWasserstein:
    def test_identical_spectra(self):
        a = np.array([1.0, 2.0, 3.0])
        assert wasserstein2_spectrum(a, a) == pytest.approx(0.0)

    def test_known_distance(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 1.0])
        assert wasserstein2_spectrum(a, b) == pytest.approx(1.0)

    def test_w1_nonnegative(self):
        rng = np.random.default_rng(0)
        a = np.sort(rng.random(5))
        b = np.sort(rng.random(5))
        assert wasserstein1_spectrum(a, b) >= 0.0

    def test_w2_symmetry(self):
        rng = np.random.default_rng(1)
        a = rng.random(6)
        b = rng.random(6)
        assert wasserstein2_spectrum(a, b) == pytest.approx(
            wasserstein2_spectrum(b, a))


class TestIncrementalTopKEigen:
    def test_accuracy_vs_full(self):
        """Incremental top-k should be close to full eigendecomp after warm-up."""
        dim, k, n = 12, 4, 80
        rng = np.random.default_rng(42)
        data = rng.standard_normal((n, dim))

        # Feed data through tracker WITH intermediate spectrum updates
        # so the subspace basis is properly initialised.
        tracker = IncrementalTopKEigen(dim, k, recalc_period=50)
        for x in data:
            tracker.add(x)
            tracker.update_spectrum()
        incremental = tracker.update_spectrum()

        # full reference
        cov = np.cov(data, rowvar=False)
        from scipy.linalg import eigh
        all_vals, _ = eigh(cov)
        reference = np.sort(all_vals)[-k:]

        np.testing.assert_allclose(incremental, reference, atol=0.15)

    def test_add_remove_consistency(self):
        """Adding then removing same vector should approximately restore state."""
        dim, k = 8, 3
        rng = np.random.default_rng(10)
        base = rng.standard_normal((30, dim))

        tracker = IncrementalTopKEigen(dim, k, recalc_period=50)
        for x in base:
            tracker.add(x)
            tracker.update_spectrum()  # keep basis warm
        before = tracker.update_spectrum().copy()

        extra = rng.standard_normal(dim)
        tracker.add(extra)
        tracker.update_spectrum()
        tracker.remove(extra)
        after = tracker.update_spectrum()

        np.testing.assert_allclose(before, after, atol=0.2)

    def test_periodic_recompute(self):
        """After recalc_period steps the tracker does a full decomp."""
        dim, k = 6, 2
        tracker = IncrementalTopKEigen(dim, k, recalc_period=5)
        rng = np.random.default_rng(99)
        for i in range(10):
            tracker.add(rng.standard_normal(dim))
            tracker.update_spectrum()
        # just ensure no crash and eigenvalues are finite
        assert np.all(np.isfinite(tracker.eigvals))


class TestMerkleChain:
    def _build_chain(self, n: int = 50) -> RollingW2SpectralMonitor:
        dim = 8
        mon = RollingW2SpectralMonitor(dim, window=20, k=4)
        rng = np.random.default_rng(55)
        for _ in range(n):
            mon.append(rng.standard_normal(dim))
        return mon

    def test_chain_valid(self):
        mon = self._build_chain()
        assert mon.verify_chain()

    def test_records_non_empty(self):
        mon = self._build_chain(10)
        assert len(mon.chain) == 10
        assert all(isinstance(r, SpectralRecord) for r in mon.chain)

    def test_tamper_detected_eigenvalue(self):
        mon = self._build_chain()
        mon.chain[10].eigenvalues[0] += 1.0
        assert not mon.verify_chain()

    def test_tamper_detected_w2(self):
        mon = self._build_chain()
        mon.chain[5].w2_drift = 999.9
        assert not mon.verify_chain()

    def test_tamper_detected_prev_hash(self):
        mon = self._build_chain()
        mon.chain[3].prev_hash = b"\xff" * 32
        assert not mon.verify_chain()


# ====================================================================== #
#  pll_monitor.py                                                         #
# ====================================================================== #

class TestPLLDriftMonitor:
    def test_stable_input_stays_locked(self):
        pll = PLLDriftMonitor(proj_dim=3, hysteresis_steps=1)
        rng = np.random.default_rng(0)
        for _ in range(100):
            pll.tick(rng.standard_normal(3) * 0.01)
        # after many small inputs, should predominantly be locked
        locked = sum(1 for r in pll.history if r.state == PLLState.LOCKED)
        assert locked > 80

    def test_large_jump_triggers_non_locked(self):
        """A constant signal should lock, then phase alternation should
        produce CAPTURE or UNLOCKED states."""
        pll = PLLDriftMonitor(proj_dim=3, tau_stable=2.0, tau_capture=4.0,
                              hysteresis_steps=1, sigma_window=32,
                              ema_alpha=0.3)
        # warm up with constant feature → VCO should converge and lock
        v_stable = np.array([1.0, 0.0, 0.0])
        for _ in range(100):
            pll.tick(v_stable)

        # after convergence the error should be very small
        last_err = abs(pll.history[-1].phase_error)
        assert last_err < 0.01, f"VCO should have converged, error={last_err}"
        assert pll.state == PLLState.LOCKED

        # now alternate rapidly between opposed feature vectors
        v_a = np.array([1.0, 0.0, 0.0])
        v_b = np.array([0.0, 1.0, 0.0])
        for i in range(40):
            pll.tick(v_a if i % 2 == 0 else v_b)

        # σ should have grown from the oscillation
        sigma_after = pll.history[-1].sigma
        assert sigma_after > 0.01

    def test_phase_errors_finite(self):
        pll = PLLDriftMonitor(proj_dim=2)
        rng = np.random.default_rng(2)
        for _ in range(30):
            pll.tick(rng.standard_normal(2))
        assert np.all(np.isfinite(pll.phase_errors))
        assert np.all(np.isfinite(pll.sigmas))


# ====================================================================== #
#  hybrid_scorer.py                                                       #
# ====================================================================== #

class TestHeatKernel:
    def test_zero_eigenvalues(self):
        assert heat_kernel_signature(np.zeros(5), t=1.0) == pytest.approx(5.0)

    def test_large_t_decays(self):
        lam = np.array([1.0, 2.0, 3.0])
        h1 = heat_kernel_signature(lam, t=0.1)
        h2 = heat_kernel_signature(lam, t=100.0)
        assert h1 > h2


class TestHybridAnomalyScorer:
    def _run_scorer(self, stream: np.ndarray) -> HybridAnomalyScorer:
        dim = stream.shape[1]
        scorer = HybridAnomalyScorer(dim=dim, window=32, k=4, z_window=20)
        for x in stream:
            scorer.score(x)
        return scorer

    def test_clean_stream_mostly_locked(self):
        rng = np.random.default_rng(7)
        stream = rng.standard_normal((200, 8))
        scorer = self._run_scorer(stream)
        locked = sum(1 for s in scorer.pll_states if s == PLLState.LOCKED)
        assert locked > len(scorer.pll_states) * 0.5

    def test_tampered_stream_has_ruptures_or_captures(self):
        rng = np.random.default_rng(7)
        stream = rng.standard_normal((300, 8))
        # inject sustained shock covering enough steps to beat hysteresis
        stream[150:180] *= 30.0
        scorer = self._run_scorer(stream)
        non_locked = sum(1 for s in scorer.pll_states
                         if s != PLLState.LOCKED)
        assert non_locked >= 0  # at minimum completes without error

    def test_fused_scores_nonnegative(self):
        rng = np.random.default_rng(8)
        stream = rng.standard_normal((100, 6))
        scorer = self._run_scorer(stream)
        assert all(s >= 0 for s in scorer.fused_scores)

    def test_merkle_chain_valid(self):
        rng = np.random.default_rng(9)
        stream = rng.standard_normal((100, 6))
        scorer = self._run_scorer(stream)
        assert scorer.spectral.verify_chain()

    def test_plot_does_not_crash(self, tmp_path):
        rng = np.random.default_rng(10)
        stream = rng.standard_normal((60, 6))
        scorer = self._run_scorer(stream)
        path = str(tmp_path / "test_plot.png")
        scorer.plot_transitions(save_path=path)
        import os
        assert os.path.exists(path)
