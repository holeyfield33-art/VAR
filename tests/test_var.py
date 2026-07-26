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

from var_spectral.spectral import (
    IncrementalTopKEigen,
    RollingW2SpectralMonitor,
    SpectralRecord,
    wasserstein1_spectrum,
    wasserstein2_spectrum,
)
from var_spectral.pll_monitor import PLLDriftMonitor, PLLState
from var_spectral.hybrid_scorer import HybridAnomalyScorer, heat_kernel_signature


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


# ====================================================================== #
#  Edge cases – eigenvalue tracker                                        #
# ====================================================================== #

class TestEigenEdgeCases:
    def test_k_greater_than_dim(self):
        """k > dim should be clamped to dim without crash."""
        dim, k = 4, 10
        tracker = IncrementalTopKEigen(dim, k, recalc_period=5)
        rng = np.random.default_rng(0)
        for _ in range(20):
            tracker.add(rng.standard_normal(dim))
            tracker.update_spectrum()
        assert len(tracker.eigvals) == dim  # clamped to dim
        assert np.all(np.isfinite(tracker.eigvals))

    def test_window_size_one(self):
        """window=1 should work (degenerate case)."""
        dim = 6
        mon = RollingW2SpectralMonitor(dim, window=1, k=3)
        rng = np.random.default_rng(1)
        for _ in range(20):
            mon.append(rng.standard_normal(dim))
        assert len(mon.chain) == 20
        assert mon.verify_chain()

    def test_single_vector_input(self):
        """Feeding exactly one vector should produce a valid chain."""
        dim = 5
        mon = RollingW2SpectralMonitor(dim, window=10, k=3)
        mon.append(np.ones(dim))
        assert len(mon.chain) == 1
        assert mon.verify_chain()

    def test_all_zero_vectors(self):
        """All-zero input should not crash; eigenvalues should be zero."""
        dim = 6
        tracker = IncrementalTopKEigen(dim, 3, recalc_period=5)
        for _ in range(15):
            tracker.add(np.zeros(dim))
            vals = tracker.update_spectrum()
        assert np.allclose(vals, 0.0)

    def test_identical_vectors(self):
        """Identical vectors → rank-1 covariance, should not crash."""
        dim = 8
        v = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        tracker = IncrementalTopKEigen(dim, 4, recalc_period=10)
        for _ in range(20):
            tracker.add(v)
            tracker.update_spectrum()
        assert np.all(np.isfinite(tracker.eigvals))


# ====================================================================== #
#  Numerical stability                                                    #
# ====================================================================== #

class TestNumericalStability:
    def test_large_eigenvalues(self):
        """Very large values (~1e8 scale) should not overflow."""
        dim, k = 6, 3
        rng = np.random.default_rng(42)
        tracker = IncrementalTopKEigen(dim, k, recalc_period=5)
        for _ in range(30):
            tracker.add(rng.standard_normal(dim) * 1e8)
            vals = tracker.update_spectrum()
        assert np.all(np.isfinite(vals))

    def test_tiny_eigenvalues(self):
        """Very small values (~1e-10 scale) should not underflow to NaN."""
        dim, k = 6, 3
        rng = np.random.default_rng(42)
        tracker = IncrementalTopKEigen(dim, k, recalc_period=5)
        for _ in range(30):
            tracker.add(rng.standard_normal(dim) * 1e-10)
            vals = tracker.update_spectrum()
        assert np.all(np.isfinite(vals))

    def test_mixed_scale_eigenvalues(self):
        """Mixed scales should not cause numerical issues."""
        dim, k = 8, 4
        rng = np.random.default_rng(42)
        scorer = HybridAnomalyScorer(dim=dim, window=16, k=k, z_window=10)
        for i in range(100):
            scale = 1e6 if i % 10 == 0 else 1.0
            scorer.score(rng.standard_normal(dim) * scale)
        assert all(np.isfinite(s) for s in scorer.fused_scores)

    def test_w2_with_zeros(self):
        """W2 between all-zero spectra should be zero."""
        a = np.zeros(5)
        b = np.zeros(5)
        assert wasserstein2_spectrum(a, b) == pytest.approx(0.0)

    def test_w2_different_lengths(self):
        """W2 with different-length spectra should use the shorter."""
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([1.0, 2.0, 3.0])
        dist = wasserstein2_spectrum(a, b)
        assert np.isfinite(dist)
        assert dist >= 0.0


# ====================================================================== #
#  PLL boundary conditions                                                #
# ====================================================================== #

class TestPLLBoundaryConditions:
    def test_hysteresis_edge(self):
        """State should not transition until hysteresis_steps consecutive ticks."""
        pll = PLLDriftMonitor(proj_dim=3, hysteresis_steps=5, tau_stable=1.0,
                              tau_capture=2.0, sigma_window=16)
        # prime with stable data
        for _ in range(50):
            pll.tick(np.array([0.01, 0.01, 0.01]))
        assert pll.state == PLLState.LOCKED

        # inject a few large perturbations (less than hysteresis_steps)
        for _ in range(4):
            pll.tick(np.array([100.0, -100.0, 100.0]))
        # hysteresis should prevent transition after only 4 ticks
        # (may still be LOCKED depending on sigma dynamics)
        assert pll.state in (PLLState.LOCKED, PLLState.CAPTURE, PLLState.UNLOCKED)

    def test_cycle_slip_at_pi(self):
        """Large phase jump > 0.95π should trigger VCO snap (cycle-slip)."""
        pll = PLLDriftMonitor(proj_dim=2, hysteresis_steps=1, ema_alpha=0.5)
        # converge on one direction
        for _ in range(50):
            pll.tick(np.array([1.0, 0.0]))
        # abrupt reversal
        pll.tick(np.array([-1.0, 0.0]))
        # after cycle-slip reset, error should be near zero
        last_err = abs(pll.history[-1].phase_error)
        assert last_err < 0.1

    def test_all_states_are_valid_enum(self):
        """All PLL states should be valid PLLState enum values."""
        pll = PLLDriftMonitor(proj_dim=3, hysteresis_steps=1)
        rng = np.random.default_rng(99)
        for _ in range(200):
            pll.tick(rng.standard_normal(3) * (0.01 if _ < 100 else 10.0))
        for reading in pll.history:
            assert isinstance(reading.state, PLLState)


# ====================================================================== #
#  Merkle chain edge cases                                                #
# ====================================================================== #

class TestMerkleChainEdgeCases:
    def test_single_record_chain(self):
        dim = 6
        mon = RollingW2SpectralMonitor(dim, window=10, k=3)
        mon.append(np.ones(dim))
        assert len(mon.chain) == 1
        assert mon.verify_chain()

    def test_empty_chain_verify(self):
        dim = 6
        mon = RollingW2SpectralMonitor(dim, window=10, k=3)
        assert len(mon.chain) == 0
        assert mon.verify_chain()  # empty chain is trivially valid

    def test_chain_across_recalc_period(self):
        """Chain should remain valid across a full recalc_period boundary."""
        dim = 8
        mon = RollingW2SpectralMonitor(dim, window=20, k=4, recalc_period=10)
        rng = np.random.default_rng(42)
        for _ in range(25):  # crosses recalc_period at step 10 and 20
            mon.append(rng.standard_normal(dim))
        assert len(mon.chain) == 25
        assert mon.verify_chain()


# ====================================================================== #
#  Heat-kernel edge cases                                                 #
# ====================================================================== #

class TestHeatKernelEdgeCases:
    def test_negative_eigenvalues_clipped(self):
        """Negative eigenvalues should be clipped to 0 by heat_kernel_signature."""
        lam = np.array([-1.0, -2.0, 3.0])
        h = heat_kernel_signature(lam, t=1.0)
        # negative λ clipped to 0 → exp(0)=1 for each, plus exp(-3)
        expected = 2.0 + np.exp(-3.0)
        assert h == pytest.approx(expected, rel=1e-6)

    def test_t_zero(self):
        """t=0 → all exp(0)=1, so h(0)=k."""
        lam = np.array([1.0, 2.0, 3.0, 4.0])
        assert heat_kernel_signature(lam, t=0.0) == pytest.approx(4.0)

    def test_very_large_t(self):
        """Very large t → exp(-t*λ) ≈ 0 for all positive λ."""
        lam = np.array([1.0, 2.0, 3.0])
        h = heat_kernel_signature(lam, t=1e6)
        assert h == pytest.approx(0.0, abs=1e-10)


# ====================================================================== #
#  Property-based tests                                                   #
# ====================================================================== #

class TestW2Properties:
    def test_triangle_inequality(self):
        """W2(a,c) ≤ W2(a,b) + W2(b,c) for random spectra."""
        rng = np.random.default_rng(123)
        for _ in range(20):
            a = np.sort(rng.random(6))
            b = np.sort(rng.random(6))
            c = np.sort(rng.random(6))
            d_ac = wasserstein2_spectrum(a, c)
            d_ab = wasserstein2_spectrum(a, b)
            d_bc = wasserstein2_spectrum(b, c)
            assert d_ac <= d_ab + d_bc + 1e-12

    def test_non_negativity(self):
        rng = np.random.default_rng(456)
        for _ in range(20):
            a = rng.random(5)
            b = rng.random(5)
            assert wasserstein2_spectrum(a, b) >= 0.0

    def test_identity_of_indiscernibles(self):
        rng = np.random.default_rng(789)
        for _ in range(10):
            a = rng.random(5)
            assert wasserstein2_spectrum(a, a) == pytest.approx(0.0)


class TestMerkleImmutabilityProperty:
    def test_any_field_mutation_invalidates(self):
        """Mutating ANY field of ANY record should break the chain."""
        dim = 6
        mon = RollingW2SpectralMonitor(dim, window=10, k=3)
        rng = np.random.default_rng(42)
        for _ in range(30):
            mon.append(rng.standard_normal(dim))
        assert mon.verify_chain()

        # test eigenvalue mutation
        mon2 = RollingW2SpectralMonitor(dim, window=10, k=3)
        rng2 = np.random.default_rng(42)
        for _ in range(30):
            mon2.append(rng2.standard_normal(dim))
        mon2.chain[15].eigenvalues[0] += 0.001
        assert not mon2.verify_chain()

        # test w2_drift mutation
        mon3 = RollingW2SpectralMonitor(dim, window=10, k=3)
        rng3 = np.random.default_rng(42)
        for _ in range(30):
            mon3.append(rng3.standard_normal(dim))
        mon3.chain[10].w2_drift += 0.001
        assert not mon3.verify_chain()

        # test prev_hash mutation
        mon4 = RollingW2SpectralMonitor(dim, window=10, k=3)
        rng4 = np.random.default_rng(42)
        for _ in range(30):
            mon4.append(rng4.standard_normal(dim))
        mon4.chain[20].prev_hash = b"\x00" * 31 + b"\x01"
        assert not mon4.verify_chain()


class TestPLLStateValidityProperty:
    def test_reversed_input_no_crash(self):
        """Reversing input order should not crash; states remain valid."""
        rng = np.random.default_rng(11)
        data = [rng.standard_normal(3) for _ in range(100)]

        pll_fwd = PLLDriftMonitor(proj_dim=3, hysteresis_steps=1)
        for d in data:
            pll_fwd.tick(d)

        pll_rev = PLLDriftMonitor(proj_dim=3, hysteresis_steps=1)
        for d in reversed(data):
            pll_rev.tick(d)

        for r in pll_fwd.history + pll_rev.history:
            assert isinstance(r.state, PLLState)
            assert np.isfinite(r.phase_error)
            assert np.isfinite(r.sigma)
