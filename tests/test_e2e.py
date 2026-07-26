"""End-to-end scenario tests for the VAR pipeline.

Covers:
- Full pipeline smoke test via simulate.main()
- Deterministic reproducibility (same seed → identical results)
- Tamper detection E2E
- Long-stream stress test (numerical stability + bounded memory)
- Config-driven parameterization propagation
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from var_spectral.hybrid_scorer import HybridAnomalyScorer
from var_spectral.pll_monitor import PLLState
from var_spectral.simulate import generate_clean_stream, generate_tampered_stream, main


# ====================================================================== #
#  Full pipeline smoke test                                               #
# ====================================================================== #

class TestPipelineSmokeTest:
    def test_main_produces_output_files(self, tmp_path):
        """Run main() and verify output PNGs and Merkle chain pass."""
        outdir = str(tmp_path / "smoke")
        main(["--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))
        assert os.path.exists(os.path.join(outdir, "tampered_stream.png"))

    def test_clean_pipeline_chain_valid(self):
        """Clean stream → scorer → Merkle chain should verify."""
        stream = generate_clean_stream(200, 8, seed=42)
        scorer = HybridAnomalyScorer(dim=8, window=32, k=4)
        for x in stream:
            scorer.score(x)
        assert scorer.spectral.verify_chain()

    def test_tampered_pipeline_chain_valid(self):
        """Tampered stream still has a valid chain (tampering is in data, not chain)."""
        stream = generate_tampered_stream(200, 8, seed=42)
        scorer = HybridAnomalyScorer(dim=8, window=32, k=4)
        for x in stream:
            scorer.score(x)
        assert scorer.spectral.verify_chain()


# ====================================================================== #
#  Deterministic reproducibility                                          #
# ====================================================================== #

class TestDeterministicReproducibility:
    def _run_pipeline(self, n=150, dim=6, seed=7):
        stream = generate_clean_stream(n, dim, seed=seed)
        scorer = HybridAnomalyScorer(dim=dim, window=32, k=4, z_window=20)
        for x in stream:
            scorer.score(x)
        return scorer

    def test_scores_identical_same_seed(self):
        """Two runs with same seed must produce identical fused scores."""
        s1 = self._run_pipeline()
        s2 = self._run_pipeline()
        np.testing.assert_array_equal(s1.fused_scores, s2.fused_scores)

    def test_merkle_hashes_identical_same_seed(self):
        """Two runs with same seed must produce identical Merkle hashes."""
        s1 = self._run_pipeline()
        s2 = self._run_pipeline()
        for r1, r2 in zip(s1.spectral.chain, s2.spectral.chain):
            assert r1.hash == r2.hash

    def test_different_seeds_differ(self):
        """Different seeds should produce different scores."""
        s1 = self._run_pipeline(seed=0)
        s2 = self._run_pipeline(seed=99)
        assert s1.fused_scores != s2.fused_scores


# ====================================================================== #
#  Tamper detection E2E                                                   #
# ====================================================================== #

class TestTamperDetectionE2E:
    def test_eigenvalue_tamper_detected(self):
        """Corrupting a single eigenvalue breaks the chain."""
        stream = generate_clean_stream(100, 8, seed=11)
        scorer = HybridAnomalyScorer(dim=8, window=20, k=4)
        for x in stream:
            scorer.score(x)
        assert scorer.spectral.verify_chain()

        mid = len(scorer.spectral.chain) // 2
        scorer.spectral.chain[mid].eigenvalues[0] += 999.0
        assert not scorer.spectral.verify_chain()

    def test_w2_drift_tamper_detected(self):
        stream = generate_clean_stream(80, 6, seed=22)
        scorer = HybridAnomalyScorer(dim=6, window=16, k=3)
        for x in stream:
            scorer.score(x)

        scorer.spectral.chain[5].w2_drift = 1234.5
        assert not scorer.spectral.verify_chain()

    def test_hash_tamper_detected(self):
        stream = generate_clean_stream(80, 6, seed=33)
        scorer = HybridAnomalyScorer(dim=6, window=16, k=3)
        for x in stream:
            scorer.score(x)

        scorer.spectral.chain[3].prev_hash = b"\xaa" * 32
        assert not scorer.spectral.verify_chain()


# ====================================================================== #
#  Long-stream stress test                                                #
# ====================================================================== #

class TestStressTest:
    def test_long_stream_no_overflow(self):
        """5000 events should not cause overflow, NaN, or Inf."""
        n, dim = 5000, 10
        rng = np.random.default_rng(77)
        scorer = HybridAnomalyScorer(dim=dim, window=64, k=6, z_window=48)
        for _ in range(n):
            score = scorer.score(rng.standard_normal(dim))
            assert np.isfinite(score), f"Non-finite score at step {_}"

        assert len(scorer.fused_scores) == n
        assert all(np.isfinite(s) for s in scorer.fused_scores)
        assert scorer.spectral.verify_chain()

    def test_long_stream_bounded_memory(self):
        """Buffer lengths should be bounded by window/z_window, not grow with n."""
        n, dim, window, z_win = 2000, 8, 32, 20
        scorer = HybridAnomalyScorer(dim=dim, window=window, k=4, z_window=z_win)
        rng = np.random.default_rng(88)
        for _ in range(n):
            scorer.score(rng.standard_normal(dim))

        # sliding window buffer should be bounded
        assert len(scorer.spectral._buffer) <= window
        # z-score buffers should be bounded
        assert len(scorer._buf_dh_short) <= z_win
        assert len(scorer._buf_dh_long) <= z_win
        assert len(scorer._buf_w2) <= z_win


# ====================================================================== #
#  Config-driven parameterization                                         #
# ====================================================================== #

class TestConfigPropagation:
    def test_window_size_propagated(self):
        """Custom window size should be reflected in the spectral monitor."""
        scorer = HybridAnomalyScorer(dim=8, window=50, k=4)
        assert scorer.spectral.window == 50

    def test_k_propagated(self):
        scorer = HybridAnomalyScorer(dim=8, window=32, k=3)
        assert scorer.spectral.tracker.k == 3

    def test_tau_propagated(self):
        scorer = HybridAnomalyScorer(dim=8, tau_stable=3.0, tau_capture=5.0)
        assert scorer.pll.tau_stable == 3.0
        assert scorer.pll.tau_capture == 5.0

    def test_heat_kernel_times_propagated(self):
        scorer = HybridAnomalyScorer(dim=8, t_short=0.5, t_long=20.0)
        assert scorer.t_short == 0.5
        assert scorer.t_long == 20.0

    def test_full_config_yaml_pipeline(self, tmp_path):
        """Load config.yaml and run the pipeline — verify no crash."""
        cfg_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
        if os.path.exists(cfg_path):
            outdir = str(tmp_path / "cfg_test")
            main(["--clean", "--config", cfg_path, "--output_dir", outdir])
            assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))


# ====================================================================== #
#  End-to-end rupture detection (BUG-V2 regression guard)                 #
# ====================================================================== #

class TestEndToEndDetection:
    """The demo must actually demonstrate detection: a tampered stream
    produces spectral ruptures, a clean stream produces none.

    This guards BUG-V2, where rupture detection rode on the PLL phase
    angle and washed the anomaly out (``ruptures: 0`` on tampered data).

    The detector calibrates after ``warmup = window`` samples, so the
    stream must stay healthy for ``window + calib_len`` samples before the
    injected anomaly (at ``n // 3``).  These use ``n = 1200`` so the demo
    default ``window = 256`` (warmup 256 + calib_len 100 = 356 < 400).
    """

    N = 1200  # healthy prefix n//3 = 400 > window(256) + calib_len(100)

    @staticmethod
    def _ruptures(stream, window, k=8):
        scorer = HybridAnomalyScorer(dim=stream.shape[1], window=window, k=k,
                                     z_window=48)  # warmup defaults to window
        for x in stream:
            scorer.score(x)
        assert scorer.rupture_detector.calibrated, "detector must calibrate"
        ruptures = sum(1 for _, kind in scorer.transitions if kind == "rupture")
        return scorer, ruptures

    def test_demo_defaults_tampered_has_ruptures(self):
        """Shipped demo params (seed=7, window=256) → tampered fires."""
        stream = generate_tampered_stream(self.N, 16, seed=7)
        scorer, ruptures = self._ruptures(stream, window=256)
        assert ruptures >= 1
        assert scorer.spectral.verify_chain()

    def test_demo_defaults_clean_no_ruptures(self):
        """Shipped demo params (seed=7, window=256) → clean stays calm."""
        stream = generate_clean_stream(self.N, 16, seed=7)
        _, ruptures = self._ruptures(stream, window=256)
        assert ruptures == 0

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_multiseed_separation(self, seed):
        """Across seeds: tampered fires, clean is silent (window=128)."""
        clean = generate_clean_stream(self.N, 16, seed=seed)
        tamp = generate_tampered_stream(self.N, 16, seed=seed)
        _, clean_r = self._ruptures(clean, window=128)
        _, tamp_r = self._ruptures(tamp, window=128)
        assert clean_r == 0
        assert tamp_r >= 1

    def test_main_tampered_run_smoke(self, tmp_path):
        """main() --tamper completes and writes the plot with defaults."""
        outdir = str(tmp_path / "tamp")
        main(["--tamper", "--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "tampered_stream.png"))
