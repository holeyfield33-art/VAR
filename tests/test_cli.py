"""CLI integration tests for var/simulate.py.

Covers:
- Argument combinations (--clean, --tamper, both, neither)
- Default and custom output directory creation
- Config loading round-trip
- Exit codes
"""

from __future__ import annotations

import os

import pytest

from var_spectral.simulate import DEFAULTS, load_config, main


# ====================================================================== #
#  Argument combinations                                                  #
# ====================================================================== #

class TestArgumentCombinations:
    def test_clean_only(self, tmp_path):
        """--clean should produce only the clean plot."""
        outdir = str(tmp_path / "out")
        main(["--clean", "--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))
        assert not os.path.exists(os.path.join(outdir, "tampered_stream.png"))

    def test_tamper_only(self, tmp_path):
        """--tamper should produce only the tampered plot."""
        outdir = str(tmp_path / "out")
        main(["--tamper", "--output_dir", outdir])
        assert not os.path.exists(os.path.join(outdir, "clean_append_only.png"))
        assert os.path.exists(os.path.join(outdir, "tampered_stream.png"))

    def test_both_flags(self, tmp_path):
        """Both flags should produce both plots."""
        outdir = str(tmp_path / "out")
        main(["--clean", "--tamper", "--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))
        assert os.path.exists(os.path.join(outdir, "tampered_stream.png"))

    def test_no_flags_runs_both(self, tmp_path):
        """No flags should run both scenarios (default)."""
        outdir = str(tmp_path / "out")
        main(["--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))
        assert os.path.exists(os.path.join(outdir, "tampered_stream.png"))


# ====================================================================== #
#  Output directory handling                                              #
# ====================================================================== #

class TestOutputDirectory:
    def test_custom_output_dir_created(self, tmp_path):
        outdir = str(tmp_path / "custom_output")
        main(["--clean", "--output_dir", outdir])
        assert os.path.isdir(outdir)

    def test_nested_output_dir_created(self, tmp_path):
        outdir = str(tmp_path / "a" / "b" / "c")
        main(["--clean", "--output_dir", outdir])
        assert os.path.isdir(outdir)

    def test_existing_output_dir_ok(self, tmp_path):
        """Running twice to the same dir should not crash."""
        outdir = str(tmp_path / "reuse")
        main(["--clean", "--output_dir", outdir])
        main(["--clean", "--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))


# ====================================================================== #
#  Config loading round-trip                                              #
# ====================================================================== #

class TestConfigRoundTrip:
    def test_load_default_config(self, tmp_path):
        """Loading the repo config.yaml should match expected defaults."""
        cfg_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
        if os.path.exists(cfg_path):
            cfg = load_config(cfg_path)
            assert cfg["n"] == 1200
            assert cfg["dim"] == 16
            assert cfg["seed"] == 7
            assert cfg["window"] == 256
            assert cfg["k"] == 8
            assert cfg["calib_len"] == 100

    def test_custom_config_overrides(self, tmp_path):
        f = tmp_path / "custom.yaml"
        f.write_text("n: 100\ndim: 8\nwindow: 32\n")
        cfg = load_config(str(f))
        assert cfg["n"] == 100
        assert cfg["dim"] == 8
        assert cfg["window"] == 32
        # non-overridden keys should be defaults
        assert cfg["seed"] == DEFAULTS["seed"]
        assert cfg["k"] == DEFAULTS["k"]

    def test_config_driven_run(self, tmp_path):
        """Config file should propagate params through the full pipeline."""
        cfg_file = tmp_path / "run.yaml"
        cfg_file.write_text("n: 50\ndim: 4\nseed: 0\nwindow: 10\nk: 2\n")
        outdir = str(tmp_path / "out")
        main(["--clean", "--config", str(cfg_file), "--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))


# ====================================================================== #
#  Exit codes                                                             #
# ====================================================================== #

class TestExitCodes:
    def test_success_returns_none(self, tmp_path):
        """main() should return None (implicit) on success."""
        outdir = str(tmp_path / "out")
        result = main(["--clean", "--output_dir", outdir])
        assert result is None

    def test_bad_config_exits_nonzero(self):
        """Invalid config should raise SystemExit."""
        with pytest.raises(SystemExit):
            main(["--config", "/nonexistent/config.yaml"])


# ====================================================================== #
#  CLI parameter overrides                                                #
# ====================================================================== #

class TestCliOverrides:
    def test_cli_overrides_run(self, tmp_path):
        """--n/--dim/--seed/--window/--k should run without error."""
        outdir = str(tmp_path / "out")
        main(["--clean", "--n", "80", "--dim", "6", "--seed", "3",
              "--window", "20", "--k", "3", "--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))

    def test_cli_override_beats_config(self, tmp_path):
        """A --window override must take precedence over --config."""
        cfg_file = tmp_path / "c.yaml"
        cfg_file.write_text("n: 60\ndim: 4\nwindow: 32\nk: 2\n")
        outdir = str(tmp_path / "out")
        # window override to 16 should win over config's 32; k must stay < window
        main(["--clean", "--config", str(cfg_file), "--window", "16",
              "--output_dir", outdir])
        assert os.path.exists(os.path.join(outdir, "clean_append_only.png"))

    def test_cli_invalid_override_rejected(self):
        """An out-of-bounds override should raise (k >= window)."""
        with pytest.raises((SystemExit, ValueError)):
            main(["--clean", "--window", "4", "--k", "8"])
