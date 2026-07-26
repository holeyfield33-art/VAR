"""Security tests for VAR – validates hardening against adversarial inputs.

Covers:
- Path traversal via --config (arbitrary file read)
- Path traversal via --output_dir (arbitrary write)
- Config parameter bounds enforcement (DoS prevention)
- Config parameter type enforcement
- Malformed / missing / empty config file handling
"""

from __future__ import annotations

import os
import textwrap

import pytest

from var_spectral.simulate import (
    DEFAULTS,
    _validate_config,
    _validate_config_path,
    _validate_output_dir,
    load_config,
    main,
)


# ====================================================================== #
#  Path traversal – --config                                              #
# ====================================================================== #

class TestConfigPathTraversal:
    def test_etc_passwd_rejected(self, tmp_path):
        """Attempting to read /etc/passwd via --config must fail."""
        with pytest.raises(SystemExit, match="[Ee]rror"):
            load_config("/etc/passwd")

    def test_relative_traversal_rejected(self, tmp_path):
        """../../etc/shadow must be rejected."""
        with pytest.raises(SystemExit, match="[Ee]rror"):
            load_config("../../etc/shadow")

    def test_nonexistent_file_rejected(self):
        with pytest.raises(SystemExit, match="not found"):
            load_config("/nonexistent/path/config.yaml")

    def test_directory_rejected(self, tmp_path):
        """A directory (not a file) should be rejected."""
        d = tmp_path / "somedir.yaml"
        d.mkdir()
        with pytest.raises(SystemExit, match="not a regular file"):
            load_config(str(d))

    def test_non_yaml_extension_rejected(self, tmp_path):
        """A .txt file should be rejected even if it contains valid YAML."""
        f = tmp_path / "config.txt"
        f.write_text("n: 100\n")
        with pytest.raises(SystemExit, match="extension"):
            load_config(str(f))

    def test_valid_yaml_accepted(self, tmp_path):
        """A valid .yaml file with correct params should pass."""
        f = tmp_path / "good.yaml"
        f.write_text("n: 100\ndim: 8\nseed: 42\n")
        cfg = load_config(str(f))
        assert cfg["n"] == 100
        assert cfg["dim"] == 8

    def test_valid_yml_accepted(self, tmp_path):
        """Files with .yml extension should also be accepted."""
        f = tmp_path / "good.yml"
        f.write_text("n: 200\n")
        cfg = load_config(str(f))
        assert cfg["n"] == 200


# ====================================================================== #
#  Path traversal – --output_dir                                          #
# ====================================================================== #

class TestOutputDirTraversal:
    def test_dotdot_rejected(self):
        """Output dir containing '..' must be rejected."""
        with pytest.raises(SystemExit, match="\\.\\."):
            _validate_output_dir("../../etc")

    def test_nested_dotdot_rejected(self):
        with pytest.raises(SystemExit, match="\\.\\."):
            _validate_output_dir("/tmp/foo/../../bar")

    def test_normal_path_accepted(self, tmp_path):
        result = _validate_output_dir(str(tmp_path / "output"))
        assert result.is_absolute()

    def test_relative_path_accepted(self):
        result = _validate_output_dir("output")
        assert result.is_absolute()


# ====================================================================== #
#  Config bounds validation                                               #
# ====================================================================== #

class TestConfigBounds:
    def test_huge_n_rejected(self):
        """n=10^9 causes OOM and must be rejected."""
        cfg = dict(DEFAULTS)
        cfg["n"] = 1_000_000_000
        with pytest.raises(ValueError, match="n.*out of bounds"):
            _validate_config(cfg)

    def test_huge_dim_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["dim"] = 100_000
        with pytest.raises(ValueError, match="dim.*out of bounds"):
            _validate_config(cfg)

    def test_negative_seed_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["seed"] = -1
        with pytest.raises(ValueError, match="seed.*out of bounds"):
            _validate_config(cfg)

    def test_zero_n_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["n"] = 0
        with pytest.raises(ValueError, match="n.*out of bounds"):
            _validate_config(cfg)

    def test_zero_window_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["window"] = 0
        with pytest.raises(ValueError, match="window.*out of bounds"):
            _validate_config(cfg)

    def test_valid_config_passes(self):
        cfg = dict(DEFAULTS)
        result = _validate_config(cfg)
        assert result["n"] == 1200
        assert result["dim"] == 16

    def test_huge_tau_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["tau_stable"] = 999.0
        with pytest.raises(ValueError, match="tau_stable.*out of bounds"):
            _validate_config(cfg)

    def test_k_ge_window_rejected(self):
        """k must be strictly less than window."""
        cfg = dict(DEFAULTS)
        cfg["k"] = 64
        cfg["window"] = 64
        with pytest.raises(ValueError, match="k.*must be less than.*window"):
            _validate_config(cfg)

    def test_k_greater_than_window_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["k"] = 100
        cfg["window"] = 50
        with pytest.raises(ValueError, match="k.*must be less than.*window"):
            _validate_config(cfg)

    def test_tau_stable_ge_tau_capture_rejected(self):
        """tau_stable must be strictly less than tau_capture."""
        cfg = dict(DEFAULTS)
        cfg["tau_stable"] = 4.0
        cfg["tau_capture"] = 4.0
        with pytest.raises(ValueError, match="tau_stable.*must be less than.*tau_capture"):
            _validate_config(cfg)

    def test_tau_stable_greater_than_tau_capture_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["tau_stable"] = 5.0
        cfg["tau_capture"] = 3.0
        with pytest.raises(ValueError, match="tau_stable.*must be less than.*tau_capture"):
            _validate_config(cfg)


# ====================================================================== #
#  Config type validation                                                 #
# ====================================================================== #

class TestConfigTypes:
    def test_string_n_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["n"] = "not_a_number"
        with pytest.raises(ValueError, match="must be numeric"):
            _validate_config(cfg)

    def test_bool_dim_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["dim"] = True
        with pytest.raises(ValueError, match="must be numeric"):
            _validate_config(cfg)

    def test_none_seed_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["seed"] = None
        with pytest.raises(ValueError, match="must be numeric"):
            _validate_config(cfg)

    def test_list_k_rejected(self):
        cfg = dict(DEFAULTS)
        cfg["k"] = [1, 2, 3]
        with pytest.raises(ValueError, match="must be numeric"):
            _validate_config(cfg)


# ====================================================================== #
#  Malformed config files                                                 #
# ====================================================================== #

class TestMalformedConfig:
    def test_empty_yaml(self, tmp_path):
        """Empty YAML should return defaults."""
        f = tmp_path / "empty.yaml"
        f.write_text("")
        cfg = load_config(str(f))
        assert cfg["n"] == DEFAULTS["n"]

    def test_invalid_yaml_syntax(self, tmp_path):
        f = tmp_path / "bad.yaml"
        f.write_text("n: [unclosed bracket\n")
        with pytest.raises(SystemExit, match="invalid YAML"):
            load_config(str(f))

    def test_yaml_list_not_mapping(self, tmp_path):
        f = tmp_path / "list.yaml"
        f.write_text("- 1\n- 2\n- 3\n")
        with pytest.raises(SystemExit, match="YAML mapping"):
            load_config(str(f))

    def test_oob_param_in_file(self, tmp_path):
        """A YAML file with an out-of-bounds param must fail validation."""
        f = tmp_path / "oob.yaml"
        f.write_text("n: 999999999\n")
        with pytest.raises(ValueError, match="n.*out of bounds"):
            load_config(str(f))

    def test_unknown_keys_ignored(self, tmp_path):
        """Unknown YAML keys should be silently ignored (not crash)."""
        f = tmp_path / "extra.yaml"
        f.write_text("n: 100\nunknown_key: 42\n")
        cfg = load_config(str(f))
        assert cfg["n"] == 100
        assert "unknown_key" not in cfg


# ====================================================================== #
#  CLI integration – --config with SystemExit                             #
# ====================================================================== #

class TestCLIConfigSecurity:
    def test_main_rejects_bad_config(self):
        """main() should exit cleanly when --config points to /etc/passwd."""
        with pytest.raises(SystemExit):
            main(["--config", "/etc/passwd"])

    def test_main_rejects_missing_config(self):
        with pytest.raises(SystemExit):
            main(["--config", "/no/such/file.yaml"])

    def test_main_rejects_dotdot_output(self):
        with pytest.raises(SystemExit):
            main(["--output_dir", "../../etc", "--clean"])
