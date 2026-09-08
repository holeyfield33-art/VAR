"""Installed-wheel namespace contract (install this project before running)."""
import importlib.metadata
import subprocess
import sys


def test_installed_detector_calibrates_and_detects():
    from var_spectral.detector import SpectralRuptureDetector, RuptureState
    assert importlib.metadata.version('var-spectral') == '1.1.0'
    detector = SpectralRuptureDetector()
    for i in range(99):
        detector.update(1 + (i % 3 - 1) * .01)
    assert not detector.calibrated
    detector.update(1.)
    assert detector.calibrated
    assert detector.state is RuptureState.CALM
    for _ in range(3):
        detector.update(10.)
    assert detector.state is RuptureState.RUPTURED
    for _ in range(3):
        detector.update(1.)
    assert detector.state is RuptureState.CALM


def test_installed_cli_namespace():
    result = subprocess.run([sys.executable, '-m', 'var_spectral.simulate', '--help'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '--clean' in result.stdout
