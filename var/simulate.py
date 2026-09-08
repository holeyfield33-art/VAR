#!/usr/bin/env python3
"""Simulation driver – exercises all three modules end-to-end.

Generates two synthetic event streams:
  1. **Append-only (clean)** – Gaussian vectors with a slow mean drift.
  2. **Tampered** – Same stream but with injected spike anomalies and a
     sudden covariance shift (simulating data tampering).

For each stream the driver:
* Runs the HybridAnomalyScorer (which internally uses the rolling W2
  spectral monitor + Merkle chain + PLL drift monitor).
* Verifies the Merkle chain integrity.
* Produces a multi-panel visualisation saved to the output directory.

Usage::

    python var/simulate.py                      # run both scenarios
    python var/simulate.py --clean              # clean stream only
    python var/simulate.py --tamper             # tampered stream only
    python var/simulate.py --output_dir results # custom output folder
    python var/simulate.py --config config.yaml # load params from YAML
"""

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import sys
from typing import Any, Dict

# Allow running as a plain script (``python var/simulate.py``) without a prior
# editable install: put the repo root on sys.path so ``import var`` resolves.
if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

if __package__ in (None, ""):
    from var.hybrid_scorer import HybridAnomalyScorer
else:
    from .hybrid_scorer import HybridAnomalyScorer

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  Default parameters (overridden by config.yaml when supplied)       #
# ------------------------------------------------------------------ #
DEFAULTS: Dict[str, Any] = dict(
    n=1200,              # healthy prefix (n//3) must exceed window+calib_len
    dim=16,
    seed=7,
    window=256,          # window>=256 for strong detection (see README)
    k=8,
    t_short=0.1,
    t_long=10.0,
    tau_stable=2.0,
    tau_capture=4.0,
    z_window=48,
    recalc_period=100,
    rupture_sigma=6.0,   # spectral rupture threshold in baseline σ
    rupture_hysteresis=3,
    calib_len=100,       # post-warmup healthy-baseline calibration length
)

# Bounds for integer config parameters: (min, max)
_INT_BOUNDS: Dict[str, tuple] = {
    "n": (1, 100_000),
    "dim": (1, 1_000),
    "seed": (0, 2**31 - 1),
    "window": (2, 10_000),
    "k": (1, 512),
    "z_window": (2, 10_000),
    "recalc_period": (1, 100_000),
    "rupture_hysteresis": (1, 10_000),
    "calib_len": (2, 100_000),
}

# Bounds for float config parameters: (min, max)
_FLOAT_BOUNDS: Dict[str, tuple] = {
    "t_short": (1e-6, 1e6),
    "t_long": (1e-6, 1e6),
    "tau_stable": (0.01, 100.0),
    "tau_capture": (0.01, 100.0),
    "rupture_sigma": (0.1, 1000.0),
}


def _validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate config parameter types and bounds.  Raises ValueError."""
    for key, (lo, hi) in _INT_BOUNDS.items():
        val = cfg.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError(f"Config '{key}' must be numeric, got {type(val).__name__}")
        val = int(val)
        if val < lo or val > hi:
            raise ValueError(f"Config '{key}' = {val} out of bounds [{lo}, {hi}]")
        cfg[key] = val

    for key, (lo, hi) in _FLOAT_BOUNDS.items():
        val = cfg.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError(f"Config '{key}' must be numeric, got {type(val).__name__}")
        val = float(val)
        if val < lo or val > hi:
            raise ValueError(f"Config '{key}' = {val} out of bounds [{lo}, {hi}]")
        cfg[key] = val

    # Cross-parameter constraints
    if cfg["k"] >= cfg["window"]:
        raise ValueError(
            f"Config 'k' ({cfg['k']}) must be less than 'window' ({cfg['window']})")
    if cfg["tau_stable"] >= cfg["tau_capture"]:
        raise ValueError(
            f"Config 'tau_stable' ({cfg['tau_stable']}) must be less than "
            f"'tau_capture' ({cfg['tau_capture']})")

    return cfg


def _validate_config_path(path_str: str) -> pathlib.Path:
    """Validate --config path: must exist, be a regular file, have .yaml/.yml extension."""
    p = pathlib.Path(path_str).resolve()
    if not p.exists():
        raise SystemExit("Error: config file not found")
    if not p.is_file():
        raise SystemExit("Error: config path is not a regular file")
    if p.suffix.lower() not in (".yaml", ".yml"):
        raise SystemExit("Error: config file must have .yaml or .yml extension")
    return p


def _validate_output_dir(dir_str: str) -> pathlib.Path:
    """Validate --output_dir: reject path traversal via '..' components."""
    p = pathlib.Path(dir_str).resolve()
    # Reject if the raw input contains '..' components (traversal attempt)
    if ".." in pathlib.Path(dir_str).parts:
        raise SystemExit("Error: output directory must not contain '..' components")
    return p


def load_config(path: str) -> Dict[str, Any]:
    """Load YAML config, falling back to defaults for missing keys.

    Raises SystemExit with a sanitized message on any I/O or parse error.
    """
    import yaml  # deferred so yaml is optional if not using --config

    resolved = _validate_config_path(path)

    try:
        with open(resolved) as fh:
            raw = yaml.safe_load(fh) or {}
    except yaml.YAMLError:
        raise SystemExit("Error: invalid YAML syntax in config file")
    except OSError:
        raise SystemExit("Error: could not read config file")

    if not isinstance(raw, dict):
        raise SystemExit("Error: config file must contain a YAML mapping")

    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in raw.items() if k in DEFAULTS})
    return _validate_config(cfg)


# ------------------------------------------------------------------ #
#  Stream generators                                                  #
# ------------------------------------------------------------------ #

def generate_clean_stream(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """Append-only Gaussian stream with slow linear mean drift."""
    rng = np.random.default_rng(seed)
    drift = np.linspace(0, 2.0, n).reshape(-1, 1) * rng.standard_normal(dim)
    noise = rng.standard_normal((n, dim))
    return noise + drift


def generate_tampered_stream(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """Stream with injected spike anomalies and a covariance shift."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, dim))

    # Phase 1: normal (steps 0..n//3)
    # Phase 2: sudden covariance blow-up (steps n//3..2n//3)
    shift_start = n // 3
    shift_end = 2 * n // 3
    data[shift_start:shift_end] *= 4.0

    # Phase 3: spike anomalies scattered in last third
    spike_indices = rng.choice(range(shift_end, n), size=n // 20, replace=False)
    data[spike_indices] += rng.standard_normal((len(spike_indices), dim)) * 15.0

    return data


# ------------------------------------------------------------------ #
#  Run scenario                                                       #
# ------------------------------------------------------------------ #

def run_scenario(name: str, stream: np.ndarray, outdir: str,
                 cfg: Dict[str, Any]) -> None:
    dim = stream.shape[1]
    scorer = HybridAnomalyScorer(
        dim=dim,
        window=cfg["window"],
        k=cfg["k"],
        t_short=cfg["t_short"],
        t_long=cfg["t_long"],
        tau_stable=cfg["tau_stable"],
        tau_capture=cfg["tau_capture"],
        z_window=cfg["z_window"],
        rupture_sigma=cfg["rupture_sigma"],
        rupture_hysteresis=cfg["rupture_hysteresis"],
        calib_len=cfg["calib_len"],
    )

    for x in stream:
        scorer.score(x)

    # Warn if the detector never calibrated (stream too short for
    # warmup + calib_len healthy samples): ruptures are then meaningless.
    det = scorer.rupture_detector
    if not det.calibrated:
        log.warning("[%s] rupture detector did not calibrate "
                    "(need >= %d healthy samples, got %d); "
                    "rupture counts are not meaningful",
                    name, det.calib_end, len(stream))

    # verify Merkle chain
    chain_ok = scorer.spectral.verify_chain()
    tag = "PASS" if chain_ok else "FAIL"
    log.info("[%s] Merkle chain verification: %s  (records=%d)",
             name, tag, len(scorer.spectral.chain))

    n_locks = sum(1 for _, k in scorer.transitions if k == "lock")
    n_ruptures = sum(1 for _, k in scorer.transitions if k == "rupture")
    log.info("[%s] Transitions – locks: %d,  ruptures: %d",
             name, n_locks, n_ruptures)

    fig_path = os.path.join(outdir, f"{name}.png")
    scorer.plot_transitions(title=name, save_path=fig_path)
    log.info("[%s] Figure saved to %s", name, fig_path)


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #

def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="VAR simulation driver – spectral drift + PLL monitor")
    parser.add_argument(
        "--clean", action="store_true",
        help="Run only the clean (append-only) stream scenario")
    parser.add_argument(
        "--tamper", action="store_true",
        help="Run only the tampered stream scenario")
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory for output plots (default: <repo>/output)")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file for tunable parameters")
    # Direct CLI overrides for the most common knobs (take precedence over
    # both DEFAULTS and any --config value).
    parser.add_argument("--n", type=int, default=None,
                        help="Number of events per stream")
    parser.add_argument("--dim", type=int, default=None,
                        help="Dimensionality of event vectors")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for reproducibility")
    parser.add_argument("--window", type=int, default=None,
                        help="Spectral sliding-window size")
    parser.add_argument("--k", type=int, default=None,
                        help="Number of top eigenvalues to track")
    args = parser.parse_args(argv)

    # config
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = dict(DEFAULTS)

    # apply CLI overrides, then (re)validate the merged config
    overrides = {key: getattr(args, key)
                 for key in ("n", "dim", "seed", "window", "k")
                 if getattr(args, key) is not None}
    cfg.update(overrides)
    cfg = _validate_config(cfg)

    # output dir
    if args.output_dir:
        outdir = str(_validate_output_dir(args.output_dir))
    else:
        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "output")
    outdir = str(pathlib.Path(outdir).resolve())
    os.makedirs(outdir, mode=0o755, exist_ok=True)

    N, D, seed = int(cfg["n"]), int(cfg["dim"]), int(cfg["seed"])
    run_clean = args.clean or (not args.clean and not args.tamper)
    run_tamper = args.tamper or (not args.clean and not args.tamper)

    log.info("=== Generating streams ===")

    if run_clean:
        clean = generate_clean_stream(N, D, seed=seed)
        log.info("=== Clean (append-only) stream ===")
        run_scenario("clean_append_only", clean, outdir, cfg)

    if run_tamper:
        tampered = generate_tampered_stream(N, D, seed=seed)
        log.info("=== Tampered stream ===")
        run_scenario("tampered_stream", tampered, outdir, cfg)

    # demonstrate Merkle tamper detection
    log.info("=== Merkle tamper-detection demo ===")
    clean_demo = generate_clean_stream(200, D, seed=seed)
    scorer = HybridAnomalyScorer(dim=D, window=int(cfg["window"]), k=int(cfg["k"]))
    for x in clean_demo:
        scorer.score(x)
    log.info("  Chain valid before tamper: %s", scorer.spectral.verify_chain())
    # corrupt a middle record's eigenvalues
    mid = len(scorer.spectral.chain) // 2
    scorer.spectral.chain[mid].eigenvalues[0] += 999.0
    log.info("  Chain valid after tamper:  %s", scorer.spectral.verify_chain())

    log.info("Done.")


if __name__ == "__main__":
    main()
