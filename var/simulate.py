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
import os
import sys
from typing import Any, Dict

import numpy as np

# allow running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from var.hybrid_scorer import HybridAnomalyScorer

# ------------------------------------------------------------------ #
#  Default parameters (overridden by config.yaml when supplied)       #
# ------------------------------------------------------------------ #
DEFAULTS: Dict[str, Any] = dict(
    n=600,
    dim=16,
    seed=7,
    window=64,
    k=6,
    t_short=0.1,
    t_long=10.0,
    tau_stable=2.0,
    tau_capture=4.0,
    z_window=48,
    recalc_period=100,
)


def load_config(path: str) -> Dict[str, Any]:
    """Load YAML config, falling back to defaults for missing keys."""
    import yaml  # deferred so yaml is optional if not using --config

    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in raw.items() if k in DEFAULTS})
    return cfg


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
    )

    for x in stream:
        scorer.score(x)

    # verify Merkle chain
    chain_ok = scorer.spectral.verify_chain()
    tag = "PASS" if chain_ok else "FAIL"
    print(f"[{name}] Merkle chain verification: {tag}  "
          f"(records={len(scorer.spectral.chain)})")

    n_locks = sum(1 for _, k in scorer.transitions if k == "lock")
    n_ruptures = sum(1 for _, k in scorer.transitions if k == "rupture")
    print(f"[{name}] Transitions – locks: {n_locks},  ruptures: {n_ruptures}")

    fig_path = os.path.join(outdir, f"{name}.png")
    scorer.plot_transitions(title=name, save_path=fig_path)
    print(f"[{name}] Figure saved to {fig_path}")


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #

def main(argv: list[str] | None = None) -> None:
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
    args = parser.parse_args(argv)

    # config
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = dict(DEFAULTS)

    # output dir
    if args.output_dir:
        outdir = args.output_dir
    else:
        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "output")
    os.makedirs(outdir, exist_ok=True)

    N, D, seed = int(cfg["n"]), int(cfg["dim"]), int(cfg["seed"])
    run_clean = args.clean or (not args.clean and not args.tamper)
    run_tamper = args.tamper or (not args.clean and not args.tamper)

    print("=== Generating streams ===")

    if run_clean:
        clean = generate_clean_stream(N, D, seed=seed)
        print("\n=== Clean (append-only) stream ===")
        run_scenario("clean_append_only", clean, outdir, cfg)

    if run_tamper:
        tampered = generate_tampered_stream(N, D, seed=seed)
        print("\n=== Tampered stream ===")
        run_scenario("tampered_stream", tampered, outdir, cfg)

    # demonstrate Merkle tamper detection
    print("\n=== Merkle tamper-detection demo ===")
    clean_demo = generate_clean_stream(200, D, seed=seed)
    scorer = HybridAnomalyScorer(dim=D, window=int(cfg["window"]), k=int(cfg["k"]))
    for x in clean_demo:
        scorer.score(x)
    print(f"  Chain valid before tamper: {scorer.spectral.verify_chain()}")
    # corrupt a middle record's eigenvalues
    mid = len(scorer.spectral.chain) // 2
    scorer.spectral.chain[mid].eigenvalues[0] += 999.0
    print(f"  Chain valid after tamper:  {scorer.spectral.verify_chain()}")

    print("\nDone.")


if __name__ == "__main__":
    main()
