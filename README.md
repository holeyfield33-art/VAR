# VAR – Verified Anomaly Recognition

**Holeyfield Unitarity Lab v1.0** — Rolling spectral invariants, PLL-style drift monitoring, and hybrid anomaly scoring with Merkle-authenticated sequence storage.

**Status:** Validated research prototype — detects spectral anomalies (Cohen's d up to ~1.45 at window=512), with a validated Merkle integrity chain. Candidate for consolidation into [unitarity-lab](https://github.com/holeyfield33-art/unitarity-lab) as a spectral-monitoring + integrity module.

> *Research prototype.*  Complements (does not replace) cryptographic
> integrity mechanisms.  Spectral fingerprinting is inspired by
> Riemann/GUE spectral universality — these motivations are conceptual,
> not operational.

## Modules

| Module | Purpose |
|---|---|
| `var/spectral.py` | Rolling Wasserstein-2 spectral invariant with incremental top-k eigenvalue tracking (subspace iteration + periodic full recompute) and Merkle-linked hash chain |
| `var/pll_monitor.py` | Streaming PLL-style drift monitor with hashed phase projection, adaptive σ-thresholds (τ_stable, τ_capture), hysteresis, and cycle-slip reset |
| `var/hybrid_scorer.py` | Hybrid anomaly scorer fusing short/long heat-kernel drift with pole-based W2 drift; visualises lock/rupture transitions |
| `var/simulate.py` | Simulation driver with `argparse` CLI — clean, tampered, and Merkle-tamper-detection demos |
| `config.yaml` | Central YAML config for all tunable parameters |
| `tests/test_var.py` | Unit tests (pytest) covering spectral, PLL, and hybrid modules |

## Quick start

```bash
pip install -r requirements.txt
python var/simulate.py                      # both scenarios
python var/simulate.py --clean              # clean stream only
python var/simulate.py --tamper             # tampered stream only
python var/simulate.py --output_dir results # custom output folder
python var/simulate.py --config config.yaml # load params from YAML
```

Output plots are written to `output/` (or the directory specified by `--output_dir`).

Run tests:

```bash
pytest tests/ -v
```

## Architecture

```
Event stream
    │
    ▼
┌──────────────────────────────┐
│  RollingW2SpectralMonitor    │  sliding window → incremental top-k eigen
│  (var/spectral.py)           │  → W2 drift → Merkle chain
└──────────┬───────────────────┘
           │  eigenvalues + W2
           ▼
┌──────────────────────────────┐
│  HybridAnomalyScorer         │  heat-kernel Δh(t_s), Δh(t_l) + W2
│  (var/hybrid_scorer.py)      │  → z-score fusion → scalar anomaly score
└──────────┬───────────────────┘
           │  3-d drift feature f = [z(W2), z(Δh_short), z(Δh_long)]
           ▼
┌──────────────────────────────┐
│  PLLDriftMonitor             │  hashed phase projection → phase error
│  (var/pll_monitor.py)        │  → adaptive σ thresholds → state machine
└──────────────────────────────┘
           │
    LOCKED / CAPTURE / UNLOCKED
```

## Incremental top-k eigenvalue update

`IncrementalTopKEigen` uses **subspace iteration** (orthogonal iteration)
to maintain the top-k eigenvalues of a sliding-window covariance in
O(k² d) per step:

1. Project the covariance into the (k+p)-dim subspace of current
   eigenvectors + *p* oversampling columns (default p=2).
2. QR-factorise the image, solve the small Rayleigh-Ritz eigenproblem.
3. Rotate basis and re-orthonormalise.

**Periodic full recompute** (default every 100 steps via
`scipy.linalg.eigh`) flushes accumulated numerical error.  For very
large *d*, `scipy.sparse.linalg.svds` or randomized SVD variants can
replace the explicit subspace iteration.

### Pseudocode

```
FUNCTION IncrTopK(V_k, Λ_k, u_add, u_del, n):
    FOR u, sign IN [(u_add, +1/n), (u_del, -1/n)]:
        z  ← V_k^T u
        r  ← u - V_k z
        ρ  ← ‖r‖
        IF ρ > ε:
            r̂ ← r / ρ
            H ← [[diag(Λ_k) + sign·z zᵀ,  sign·ρ z],
                  [sign·ρ zᵀ,             sign·ρ² ]]
            vals, vecs ← eigh(H)
            idx ← argsort(vals)[-k:]
            Λ_k ← vals[idx]
            V_k  ← [V_k | r̂] @ vecs[:, idx]
        ELSE:
            Λ_k ← eigenvalues(diag(Λ_k) + sign·z zᵀ)[-k:]
    RETURN V_k, Λ_k
```

## Merkle chain integrity

Each spectral snapshot is SHA-256 committed as:

```
record_i.hash = SHA256( prev_hash ‖ json(eigenvalues + [w2_dist]) ‖ seq )
```

JSON encoding ensures cross-platform reproducibility (avoids endian /
dtype variance of raw `tobytes`).  Tampering any record invalidates all
successors — verified in O(n) full-chain or O(1) incremental.

## PLL drift monitor

The feature vector fed into the PLL is explicitly:

```
f = [z(W2_drift),  z(Δh_short),  z(Δh_long)]
```

where `z(·)` is a rolling z-score.  Phase is computed as
`θ = atan2(a·f, b·f)` using deterministic random projections.
The VCO (EMA of θ) tracks expected phase; deviations drive state
transitions through **hysteresis** (configurable consecutive-tick
count) to suppress flapping.  On large phase jumps (|Δθ| > π), the
VCO snaps to observed phase (cycle-slip reset) for fast re-acquisition.

## Configuration

All tunable parameters are centralised in `config.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `window` | 256 | Sliding-window size |
| `k` | 8 | Top-k eigenvalues |
| `recalc_period` | 100 | Full eigendecomp cadence |
| `t_short` | 0.1 | Short heat-kernel diffusion time |
| `t_long` | 10.0 | Long heat-kernel diffusion time |
| `tau_stable` | 2.0 | σ multiplier: locked→capture |
| `tau_capture` | 4.0 | σ multiplier: capture→unlocked |
| `z_window` | 48 | Z-score rolling window |

## Measured Results

Window/k parameter sweep (5 seeds, covariance anomalies vs isotropic baseline):

| Window | Cohen's d | FP rate | Verdict |
|--------|-----------|---------|---------|
| 64  | ~0.4–0.5 | ~2% | Weak — too small |
| 128 | ~0.83–0.88 | ~3% | Moderate |
| 256 | ~0.89–1.01 | ~3% | Strong |
| 512 (k=8) | ~1.45 | ~1.1% | Strong + low false positives |

**Window is the dominant parameter** (k plateaus quickly). Use window ≥256 for reliable
detection. Validated findings:
- Detects spectral / covariance anomalies (strong at window ≥256).
- Does NOT detect mean shifts (by design — covariance/structure monitor).
- Merkle tamper-detection validated: corrupting any committed record flips
  `verify_chain()` True→False.
- False-positive rate low (~1–3%) across all configs.

## Limitations

* **Window sensitivity.** Detection quality is window-dependent: weak at window=64
  (d≈0.4), strong at window≥256 (d≈1.0+). The default config now ships window=256.
  Detects covariance/spectral anomalies, not mean shifts.
* **Stationarity assumption.** Healthy-baseline PLL thresholds assume
  roughly stationary covariance under normal conditions.  Sustained
  workload changes (e.g., seasonal traffic) require periodic
  recalibration.
* **Prototype scope.** No fail-closed runtime assertions; real
  deployment needs domain-specific baseline calibration.
* **Branding.** "Holeyfield Unitarity" and "spectral fingerprints" are
  evocative labels; Riemann/GUE motivations remain inspirational, not
  operational.

## License

MIT — see [LICENSE](LICENSE).