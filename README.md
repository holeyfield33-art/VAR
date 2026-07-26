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
| `var_spectral/spectral.py` | Rolling Wasserstein-2 spectral invariant with incremental top-k eigenvalue tracking (subspace iteration + periodic full recompute) and Merkle-linked hash chain |
| `var_spectral/detector.py` | **Primary** rupture detector: calibrated healthy-baseline threshold on the W2 drift signal, with hysteresis. Emits lock/rupture events |
| `var_spectral/pll_monitor.py` | *Secondary / experimental* PLL-style drift monitor (hashed phase projection, adaptive σ-thresholds, hysteresis, cycle-slip reset). Retained for state colouring — see note below |
| `var_spectral/hybrid_scorer.py` | Hybrid anomaly scorer fusing short/long heat-kernel drift with pole-based W2 drift; drives the spectral rupture detector and visualises lock/rupture transitions |
| `var_spectral/simulate.py` | Simulation driver with `argparse` CLI — clean, tampered, and Merkle-tamper-detection demos |
| `config.yaml` | Central YAML config for all tunable parameters |
| `tests/` | Pytest suite (130 tests) covering spectral, detector, PLL, hybrid, CLI, security, and end-to-end scenarios |

## Naming

| | |
|---|---|
| GitHub repository | `VAR` |
| PyPI distribution | `var-spectral` |
| Python import | `var_spectral` |

Before 1.1.0 both the distribution and the import package were called `var`.
That name is taken on PyPI by an unrelated project (portfolio Value-at-Risk,
[ibaris/VaR](https://github.com/ibaris/VaR)) which also installs a top-level
`var/` package — so `pip install var` fetched the wrong code, and in an
environment holding both, `from var.detector import ...` resolved
unpredictably.

Legacy call sites can opt into an `import var` alias:

```python
import var_spectral.compat          # registers the alias, warns once
from var.detector import SpectralRuptureDetector
```

The alias is registered at runtime rather than shipped as a `var/` directory,
so installing this package can never shadow the other project. New code should
import `var_spectral` directly.

## Quick start

```bash
pip install -r requirements.txt
python -m var_spectral.simulate                      # both scenarios
python -m var_spectral.simulate --clean              # clean stream only
python -m var_spectral.simulate --tamper             # tampered stream only
python -m var_spectral.simulate --output_dir results # custom output folder
python -m var_spectral.simulate --config config.yaml # load params from YAML
```

`simulate.py` bootstraps its own import path, so the commands above work
straight from a checkout (no `pip install -e .` required).

Common parameters can also be overridden directly on the CLI — these win
over both the built-in defaults and any `--config` file:

```bash
python -m var_spectral.simulate --tamper --n 1200 --window 128 --k 8 --seed 3
# --n, --dim, --seed, --window, --k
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
┌────────────────────────────────────┐
│  RollingW2SpectralMonitor          │  sliding window → incremental top-k eigen
│  (var_spectral/spectral.py)        │  → W2 drift → Merkle chain
└──────────┬─────────────────────────┘
           │  eigenvalues + W2
           ▼
┌────────────────────────────────────┐
│  HybridAnomalyScorer               │  heat-kernel Δh(t_s), Δh(t_l) + W2
│  (var_spectral/hybrid_scorer.py)   │  → z-score fusion → scalar anomaly score
└──────────┬─────────────────────────┘
           │  3-d drift feature f = [z(W2), z(Δh_short), z(Δh_long)]
           ▼
┌────────────────────────────────────┐
│  SpectralRuptureDetector  PRIMARY  │  calibrated healthy baseline on W2 drift
│  (var_spectral/detector.py)        │  → μ + rupture_sigma·σ threshold + hysteresis
└──────────┬─────────────────────────┘
           │        (PLLDriftMonitor runs in parallel as a secondary,
           │         experimental signal used only for plot colouring)
           ▼
      LOCK / RUPTURE events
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

## Rupture detection (primary)

Ruptures and locks are driven by the **calibrated spectral rupture
detector** (`var_spectral/detector.py`) operating directly on the Wasserstein-2
drift signal — the signal validated in *Measured Results*:

1. **Warm up.** Skip the first `warmup` samples. The W2 drift is only
   stationary once the sliding window is *full*; while it fills, each new
   vector is a large fraction of the buffer and the drift is inflated
   (~3× the steady-state level at half-fill). `warmup` defaults to the
   spectral `window` so calibration never sees that transient.
2. **Calibrate.** Over the next `calib_len` samples, estimate a **robust**
   baseline — median and MAD (median absolute deviation) — so a single
   glitch can't inflate the threshold the way mean/σ would.
3. **Detect.** Flag a sample as elevated when
   `w2 > median + rupture_sigma · (1.4826 · MAD)`. A **rupture** fires once
   elevation holds for `rupture_hysteresis` consecutive samples; a **lock**
   fires when the signal settles back below threshold for the same span.

This deliberately uses a *fixed* healthy baseline rather than a fully
adaptive rolling z-score, which would re-baseline onto a sustained anomaly
and erase it. It requires **`warmup + calib_len` healthy samples before any
anomaly** (the stationarity assumption made concrete); if the stream is
shorter the detector stays silent and reports `calibrated is False` rather
than firing on a mis-calibrated threshold. This is why the demo ships
`n = 1200` (healthy prefix `n//3 = 400 > 256 + 100`).

> **Calibrating on the transient inflates the threshold.** An earlier
> version calibrated over samples 10–150 regardless of `window`; for
> `window = 256` that is entirely within the window-fill transient, so the
> baseline `σ` was ~8× too large and *real, subtle* anomalies at steady
> state were silently missed. Tying `warmup` to `window` fixed this and, as
> a side effect, made every benchmark seed fire (previously seed 0 was
> missed).

> **Note on the PLL.** The `PLLDriftMonitor` is retained as a *secondary,
> experimental* signal (state colouring in plots). Its phase projection
> `θ = atan2(a·f, b·f)` is scale-invariant, so a coordinated magnitude
> spike — exactly what a covariance anomaly produces — barely moves the
> phase and does not reliably trigger ruptures. Detection is therefore
> anchored on the spectral drift detector above.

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
| `tau_stable` | 2.0 | σ multiplier: locked→capture (PLL, secondary) |
| `tau_capture` | 4.0 | σ multiplier: capture→unlocked (PLL, secondary) |
| `z_window` | 48 | Z-score rolling window |
| `rupture_sigma` | 6.0 | Rupture threshold in robust-σ (1.4826·MAD) above the baseline median |
| `rupture_hysteresis` | 3 | Consecutive elevated samples before a rupture fires |
| `calib_len` | 100 | Post-warmup healthy samples used to calibrate the baseline (warmup = `window`) |

The rupture detector calibrates only after the sliding window is full
(`warmup = window`), so the demo `n` (1200) is sized to give
`window + calib_len` healthy samples before the injected anomaly at `n//3`.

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
- End-to-end demo demonstrates detection: with default params the tampered
  stream produces spectral ruptures while the clean stream produces none
  (verified across seeds 0–4; guarded by `tests/test_e2e.py`).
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