"""Rolling Wasserstein-2 spectral invariant with Merkle-linked sequence storage.

Key ideas
---------
* Maintain a sliding window of covariance matrices over a streaming event
  sequence.
* At each step, extract the top-k eigenvalues of the windowed covariance
  (the "spectral invariant").
* Compute the Wasserstein-2 distance between consecutive spectral snapshots
  as a scalar drift signal.
* Chain every snapshot into a Merkle-linked list so that any historical
  window can be verified without trusting intermediate storage.

Incremental top-k eigenvalue update
------------------------------------
Full eigen-decomposition on every append is O(d³).  We amortise the cost
via **subspace iteration** (orthogonal iteration):

1. **Subspace projection.**  Project the new covariance into the (k+p)-
   dimensional subspace spanned by the previous top eigenvectors plus a
   small oversampling block (p extra random columns for stability).  Solve
   the small (k+p)×(k+p) eigenproblem and rotate the basis accordingly.
   Cost: O(k d) matrix-vector products + O(k³) small eigensolve ≈ O(k² d)
   per step when k ≪ d.

   Alternatively, ``scipy.sparse.linalg.svds`` or a custom power method
   can replace the explicit subspace iteration for very large d.

2. **Periodic full recomputation.**  Every ``recalc_period`` steps
   (default 100; values in [50, 500] work well) we run a full
   ``scipy.linalg.eigh`` to flush accumulated numerical error.  This
   bounds worst-case angular drift of the eigenvectors to
   O(recalc_period · ε_mach · κ(C)).

Pseudocode for incremental top-k eigenvalue update
---------------------------------------------------
```
FUNCTION IncrTopK(V_k, Λ_k, u_add, u_del, n):
    # V_k  : d×k  eigenvectors     Λ_k : k  eigenvalues
    # u_add: entering vector        u_del: departing vector
    FOR u, sign IN [(u_add, +1/n), (u_del, -1/n)]:
        z  ← V_k^T u                         # project onto current basis
        r  ← u - V_k z                        # residual
        ρ  ← ‖r‖
        IF ρ > ε:
            r̂ ← r / ρ
            # Build (k+1)×(k+1) arrowhead matrix
            H ← [[diag(Λ_k) + sign·z z^T,  sign·ρ z],
                  [sign·ρ z^T,             sign·ρ²   ]]
            vals, vecs ← eigh(H)              # O(k²)
            # keep top-k
            idx ← argsort(vals)[-k:]
            Λ_k ← vals[idx]
            V_k  ← [V_k | r̂] @ vecs[:, idx]  # d×(k+1) @ (k+1)×k
        ELSE:
            # u lies in span(V_k) – cheaper path
            Λ_k ← eigenvalues(diag(Λ_k) + sign·z z^T)[-k:]
    RETURN V_k, Λ_k
```

Authenticated hash chaining (Merkle-linked list)
-------------------------------------------------
Each snapshot record contains::

    record_i = {
        seq        : i,
        eigenvalues: Λ_k,
        w2_drift   : W2(Λ_{i-1}, Λ_i),
        prev_hash  : H(record_{i-1}),
        hash       : H(seq ‖ eigenvalues ‖ w2_drift ‖ prev_hash)
    }

Verification is O(n) in chain length but O(1) per incremental check;
any single tampered record invalidates all successors.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import struct
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh
from scipy.stats import wasserstein_distance


# --------------------------------------------------------------------------- #
#  Wasserstein-2 between 1-D sorted spectra                                   #
# --------------------------------------------------------------------------- #

def wasserstein2_spectrum(a: NDArray, b: NDArray) -> float:
    """W2 distance between two sorted non-negative eigenvalue vectors.

    For 1-D discrete distributions supported on sorted values with equal
    mass at each point, W2² = (1/k) Σ (a_i - b_i)².  More sensitive to
    large individual shifts than W1.
    """
    k = min(len(a), len(b))
    aa = np.sort(a)[-k:]
    bb = np.sort(b)[-k:]
    return float(np.sqrt(np.mean((aa - bb) ** 2)))


def wasserstein1_spectrum(a: NDArray, b: NDArray) -> float:
    """W1 (Earth-Mover) distance via scipy for reference / cross-check."""
    return float(wasserstein_distance(np.sort(a), np.sort(b)))


# --------------------------------------------------------------------------- #
#  Merkle-linked snapshot record                                               #
# --------------------------------------------------------------------------- #

def _hash_record(seq: int, eigenvalues: NDArray, w2: float,
                 prev_hash: bytes) -> bytes:
    """SHA-256 commitment of a spectral snapshot.

    Payload: prev_hash ‖ json(eigenvalues.tolist() + [w2]) ‖ seq.
    The JSON encoding ensures cross-platform reproducibility of the
    eigenvalue serialisation (avoids endian / dtype variance of tobytes).
    """
    h = hashlib.sha256()
    h.update(prev_hash)
    payload = json.dumps(eigenvalues.tolist() + [w2], sort_keys=True)
    h.update(payload.encode("utf-8"))
    h.update(struct.pack(">Q", seq))
    return h.digest()


@dataclass
class SpectralRecord:
    """One link in the Merkle-chained spectral sequence."""
    seq: int
    eigenvalues: NDArray
    w2_drift: float
    prev_hash: bytes
    hash: bytes = field(init=False)

    def __post_init__(self):
        self.hash = _hash_record(
            self.seq, self.eigenvalues, self.w2_drift, self.prev_hash)

    def verify(self) -> bool:
        expected = _hash_record(
            self.seq, self.eigenvalues, self.w2_drift, self.prev_hash)
        return hmac.compare_digest(self.hash, expected)


# --------------------------------------------------------------------------- #
#  Incremental top-k eigenvalue tracker                                        #
# --------------------------------------------------------------------------- #

class IncrementalTopKEigen:
    """Maintain the top-k eigenvalues of a sliding-window covariance.

    Uses **subspace iteration** (orthogonal iteration) on the projected
    covariance to update eigenvalues in O(k² d) per step, with periodic
    full ``scipy.linalg.eigh`` recomputation every ``recalc_period`` steps
    to flush accumulated numerical error.

    Parameters
    ----------
    dim : int
        Dimensionality of vectors.
    k : int
        Number of eigenvalues to track.
    recalc_period : int
        Full recomputation interval (default 100).  Choosing a value in
        [50, 500] balances accuracy vs. throughput.
    oversample : int
        Extra columns in the subspace basis for numerical stability
        (default 2).  Larger values improve accuracy at marginal cost
        when k ≪ d.
    """

    def __init__(self, dim: int, k: int, recalc_period: int = 100,
                 oversample: int = 2):
        self.dim = dim
        self.k = min(k, dim)
        self.recalc_period = recalc_period
        self.oversample = min(oversample, max(0, dim - self.k))

        # running covariance sufficient statistics
        self._sum: NDArray = np.zeros(dim)
        self._sq: NDArray = np.zeros((dim, dim))
        self._n: int = 0
        self._step: int = 0

        # current top-k decomposition
        self.eigvals: NDArray = np.zeros(self.k)
        self.eigvecs: NDArray = np.zeros((dim, self.k))

    # -- public API -------------------------------------------------------- #

    def add(self, x: NDArray) -> None:
        """Add a new observation to the running covariance."""
        self._sum += x
        self._sq += np.outer(x, x)
        self._n += 1
        self._step += 1

    def remove(self, x: NDArray) -> None:
        """Remove an old observation from the running covariance."""
        self._sum -= x
        self._sq -= np.outer(x, x)
        self._n -= 1

    def update_spectrum(self) -> NDArray:
        """Recompute top-k eigenvalues (full or rank-update path).

        Returns the current top-k eigenvalue vector (sorted ascending).
        """
        if self._n < 1:
            self.eigvals = np.zeros(self.k)
            return self.eigvals

        cov = self._covariance()

        if self._step % self.recalc_period == 0 or self._step <= 2:
            # full decomposition
            return self._full_decomp(cov)

        # incremental path: eigendecompose in the subspace spanned by
        # the previous top-k eigenvectors (cheap when k << d)
        return self._subspace_update(cov)

    # -- internal ---------------------------------------------------------- #

    def _covariance(self) -> NDArray:
        mean = self._sum / self._n
        return self._sq / self._n - np.outer(mean, mean)

    def _full_decomp(self, cov: NDArray) -> NDArray:
        """Full eigendecomposition via scipy.linalg.eigh (O(d³))."""
        all_vals, all_vecs = eigh(cov)
        idx = np.argsort(all_vals)[-self.k:]
        self.eigvals = all_vals[idx]
        self.eigvecs = all_vecs[:, idx]
        return self.eigvals.copy()

    def _subspace_update(self, cov: NDArray) -> NDArray:
        """Subspace iteration in the span of previous eigenvectors.

        Optionally expands basis with ``oversample`` random columns for
        better capture of eigenvalue migration across the boundary.
        Cost: O((k + p)² d) where p = oversample.
        """
        V = self.eigvecs  # d × k

        # expand basis with oversampling columns for stability
        if self.oversample > 0 and self.dim > self.k:
            rng = np.random.default_rng(self._step)  # deterministic per step
            extra = rng.standard_normal((self.dim, self.oversample))
            # orthogonalise extra against V
            extra -= V @ (V.T @ extra)
            extra, _ = np.linalg.qr(extra)
            V_ext = np.hstack([V, extra[:, :self.oversample]])
        else:
            V_ext = V

        # one step of subspace iteration: Y = C V_ext, then QR
        Y = cov @ V_ext
        Q, _ = np.linalg.qr(Y)

        # Rayleigh-Ritz: solve reduced eigenproblem in Q's column space
        H = Q.T @ cov @ Q
        vals, vecs = eigh(H)
        idx = np.argsort(vals)[-self.k:]
        self.eigvals = vals[idx]
        self.eigvecs = Q @ vecs[:, idx]

        # re-orthonormalise to suppress accumulated drift
        self.eigvecs, _ = np.linalg.qr(self.eigvecs)
        return self.eigvals.copy()


# --------------------------------------------------------------------------- #
#  Rolling W2 Spectral Monitor with Merkle chain                              #
# --------------------------------------------------------------------------- #

class RollingW2SpectralMonitor:
    """Full pipeline: sliding window → incremental top-k → W2 drift → chain.

    Parameters
    ----------
    dim : int
        Dimensionality of incoming vectors.
    window : int
        Sliding-window length.
    k : int
        Number of top eigenvalues to track.
    recalc_period : int
        Full eigen-recomputation cadence.
    """

    def __init__(self, dim: int, window: int = 128, k: int = 8,
                 recalc_period: int = 100):
        self.window = window
        self.tracker = IncrementalTopKEigen(dim, k, recalc_period)
        self._buffer: deque[NDArray] = deque()
        self._prev_spectrum: Optional[NDArray] = None
        self.chain: List[SpectralRecord] = []

    # ---------------------------------------------------------------------- #

    def append(self, x: NDArray) -> SpectralRecord:
        """Ingest one vector, return the new Merkle-linked record."""
        # maintain sliding window
        self.tracker.add(x)
        self._buffer.append(x)
        if len(self._buffer) > self.window:
            old = self._buffer.popleft()
            self.tracker.remove(old)

        spectrum = self.tracker.update_spectrum()

        # Wasserstein-2 drift
        if self._prev_spectrum is not None:
            w2 = wasserstein2_spectrum(self._prev_spectrum, spectrum)
        else:
            w2 = 0.0
        self._prev_spectrum = spectrum.copy()

        # Merkle chain
        seq = len(self.chain)
        prev_hash = self.chain[-1].hash if self.chain else b"\x00" * 32
        record = SpectralRecord(seq, spectrum, w2, prev_hash)
        self.chain.append(record)
        return record

    def verify_chain(self) -> bool:
        """Walk the Merkle chain and verify every link."""
        prev = b"\x00" * 32
        for rec in self.chain:
            if rec.prev_hash != prev:
                return False
            if not rec.verify():
                return False
            prev = rec.hash
        return True

    @property
    def drift_series(self) -> NDArray:
        return np.array([r.w2_drift for r in self.chain])
