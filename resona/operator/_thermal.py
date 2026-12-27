"""
resona.operator — finite-temperature quantum reads on top of `apply`.

Quantum typicality: ONE random vector evolved in imaginary time,
|ψ_β⟩ = e^{−βH/2}|r⟩, already carries thermal expectation values with error
~ 1/√(D_eff) (D_eff = the thermal participation dimension) — no
diagonalization, no density matrix, no sign problem.  Three functions:

    state(Hmv, beta, N)          →  (ψ_β normalized, weight N·‖e^{−βH/2}r‖²)
    expect(Hmv, Omv, beta, N)    →  ⟨O⟩_β  (probe-averaged, with stderr)
    correlator(Hmv, Omv, beta, ts, N) → C(t) = ⟨O(t) O⟩_β  (complex array)

C(t)'s Fourier transform is the spectral function S(ω) — the bread of
condensed-matter response theory, matrix-free at sizes where dense
diagonalization is dead.

Limits.  Typicality error decays with the EFFECTIVE thermal dimension,
not raw 2^L — at very low temperature (β large, few occupied states) the
estimator degrades toward a ground-state projector and needs more probes (the
stderr reports this).  Krylov imaginary/real-time steps inherit `apply`'s k
budget: large β·‖H‖ or t·‖H‖ may need larger k — verified against dense
ground truth in tests on small chains.
"""
from __future__ import annotations

from .._core.errors import InvalidArgument

from typing import Callable

import numpy as np
from .._core._lanczos import _eigh_tridiag
from .._core._lanczos import apply as _apply, _thermal_state

__all__ = ["state", "expect"]


def state(Hmv: Callable, beta: float, N: int, seed: int = 0,
          k: int = 64) -> tuple[np.ndarray, float]:
    """|ψ_β⟩ = e^{−βH/2}|r⟩ (normalized) and its partition-function weight N·‖e^{−βH/2}r‖².

    The weight is an unbiased single-probe estimator of the partition function:
    Z ≈ E_r[weight]."""
    return _thermal_state(Hmv, beta, N, seed=seed, k=k)


def expect(Hmv: Callable, Omv: Callable, beta: float, N: int, probes: int = 8,
           k: int = 64, seed: int = 0) -> tuple[float, float]:
    """⟨O⟩_β = Tr[O e^{−βH}]/Z by typicality, probe-averaged.

    Returns (value, stderr) — the (value, error) pair, like `trace(with_err=True)`."""
    if probes < 1:
        raise InvalidArgument("probes must be >= 1")
    vals, log_wts = [], []
    for p in range(probes):
        psi, lw = _thermal_state(Hmv, beta, N, seed=seed + p, k=k, return_log_weight=True)
        vals.append(float(np.real(np.vdot(psi, Omv(psi)))))
        log_wts.append(lw)
    vals = np.array(vals, dtype=float)
    log_wts = np.array(log_wts, dtype=float)
    lw_max = float(np.max(log_wts))
    wts = np.exp(log_wts - lw_max)
    mean = float(np.sum(vals * wts) / np.sum(wts))
    if probes < 2:
        return mean, float("nan")
    dev = (vals - mean) * (wts / wts.mean())
    return mean, float(np.std(dev, ddof=1) / np.sqrt(probes))


