"""
resona.thermal — finite-temperature quantum reads on top of `apply`.

Quantum typicality: ONE random vector evolved in imaginary time,
|ψ_β⟩ = e^{−βH/2}|r⟩, already carries thermal expectation values with error
~ 1/√(D_eff) (D_eff = the thermal participation dimension) — no
diagonalization, no density matrix, no sign problem.  Three functions:

    state(Hmv, beta, N)          →  (ψ_β normalized, weight ‖e^{−βH/2}r‖²)
    expect(Hmv, Omv, beta, N)    →  ⟨O⟩_β  (probe-averaged, with stderr)
    correlator(Hmv, Omv, beta, ts, N) → C(t) = ⟨O(t) O⟩_β  (complex array)

C(t)'s Fourier transform is the spectral function S(ω) — the bread of
condensed-matter response theory, matrix-free at sizes where dense
diagonalization is dead.

HONEST LIMITS.  Typicality error decays with the EFFECTIVE thermal dimension,
not raw 2^L — at very low temperature (β large, few occupied states) the
estimator degrades toward a ground-state projector and needs more probes (the
stderr reports this).  Krylov imaginary/real-time steps inherit `apply`'s k
budget: large β·‖H‖ or t·‖H‖ may need larger k — verified against dense
ground truth in tests on small chains.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from .spectral import apply as _apply

__all__ = ["state", "expect", "correlator"]


def state(Hmv: Callable, beta: float, N: int, seed: int = 0,
          k: int = 64) -> tuple[np.ndarray, float]:
    """|ψ_β⟩ = e^{−βH/2}|r⟩ (normalized) and its weight ‖e^{−βH/2}r‖².

    The weight is the probe's share of the partition function:
    Z ≈ N · E_r[weight]."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(N) / np.sqrt(N)
    psi = _apply(Hmv, lambda lam: np.exp(-0.5 * beta * lam), r, k=k)
    w = float(np.real(np.vdot(psi, psi)))
    w = max(w, np.finfo(float).tiny)                        # floor: large β underflow
    return psi / np.sqrt(w), w * N


def expect(Hmv: Callable, Omv: Callable, beta: float, N: int, probes: int = 8,
           k: int = 64, seed: int = 0) -> tuple[float, float]:
    """⟨O⟩_β = Tr[O e^{−βH}]/Z by typicality, probe-averaged.

    Returns (value, stderr) — the honest pair, like `trace(with_err=True)`."""
    if probes < 1:
        raise ValueError("probes must be >= 1")
    vals, wts = [], []
    for p in range(probes):
        psi, w = state(Hmv, beta, N, seed=seed + p, k=k)
        vals.append(float(np.real(np.vdot(psi, Omv(psi)))))
        wts.append(w)
    vals, wts = np.array(vals), np.array(wts)
    mean = float(np.sum(vals * wts) / np.sum(wts))
    if probes < 2:
        return mean, float("nan")
    dev = (vals - mean) * wts / wts.mean()
    return mean, float(np.std(dev, ddof=1) / np.sqrt(probes))


def _evolve_all(Hmv, v, ts, k, tol):
    """e^{−iHt}·v for every t in ts from ONE Lanczos basis of v (H Hermitian):
    columns of an (N, len(ts)) array, or None if the a-posteriori Krylov
    error β_k·|e_kᵀ e^{−iT t} e₁| exceeds tol·‖v‖ at some t."""
    from .spectral import _lanczos_core
    nv = float(np.linalg.norm(v))
    al, be, V = _lanczos_core(Hmv, np.asarray(v, complex) / nv, k + 1, True)
    m = len(al)
    if m > k:                                   # no breakdown: estimate the error
        beta_k = float(be[k - 1])
        al, be, V, m = al[:k], be[:k - 1], V[:, :k], k
    else:
        beta_k = 0.0                            # invariant subspace: exact
    T = np.diag(al) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1)
    th, U = np.linalg.eigh(T)
    C = U @ (np.exp(-1j * th[:, None] * ts[None, :]) * U[0, :, None])   # (m, nt)
    if beta_k * float(np.max(np.abs(C[-1]))) > tol:
        return None
    return nv * (V @ C)


def _correlator_one_basis(Hmv, Omv, beta, ts, N, probes, k, seed, tol=1e-12):
    """C(t) on the whole grid from one Krylov basis per vector — the basis of
    ψ_β (and of Oψ_β) does not depend on t.  None → the caller's stepping
    path (the basis is too short for the largest t)."""
    out = np.zeros((probes, len(ts)), complex)
    wts = np.zeros(probes)
    for p in range(probes):
        psi, w = state(Hmv, beta, N, seed=seed + p, k=k)
        wts[p] = w
        phi = np.asarray(Omv(psi), complex)
        Ps = _evolve_all(Hmv, psi, ts, k, tol)
        Fs = None if Ps is None else _evolve_all(Hmv, phi, ts, k, tol)
        if Fs is None:
            return None
        for i in range(len(ts)):
            out[p, i] = np.vdot(Ps[:, i], np.asarray(Omv(Fs[:, i]), complex))
    return (out * wts[:, None]).sum(0) / wts.sum()


def correlator(Hmv: Callable, Omv: Callable, beta: float, ts, N: int,
               probes: int = 4, k: int = 64, seed: int = 0) -> np.ndarray:
    """C(t) = ⟨O(t) O⟩_β = ⟨ψ_β| e^{iHt} O e^{−iHt} O |ψ_β⟩, typicality-averaged.

    H must be Hermitian (as everywhere in this module).  The Krylov basis of
    ψ_β and of O·ψ_β does not depend on t, so by default ONE Lanczos basis
    per vector serves the whole time grid — O(probes · k) matvecs — and is
    used only when its a-posteriori error β_k·|e_kᵀe^{−iTt}e₁| stays below
    1e-12 at every t; otherwise (t·‖H‖ too large for k) the per-step
    Krylov evolution below is used.  FFT C(t) for the spectral function S(ω)."""
    ts = np.asarray(ts, float)
    fast = _correlator_one_basis(Hmv, Omv, beta, ts, N, probes, k, seed)
    if fast is not None:
        return fast
    dts = np.diff(ts)
    uniform = len(ts) > 1 and np.allclose(dts, dts[0])
    out = np.zeros((probes, len(ts)), complex)
    wts = np.zeros(probes)
    for p in range(probes):
        psi, w = state(Hmv, beta, N, seed=seed + p, k=k)
        wts[p] = w
        phi = np.asarray(Omv(psi), complex)
        if uniform:
            # incremental stepping: ONE Δt-evolution per time point instead of
            # evolving from t=0 each time — O(len(ts)) instead of O(len(ts)²)
            # matvecs; per-step Krylov error ~1e-12 accumulates linearly and
            # stays far below the typicality noise
            dt = float(dts[0])
            step = lambda v: _apply(Hmv, lambda lam: np.exp(-1j * dt * lam),
                                   v, k=k, hermitian=False)
            psi_t, phi_t = psi.astype(complex), phi
            if ts[0] != 0.0:
                # grid starts at t0≠0: evolve the β-state pair to t0 BEFORE the
                # incremental loop, else i=0 would report C(t−ts[0]).
                t0 = float(ts[0])
                evolve0 = lambda v: _apply(Hmv,
                                           lambda lam: np.exp(-1j * t0 * lam),
                                           v, k=k, hermitian=False)
                psi_t, phi_t = evolve0(psi_t), evolve0(phi_t)
            for i, t in enumerate(ts):
                if i > 0:
                    psi_t, phi_t = step(psi_t), step(phi_t)
                out[p, i] = np.vdot(psi_t, np.asarray(Omv(phi_t), complex))
        else:
            for i, t in enumerate(ts):
                if t == 0.0:
                    psi_t, phi_t = psi.astype(complex), phi
                else:
                    psi_t = _apply(Hmv, lambda lam: np.exp(-1j * t * lam),
                                  psi.astype(complex), k=k, hermitian=False)
                    phi_t = _apply(Hmv, lambda lam: np.exp(-1j * t * lam),
                                  phi, k=k, hermitian=False)
                out[p, i] = np.vdot(psi_t, np.asarray(Omv(phi_t), complex))
    return (out * wts[:, None]).sum(0) / wts.sum()
