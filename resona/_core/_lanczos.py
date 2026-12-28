"""Lanczos / Gauss-quadrature kernels and the matrix-function engine.

Stochastic Lanczos quadrature (host, block BLAS-3 and device variants), the
Golub–Meurant Gauss/Radau brackets, and ``apply`` — f(A)·v by a Krylov
projection.  Shared by the operator, dynamics and free subsystems.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Callable, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from .errors import DomainError, InvalidArgument, NonFiniteInput, OperatorAccessError, PrecisionLoss, ShapeError
Operator = Any
Func = Union[Callable[[np.ndarray], np.ndarray], str]
ArrayLike = Any

from ._backend import (_ACCEL, _copy, _count, _fingerprint, _promote_vec, _safe_host_norm, _snapshot, _unit_and_norm, _as_operator, _check_finite, _colstack, _complexified, _dtype_of, _is_complex_operator, _probe_operator, _supports_block, _supports_block_xp, _xp, _zeros)
from ._funm import funm_hessenberg_e1

def _eigh_tridiag(al, be, vectors: bool = True):
    """Eigen-decomposition of the Jacobi matrix tridiag(β, α, β) (β = be[:m-1]).
    numpy LAPACK on the dense m×m matrix (m is the Krylov depth, small)."""
    al = np.asarray(al, float); m = len(al); be = np.asarray(be, float)[:m - 1]
    T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
    return np.linalg.eigh(T) if vectors else np.linalg.eigvalsh(T)

# Invariant-subspace breakdown is RELATIVE: β_j ≤ 1e-12·s_max with s_max the
# largest |α_r| + β_r seen so far on that recurrence — so the recurrence is
# homogeneous under A → cA (an absolute cut stops 1e-13·A after one step).
# s_max = 0 (A q = 0) leaves only the exact breakdown β = 0.
_BREAKDOWN = 1e-12
_APPLY_BREAKDOWN = 4.0 * float(np.finfo(float).eps)


def _breakdown(b, smax, tol: float = _BREAKDOWN):
    """True where β is an invariant-subspace breakdown at operator scale smax."""
    return b <= tol * smax


def _finite_tridiags(tridiags):
    """The per-probe (α, β[, V]) list, after refusing any non-finite coefficient."""
    for t in tridiags:
        _check_finite(t[0], t[1])
    return tridiags


def _lanczos_block(matvec, V0, k, basis=False, reorth=True, *, return_residual: bool = False,
                   breakdown_tol: float = _BREAKDOWN):
    """`probes` independent Lanczos recurrences advanced together — one BLOCK
    matvec per step (BLAS-3) instead of `probes` single matvecs.  Identical math
    per probe (same probe vectors, full reorthogonalization); returns the list
    of (alpha, beta) pairs, one per probe — or (alpha, beta, V) with each
    probe's (N, m) Krylov basis when ``basis=True`` (host path only).
    ``reorth=False``: the bare three-term recurrence — no basis is stored."""
    xp = _xp(V0)
    if xp is not None:                  # device block → device recurrence
        return _lanczos_block_xp(matvec, V0, k, xp, reorth, return_residual=return_residual)
    N, p = V0.shape
    cplx = np.iscomplexobj(V0)                                   # complex HERMITIAN: same recurrence,
    al = np.zeros((p, k)); be = np.zeros((p, max(k - 1, 1)))     # basis rows CONTIGUOUS
    m = np.full(p, k); active = np.ones(p, bool)
    smax = np.zeros(p)                                           # per-probe operator scale
    bd_out = np.zeros(p, bool)
    bs_out = np.zeros(p, float)
    with np.errstate(over="ignore"):
        n0 = np.linalg.norm(V0, axis=0)
        if np.all((n0 > 1e-145) & (n0 < 1e145)):
            Q = V0 / n0                                          # conjugated inner products, real (α, β)
        else:
            Q = np.empty((N, p), complex if cplx else float)
            for i in range(p):
                Q[:, i], _ = _unit_and_norm(V0[:, i])
        if reorth:
            V = np.zeros((p, k, N), Q.dtype); V[:, 0, :] = Q.T   # (p, k, N): each probe's
        Qprev = np.zeros((N, p), Q.dtype); b = np.zeros(p)
        for j in range(k):
            W = matvec(Q) - b * Qprev
            a_j = np.einsum('np,np->p', Q.conj(), W).real if cplx else np.einsum('np,np->p', Q, W)
            al[:, j] = np.where(active, a_j, al[:, j])
            W = W - a_j * Q
            for i in range(p if reorth else 0):                  # full reorth against
                Vi = V[i, :j + 1]                                # each probe's OWN basis:
                W[:, i] -= Vi.T @ ((Vi.conj() if cplx else Vi) @ W[:, i])   # Σ_r q_r q_r^* w
            if j < k - 1:
                nb = np.linalg.norm(W, axis=0)
                if np.all((~active) | ((nb > 1e-145) & (nb < 1e145))):
                    smax = np.maximum(smax, np.abs(a_j) + nb)
                    tiny = _breakdown(nb, smax, breakdown_tol)
                    newly_done = active & tiny
                    if return_residual and np.any(newly_done):
                        bd_out[newly_done] = True
                        bs_out[newly_done] = nb[newly_done]
                    m[newly_done] = j + 1
                    active = active & ~newly_done
                    be[:, j] = np.where(active, nb, 0.0)
                    Qn = W / np.where(tiny | (~active), 1.0, nb)
                    Qn[:, ~active] = 0.0
                else:
                    Qn = np.zeros_like(W)
                    nb = np.zeros(p, float)
                    for i in range(p):
                        if active[i]:
                            Qn[:, i], nb[i] = _unit_and_norm(W[:, i])
                    smax = np.maximum(smax, np.abs(a_j) + nb)
                    tiny = _breakdown(nb, smax, breakdown_tol)
                    newly_done = active & tiny
                    if return_residual and np.any(newly_done):
                        bd_out[newly_done] = True
                        bs_out[newly_done] = nb[newly_done]
                    m[newly_done] = j + 1
                    active = active & ~newly_done
                    be[:, j] = np.where(active, nb, 0.0)
                    Qn[:, ~active] = 0.0
                Qprev, Q = Q, Qn
                b = be[:, j]
                if reorth:
                    V[:, j + 1, :] = Q.T
            elif return_residual and np.any(active):
                for i in range(p):
                    if active[i]:
                        nb_i = _safe_host_norm(W[:, i])
                        smax_i = max(smax[i], abs(a_j[i]) + nb_i)
                        bs_out[i] = nb_i
                        if _breakdown(nb_i, smax_i, breakdown_tol):
                            bd_out[i] = True
    if basis:
        return [(al[i, :m[i]], be[i, :m[i] - 1], V[i, :m[i]].T) for i in range(p)]
    if return_residual:
        return ([(al[i, :m[i]], be[i, :m[i] - 1]) for i in range(p)],
                [(bool(bd_out[i]), float(bs_out[i])) for i in range(p)])
    return [(al[i, :m[i]], be[i, :m[i] - 1]) for i in range(p)]


def _gauss_rules(tridiags):
    """Gauss nodes and first-component weights (θ, S[0,:]²) for every (α, β)
    pair.  Equal-length Jacobi matrices (the no-breakdown norm) are
    diagonalized in ONE batched LAPACK call; ragged lengths fall back to the
    per-probe loop.  Returns a list of (theta, w0) pairs."""
    lens = [len(t[0]) for t in tridiags]
    if _ACCEL is not None and lens and min(lens) > 0:          # C99 Golub–Welsch: first row only, O(k²)
        p, m = len(lens), max(lens)
        A = np.zeros((p, m)); B = np.zeros((p, max(m - 1, 1)))
        for r, t in enumerate(tridiags):
            A[r, :lens[r]] = t[0]
            if lens[r] > 1:
                B[r, :lens[r] - 1] = np.asarray(t[1], float)[:lens[r] - 1]
        th = np.empty((p, m)); w0 = np.empty((p, m))
        _ACCEL.golub_welsch(A, B, np.asarray(lens, np.int64), th, w0)
        return [(th[r, :lens[r]].copy(), w0[r, :lens[r]].copy()) for r in range(p)]
    if len(lens) > 1 and lens[0] > 0 and all(L == lens[0] for L in lens):
        p, m = len(lens), lens[0]
        T = np.zeros((p, m, m)); i = np.arange(m)
        T[:, i, i] = np.array([t[0] for t in tridiags])
        if m > 1:
            B = np.array([t[1][:m - 1] for t in tridiags])
            T[:, i[:-1], i[1:]] = B; T[:, i[1:], i[:-1]] = B
        th, S = np.linalg.eigh(T)
        return [(th[r], S[r, 0, :] ** 2) for r in range(p)]
    out = []
    for t in tridiags:
        al, be = t[0], t[1]; kk = len(al)
        th, S = _eigh_tridiag(al, be[:kk - 1])
        out.append((th, S[0, :] ** 2))
    return out


def _lanczos_core(matvec, q, k, cplx, *, return_residual: bool = False,
                  breakdown_tol: float = _BREAKDOWN):
    """THE Lanczos loop (full reorthogonalization), consolidated in 2.0 —
    one implementation behind `_lanczos`, `_lanczos_herm` AND `apply`'s
    Hermitian branches (formerly three inline copies; the gallery ratchet
    is the bit-parity certificate of the merge).

    `q` must be UNIT (callers own the normalization — that is what keeps
    each call site bit-identical to its pre-merge inline loop).
    Returns (alpha[:m], beta[:m−1], V[:, :m]) or (..., broke_down, b_stop)."""
    N = len(q)
    V = np.zeros((N, k), complex if cplx else float)
    al = np.zeros(k); be = np.zeros(k)
    V[:, 0] = q
    qprev = np.zeros(N, complex if cplx else float); b = 0.0; m = k; smax = 0.0
    broke_down = False
    dgks = breakdown_tol < _BREAKDOWN
    with np.errstate(over="ignore", under="ignore"):
        for j in range(k):
            if cplx:
                w = np.asarray(matvec(q), complex) - b * qprev
                al[j] = float(np.real(np.vdot(q, w)))
            else:
                w = matvec(q) - b * qprev
                al[j] = float(q @ w)
            w = w - al[j] * q
            if dgks:
                s0 = float(np.vdot(w, w).real) if cplx else float(w @ w)
                nb0 = math.sqrt(s0) if 1e-290 < s0 < 1e290 else _safe_host_norm(w)
            else:
                nb0 = 0.0
            Vj = V[:, :j + 1]
            w -= Vj @ ((Vj.conj().T if cplx else Vj.T) @ w)
            sb = float(np.vdot(w, w).real) if cplx else float(w @ w)
            b = math.sqrt(sb) if 1e-290 < sb < 1e290 else _safe_host_norm(w)
            if dgks and b <= 0.5 * nb0 and b > 0.0:
                w -= Vj @ ((Vj.conj().T if cplx else Vj.T) @ w)
                sb = float(np.vdot(w, w).real) if cplx else float(w @ w)
                b = math.sqrt(sb) if 1e-290 < sb < 1e290 else _safe_host_norm(w)
            smax = max(smax, abs(al[j]) + b)
            if _breakdown(b, smax, breakdown_tol):
                broke_down = True
                m = j + 1
                break
            if j < k - 1:
                be[j] = b
                q_next = (w / b) if (1e-145 < b < 1e145) else _unit_and_norm(w)[0]
                qprev, q = q, q_next
                V[:, j + 1] = q
    if return_residual:
        return al[:m], be[:m - 1], V[:, :m], broke_down, b
    return al[:m], be[:m - 1], V[:, :m]


def _lanczos(matvec, v0, k, *, return_residual: bool = False):
    """k-step Lanczos with full reorthogonalization. Returns (alpha, beta)."""
    xp = _xp(v0)
    if xp is not None:                  # device vector → device recurrence
        return _lanczos_xp(matvec, v0, k, xp, return_residual=return_residual)
    with np.errstate(over="ignore"):
        nv = float(np.linalg.norm(v0))
    q = (v0 / nv) if (1e-145 < nv < 1e145) else _unit_and_norm(v0)[0]
    if return_residual:
        al, be, _, bd, bs = _lanczos_core(matvec, q, k, False, return_residual=True)
        return al, be, bd, bs
    al, be, _ = _lanczos_core(matvec, q, k, False)
    return al, be


def _lanczos_herm(matvec, v0, k, *, return_residual: bool = False):
    """k-step Lanczos for a complex HERMITIAN operator, full reorthogonalization.

    The recurrence runs in complex arithmetic, but Hermiticity makes the Jacobi
    tridiagonal REAL (α real by ⟨q, Hq⟩ ∈ ℝ, β ≥ 0) — so everything downstream
    (eigh of T, nodes/weights) is unchanged.  Returns (alpha, beta), real.
    """
    xp = _xp(v0)
    if xp is not None:                  # device vector → device recurrence
        return _lanczos_xp(matvec, xp.as_complex(v0), k, xp, return_residual=return_residual)
    q0 = np.asarray(v0, complex)
    with np.errstate(over="ignore"):
        nv = float(np.linalg.norm(q0))
    q = (q0 / nv) if (1e-145 < nv < 1e145) else _unit_and_norm(q0)[0]
    if return_residual:
        al, be, _, bd, bs = _lanczos_core(matvec, q, k, True, return_residual=True)
        return al, be, bd, bs
    al, be, _ = _lanczos_core(matvec, q, k, True)
    return al, be


def _topk_pairs(matvec, N, K, extra=None, seed=0, xp=None, ref=None):
    """Top-K Ritz pairs (values, vectors) from Lanczos with a stored basis
    (extremes converge first — Kaniel–Paige).  Used by `of(deflate=K)`; with
    `xp` the basis lives on ref's device and so do the returned vectors.
    When an invariant subspace closes before K directions are spanned (e.g. a
    degenerate / scalar operator), fresh orthogonal probes continue in the
    complement so all K orthonormal eigenvectors are harvested."""
    if K > N:
        raise InvalidArgument(f"deflate ({K}) cannot exceed operator dimension N ({N})")
    put = (lambda a: a) if xp is None else (lambda a: xp.asarray(a, like=ref))
    nrm = np.linalg.norm if xp is None else xp.norm
    H = (lambda M: M.T) if xp is None else (lambda M: xp.conj(M).T)
    if K == N:
        E = np.eye(N)
        Cols = [matvec(put(E[:, i])) for i in range(N)]
        M = np.column_stack([np.asarray(c) for c in Cols]) if xp is None else np.column_stack(
            [np.asarray(xp.host(c)) for c in Cols]
        )
        M = 0.5 * (M + M.T)
        lam, W = np.linalg.eigh(M)
        return lam, (W if xp is None else put(W))
    extra = extra if extra is not None else max(16, K // 2)
    k = min(N, K + extra)
    rng = np.random.default_rng(seed + 7919)
    al = np.zeros(k); be = np.zeros(k)
    q = rng.standard_normal(N); q /= np.linalg.norm(q)
    V = np.zeros((N, k)) if xp is None else xp.zeros((N, k), like=ref)
    q = put(q); V[:, 0] = q; qp = q * 0.0; b = 0.0; smax = 0.0
    q0 = q
    had_restart = False
    for j in range(k):
        w = matvec(q) - b * qp
        al[j] = float(q @ w) if xp is None else xp.rdot(q, w)
        w = w - al[j] * q
        for _ in range(2):
            w = w - V[:, :j + 1] @ (H(V[:, :j + 1]) @ w)
        b = float(nrm(w))
        _check_finite(al[j], b)
        smax = max(smax, abs(al[j]) + b)
        if j < k - 1:
            if _breakdown(b, smax):
                if j + 1 < K:
                    # Invariant subspace closed before K pairs were collected:
                    # pick a fresh random direction in V[:, :j+1]^perp (since A is
                    # symmetric, q_new^T A V[:, :j+1] = 0 so T stays tridiagonal with be[j]=0).
                    qf = put(rng.standard_normal(N))
                    for _ in range(2):
                        qf = qf - V[:, :j + 1] @ (H(V[:, :j + 1]) @ qf)
                    nf = float(nrm(qf))
                    if nf <= 1e-13:
                        k = j + 1
                        break
                    be[j] = 0.0
                    b = 0.0
                    qp = q * 0.0
                    q = qf / nf
                    V[:, j + 1] = q
                    had_restart = True
                    continue
                k = j + 1
                break
            be[j] = b; qp, q = q, w / b; V[:, j + 1] = q
    th, S = _eigh_tridiag(al[:k], be[:k - 1])
    k_got = min(K, len(th))
    idx = np.argsort(th)[-k_got:]
    scale = float(np.abs(th).max()) if len(th) else 0.0       # relative: A → cA covariant
    if b * np.abs(S[-1, idx]).max() > 1e-8 * scale and K < N:
        from ._krylov import eigsh
        return eigsh(matvec, N, k=K, which="LA", v0=q0, tol=1e-10)
    X = V[:, :k] @ put(S[:, idx])
    if K > 1 and k_got == K and K < N:
        # one start vector sees one direction per eigenspace: complete the
        # copies of multiple top eigenvalues by deflated continuation.
        from ._krylov import _complete_multiplicity
        if had_restart:
            AX = np.column_stack([matvec(X[:, i]) for i in range(K)]) if xp is None else xp.mod.stack(
                [matvec(X[:, i]) for i in range(K)], axis=1
            )
        else:
            AX = X * put(th[idx]) + w[:, None] * put(S[-1, idx])[None, :]
        o = idx[::-1]                                         # wanted order: descending
        lam, Xc, _ = _complete_multiplicity(matvec, N, K, "LA", th[o], X[:, ::-1] if xp is None
                                            else X[:, list(range(K - 1, -1, -1))],
                                            AX[:, ::-1] if xp is None
                                            else AX[:, list(range(K - 1, -1, -1))],
                                            1e-10, scale,
                                            T0=np.diag(al[:k]) + np.diag(be[:k - 1], 1)
                                            + np.diag(be[:k - 1], -1))
        a = np.argsort(lam)
        return lam[a], Xc[:, a] if xp is None else Xc[:, [int(i) for i in a]]
    return th[idx], X


def _kpm_tridiags(matvec, N, k, probes, rng, block, xp=None, ref=None):
    """KPM harvest: Chebyshev moments (NO reorthogonalization — the O(N·k²)
    term vanishes, stable at thousands of moments), Jackson-damped density per
    probe, Gauss nodes via the measure's own recurrence (`from_measure`).
    Returns the per-probe (α, β) list, same contract as the Lanczos engines."""
    put = (lambda a: a) if xp is None else (lambda a: xp.asarray(a, like=ref))
    cdot = ((lambda X, Y: np.einsum('np,np->p', X, Y)) if xp is None
            else (lambda X, Y: xp.colsum(X * Y)))             # per-probe ⟨v, T_m v⟩ → host
    M = max(4 * k, 256)                                   # moment count
    s0_tris = _finite_tridiags([_lanczos(matvec, put(rng.standard_normal(N)), 12) for _ in range(2)])
    ths = np.concatenate([_eigh_tridiag(al, be, vectors=False) for al, be in s0_tris])
    lo, hi = ths.min(), ths.max()
    pad = 0.06 * (hi - lo) + (1e-12 * max(abs(lo), abs(hi)) or 1e-12)   # relative: A → cA covariant
    lo, hi = lo - pad, hi + pad
    c, h = 0.5 * (hi + lo), 0.5 * (hi - lo)
    jj = np.arange(M + 1)
    g = ((M - jj + 1) * np.cos(np.pi * jj / (M + 1))
         + np.sin(np.pi * jj / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)
    G = 2048
    xs = np.cos((np.arange(G) + 0.5) * np.pi / G)          # Chebyshev nodes = the DCT-III grid
    Vp = rng.standard_normal((N, probes))
    Vp /= np.linalg.norm(Vp, axis=0)
    Vp = put(Vp)
    MU = np.empty((M + 1, probes))
    if block:
        tilde = lambda X: (matvec(X) - c * X) / h
        T0, T1 = Vp, tilde(Vp)
        MU[0] = cdot(Vp, T0)
        MU[1] = cdot(Vp, T1)
        for m in range(2, M + 1):
            T0, T1 = T1, 2.0 * tilde(T1) - T0
            MU[m] = cdot(Vp, T1)
    else:
        tilde = lambda v: (matvec(v) - c * v) / h
        for p in range(probes):
            v = Vp[:, p]
            t0, t1 = v, tilde(v)
            MU[0, p] = float(v @ t0); MU[1, p] = float(v @ t1)
            for m in range(2, M + 1):
                t0, t1 = t1, 2.0 * tilde(t1) - t0
                MU[m, p] = float(v @ t1)
    # Jackson-damped density at the nodes: y_s = Σ_j coef_j cos(jπ(2s+1)/2G) is a DCT-III —
    # one FFT of length 2G for all probes (terms j ≥ 2G fold by periodicity of e^{i2πjs/2G})
    coef = (MU * g[:, None]).T; coef[:, 1:] *= 2.0               # (probes, M+1)
    b = np.zeros((probes, 2 * G), complex)
    np.add.at(b, (slice(None), jj % (2 * G)), coef * np.exp(1j * np.pi * jj / (2 * G)))
    w = np.clip((np.fft.ifft(b, axis=1)[:, :G] * (2 * G)).real, 0.0, None)
    w /= w.sum(axis=1, keepdims=True)
    lam = c + h * xs                                             # Gauss nodes per probe: Lanczos on
    return _lanczos_block(lambda X: lam[:, None] * X, np.sqrt(w).T, k)   # diag(lam), all probes in one block



def _lanczos_xp(matvec, v0, k, xp, *, return_residual: bool = False):
    """`_lanczos`/`_lanczos_herm` with the vectors living on v0's device.
    Same recurrence (full reorthogonalization), real or complex-Hermitian by
    dtype; only the scalar Jacobi coefficients (α, β) cross to the host, where
    the small k×k eigh already lives.  Returns host (alpha, beta), real."""
    N = v0.shape[0]
    V = xp.zeros((k, N), like=v0)                # device basis, rows contiguous
    alpha = np.zeros(k); beta = np.zeros(max(k - 1, 0))
    q = v0 / xp.norm(v0)
    V[0, :] = q
    qprev = xp.zeros((N,), like=v0); b = 0.0; smax = 0.0
    for j in range(k):
        w = matvec(q) - b * qprev
        a = xp.rdot(q, w); alpha[j] = a
        w = w - a * q
        Vj = V[:j + 1, :]
        w = w - Vj.T @ (xp.conj(Vj) @ w)         # full reorth, on-device
        b = xp.norm(w)
        smax = max(smax, abs(a) + b)
        if _breakdown(b, smax):
            if return_residual:
                return alpha[:j + 1], beta[:j], True, b
            return alpha[:j + 1], beta[:j]
        if j < k - 1:
            beta[j] = b
            qprev, q = q, w / b
            V[j + 1, :] = q
    if return_residual:
        return alpha, beta, False, b
    return alpha, beta


def _lanczos_block_xp(matvec, V0, k, xp, reorth=True, *, return_residual: bool = False):
    """`_lanczos_block` with the block on V0's device: one block matvec per
    step, per-probe reorthogonalization on-device; only the per-step (p,)
    coefficient rows sync to the host.  Same math per probe.  Our own blocks
    (Qprev, W after the first subtraction) are updated in place — never the
    matvec's output — so a step holds ~5 (N, p) blocks besides the basis."""
    N, p = V0.shape
    Q = V0 / xp.asarray(xp.colnorms(V0), like=V0)
    Vd = None
    if reorth:
        Vd = xp.zeros((p, k, N), like=V0); Vd[:, 0, :] = Q.T
    batched = all(hasattr(Q, a) for a in ("conj", "swapaxes"))    # cupy/torch-style arrays
    al = np.zeros((p, k)); be = np.zeros((p, max(k - 1, 1)))
    Qprev = xp.zeros((N, p), like=V0); b = np.zeros(p)
    m = np.full(p, k); active = np.ones(p, bool)
    smax = np.zeros(p)                           # per-probe operator scale (host, from the synced rows)
    bd_out = np.zeros(p, bool)
    bs_out = np.zeros(p, float)
    for j in range(k):
        Qprev *= xp.asarray(b, like=V0)          # dead after this step: scaled in place
        W = matvec(Q) - Qprev
        a_j = xp.colsum(xp.mod.real(xp.conj(Q) * W))                     # Re⟨q, w⟩, conjugated
        al[:, j] = np.where(active, a_j, al[:, j])
        W -= xp.asarray(a_j, like=V0) * Q
        if not reorth:                           # three-term recurrence: nothing to store
            pass
        elif batched:                            # reorth against each probe's OWN basis:
            Vj = Vd[:, :j + 1, :]                # all probes in two batched matmuls (2 kernels
            c = xp.conj(Vj) @ W.T[:, :, None]    # per step instead of 2p), the basis read as stored
            W -= (c.swapaxes(1, 2) @ Vj)[:, 0, :].T
        else:                                    # minimal array-API backends
            for i in range(p):
                Vi = Vd[i, :j + 1, :]
                W[:, i] = W[:, i] - Vi.T @ (xp.conj(Vi) @ W[:, i])
        if j < k - 1:
            nb = xp.colnorms(W)
            smax = np.maximum(smax, np.abs(a_j) + nb)
            tiny = _breakdown(nb, smax)
            newly_done = active & tiny
            if return_residual and np.any(newly_done):
                bd_out[newly_done] = True
                bs_out[newly_done] = nb[newly_done]
            m[newly_done] = j + 1
            active = active & ~newly_done
            be[:, j] = np.where(active, nb, 0.0)
            W /= xp.asarray(np.where(tiny, 1.0, nb), like=V0)
            if not active.all():
                W *= xp.asarray(active.astype(float), like=V0)
            Qprev, Q = Q, W
            b = be[:, j]
            if reorth:
                Vd[:, j + 1, :] = Q.T
        elif return_residual and np.any(active):
            nb = xp.colnorms(W)
            smax = np.maximum(smax, np.abs(a_j) + nb)
            tiny = _breakdown(nb, smax)
            bs_out[active] = nb[active]
            bd_out[active & tiny] = True
    if return_residual:
        return ([(al[i, :m[i]], be[i, :m[i] - 1]) for i in range(p)],
                [(bool(bd_out[i]), float(bs_out[i])) for i in range(p)])
    return [(al[i, :m[i]], be[i, :m[i] - 1]) for i in range(p)]


def _harvest_xp(matvec, N, k, probes, rng, is_c, xp, ref, proj=None, *, return_residual: bool = False):
    """`of`'s harvest on ref's device: the SAME numpy probe draws as the cpu
    path, moved across once; the block matvec is used when the device matvec
    maps (N, m) blocks (verified on-device).  `proj` (deflation) projects the
    probes onto the complement, as on the host."""
    if is_c:                                     # complex Gaussian probes, same draw order
        Z = np.stack([(rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
                      for _ in range(probes)])
    else:
        Z = rng.standard_normal((probes, N))     # rows = the sequential draws
    proj = proj or (lambda X: X)
    if probes > 1 and _supports_block_xp(matvec, N, xp, ref):
        return _lanczos_block_xp(matvec, proj(xp.asarray(Z.T, like=ref)), k, xp,
                                 return_residual=return_residual)
    if return_residual:
        runs = [_lanczos_xp(matvec, proj(xp.asarray(Z[i], like=ref)), k, xp, return_residual=True)
                for i in range(probes)]
        return [(r[0], r[1]) for r in runs], [(bool(r[2]), float(r[3])) for r in runs]
    return [_lanczos_xp(matvec, proj(xp.asarray(Z[i], like=ref)), k, xp)
            for i in range(probes)]


# The stored Krylov bases of one harvest chunk stay under this many bytes:
# probes are harvested in chunks (same draws, same per-probe math) when
# probes·k·N·itemsize would exceed it.  Fixed, so results never depend on how
# much memory happens to be free.
_WORKSPACE = 1 << 30


def _harvest_chunked(mv, N, k, probes, chunk, rng, is_c, xp, ref, proj, reorth, *, return_residual: bool = False):
    """`of`'s harvest in probe chunks of `chunk`, every chunk through the block
    recurrence (a column loop when `mv` is not block-capable).  The draws are
    the ones the unchunked harvest makes, in the same order."""
    block = (_supports_block(mv, N) if xp is None else _supports_block_xp(mv, N, xp, ref))
    mvb = mv if block else (lambda X: _colstack([mv(X[:, i]) for i in range(X.shape[1])]))
    out = []
    b_stops = []
    for s0 in range(0, probes, chunk):
        b = min(chunk, probes - s0)
        draw = ((lambda: (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2))
                if is_c else (lambda: rng.standard_normal(N)))
        V0 = _zeros((N, b), complex if is_c else _dtype_of(ref) if xp is not None else float, ref)
        for i in range(b):                       # one probe at a time: the host holds one N-vector
            V0[:, i] = draw() if xp is None else xp.asarray(draw(), like=V0)
        if return_residual:
            tri_c, bs_c = _lanczos_block(mvb, V0 if proj is None else proj(V0), k, reorth=reorth,
                                         return_residual=True)
            out += tri_c
            b_stops += bs_c
        else:
            out += _lanczos_block(mvb, V0 if proj is None else proj(V0), k, reorth=reorth)
    if return_residual:
        return out, b_stops
    return out


def _coalesce(theta, w, rtol=1e-10):
    """Merge numerically equal Ritz values into one node at their weighted mean,
    weights summed (total mass and first moment exact).  Without
    reorthogonalization a converged eigenvalue returns as several copies
    (Paige) that agree to ~1e-14 relative and split its weight; merged, the
    rule reads like the reorthogonalized one.  Ritz values with zero weight
    (≤ 1e-28: a copy still in transit, the spurious kind of Cullum–Willoughby)
    carry nothing to any read and are dropped."""
    keep = w > 1e-28
    theta, w = theta[keep], w[keep]
    o = np.argsort(theta); theta, w = theta[o], w[o]
    scale = max(float(np.abs(theta).max()), 1e-300)
    cuts = np.r_[0, np.nonzero(np.diff(theta) > rtol * scale)[0] + 1]
    W = np.add.reduceat(w, cuts)
    T = np.add.reduceat(w * theta, cuts)
    return np.where(W > 0, T / np.where(W > 0, W, 1.0), theta[cuts]), W


def _ldexp_vec(arr, exp2: int, xp=None):
    """Scale host or device vector by 2**exp2 without intermediate float64 overflow."""
    if exp2 == 0:
        return arr
    if xp is None:
        arr = np.asarray(arr)
        with np.errstate(over="ignore", under="ignore"):
            out = (np.ldexp(arr.real, exp2) + 1j * np.ldexp(arr.imag, exp2)
                   if np.iscomplexobj(arr) else np.ldexp(arr, exp2))
        return out
    rem = int(exp2)
    out = arr
    while rem != 0:
        step = max(-1000, min(1000, rem))
        out = out * math.ldexp(1.0, step)
        rem -= step
    return out


def _eval_lanczos_func_coeffs(theta, S, f, nv: float, exp_scale=None):
    """Return ``(coeff_mant, total_exp2)`` for ``nv * S @ (f(theta) * S[0, :])``
    separating base-2 exponents when ``exp_scale is not None`` so large positive
    or negative eigenvalues combine cleanly with ``nv`` before float64 clamping."""
    if exp_scale is None:
        fth = np.asarray(f(theta))
        if not np.iscomplexobj(fth):
            fth = fth.astype(float)
        nv_mant, exp2_v = math.frexp(float(nv))
        return nv_mant * (S @ (fth * S[0, :])), exp2_v
    sc = complex(exp_scale)
    nv_mant, exp2_v = math.frexp(float(nv))
    re_vals = sc.real * theta
    re_max = float(np.max(re_vals))
    k_exp2 = int(math.floor(re_max / math.log(2.0)))
    sh_re = (re_vals - k_exp2 * _LN2_HI) - k_exp2 * _LN2_LO
    with np.errstate(under="ignore"):
        if sc.imag == 0.0:
            fth = np.exp(sh_re)
        else:
            fth = np.exp(sh_re + 1j * (sc.imag * theta))
    return nv_mant * (S @ (fth * S[0, :])), k_exp2 + exp2_v


def _apply_xp(matvec, f, v, k, hermitian, xp, *, exp_scale=None):
    """`apply` with v on its own device: the Krylov basis and every O(N) op
    stay on the device; only the small projected eigenproblem visits the host.
    Returns an array on v's device (complex for the Arnoldi path)."""
    v = _promote_vec(v, complex_out=not hermitian)
    if len(v.shape) == 2:                        # a block of right-hand sides: column-wise
        return xp.mod.stack([_apply_xp(matvec, f, v[:, j], k, hermitian, xp, exp_scale=exp_scale)
                             for j in range(v.shape[1])], 1)
    N = int(v.shape[0])
    k = min(int(k), N)
    nv = xp.norm(v)
    if nv == 0:
        return xp.zeros(v.shape, like=v)
    if hermitian:                                # ── Lanczos (self-adjoint) ──
        q = v / nv
        if xp.iscomplex(v):                      # complex v on a possibly-real
            mv = _complexified(matvec, xp)       # A: linearity if A rejects C^N
            w0 = xp.as_complex(mv(q))
        else:
            mv = matvec                          # the first step doubles as the
            try:                                 # complex-HERMITIAN probe: a
                w0 = mv(q)                       # complex A may reject a real q
            except Exception:
                v = xp.as_complex(v); q = xp.as_complex(q)
                w0 = mv(q)
            if xp.iscomplex(w0) and not xp.iscomplex(v):  # …or promote it —
                v = xp.as_complex(v); q = xp.as_complex(q)  # complex Lanczos,
            if xp.iscomplex(v):                  # REAL tridiagonal (the host
                mv = _complexified(matvec, xp)   # contract, on the device)
                w0 = xp.as_complex(w0)
        V = xp.zeros((k, N), like=v)
        al = np.zeros(k); be = np.zeros(k); m = k
        V[0, :] = q
        qprev = xp.zeros((N,), like=v); b = 0.0; smax = 0.0
        cplx = xp.iscomplex(v)
        for j in range(k):
            w = w0 if j == 0 else (xp.as_complex(mv(q)) if cplx else mv(q))
            w = w - b * qprev
            a = xp.rdot(q, w); al[j] = a
            w = w - a * q
            nb0 = xp.norm(w)
            Vj = V[:j + 1, :]
            w = w - Vj.T @ (xp.conj(Vj) @ w)     # full reorth
            if j < k - 1:
                b = xp.norm(w)
                if b <= 0.5 * nb0 and b > 0.0:
                    w = w - Vj.T @ (xp.conj(Vj) @ w)
                    b = xp.norm(w)
                smax = max(smax, abs(a) + b)
                if _breakdown(b, smax, _APPLY_BREAKDOWN):
                    m = j + 1; break
                be[j] = b; qprev, q = q, w / b; V[j + 1, :] = q
        _check_finite(al[:m], be[:m - 1])
        theta, S = _eigh_tridiag(al[:m], be[:m - 1])
        y_mant, tot_exp2 = _eval_lanczos_func_coeffs(theta, S, f, float(nv), exp_scale=exp_scale)
        return _ldexp_vec(V[:m, :].T @ xp.asarray(y_mant, like=v), tot_exp2, xp=xp)
    v = xp.as_complex(v)                         # ── Arnoldi (general) ──
    Q = xp.zeros((k + 1, N), like=v)
    H = np.zeros((k + 1, k), complex); m = k
    Q[0, :] = v / nv
    mvc = _complexified(matvec, xp)
    smax = 0.0
    for j in range(k):
        w = _copy(xp.as_complex(mvc(Q[j, :])))
        for i in range(j + 1):                   # two-pass modified Gram-Schmidt
            hij = xp.vdot(Q[i, :], w); H[i, j] = hij
            w = w - hij * Q[i, :]
        for i in range(j + 1):
            dh = xp.vdot(Q[i, :], w); H[i, j] += dh
            w = w - dh * Q[i, :]
        h = xp.norm(w); H[j + 1, j] = h
        smax = max(smax, float(np.abs(H[:j + 2, j]).sum()))
        if _breakdown(h, smax, _APPLY_BREAKDOWN):
            m = j + 1; break
        Q[j + 1, :] = w / h
    _check_finite(H[:m + 1, :m])
    Hm = H[:m, :m]
    fHe1_mant, k_exp2 = funm_hessenberg_e1(Hm, f, exp_scale=exp_scale, return_exp2=True)
    nv_mant, exp2_v = math.frexp(float(nv))
    return _ldexp_vec(Q[:m, :].T @ xp.asarray(nv_mant * fHe1_mant, like=v), k_exp2 + exp2_v, xp=xp)


# f-families with sign-definite high derivatives on (0, ∞) — the Golub–Meurant
# certificate set: (callable, which side plain Gauss lands on, which endpoint
# the Radau rule must pin).  log/sqrt: f^(2k)<0 → Gauss OVER, Radau(a) under.
# inv: f^(2k)>0, f^(2k+1)<0 → Gauss UNDER, Radau(a) over.  exp: all derivatives
# positive → Gauss UNDER, Radau(b) over.
_FAMS = {
    "log":  (np.log,            "over",  "a"),
    "sqrt": (np.sqrt,           "over",  "a"),
    "inv":  (lambda x: 1.0 / x, "under", "a"),
    "exp":  (np.exp,            "under", "b"),
}


def _resolve_f(f):
    """Accept a callable, a family name ('log', 'inv', 'sqrt', 'exp'), or ('exp', t)."""
    if callable(f):
        return f, None
    if isinstance(f, tuple) and len(f) == 2 and isinstance(f[0], str) and f[0] == "exp":
        try:
            t_c = complex(f[1])
        except (TypeError, ValueError) as exc:
            raise InvalidArgument(f"f=('exp', t) needs a numeric exponent t; got {f[1]!r}") from exc
        if not (math.isfinite(t_c.real) and math.isfinite(t_c.imag)):
            raise NonFiniteInput("f=('exp', t) exponent t must be finite")
        t_val = float(t_c.real) if t_c.imag == 0.0 else t_c
        return (lambda x, s=t_val: np.exp(s * np.asarray(x))), ("exp", t_val)
    if f in _FAMS:
        return _FAMS[f][0], f
    raise InvalidArgument(f"unknown f family {f!r}; use a callable or one of {list(_FAMS)}")


def _gauss_value(al, be, f):
    kk = len(al)
    th, S = _eigh_tridiag(al, be[:kk - 1])
    w0 = S[0, :] ** 2
    vals = w0 * np.asarray(f(th))
    tot = complex(np.sum(vals)) if np.iscomplexobj(vals) else float(np.sum(vals))
    return tot, float(th[0]), float(th[-1])


def _rule_eval_real(al, be, func):
    kk = len(al)
    th, S = _eigh_tridiag(al, be[:kk - 1])
    w0 = S[0, :] ** 2
    ws = float(np.sum(w0))
    if ws > 0.0:
        w0 = w0 / ws
    fth = np.asarray(func(th), dtype=float)
    return float(np.sum(w0 * fth)), float(np.sum(w0 * np.abs(fth)))


# Exact Cody-Waite high/low split of ln(2): _LN2_HI has 16 zero trailing significand bits
# so (2 * e2) * _LN2_HI is exact to 0 ULP for all float64 exponents |e2| <= 2048.
from decimal import Decimal as _Decimal, localcontext as _localcontext
_LN2_HI = float.fromhex("0x1.62e42fefa0000p-1")
with _localcontext() as _ctx:
    _ctx.prec = 64
    _LN2_LO = float(_Decimal(2).ln() - _Decimal.from_float(_LN2_HI))


def _shift_exp_ldexp(nodes, anchor: float) -> Tuple[np.ndarray, int]:
    """Return ``(u, k_exp2)`` with ``exp(nodes) == exp(u) * 2**k_exp2`` and
    ``anchor - k_exp2 * ln(2) in [0, ln(2))`` to < 0.5 ULP across arbitrary scales."""
    nodes = np.asarray(nodes, dtype=float)
    k_exp2 = int(math.floor(float(anchor) / math.log(2.0)))
    if abs(k_exp2) <= 65536:
        u = (nodes - k_exp2 * _LN2_HI) - k_exp2 * _LN2_LO
        return u, k_exp2
    digits = int(math.ceil(math.log10(max(abs(anchor), 1.0)))) + 40
    with _localcontext() as ctx:
        ctx.prec = max(80, digits)
        ln2_d = _Decimal(2).ln()
        anch_d = _Decimal.from_float(float(anchor))
        k_exp2 = int(math.floor(anch_d / ln2_d))
        shift_d = _Decimal(k_exp2) * ln2_d
        u = np.array([float(_Decimal.from_float(float(x)) - shift_d) for x in nodes.ravel()],
                     dtype=float).reshape(nodes.shape)
    return u, k_exp2


def _scaled_exp_sum(nodes, weights, mult_mant: float, mult_exp2: int) -> float:
    """Evaluate ``(mult_mant * 2**mult_exp2) * sum_i weights_i * exp(nodes_i)`` without
    premature underflow or overflow of ``exp(nodes_i)`` before multiplying by ``mult``."""
    nodes = np.asarray(nodes, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    if mult_mant == 0.0 or nodes.size == 0:
        return 0.0
    pos = weights > 0.0
    if not np.any(pos):
        return 0.0
    nd_p, wt_p = nodes[pos], weights[pos]
    anchor = float(np.max(nd_p))
    u, k_exp2 = _shift_exp_ldexp(nd_p, anchor)
    with np.errstate(under="ignore"):
        terms = np.exp(u + np.log(wt_p))
    s_mant = float(mult_mant) * float(np.sum(terms))
    if s_mant == 0.0:
        return 0.0
    sm, se = math.frexp(s_mant)
    tot_e = k_exp2 + int(mult_exp2) + se
    if tot_e > 1024:
        return math.inf
    if tot_e < -1075:
        return 0.0
    return math.ldexp(sm, tot_e)


def _ldexp_outward_nonneg(lo_m: float, hi_m: float, exp2: int) -> Tuple[float, float]:
    """Convert ``[lo_m, hi_m] * 2**exp2`` (``0 <= lo_m <= hi_m``) to IEEE-754 float64
    with strict outward rounding (at least 1 ULP outward, including subnormals)."""
    if hi_m <= 0.0:
        return 0.0, 0.0
    hm, he = math.frexp(hi_m)
    e_hi = int(exp2) + he
    if e_hi > 1024:
        raise PrecisionLoss("exponential bracket overflows float64 working range")
    if lo_m <= 0.0:
        lo_out = 0.0
    else:
        lm, le = math.frexp(lo_m)
        e_lo = int(exp2) + le
        if e_lo < -1075:
            lo_out = 0.0
        else:
            lo_near = math.ldexp(lm, e_lo)
            lo_out = max(0.0, float(np.nextafter(lo_near, -np.inf))) if lo_near > 0.0 else 0.0
    if e_hi < -1075:
        hi_out = float(np.nextafter(0.0, np.inf))
    else:
        try:
            hi_near = math.ldexp(hm, e_hi)
        except OverflowError as exc:
            raise PrecisionLoss("exponential bracket overflows float64 working range") from exc
        if not math.isfinite(hi_near):
            raise PrecisionLoss("exponential bracket overflows float64 working range")
        hi_out = float(np.nextafter(hi_near, np.inf))
        if not math.isfinite(hi_out):
            raise PrecisionLoss("exponential bracket overflows float64 working range")
    return lo_out, hi_out


def _probe_matvec_err(raw_op, matvec, N: int, vh=None, nv: float = 1.0) -> Tuple[float, float]:
    """Return ``(matvec_err, eps_mv)`` for certified quadratic-form and trace brackets.

    Inspects actual returned dtype of ``matvec`` (catching ``float16`` / ``float32``
    outputs directly) and probes homogeneity plus linearity across multiple scales
    ``delta in (2**-50, 2**-23, 2**-10)`` so a callable internally casting to single
    or half precision reports its true perturbation floor (~1.2e-7 for float32)."""
    eps = float(np.finfo(float).eps)
    xv = None if vh is None else _xp(vh)
    if isinstance(raw_op, np.ndarray) and raw_op.ndim == 2 and xv is None:
        if vh is not None:
            q0, _ = _unit_and_norm(vh)
        else:
            idx = np.arange(N, dtype=float)
            q0, _ = _unit_and_norm(np.cos(0.7 * idx) + 0.1)
        aq = np.abs(q0)
        s2 = 0.0
        for r0 in range(0, N, 8):
            row_abs = np.abs(raw_op[r0:r0 + 8]) @ aq
            s2 += float(np.dot(row_abs, row_abs))
        return (math.sqrt(N) + 2.0) * eps * math.sqrt(s2), eps
    if xv is None and raw_op is not None and (
        hasattr(raw_op, "tocsr") or (hasattr(raw_op, "data") and hasattr(raw_op, "__abs__"))
    ):
        if vh is not None:
            q0, _ = _unit_and_norm(vh)
        else:
            idx = np.arange(N, dtype=float)
            q0, _ = _unit_and_norm(np.cos(0.7 * idx) + 0.1)
        abs_Aq = abs(raw_op) @ np.abs(q0)
        return (math.sqrt(N) + 2.0) * eps * _safe_host_norm(abs_Aq), eps

    if xv is None:
        _, xp_op, ref_op = _probe_operator(matvec, N)
    else:
        xp_op, ref_op = xv, vh

    if xp_op is None:
        idx = np.arange(N, dtype=float)
        u_raw = np.cos(1.618033988749895 * (idx + 1.0) + 0.37)
        u, _ = _unit_and_norm(u_raw)
        if vh is not None:
            q0, _ = _unit_and_norm(vh)
            if np.iscomplexobj(q0):
                u_c, _ = _unit_and_norm(u_raw + 1j * np.sin(2.718281828459045 * (idx + 1.0) + 0.19))
                u = u_c
        else:
            q0, _ = _unit_and_norm(np.cos(0.7 * idx) + 0.1)
        try:
            w0_raw = matvec(q0)
            Au_raw = matvec(u)
        except Exception:
            q0 = q0.astype(complex)
            u = u.astype(complex)
            w0_raw = matvec(q0)
            Au_raw = matvec(u)
        w0 = np.asarray(w0_raw)
        Au = np.asarray(Au_raw)
        eps_mv = eps
        for arr_y in (w0, Au):
            if np.issubdtype(arr_y.dtype, np.inexact):
                eps_mv = max(eps_mv, float(np.finfo(arr_y.dtype).eps))
        nw0 = _safe_host_norm(w0)
        nAu = _safe_host_norm(Au)
        err0 = 0.0
        if vh is not None and nv != 1.0 and 1e-140 < nv < 1e140:
            err0 = _safe_host_norm(np.asarray(matvec(vh)) / nv - w0)
        # Non-dyadic homogeneity probe catches internal float32/float16 quantization even on sparse q0
        c_hom = 1.0 / 3.0
        if nAu > 0.0:
            Acu = np.asarray(matvec(c_hom * u))
            if np.issubdtype(Acu.dtype, np.inexact):
                eps_mv = max(eps_mv, float(np.finfo(Acu.dtype).eps))
            eps_hom = _safe_host_norm(Acu - c_hom * Au) / (c_hom * nAu)
            eps_mv = max(eps_mv, 2.0 * eps_hom)
        # Multi-scale linearity probes across float64, float32, and float16 thresholds
        for d_base in (2.0 ** -50, 2.0 ** -23, 2.0 ** -10):
            d_s = d_base * (1.0 + 1.0 / 7.0)
            yd = np.asarray(matvec(q0 + d_s * u))
            if np.issubdtype(yd.dtype, np.inexact):
                eps_mv = max(eps_mv, float(np.finfo(yd.dtype).eps))
            lin_res = _safe_host_norm(yd - w0 - d_s * Au)
            denom = nw0 + d_s * nAu
            if denom > 0.0:
                eps_mv = max(eps_mv, 2.0 * (lin_res / denom))
        op_scale = max(nw0, nAu)
        matvec_err = max(1.5 * err0, (math.sqrt(N) + 2.0) * eps_mv * op_scale)
        return matvec_err, eps_mv

    # Device operator path
    q0 = (vh / nv) if vh is not None else _probe_operator(matvec, N)[2]
    q0 = q0 / float(xp_op.norm(q0))
    w0 = matvec(q0)
    dt_w = _dtype_of(w0)
    eps_mv = float(np.finfo(dt_w).eps) if np.issubdtype(dt_w, np.inexact) else eps
    nw0 = float(xp_op.norm(w0))
    err0 = 0.0
    if vh is not None and nv != 1.0 and 1e-30 < nv < 1e30:
        err0 = float(xp_op.norm(matvec(vh) / nv - w0))
    c_hom = 1.0 / 3.0
    if nw0 > 0.0:
        wc = matvec(q0 * c_hom)
        eps_mv = max(eps_mv, 2.0 * float(xp_op.norm(wc - w0 * c_hom)) / (c_hom * nw0))
    matvec_err = max(1.5 * err0, (math.sqrt(N) + 2.0) * eps_mv * nw0)
    return matvec_err, eps_mv


def _radau_value(al, be, f, end):
    """Gauss–Radau with the node pinned at `end`, built from the STORED
    recurrence: T_{k-1} extended by one row via β_{k-1} (Golub–Meurant) —
    zero extra matvecs.  Defined for any k >= 1."""
    kk = len(al)
    if kk == 1:
        return float(np.asarray(f(np.array([end], dtype=float)))[0])
    d = al[0] - end
    for j in range(1, kk - 1):
        d = (al[j] - end) - be[j - 1] * (be[j - 1] / d)
    al_ext = np.append(al[:kk - 1], end + be[kk - 2] * (be[kk - 2] / d))
    th, S = _eigh_tridiag(al_ext, be[:kk - 1])
    w0 = S[0, :] ** 2
    ws = float(np.sum(w0))
    if ws > 0.0:
        w0 = w0 / ws
    return float(np.sum(w0 * np.asarray(f(th), dtype=float)))


def _radau_eval_real(al, be, func, end):
    kk = len(al)
    if kk == 1:
        v = float(np.asarray(func(np.array([end], dtype=float)), dtype=float)[0])
        return v, abs(v)
    d = al[0] - end
    for j in range(1, kk - 1):
        d = (al[j] - end) - be[j - 1] * (be[j - 1] / d)
    al_ext = np.append(al[:kk - 1], end + be[kk - 2] * (be[kk - 2] / d))
    return _rule_eval_real(al_ext, be[:kk - 1], func)


def _exp_with_norm_sq(nodes, nv: float):
    """Evaluate nv**2 * exp(nodes) without intermediate underflow/overflow of exp(nodes) or nv**2."""
    nodes = np.asarray(nodes, dtype=float)
    if nv == 0.0:
        return np.zeros_like(nodes)
    mant, e2 = math.frexp(nv)
    k2 = 2.0 * float(e2)
    arg = (nodes + k2 * _LN2_HI) + (2.0 * math.log(mant) + k2 * _LN2_LO)
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(arg)


def _bracket(al, be, fam, support, *, broke_down: bool = False, b_stop: float = 0.0,
             matvec_err: float = 0.0, nv_scale: Optional[float] = None,
             eps_op: float = 0.0, mult_ldexp: Optional[Tuple[float, int]] = None):
    """Certified [lo, hi] for ∫f dμ of ONE unit-mass tridiagonal measure
    (or scaled directly by ``mult_ldexp = (m_M, e_M)`` / ``nv_scale**2`` inside
    base-2 ``ldexp`` log-space when ``fam == 'exp'`` or ``('exp', t)``).

    Accounts for Lanczos projection residual, operator evaluation roundoff
    ``matvec_err``, and tridiagonal eigensolver backward error ||ΔA||_2 <= δ via
    Lowner operator monotonicity + boundary sensitivity (for inv, log, sqrt) and
    Duhamel's operator-norm bound (for exp), plus outward IEEE-754 rounding.
    Works for any m >= 1 (early invariant-subspace breakdown uses exact Gauss on
    the shifted projections) and refuses with PrecisionLoss when support lies within
    floating-point rounding uncertainty of a singularity.
    """
    al = np.asarray(al, dtype=float)
    be = np.asarray(be, dtype=float)
    m = len(al)
    if m < 1:
        raise ShapeError("certified bounds need at least 1 Lanczos step")

    # Reduce ('exp', t) with real t to 'exp' on the scaled Jacobi matrix t * T_m
    if isinstance(fam, tuple) and len(fam) == 2 and fam[0] == "exp":
        t_val = fam[1]
        if isinstance(t_val, complex) and t_val.imag != 0.0:
            raise DomainError("certified exponential bracket requires a real exponent t in ('exp', t)")
        t_f = float(t_val)
        a_sup, b_sup = (support if support is not None else (None, None))
        if t_f > 0.0:
            if b_sup is None:
                raise OperatorAccessError("f=('exp', t) with t > 0 needs support=(..., b) with b >= lambda_max")
            sup_scaled = (None, t_f * float(b_sup))
        elif t_f < 0.0:
            if a_sup is None:
                raise OperatorAccessError("f=('exp', t) with t < 0 needs support=(a, ...) with a <= lambda_min")
            sup_scaled = (None, t_f * float(a_sup))
        else:
            sup_scaled = (None, 0.0)
        return _bracket(
            t_f * al,
            abs(t_f) * be,
            "exp",
            sup_scaled,
            broke_down=broke_down,
            b_stop=abs(t_f) * float(b_stop),
            matvec_err=abs(t_f) * float(matvec_err),
            nv_scale=nv_scale,
            eps_op=eps_op,
            mult_ldexp=mult_ldexp,
        )

    func, _, which = _FAMS[fam]
    # Single eigendecomposition of T_m: T_m ± δ I has identical eigenvectors S and shifted nodes th ± δ!
    th, S = _eigh_tridiag(al, be[:m - 1])
    w0 = S[0, :] ** 2
    ws = float(np.sum(w0))
    if ws > 0.0:
        w0 = w0 / ws
    th_lo, th_hi = float(th[0]), float(th[-1])
    tnorm = max(abs(th_lo), abs(th_hi), float(np.max(np.abs(al))), 1e-300)
    eps = float(np.finfo(float).eps)
    eps_eff = max(eps, float(eps_op))
    delta_mv = math.sqrt(2.0 * m) * float(matvec_err) + 4.0 * eps_eff * tnorm
    delta = ((float(b_stop) if broke_down else 0.0)
             + (4.0 * m + 16.0) * eps_eff * tnorm
             + math.sqrt(2.0 * m) * float(matvec_err))
    pad_scale = (4.0 * m + 16.0) * eps

    def _wsum(nodes):
        fth = np.asarray(func(nodes), dtype=float)
        return float(np.sum(w0 * fth)), float(np.sum(w0 * np.abs(fth)))

    a, b = (support if support is not None else (None, None))
    if which == "a":
        if a is None:
            raise OperatorAccessError(f"f={fam!r} needs support=(a, ...) with 0 < a <= lambda_min "
                                      "(e.g. a known shift/regularizer)")
        a = float(a)
        if not math.isfinite(a):
            raise NonFiniteInput(f"support endpoint a={a!r} must be finite")
        if a <= 0.0 or a > th_lo + delta:
            raise DomainError(f"support endpoint a={a} must satisfy 0 < a <= lambda_min "
                              f"(observed Ritz min {th_lo:.6g})")
        floor = 4.0 * eps_eff * tnorm
        if a - 2.25 * delta <= floor or th_lo - delta <= floor:
            raise PrecisionLoss(
                f"working precision cannot certify f={fam!r}: support endpoint "
                f"a={a:.3g} (Ritz min {th_lo:.3g}) lies within perturbation uncertainty "
                f"{2.25 * delta:.3g} of 0 at operator scale {tnorm:.3g}")
        a_pin = min(a - 2.25 * delta, (th_lo - delta) * (1.0 - 16.0 * eps_eff) - floor)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            if fam == "inv":
                lo_v, lo_a = _wsum(th + delta)
                hi_v, hi_a = (_wsum(th - delta) if broke_down
                              else _radau_eval_real(al - delta, be, func, a_pin))
                sens = (delta_mv / a_pin) / a_pin
            elif fam == "log":
                hi_v, hi_a = _wsum(th + delta)
                lo_v, lo_a = (_wsum(th - delta) if broke_down
                              else _radau_eval_real(al - delta, be, func, a_pin))
                sens = delta_mv / a_pin
            else:
                hi_v, hi_a = _wsum(th + delta)
                lo_v, lo_a = (_wsum(th - delta) if broke_down
                              else _radau_eval_real(al - delta, be, func, a_pin))
                sens = 0.5 * delta_mv / math.sqrt(a_pin)
            lo = lo_v - sens - pad_scale * max(abs(lo_v), lo_a)
            hi = hi_v + sens + pad_scale * max(abs(hi_v), hi_a)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise PrecisionLoss(f"certified {fam!r} bracket overflowed float64 working range")
        lo, hi = min(lo, hi), max(lo, hi)
        lo = float(np.nextafter(lo, -np.inf))
        hi = float(np.nextafter(hi, np.inf))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise PrecisionLoss(f"certified {fam!r} bracket overflowed float64 working range")
        return (lo, hi)
    if b is None:
        raise OperatorAccessError(f"f={fam!r} needs support=(..., b) with b >= lambda_max")
    b = float(b)
    if not math.isfinite(b):
        raise NonFiniteInput(f"support endpoint b={b!r} must be finite")
    if b < th_hi - delta:
        raise DomainError(f"support endpoint b={b} must satisfy b >= lambda_max "
                          f"(observed Ritz max {th_hi:.6g})")
    b_pin = max(b + 2.25 * delta, (th_hi + delta) + 16.0 * eps_eff * max(1.0, abs(th_hi)) + 4.0 * eps_eff * tnorm)

    if mult_ldexp is None and nv_scale is not None:
        nv_f = float(nv_scale)
        if nv_f == 0.0:
            return (0.0, 0.0)
        m_nv, e_nv = math.frexp(nv_f)
        mult_ldexp = (m_nv * m_nv, 2 * e_nv)

    m_M, e_M = (1.0, 0) if mult_ldexp is None else (float(mult_ldexp[0]), int(mult_ldexp[1]))
    if m_M == 0.0:
        return (0.0, 0.0)
    if m_M < 0.0:
        raise InvalidArgument("exponential bracket scale multiplier must be non-negative")

    # Base-2 (mantissa, 2^k) evaluation folding log(weight) and (m_M, 2^e_M) BEFORE exp/ldexp
    u_th, k_exp2 = _shift_exp_ldexp(th, b_pin)
    u_pin = float(_shift_exp_ldexp(np.array([b_pin], dtype=float), b_pin)[0][0])
    pos_g = w0 > 0.0
    with np.errstate(under="ignore"):
        lo_mant = m_M * float(np.sum(np.exp(u_th[pos_g] + np.log(w0[pos_g])))) if np.any(pos_g) else 0.0
    if broke_down:
        hi_mant = lo_mant
    elif m == 1:
        hi_mant = m_M * math.exp(u_pin)
    else:
        d_rad = al[0] - b_pin
        for j in range(1, m - 1):
            d_rad = (al[j] - b_pin) - be[j - 1] * (be[j - 1] / d_rad)
        al_ext = np.append(al[:m - 1], b_pin + be[m - 2] * (be[m - 2] / d_rad))
        th_r, S_r = _eigh_tridiag(al_ext, be[:m - 1])
        w_r = S_r[0, :] ** 2
        ws_r = float(np.sum(w_r))
        if ws_r > 0.0:
            w_r = w_r / ws_r
        u_r = _shift_exp_ldexp(th_r, b_pin)[0] - (int(math.floor(float(b_pin) / math.log(2.0))) - k_exp2) * math.log(2.0)
        # Re-use exact same k_exp2 shift as u_th
        if abs(k_exp2) <= 65536:
            u_r = (th_r - k_exp2 * _LN2_HI) - k_exp2 * _LN2_LO
        else:
            u_r, k_r = _shift_exp_ldexp(th_r, b_pin)
            if k_r != k_exp2:
                u_r = u_r + (k_r - k_exp2) * math.log(2.0)
        pos_r = w_r > 0.0
        with np.errstate(under="ignore"):
            hi_mant = m_M * float(np.sum(np.exp(u_r[pos_r] + np.log(w_r[pos_r])))) if np.any(pos_r) else 0.0

    duh_mant = m_M * delta * math.exp(u_pin)
    pad_exp = pad_scale + 4.0 * eps * (abs(e_M) * math.log(2.0) + 2.0)
    lo_m = max(0.0, lo_mant - duh_mant - pad_exp * lo_mant)
    hi_m = max(lo_m, hi_mant + duh_mant + pad_exp * hi_mant)
    return _ldexp_outward_nonneg(lo_m, hi_m, k_exp2 + e_M)



def _lanczos_at(matvec, v, k, *, return_residual: bool = False):
    """One Lanczos from a CHOSEN vector v → (host α, host β, ‖v‖²) (or with
    (‖v‖, broke_down, b_stop) when ``return_residual=True``).  Promotes narrow
    integer / float16 inputs to float64 / complex128 before computing norms."""
    xv = _xp(v)
    v = _promote_vec(v)
    if xv is None and v.ndim != 1:
        raise ShapeError(f"v must be a 1-D vector, got shape {v.shape}")
    if xv is not None and len(v.shape) != 1:
        raise ShapeError(f"v must be a 1-D vector, got shape {tuple(v.shape)}")
    is_c, xp, ref = _probe_operator(matvec, int(v.shape[0]))
    xp = xv or xp
    if xp is None:
        q, nv = _unit_and_norm(v)
        if nv == 0.0:
            raise DomainError("probe/seed vector is (near) zero")
        if np.iscomplexobj(v) or is_c:
            al, be, _, bd, bs = _lanczos_core(matvec, np.asarray(q, complex), k, True, return_residual=True)
        else:
            al, be, _, bd, bs = _lanczos_core(matvec, np.asarray(q, float), k, False, return_residual=True)
        _check_finite(al, be)
        if return_residual:
            return al, be, nv, bd, bs
        return al, be, nv * nv
    if xv is None:
        v = xp.asarray(v, like=ref)
    if is_c or xp.iscomplex(v):
        v = xp.as_complex(v)
    nv = xp.norm(v)
    if nv == 0.0:
        raise DomainError("probe/seed vector is (near) zero")
    al, be, bd, bs = _lanczos_xp(matvec, v, k, xp, return_residual=True)
    _check_finite(al, be)
    if return_residual:
        return al, be, nv, bd, bs
    return al, be, nv * nv


def _gauss_from_moments(moments):
    """Golub–Welsch / Mysovskikh: raw moments m_1..m_2n (m_0=1) → the r-point
    Gauss quadrature (nodes, weights) reproducing them (1 <= r <= n).

    Builds the Jacobi multiplication operator J_r = L_r^{-1} H_r^{(1)} L_r^{-T}
    from the Cholesky factor L_r of the strictly positive-definite r×r Hankel
    matrix H_r (m_0..m_{2r-2}) and shifted r×r Hankel matrix H_r^{(1)}
    (m_1..m_{2r-1}), while requiring the (r+1)×(r+1) Hankel extension (when m_{2r}
    is present) to be positive semidefinite.  Handles both exact finite-support
    measures of r <= n atoms (where H_{r+1} has rank r, zero Schur complement)
    and noisy SLQ moments (reducing r until H_r is PD and H_{r+1} is PSD).
    """
    m_arr = np.asarray(moments, dtype=float).ravel()
    if not np.all(np.isfinite(m_arr)):
        raise NonFiniteInput("moments must be finite")
    L_len = int(m_arr.size)
    if L_len == 0:
        return np.zeros(1, dtype=float), np.ones(1, dtype=float)
    if L_len == 1:
        return np.array([float(m_arr[0])], dtype=float), np.ones(1, dtype=float)
    m = np.empty(L_len + 1, dtype=float)
    m[0] = 1.0
    m[1:] = m_arr
    m1, m2 = float(m[1]), float(m[2])
    scale = max(abs(m1), math.sqrt(abs(m2)))
    if m2 < -1e-12 * max(1.0, m1 * m1):
        raise DomainError("moments do not determine a positive measure")
    if scale == 0.0:
        if np.any(m[2::2] < -1e-14) or np.any(np.abs(m[1:]) > 1e-14):
            raise DomainError("moments do not determine a positive measure")
        return np.zeros(1, dtype=float), np.ones(1, dtype=float)
    ms = m if scale == 1.0 else (m / (scale ** np.arange(L_len + 1, dtype=float)))
    n_max = L_len // 2
    if 2 * n_max < len(ms) and n_max >= 1:
        # Fast Chebyshev-Cholesky tridiagonal path (uses C99 golub_welsch when H_{n+1} is strictly PD)
        idx1 = np.arange(n_max + 1)
        H_ext = ms[idx1[:, None] + idx1[None, :]]
        try:
            L_ext = np.linalg.cholesky(H_ext)
            d_ext = np.diag(L_ext)
            diag_ext = np.diag(H_ext)
            dmax_ext = max(float(np.max(np.abs(diag_ext))), 1.0)
            if np.all(d_ext * d_ext > 1e-11 * np.maximum(1.0, np.maximum(diag_ext, dmax_ext))):
                sub = np.diag(L_ext, -1) / d_ext[:-1]
                al = sub.copy()
                if n_max > 1:
                    al[1:] -= sub[:-1]
                be = d_ext[1:-1] / d_ext[:-2] if n_max > 1 else np.zeros(0, dtype=float)
                th, w = _gauss_rules([(al, be)])[0]
                return th * scale, w
        except np.linalg.LinAlgError:
            pass
    idx_full = np.arange(n_max)
    grid = idx_full[:, None] + idx_full[None, :]
    H_full = ms[grid]
    H1_full = ms[grid + 1]
    r = n_max
    while r >= 1:
        H_r = H_full[:r, :r]
        diag_r = np.diag(H_r)
        diag_max = max(float(np.max(np.abs(diag_r))), 1.0)
        L_r = None
        try:
            Lc = np.linalg.cholesky(H_r)
            d_lc = np.diag(Lc)
            if np.all(d_lc * d_lc > 1e-12 * np.maximum(1.0, np.maximum(diag_r, diag_max))):
                L_r = Lc
        except np.linalg.LinAlgError:
            L_r = None
        if L_r is None:
            r -= 1
            continue
        if 2 * r < len(ms):
            v = np.linalg.solve(L_r, ms[r:2 * r])
            vv = float(v @ v)
            schur = float(ms[2 * r]) - vv
            if schur < -1e-10 * max(1.0, abs(float(ms[2 * r])), vv):
                r -= 1
                continue
        Y = np.linalg.solve(L_r, H1_full[:r, :r])
        J = np.linalg.solve(L_r, Y.T).T
        J = 0.5 * (J + J.T)
        theta, S = np.linalg.eigh(J)
        w = S[0, :] ** 2
        ws = float(np.sum(w))
        if ws > 0.0:
            w = w / ws
        return theta * scale, w
    raise DomainError("moments do not determine a positive measure")


# ── APPLY (matrix function on a vector — the universal solve/evolve engine) ───
def apply(matvec: Operator, f: Func, v: ArrayLike, k: int = 48,
          hermitian: bool = True, *, engine: str = "krylov", spectral_interval=None,
          rtol: Optional[float] = None, certify: bool = True):
    """f(A) · v, matrix-free — the universal engine (not just spectra).

    Any scalar function of an operator applied to a vector, from matvecs only:
        f = 1/λ        →  A⁻¹·v          (SOLVE a linear system, matrix-free)
        f = exp(tλ)    →  exp(tA)·v      (EVOLVE: heat / diffusion / dynamics)
        f = exp(-itλ)  →  exp(-itA)·v    (quantum / wave propagation; complex f)
        f = a low-pass →  filter(A)·v    (DENOISE a signal on any operator)
        f = √λ, sign…  →  √A·v, projectors (whiten, sample, split spectrum)
    Lift a NONLINEAR problem to a linear operator K (Carleman / Koopman /
    Cole–Hopf) and evolve ``u(t)=exp(tK)·u0`` — so this also solves nonlinear
    ODE/PDE on the manifold where they linearize.

    hermitian=True : symmetric/self-adjoint A — Lanczos (cheapest).  f may be
                     COMPLEX here too (e^{-iHt} on a Hermitian H: θ are real,
                     f(θ) is kept complex — measured 4.4e-16 vs expm; ~10×
                     faster than Arnoldi from a real start vector).
    hermitian=False: GENERAL (non-symmetric / non-normal) A — Arnoldi, f real
                     or complex.  The result is returned complex if f or A
                     drives it complex.  This is what makes resona a general
                     solver, not a spectra-only tool.

    v may be a BLOCK (N, p) of right-hand sides: the result is f(A)·V column-
    wise; for a real symmetric A with a block-capable matvec all columns ride
    one block Lanczos (BLAS-3), otherwise each column is applied in turn.

    If v is a torch/cupy/array-API array, the whole Krylov loop runs on its
    device and the result is returned there (float32 caveat: see `operator.probe`).
    `matvec` may be a callable, LinearOperator, sparse matrix, or ndarray.

    f may also be the pair ``('exp', s)`` for f(λ) = e^{sλ}, s complex
    (e^{−itA}·v is ``('exp', -1j*t)``, e^{tA}·v is ``('exp', t)``).

    engine='krylov' (default): the projection above; returns the array.
    engine='chebyshev': Chebyshev propagation of e^{sA}·v for a Hermitian A —
        f must be ``('exp', s)`` and hermitian True (``k`` and ``hermitian``
        belong to the Krylov engine).  The recurrence spends matvecs and
        axpys only, no inner product.  Returns ``(y, ChebyshevCert)``.
        ``spectral_interval``  (a, b) ⊇ σ(A), a ``HermitianSpectrum`` (widened by its
                               Krylov residual) or None (Lanczos extremes widened
                               by their residuals and 10⁻³ of the width)
        ``rtol``               truncation target relative to max_{[a,b]}|e^{sλ}|·‖v‖
                               (default 16·ε; ``ChebyshevCert.error_bound`` adds the
                               rounding floor)
        ``certify``            True: probe self-adjointness of a matrix-free operator
                               and check ‖T_K v‖ ≤ (1 + √ε)‖v‖ after the loop
        Errors: InvalidArgument (hermitian=False, f not ('exp', s)), NotHermitian
        (dense non-Hermitian A), DemandViolated (matrix-free probe fails),
        DomainError (spectrum escapes the interval), PrecisionLoss (e^{sλ}
        overflows on the interval).
    ``spectral_interval`` and ``rtol`` belong to the Chebyshev engine and are
    refused under engine='krylov'.
    """
    if engine not in ("krylov", "chebyshev"):
        raise InvalidArgument(f"engine must be 'krylov' or 'chebyshev'; got {engine!r}")
    if certify not in (True, False):
        raise InvalidArgument(f"certify must be True or False, got {certify!r}")
    exp_pair = isinstance(f, tuple) and len(f) == 2 and isinstance(f[0], str) and f[0] == "exp"
    if engine == "chebyshev":
        if hermitian not in (True, False) or not hermitian:
            raise InvalidArgument("engine='chebyshev' requires hermitian=True "
                                  "(use engine='krylov' for a general operator)")
        if not exp_pair:
            raise InvalidArgument("engine='chebyshev' needs f=('exp', s) for f(λ) = e^{sλ}")
        from ._chebyshev import chebyshev_propagate
        return chebyshev_propagate(matvec, f[1], v, spectral_interval=spectral_interval,
                                   rtol=rtol, certify=certify)
    if spectral_interval is not None or rtol is not None:
        raise InvalidArgument("spectral_interval and rtol belong to engine='chebyshev'")
    exp_scale = None
    if exp_pair:
        try:
            s_exp = complex(f[1])
        except (TypeError, ValueError):
            raise InvalidArgument(f"f=('exp', s) needs a number s; got {f[1]!r}")
        if not (math.isfinite(s_exp.real) and math.isfinite(s_exp.imag)):
            raise NonFiniteInput("f=('exp', s) exponent s must be finite")
        s_exp = s_exp.real if s_exp.imag == 0.0 else s_exp
        exp_scale = s_exp
        f = lambda x, s_exp=s_exp: np.exp(s_exp * np.asarray(x))   # noqa: E731
    elif isinstance(f, tuple):
        raise InvalidArgument(f"f must be a callable or ('exp', s); got {f!r}")
    elif f is np.exp or f is math.exp:
        exp_scale = 1.0
    elif not callable(f):
        raise InvalidArgument(f"f must be a callable or ('exp', s); got {f!r}")
    if k < 1:
        raise InvalidArgument("k must be >= 1")
    xp = _xp(v)
    if xp is not None:                  # device vector → validate shape BEFORE _as_operator & nv == 0
        v_shp = tuple(v.shape)
        if len(v_shp) not in (1, 2) or v_shp[0] == 0:
            raise ShapeError(f"v must be 1-D or 2-D, got shape {v_shp}")
        N = int(v_shp[0])
        if hasattr(matvec, "shape"):
            matvec, _ = _as_operator(matvec, N)
        elif not callable(matvec):
            raise InvalidArgument("matvec must be an operator matrix, LinearOperator or callable")
        return _apply_xp(matvec, f, v, k, hermitian, xp, exp_scale=exp_scale)
    v = _promote_vec(v, complex_out=not hermitian)
    if v.ndim not in (1, 2) or v.shape[0] == 0:
        raise ShapeError(f"v must be 1-D or 2-D, got shape {v.shape}")
    N = int(v.shape[0])
    if hasattr(matvec, "shape"):        # LinearOperator / sparse / ndarray: check N before nv == 0
        matvec, _ = _as_operator(matvec, N)
    elif not callable(matvec):
        raise InvalidArgument("matvec must be an operator matrix, LinearOperator or callable")
    if v.ndim == 2:
        return _apply_block(matvec, f, v, k, hermitian, exp_scale=exp_scale)
    k_eff = min(int(k), N)
    q0, nv = _unit_and_norm(v)
    if nv == 0.0:
        return np.zeros(N, dtype=complex if (not hermitian or np.iscomplexobj(v)) else float)

    if hermitian and (np.iscomplexobj(v) or _is_complex_operator(matvec, N)):
        al, be, Vb = _lanczos_core(matvec, np.asarray(q0, complex), k_eff, True,
                                   breakdown_tol=_APPLY_BREAKDOWN)
        _check_finite(al, be)
        m = len(al)
        theta, S = _eigh_tridiag(al, be[:m - 1])
        if exp_scale is None:
            return nv * (Vb @ (S @ (np.asarray(f(theta)) * S[0, :])))
        y_mant, tot_exp2 = _eval_lanczos_func_coeffs(theta, S, f, float(nv), exp_scale=exp_scale)
        return _ldexp_vec(Vb @ y_mant, tot_exp2)

    if hermitian:                                       # ── Lanczos (symmetric) ──
        al, be, V = _lanczos_core(matvec, np.asarray(q0, float), k_eff, False,
                                  breakdown_tol=_APPLY_BREAKDOWN)
        _check_finite(al, be)
        m = len(al)
        theta, S = _eigh_tridiag(al, be[:m - 1])
        if exp_scale is None:
            fth = np.asarray(f(theta))   # a complex f (e^{-iHt}) on a real
            if not np.iscomplexobj(fth): # symmetric A must keep its imaginary
                fth = fth.astype(float)  # part; a real f casts to float as before
            return nv * (V @ (S @ (fth * S[0, :])))
        y_mant, tot_exp2 = _eval_lanczos_func_coeffs(theta, S, f, float(nv), exp_scale=exp_scale)
        return _ldexp_vec(V @ y_mant, tot_exp2)

    # ── Arnoldi (general / non-symmetric, possibly complex) ──
    Q = np.zeros((N, k_eff + 1), complex); H = np.zeros((k_eff + 1, k_eff), complex)
    Q[:, 0] = q0; m = k_eff; smax = 0.0
    for j in range(k_eff):
        w = np.array(matvec(Q[:, j]), dtype=complex, copy=True)
        Qj = Q[:, :j + 1]
        h1 = Qj.conj().T @ w; w -= Qj @ h1              # BLAS-2 two-pass classical Gram-Schmidt
        h2 = Qj.conj().T @ w; w -= Qj @ h2
        H[:j + 1, j] = h1 + h2
        q_next, h = _unit_and_norm(w); H[j + 1, j] = h
        smax = max(smax, float(np.abs(H[:j + 2, j]).sum()))
        if _breakdown(h, smax, _APPLY_BREAKDOWN):
            m = j + 1; break
        if j < k_eff - 1:
            Q[:, j + 1] = q_next
    _check_finite(H[:m + 1, :m])
    Hm = H[:m, :m]
    fHe1_mant, k_exp2 = funm_hessenberg_e1(Hm, f, exp_scale=exp_scale, return_exp2=True)
    nv_mant, exp2_v = math.frexp(float(nv))
    return _ldexp_vec(Q[:, :m] @ (nv_mant * fHe1_mant), k_exp2 + exp2_v)


def _apply_block(matvec, f, V, k, hermitian, *, exp_scale=None):
    """f(A)·V for a BLOCK of right-hand sides V (N, p), column by column in
    meaning.  Zero columns map identically to zero columns without failing the
    remaining columns.  Real symmetric A with a block-capable matvec rides one
    block Lanczos over the non-zero columns."""
    N, p = V.shape
    norms = np.array([_safe_host_norm(V[:, j]) for j in range(p)], dtype=float)
    nz_idx = np.flatnonzero(norms > 0.0)
    if nz_idx.size == 0:
        return np.zeros((N, p), dtype=complex if (not hermitian or np.iscomplexobj(V)) else float)
    real_sym = (hermitian and not np.iscomplexobj(V) and nz_idx.size > 1
                and np.all((norms[nz_idx] > 1e-145) & (norms[nz_idx] < 1e145))
                and not _is_complex_operator(matvec, N)
                and _supports_block(matvec, N))
    if not real_sym:
        cols = [
            np.zeros(N, dtype=complex if (not hermitian or np.iscomplexobj(V)) else float)
            if norms[j] == 0.0 else apply(matvec, ("exp", exp_scale) if exp_scale is not None else f,
                                          V[:, j], k=k, hermitian=hermitian)
            for j in range(p)
        ]
        return np.column_stack(cols)
    trid = _lanczos_block(matvec, np.asarray(V[:, nz_idx], float), min(int(k), N), basis=True,
                          breakdown_tol=_APPLY_BREAKDOWN)
    for al, be, _ in trid:
        _check_finite(al, be)
    out = None
    for pos, (al, be, Vb) in enumerate(trid):
        j = int(nz_idx[pos])
        m = len(al)
        theta, S = _eigh_tridiag(al, be[:m - 1])
        if exp_scale is None:
            fth = np.asarray(f(theta))
            if not np.iscomplexobj(fth):
                fth = fth.astype(float)
            col = norms[j] * (Vb @ (S @ (fth * S[0, :])))
        else:
            y_mant, tot_exp2 = _eval_lanczos_func_coeffs(theta, S, f, float(norms[j]), exp_scale=exp_scale)
            col = _ldexp_vec(Vb @ y_mant, tot_exp2)
        if out is None:
            out = np.zeros((N, p), col.dtype)
        elif np.iscomplexobj(col) and not np.iscomplexobj(out):
            out = out.astype(complex)
        out[:, j] = col
    return out



def _thermal_state(Hmv, beta, N, seed=0, k=64, *, return_log_weight: bool = False):
    """|ψ_β⟩ = e^{−βH/2}|r⟩ (normalized) and its weight N·‖e^{−βH/2}r‖² — the
    typical thermal state shared by the static (operator) and dynamic reads.
    Evaluates the Boltzmann action in shifted energy coordinates so that arbitrary
    spectral offsets (e.g. H + 800 I) never underflow or overflow |ψ_β⟩."""
    if k < 1:
        raise InvalidArgument("k must be >= 1")
    if hasattr(Hmv, "shape"):
        Hmv, _ = _as_operator(Hmv, N)
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(N) / np.sqrt(N)
    is_c, xp, ref = _probe_operator(Hmv, N)
    if xp is not None:
        rd = xp.asarray(r, like=ref)
        if is_c:
            rd = xp.as_complex(rd)
        nv = float(xp.norm(rd))
        q = rd / nv
        Vd = xp.zeros((k, N), like=rd)
        Vd[0, :] = q
        qprev = xp.zeros((N,), like=rd)
        al = np.zeros(k); be = np.zeros(k)
        b = 0.0; m = k; smax = 0.0
        for j in range(k):
            w_step = Hmv(q) - b * qprev
            a = xp.rdot(q, w_step); al[j] = a
            w_step = w_step - a * q
            Vj = Vd[:j + 1, :]
            w_step = w_step - Vj.T @ (xp.conj(Vj) @ w_step)
            if j < k - 1:
                b = xp.norm(w_step)
                smax = max(smax, abs(a) + b)
                if _breakdown(b, smax):
                    m = j + 1; break
                be[j] = b; qprev, q = q, w_step / b; Vd[j + 1, :] = q
        _check_finite(al[:m], be[:m - 1])
        theta, S = _eigh_tridiag(al[:m], be[:m - 1])
        s0 = S[0, :]
        log_amp = -0.5 * float(beta) * theta
        mask = (s0 * s0) > 0.0
        log_max = float(np.max(log_amp[mask])) if np.any(mask) else float(np.max(log_amp))
        amp = np.exp(log_amp - log_max)
        y_sh = S @ (amp * s0)
        psi_sh = Vd[:m, :].T @ xp.asarray(y_sh, like=rd)
        nsq = float(xp.norm(psi_sh)) ** 2
        if nsq <= 0.0:
            nsq = float(np.sum((amp * s0) ** 2))
        psi_norm = psi_sh / math.sqrt(nsq)
    else:
        q0, nv = _unit_and_norm(r)
        if is_c:
            al, be, V = _lanczos_core(Hmv, np.asarray(q0, complex), k, True)
        else:
            al, be, V = _lanczos_core(Hmv, np.asarray(q0, float), k, False)
        _check_finite(al, be)
        m = len(al)
        theta, S = _eigh_tridiag(al, be[:m - 1])
        s0 = S[0, :]
        log_amp = -0.5 * float(beta) * theta
        mask = (s0 * s0) > 0.0
        log_max = float(np.max(log_amp[mask])) if np.any(mask) else float(np.max(log_amp))
        amp = np.exp(log_amp - log_max)
        y_sh = S @ (amp * s0)
        psi_sh = V @ y_sh
        nsq = float(np.real(np.vdot(psi_sh, psi_sh)))
        if nsq <= 0.0:
            nsq = max(float(np.sum((amp * s0) ** 2)), np.finfo(float).tiny)
        psi_norm = psi_sh / math.sqrt(nsq)
    log_w = math.log(float(N)) + 2.0 * math.log(nv) + 2.0 * log_max + math.log(nsq)
    if return_log_weight:
        return psi_norm, log_w
    if log_w < -745.0:
        w_out = 0.0
    elif log_w > 709.78:
        w_out = float("inf")
    else:
        w_out = math.exp(log_w)
    return psi_norm, w_out


class _Harvest(NamedTuple):
    """A stochastic-Lanczos-quadrature harvest: the pooled Gauss measure and its provenance."""
    nodes: np.ndarray
    weights: np.ndarray
    matvec: Any
    N: int
    probe_sizes: list
    tridiags: Any            # per-probe (α, β) when the measure is certifiable, else None
    scale: float             # complement mass under deflation
    n_atoms: int             # exact deflated atoms at the tail
    fingerprint: Any         # operator fingerprint (mutation guard)
    b_stops: Any = None      # per-probe (broke_down, b_stop) when certifiable


def _slq_harvest(matvec, N=None, k=48, probes=8, seed=0, engine="lanczos", deflate=0, reorth=True):
    """Stochastic Lanczos quadrature of the operator `matvec` (see
    ``operator.HermitianSpectrum.of`` for the parameters): `probes` random
    vectors, `k` Lanczos steps each, pooled into one Gauss measure."""
    if k < 1:
        raise InvalidArgument("k must be >= 1")
    _count("probes", probes)
    _count("deflate", deflate, 0)
    matvec, N = _as_operator(_snapshot(matvec), N)
    rng = np.random.default_rng(seed)
    fpl = []
    is_c, xp, ref = _probe_operator(matvec, N, fp=fpl)
    fprint = _fingerprint(fpl[-1]) if fpl else None
    item = (_dtype_of(ref).itemsize if xp is not None else 8) * (2 if is_c and xp is None else 1)
    chunk = max(1, min(probes, _WORKSPACE // max(1, (k if reorth else 12) * N * item)))
    mv, atoms, scale, proj = matvec, None, 1.0, None
    if deflate:
        if deflate > N:
            raise InvalidArgument(f"deflate ({deflate}) cannot exceed operator dimension N ({N})")
        if engine != "lanczos":
            raise InvalidArgument("deflate requires the lanczos engine")
        if is_c:
            raise DomainError("deflate: real symmetric operators only (for now)")
        lam, W = _topk_pairs(matvec, N, deflate, seed=seed, xp=xp, ref=ref)
        r_act = int(len(lam))
        if r_act == N:
            atoms_sorted = np.sort(np.asarray(lam, dtype=float))
            tridiags = [(np.array([float(a)]), np.zeros(0)) for a in atoms_sorted]
            return _Harvest(atoms_sorted, np.full(N, 1.0 / N), matvec, N, [0] * probes,
                            tridiags, 0.0, N, fprint, [(True, 0.0)] * N)
        WH = W.T if xp is None else xp.conj(W).T
        proj = lambda X: X - W @ (WH @ X)
        mv = lambda X: proj(matvec(proj(X)))
        atoms, scale = lam, (N - r_act) / N
    certifiable = True
    b_stops = None
    if engine == "kpm":
        if is_c:
            raise DomainError("engine='kpm': real symmetric operators only")
        block = (_supports_block(mv, N) if xp is None
                 else _supports_block_xp(mv, N, xp, ref))
        tridiags = _kpm_tridiags(mv, N, k, probes, rng, block, xp=xp, ref=ref)
        certifiable = False                # KPM recurrences describe the
    elif engine != "lanczos":              # SMOOTHED measure — no theorems
        raise InvalidArgument(f"unknown engine {engine!r}: 'lanczos' or 'kpm'")
    elif not reorth or chunk < probes:
        if reorth:
            tridiags, b_stops = _harvest_chunked(mv, N, k, probes, chunk, rng, is_c, xp, ref, proj,
                                                 reorth, return_residual=True)
        else:
            tridiags = _harvest_chunked(mv, N, k, probes, chunk, rng, is_c, xp, ref, proj, reorth)
        certifiable = reorth
    elif xp is not None:
        # device operator (torch/cupy/array-API): same draws, on-device;
        # the harvested (α, β) live on the host → certificates work
        tridiags, b_stops = _harvest_xp(mv, N, k, probes, rng, is_c, xp, ref, proj=proj,
                                        return_residual=True)
    elif is_c:
        # complex HERMITIAN operator: complex Gaussian probes, complex
        # Lanczos — the tridiagonal (and the whole read side) stays real
        V0 = np.stack([(rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
                       for _ in range(probes)], axis=1)          # same draws as the per-probe loop
        if probes > 1 and N >= 120 and _supports_block(mv, N):
            tridiags, b_stops = _lanczos_block(mv, V0, k, return_residual=True)
        else:
            runs = [_lanczos_herm(mv, V0[:, i], k, return_residual=True) for i in range(probes)]
            tridiags = [(r[0], r[1]) for r in runs]
            b_stops = [(bool(r[2]), float(r[3])) for r in runs]
    # block pays once the matvec is not trivially small: re-measured in 4.0
    # (dense A, best of 7) — 1.4–2.9× faster than the per-probe loop over
    # N = 120…1000 (p = 8…32), 3–8× at N = 2000; below ~100 it is a wash
    elif probes > 1 and N >= 120 and _supports_block(mv, N):
        V0 = rng.standard_normal((probes, N)).T          # same draws as the loop
        if proj is not None:
            V0 = proj(V0)                  # probes live in the complement
        tridiags, b_stops = _lanczos_block(mv, V0, k, return_residual=True)
    else:
        draws = (rng.standard_normal(N) for _ in range(probes))
        runs = [_lanczos(mv, proj(v) if proj is not None else v, k, return_residual=True)
                for v in draws]
        tridiags = [(r[0], r[1]) for r in runs]
        b_stops = [(bool(r[2]), float(r[3])) for r in runs]
    _finite_tridiags(tridiags)
    nodes, weights = [], []
    for theta, w0 in _gauss_rules(tridiags):
        if not reorth and engine == "lanczos":
            theta, w0 = _coalesce(theta, w0)
        w = w0 * (scale / probes)
        if deflate:
            # rounding leaks ~1e-16 of each probe back into the deflated
            # span; it surfaces as massless nodes near 0 that can poison
            # f (log of a stray negative).  Renormalize kept complement mass so
            # total measure mass equals 1 to machine precision.
            keep = w > 1e-14
            theta, w = theta[keep], w[keep]
            wsum = float(w.sum())
            if wsum > 0.0:
                w = w * ((scale / probes) / wsum)
        nodes.append(theta)
        weights.append(w)
    sizes = [len(th) for th in nodes]
    if atoms is not None:
        nodes.append(np.sort(atoms))
        weights.append(np.full(len(atoms), 1.0 / N))     # exact top-K atoms
    return _Harvest(np.concatenate(nodes), np.concatenate(weights), matvec, N, sizes,
                    tridiags if certifiable else None, scale, 0 if atoms is None else len(atoms),
                    fprint, b_stops if certifiable else None)


def _slq_trace(nodes, weights, N, f):
    """Tr f(A) ≈ N · Σ w·f(node) for a harvested measure."""
    f_raw = f
    f, fam = _resolve_f(f)
    if fam in ("log", "sqrt") and nodes.size and float(nodes.min()) <= 0.0:
        warnings.warn(
            f"trace('{fam}'): the spectrum reaches <= 0 (min node "
            f"{float(nodes.min()):.3g}) — {fam} is not real there, the "
            "result will be NaN", RuntimeWarning, stacklevel=3)
    if fam == "exp" or f_raw is np.exp or f_raw is math.exp:
        m_n, e_n = math.frexp(float(N))
        return _scaled_exp_sum(nodes, weights, m_n, e_n)
    if isinstance(fam, tuple) and len(fam) == 2 and fam[0] == "exp" and not isinstance(fam[1], complex):
        m_n, e_n = math.frexp(float(N))
        return _scaled_exp_sum(float(fam[1]) * np.asarray(nodes, dtype=float), weights, m_n, e_n)
    vals = weights * np.asarray(f(nodes))
    s = np.sum(vals)
    return complex(N * s) if np.iscomplexobj(vals) else float(N) * float(s)
