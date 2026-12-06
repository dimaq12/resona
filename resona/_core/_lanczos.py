"""Lanczos / Gauss-quadrature kernels and the matrix-function engine.

Stochastic Lanczos quadrature (host, block BLAS-3 and device variants), the
Golub–Meurant Gauss/Radau brackets, and ``apply`` — f(A)·v by a Krylov
projection.  Shared by the operator, dynamics and free subsystems.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from .errors import DomainError, InvalidArgument, OperatorAccessError, ShapeError
Operator = Any
Func = Union[Callable[[np.ndarray], np.ndarray], str]
ArrayLike = Any

from ._backend import (_ACCEL, _count, _fingerprint, _snapshot, _as_operator, _check_finite, _colstack, _complexified, _dtype_of, _is_complex_operator, _probe_operator, _supports_block, _supports_block_xp, _xp, _zeros)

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


def _breakdown(b, smax):
    """True where β is an invariant-subspace breakdown at operator scale smax."""
    return b <= _BREAKDOWN * smax


def _finite_tridiags(tridiags):
    """The per-probe (α, β[, V]) list, after refusing any non-finite coefficient."""
    for t in tridiags:
        _check_finite(t[0], t[1])
    return tridiags


def _lanczos_block(matvec, V0, k, basis=False, reorth=True):
    """`probes` independent Lanczos recurrences advanced together — one BLOCK
    matvec per step (BLAS-3) instead of `probes` single matvecs.  Identical math
    per probe (same probe vectors, full reorthogonalization); returns the list
    of (alpha, beta) pairs, one per probe — or (alpha, beta, V) with each
    probe's (N, m) Krylov basis when ``basis=True`` (host path only).
    ``reorth=False``: the bare three-term recurrence — no basis is stored."""
    xp = _xp(V0)
    if xp is not None:                  # device block → device recurrence
        return _lanczos_block_xp(matvec, V0, k, xp, reorth)
    N, p = V0.shape
    cplx = np.iscomplexobj(V0)                                   # complex HERMITIAN: same recurrence,
    Q = V0 / np.linalg.norm(V0, axis=0)                          # conjugated inner products, real (α, β)
    if reorth:
        V = np.zeros((p, k, N), Q.dtype); V[:, 0, :] = Q.T       # (p, k, N): each probe's
    al = np.zeros((p, k)); be = np.zeros((p, max(k - 1, 1)))     # basis rows CONTIGUOUS
    Qprev = np.zeros((N, p), Q.dtype); b = np.zeros(p)
    m = np.full(p, k); active = np.ones(p, bool)
    smax = np.zeros(p)                                           # per-probe operator scale
    for j in range(k):
        W = matvec(Q) - b * Qprev
        a_j = np.einsum('np,np->p', Q.conj(), W).real if cplx else np.einsum('np,np->p', Q, W)
        al[:, j] = np.where(active, a_j, al[:, j])
        W = W - a_j * Q
        for i in range(p if reorth else 0):                      # full reorth against
            Vi = V[i, :j + 1]                                    # each probe's OWN basis:
            W[:, i] -= Vi.T @ ((Vi.conj() if cplx else Vi) @ W[:, i])   # Σ_r q_r q_r^* w
        if j < k - 1:
            nb = np.linalg.norm(W, axis=0)
            smax = np.maximum(smax, np.abs(a_j) + nb)
            tiny = _breakdown(nb, smax)
            newly_done = active & tiny
            m[newly_done] = j + 1
            active = active & ~newly_done
            be[:, j] = np.where(active, nb, 0.0)
            Qn = W / np.where(tiny, 1.0, nb)
            Qn[:, ~active] = 0.0
            Qprev, Q = Q, Qn
            b = be[:, j]
            if reorth:
                V[:, j + 1, :] = Q.T
    if basis:
        return [(al[i, :m[i]], be[i, :m[i] - 1], V[i, :m[i]].T) for i in range(p)]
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


def _lanczos_core(matvec, q, k, cplx):
    """THE Lanczos loop (full reorthogonalization), consolidated in 2.0 —
    one implementation behind `_lanczos`, `_lanczos_herm` AND `apply`'s
    Hermitian branches (formerly three inline copies; the gallery ratchet
    is the bit-parity certificate of the merge).

    `q` must be UNIT (callers own the normalization — that is what keeps
    each call site bit-identical to its pre-merge inline loop).
    Returns (alpha[:m], beta[:m−1], V[:, :m])."""
    N = len(q)
    V = np.zeros((N, k), complex if cplx else float)
    al = np.zeros(k); be = np.zeros(k)
    V[:, 0] = q
    qprev = np.zeros(N, complex if cplx else float); b = 0.0; m = k; smax = 0.0
    for j in range(k):
        if cplx:
            w = np.asarray(matvec(q), complex) - b * qprev
            al[j] = float(np.real(np.vdot(q, w)))
        else:
            w = matvec(q) - b * qprev
            al[j] = float(q @ w)
        w = w - al[j] * q
        w -= V[:, :j + 1] @ ((V[:, :j + 1].conj().T if cplx else V[:, :j + 1].T) @ w)
        if j < k - 1:
            b = float(np.linalg.norm(w))
            smax = max(smax, abs(al[j]) + b)
            if _breakdown(b, smax):
                m = j + 1
                break
            be[j] = b
            qprev, q = q, w / b
            V[:, j + 1] = q
    return al[:m], be[:m - 1], V[:, :m]


def _lanczos(matvec, v0, k):
    """k-step Lanczos with full reorthogonalization. Returns (alpha, beta)."""
    xp = _xp(v0)
    if xp is not None:                  # device vector → device recurrence
        return _lanczos_xp(matvec, v0, k, xp)
    al, be, _ = _lanczos_core(matvec, v0 / np.linalg.norm(v0), k, False)
    return al, be


def _lanczos_herm(matvec, v0, k):
    """k-step Lanczos for a complex HERMITIAN operator, full reorthogonalization.

    The recurrence runs in complex arithmetic, but Hermiticity makes the Jacobi
    tridiagonal REAL (α real by ⟨q, Hq⟩ ∈ ℝ, β ≥ 0) — so everything downstream
    (eigh of T, nodes/weights) is unchanged.  Returns (alpha, beta), real.
    """
    xp = _xp(v0)
    if xp is not None:                  # device vector → device recurrence
        return _lanczos_xp(matvec, xp.as_complex(v0), k, xp)
    q = np.asarray(v0, complex)
    al, be, _ = _lanczos_core(matvec, q / np.linalg.norm(q), k, True)
    return al, be


def _topk_pairs(matvec, N, K, extra=None, seed=0, xp=None, ref=None):
    """Top-K Ritz pairs (values, vectors) from one Lanczos with a stored basis
    (extremes converge first — Kaniel–Paige).  Used by `of(deflate=K)`; with
    `xp` the basis lives on ref's device and so do the returned vectors.
    When the free residual bound β_k·|S[−1, i]| shows a pair unconverged
    (clustered or near-bulk tops), the restarted `_krylov.eigsh` takes over
    from the same start vector."""
    put = (lambda a: a) if xp is None else (lambda a: xp.asarray(a, like=ref))
    nrm = np.linalg.norm if xp is None else xp.norm
    extra = extra if extra is not None else max(16, K // 2)
    k = K + extra
    rng = np.random.default_rng(seed + 7919)
    al = np.zeros(k); be = np.zeros(k)
    q = rng.standard_normal(N); q /= np.linalg.norm(q)
    V = np.zeros((N, k)) if xp is None else xp.zeros((N, k), like=ref)
    q = put(q); V[:, 0] = q; qp = q * 0.0; b = 0.0; smax = 0.0
    q0 = q
    for j in range(k):
        w = matvec(q) - b * qp
        al[j] = float(q @ w); w = w - al[j] * q
        w = w - V[:, :j + 1] @ (V[:, :j + 1].T @ w)
        b = float(nrm(w))
        _check_finite(al[j], b)
        smax = max(smax, abs(al[j]) + b)
        if j < k - 1:
            if _breakdown(b, smax):
                k = j + 1; break
            be[j] = b; qp, q = q, w / b; V[:, j + 1] = q
    th, S = _eigh_tridiag(al[:k], be[:k - 1])
    idx = np.argsort(th)[-K:]
    scale = float(np.abs(th).max())                           # relative: A → cA covariant
    if b * np.abs(S[-1, idx]).max() > 1e-8 * scale and K + 2 < N:
        from ._krylov import eigsh
        return eigsh(matvec, N, k=K, which="LA", v0=q0, tol=1e-10)
    X = V[:, :k] @ put(S[:, idx])
    if K > 1 and K + 4 <= N:
        # one start vector sees one direction per eigenspace: complete the
        # copies of multiple top eigenvalues by deflated continuation.
        # A·X = X·Θ + w·S[−1, idx] (the Lanczos relation, no extra matvec)
        from ._krylov import _complete_multiplicity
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



def _lanczos_xp(matvec, v0, k, xp):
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
        if j < k - 1:
            b = xp.norm(w); beta[j] = b
            smax = max(smax, abs(a) + b)
            if _breakdown(b, smax):
                return alpha[:j + 1], beta[:j]
            qprev, q = q, w / b
            V[j + 1, :] = q
    return alpha, beta


def _lanczos_block_xp(matvec, V0, k, xp, reorth=True):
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
    return [(al[i, :m[i]], be[i, :m[i] - 1]) for i in range(p)]


def _harvest_xp(matvec, N, k, probes, rng, is_c, xp, ref, proj=None):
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
        return _lanczos_block_xp(matvec, proj(xp.asarray(Z.T, like=ref)), k, xp)
    return [_lanczos_xp(matvec, proj(xp.asarray(Z[i], like=ref)), k, xp)
            for i in range(probes)]


# The stored Krylov bases of one harvest chunk stay under this many bytes:
# probes are harvested in chunks (same draws, same per-probe math) when
# probes·k·N·itemsize would exceed it.  Fixed, so results never depend on how
# much memory happens to be free.
_WORKSPACE = 1 << 30


def _harvest_chunked(mv, N, k, probes, chunk, rng, is_c, xp, ref, proj, reorth):
    """`of`'s harvest in probe chunks of `chunk`, every chunk through the block
    recurrence (a column loop when `mv` is not block-capable).  The draws are
    the ones the unchunked harvest makes, in the same order."""
    block = (_supports_block(mv, N) if xp is None else _supports_block_xp(mv, N, xp, ref))
    mvb = mv if block else (lambda X: _colstack([mv(X[:, i]) for i in range(X.shape[1])]))
    out = []
    for s0 in range(0, probes, chunk):
        b = min(chunk, probes - s0)
        draw = ((lambda: (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2))
                if is_c else (lambda: rng.standard_normal(N)))
        V0 = _zeros((N, b), complex if is_c else _dtype_of(ref) if xp is not None else float, ref)
        for i in range(b):                       # one probe at a time: the host holds one N-vector
            V0[:, i] = draw() if xp is None else xp.asarray(draw(), like=V0)
        out += _lanczos_block(mvb, V0 if proj is None else proj(V0), k, reorth=reorth)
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


def _apply_xp(matvec, f, v, k, hermitian, xp):
    """`apply` with v on its own device: the Krylov basis and every O(N) op
    stay on the device; only the small projected eigenproblem visits the host.
    Returns an array on v's device (complex for the Arnoldi path)."""
    if len(v.shape) == 2:                        # a block of right-hand sides: column-wise
        return xp.mod.stack([_apply_xp(matvec, f, v[:, j], k, hermitian, xp)
                             for j in range(v.shape[1])], 1)
    nv = xp.norm(v)
    if nv == 0:
        return v * 1.0
    N = v.shape[0]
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
            Vj = V[:j + 1, :]
            w = w - Vj.T @ (xp.conj(Vj) @ w)     # full reorth
            if j < k - 1:
                b = xp.norm(w)
                smax = max(smax, abs(a) + b)
                if _breakdown(b, smax):
                    m = j + 1; break
                be[j] = b; qprev, q = q, w / b; V[j + 1, :] = q
        _check_finite(al[:m], be[:m - 1])
        theta, S = _eigh_tridiag(al[:m], be[:m - 1])
        # complex f on a real spectrum (e^{-iHt}) is fine when v or A is
        # complex — exactly the host contract; the real path casts to float
        fth = np.asarray(f(theta))
        if not np.iscomplexobj(fth):     # complex f (e^{-iHt}) stays complex;
            fth = fth.astype(float)      # real f casts to float (bit-for-bit)
        y = S @ (fth * S[0, :])
        return nv * (V[:m, :].T @ xp.asarray(y, like=v))
    v = xp.as_complex(v)                         # ── Arnoldi (general) ──
    Q = xp.zeros((k + 1, N), like=v)
    H = np.zeros((k + 1, k), complex); m = k
    Q[0, :] = v / nv
    mvc = _complexified(matvec, xp)
    smax = 0.0
    for j in range(k):
        w = xp.as_complex(mvc(Q[j, :]))
        for i in range(j + 1):                   # modified Gram–Schmidt
            hij = xp.vdot(Q[i, :], w); H[i, j] = hij
            w = w - hij * Q[i, :]
        h = xp.norm(w); H[j + 1, j] = h
        smax = max(smax, float(np.abs(H[:j + 2, j]).sum()))
        if _breakdown(h, smax):
            m = j + 1; break
        Q[j + 1, :] = w / h
    _check_finite(H[:m + 1, :m])
    Hm = H[:m, :m]
    vals, W = np.linalg.eig(Hm)                  # f(Hm)·e1 via eig of small Hm
    c = np.linalg.solve(W, np.eye(m, 1)[:, 0].astype(complex))
    fHe1 = W @ (np.asarray(f(vals), complex) * c)
    return nv * (Q[:m, :].T @ xp.asarray(fHe1, like=v))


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
    """Accept a callable or a family name ('log', 'inv', 'sqrt', 'exp')."""
    if callable(f):
        return f, None
    if f in _FAMS:
        return _FAMS[f][0], f
    raise InvalidArgument(f"unknown f family {f!r}; use a callable or one of {list(_FAMS)}")


def _gauss_value(al, be, f):
    kk = len(al)
    th, S = _eigh_tridiag(al, be[:kk - 1])
    return float(np.sum(S[0, :] ** 2 * f(th))), float(th[0]), float(th[-1])


def _radau_value(al, be, f, end):
    """Gauss–Radau with the node pinned at `end`, built from the STORED
    recurrence: T_{k-1} extended by one row via β_{k-1} (Golub–Meurant) —
    zero extra matvecs."""
    kk = len(al)
    d = al[0] - end                       # Schur-complement recurrence: last entry of
    for j in range(1, kk - 1):            # (T_{k-1} − end)^{-1} β²_{k-1} e_{k-1}, O(k), no matrix
        d = (al[j] - end) - be[j - 1] ** 2 / d
    al_ext = np.append(al[:kk - 1], end + be[kk - 2] ** 2 / d)
    th, S = _eigh_tridiag(al_ext, be[:kk - 1])
    return float(np.sum(S[0, :] ** 2 * f(th)))


def _bracket(al, be, fam, support):
    """Certified [lo, hi] for ∫f dμ of ONE unit-mass tridiagonal measure."""
    func, side, which = _FAMS[fam]
    if len(al) < 3:
        raise ShapeError("certified bounds need k >= 3 Lanczos steps")
    g, th_lo, th_hi = _gauss_value(al, be, func)
    a, b = (support if support is not None else (None, None))
    if which == "a":
        if a is None:
            raise OperatorAccessError(f"f={fam!r} needs support=(a, ...) with a <= λ_min "
                             "(e.g. a known shift/regularizer)")
        if a >= th_lo or (fam in ("log", "sqrt", "inv") and a <= 0):
            raise DomainError(f"support endpoint a={a} is not strictly below the "
                             f"observed spectrum (Ritz min {th_lo:.6g}) and positive")
        r = _radau_value(al, be, func, a)
    else:
        if b is None:
            raise OperatorAccessError(f"f={fam!r} needs support=(..., b) with b >= λ_max")
        if b <= th_hi:
            raise DomainError(f"support endpoint b={b} is not strictly above the "
                             f"observed spectrum (Ritz max {th_hi:.6g})")
        r = _radau_value(al, be, func, b)
    return (min(g, r), max(g, r))



def _lanczos_at(matvec, v, k):
    """One Lanczos from a CHOSEN vector v → (host α, host β, ‖v‖²).  Complex
    arithmetic when v or the operator is complex; the recurrence runs on v's
    device, or on the operator's when only the operator lives on a device."""
    xv = _xp(v)
    if xv is None:
        v = np.asarray(v)
    is_c, xp, ref = _probe_operator(matvec, int(v.shape[0]))
    xp = xv or xp
    if xp is None:
        nv2 = float(np.real(np.vdot(v, v)))
        if nv2 < 1e-30:
            raise DomainError("probe/seed vector is (near) zero")
        if np.iscomplexobj(v) or is_c:
            al, be = _lanczos_herm(matvec, np.asarray(v, complex), k)
        else:
            al, be = _lanczos(matvec, np.asarray(v, float), k)
        _check_finite(al, be)
        return al, be, nv2
    if xv is None:
        v = xp.asarray(v, like=ref)
    if is_c or xp.iscomplex(v):
        v = xp.as_complex(v)
    nv2 = xp.norm(v) ** 2
    if nv2 < 1e-30:
        raise DomainError("probe/seed vector is (near) zero")
    al, be = _lanczos_xp(matvec, v, k, xp)
    _check_finite(al, be)
    return al, be, nv2


def _gauss_from_moments(moments):
    """Golub–Welsch: raw moments m_1..m_2n (m_0=1) → the n-point Gauss
    quadrature (nodes, weights) reproducing them exactly.

    Hankel Cholesky → three-term recurrence (α, β) → Jacobi eigh.  If the
    Hankel matrix is not numerically PD (noisy moments), the point count is
    reduced until it is — the resolution the data supports.
    """
    m = [1.0] + [float(x) for x in moments]
    n = len(moments) // 2
    while n >= 1:
        H = np.array([[m[i + j] for j in range(n + 1)] for i in range(n + 1)])
        try:
            R = np.linalg.cholesky(H).T
        except np.linalg.LinAlgError:
            n -= 1
            continue
        alpha = np.empty(n); beta = np.empty(max(n - 1, 0))
        for k in range(n):
            alpha[k] = (R[k, k + 1] / R[k, k]
                        - (R[k - 1, k] / R[k - 1, k - 1] if k > 0 else 0.0))
        for k in range(1, n):
            beta[k - 1] = R[k, k] / R[k - 1, k - 1]
        theta, S = _eigh_tridiag(alpha, beta)
        return theta, S[0, :] ** 2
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
    if exp_pair:
        try:
            s_exp = complex(f[1])
        except (TypeError, ValueError):
            raise InvalidArgument(f"f=('exp', s) needs a number s; got {f[1]!r}")
        s_exp = s_exp.real if s_exp.imag == 0.0 else s_exp
        f = lambda x, s_exp=s_exp: np.exp(s_exp * np.asarray(x))   # noqa: E731
    elif isinstance(f, tuple):
        raise InvalidArgument(f"f must be a callable or ('exp', s); got {f!r}")
    if k < 1:
        raise InvalidArgument("k must be >= 1")
    if hasattr(matvec, "shape"):        # LinearOperator / sparse / ndarray
        matvec, _ = _as_operator(matvec)
    xp = _xp(v)
    if xp is not None:                  # device vector → device Krylov
        return _apply_xp(matvec, f, v, k, hermitian, xp)
    v = np.asarray(v, complex if not hermitian else None)
    if v.ndim == 2:
        return _apply_block(matvec, f, v, k, hermitian)
    nv = np.linalg.norm(v)
    if nv < 1e-15:
        raise DomainError("probe/seed vector is (near) zero")
    N = len(v)

    if hermitian and (np.iscomplexobj(v) or _is_complex_operator(matvec, N)):
        # complex HERMITIAN: complex Lanczos, REAL tridiagonal — f(θ) real-
        # valued on a real spectrum, the result reconstructed in C^N.  (For
        # complex f on a Hermitian operator — e^{-iHt} — pass hermitian=True
        # too: θ are real, f(θ) complex is fine.)  One _lanczos_core call —
        # the 2.0 consolidation; q = v/nv preserved so the merge is
        # bit-identical to the former inline loop.
        vc = np.asarray(v, complex)
        al, be, Vb = _lanczos_core(matvec, vc / nv, k, True)
        _check_finite(al, be)
        m = len(al)
        theta, S = _eigh_tridiag(al, be[:m - 1])
        return nv * (Vb @ (S @ (np.asarray(f(theta)) * S[0, :])))

    if hermitian:                                       # ── Lanczos (symmetric) ──
        v = np.asarray(v, float)
        al, be, V = _lanczos_core(matvec, v / nv, k, False)
        _check_finite(al, be)
        m = len(al)
        theta, S = _eigh_tridiag(al, be[:m - 1])
        fth = np.asarray(f(theta))       # a complex f (e^{-iHt}) on a real
        if not np.iscomplexobj(fth):     # symmetric A must keep its imaginary
            fth = fth.astype(float)      # part; a real f casts to float as before
        return nv * (V @ (S @ (fth * S[0, :])))

    # ── Arnoldi (general / non-symmetric, possibly complex) ──
    Q = np.zeros((N, k + 1), complex); H = np.zeros((k + 1, k), complex)
    Q[:, 0] = v / nv; m = k; smax = 0.0
    for j in range(k):
        w = np.asarray(matvec(Q[:, j]), complex)
        for i in range(j + 1):                          # modified Gram–Schmidt
            H[i, j] = np.vdot(Q[:, i], w); w -= H[i, j] * Q[:, i]
        h = np.linalg.norm(w); H[j + 1, j] = h
        smax = max(smax, float(np.abs(H[:j + 2, j]).sum()))
        if _breakdown(h, smax):
            m = j + 1; break
        Q[:, j + 1] = w / h
    _check_finite(H[:m + 1, :m])
    Hm = H[:m, :m]
    vals, W = np.linalg.eig(Hm)                          # f(Hm)·e1 via eig of small Hm
    c = np.linalg.solve(W, np.eye(m, 1)[:, 0].astype(complex))
    fHe1 = W @ (np.asarray(f(vals), complex) * c)
    out = nv * (Q[:, :m] @ fHe1)
    return out


def _apply_block(matvec, f, V, k, hermitian):
    """f(A)·V for a BLOCK of right-hand sides V (N, p), column by column in
    meaning.  Real symmetric A with a block-capable matvec: all columns ride
    ONE block Lanczos (BLAS-3 matvec, batched reorth and batched eigh of the
    Jacobi matrices).  Anything else: the single-vector `apply` per column."""
    N, p = V.shape
    norms = np.linalg.norm(V, axis=0)
    if np.any(norms < 1e-15):
        raise DomainError("probe/seed vector is (near) zero")
    real_sym = (hermitian and not np.iscomplexobj(V) and p > 1
                and not _is_complex_operator(matvec, N)
                and _supports_block(matvec, N))
    if not real_sym:
        cols = [apply(matvec, f, V[:, j], k=k, hermitian=hermitian) for j in range(p)]
        return np.column_stack(cols)
    trid = _lanczos_block(matvec, np.asarray(V, float), k, basis=True)
    for al, be, _ in trid:
        _check_finite(al, be)
    out = None
    for j, (al, be, Vb) in enumerate(trid):
        m = len(al)
        theta, S = _eigh_tridiag(al, be[:m - 1])
        fth = np.asarray(f(theta))
        if not np.iscomplexobj(fth):
            fth = fth.astype(float)
        col = norms[j] * (Vb @ (S @ (fth * S[0, :])))
        if out is None:
            out = np.zeros((N, p), col.dtype)
        elif np.iscomplexobj(col) and not np.iscomplexobj(out):
            out = out.astype(complex)
        out[:, j] = col
    return out



def _thermal_state(Hmv, beta, N, seed=0, k=64):
    """|ψ_β⟩ = e^{−βH/2}|r⟩ (normalized) and its weight N·‖e^{−βH/2}r‖² — the
    typical thermal state shared by the static (operator) and dynamic reads."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(N) / np.sqrt(N)
    psi = apply(Hmv, lambda lam: np.exp(-0.5 * beta * lam), r, k=k)
    w = float(np.real(np.vdot(psi, psi)))
    w = max(w, np.finfo(float).tiny)                        # floor: large β underflow
    return psi / np.sqrt(w), w * N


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
        if engine != "lanczos":
            raise InvalidArgument("deflate requires the lanczos engine")
        if is_c:
            raise DomainError("deflate: real symmetric operators only (for now)")
        lam, W = _topk_pairs(matvec, N, deflate, seed=seed, xp=xp, ref=ref)
        proj = lambda X: X - W @ (W.T @ X)
        mv = lambda X: proj(matvec(proj(X)))
        atoms, scale = lam, (N - deflate) / N
    certifiable = True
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
        tridiags = _harvest_chunked(mv, N, k, probes, chunk, rng, is_c, xp, ref, proj, reorth)
        certifiable = reorth
    elif xp is not None:
        # device operator (torch/cupy/array-API): same draws, on-device;
        # the harvested (α, β) live on the host → certificates work
        tridiags = _harvest_xp(mv, N, k, probes, rng, is_c, xp, ref, proj=proj)
    elif is_c:
        # complex HERMITIAN operator: complex Gaussian probes, complex
        # Lanczos — the tridiagonal (and the whole read side) stays real
        V0 = np.stack([(rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
                       for _ in range(probes)], axis=1)          # same draws as the per-probe loop
        if probes > 1 and N >= 120 and _supports_block(mv, N):
            tridiags = _lanczos_block(mv, V0, k)
        else:
            tridiags = [_lanczos_herm(mv, V0[:, i], k) for i in range(probes)]
    # block pays once the matvec is not trivially small: re-measured in 4.0
    # (dense A, best of 7) — 1.4–2.9× faster than the per-probe loop over
    # N = 120…1000 (p = 8…32), 3–8× at N = 2000; below ~100 it is a wash
    elif probes > 1 and N >= 120 and _supports_block(mv, N):
        V0 = rng.standard_normal((probes, N)).T          # same draws as the loop
        if proj is not None:
            V0 = proj(V0)                  # probes live in the complement
        tridiags = _lanczos_block(mv, V0, k)
    else:
        draws = (rng.standard_normal(N) for _ in range(probes))
        tridiags = [_lanczos(mv, proj(v) if proj is not None else v, k)
                    for v in draws]
    _finite_tridiags(tridiags)
    nodes, weights = [], []
    for theta, w0 in _gauss_rules(tridiags):
        if not reorth and engine == "lanczos":
            theta, w0 = _coalesce(theta, w0)
        w = w0 * (scale / probes)
        if deflate:
            # rounding leaks ~1e-16 of each probe back into the deflated
            # span; it surfaces as massless nodes near 0 that can poison
            # f (log of a stray negative).  Mass dropped here: < k·1e-14.
            keep = w > 1e-14
            theta, w = theta[keep], w[keep]
        nodes.append(theta)
        weights.append(w)
    sizes = [len(th) for th in nodes]
    if atoms is not None:
        nodes.append(np.sort(atoms))
        weights.append(np.full(len(atoms), 1.0 / N))     # exact top-K atoms
    return _Harvest(np.concatenate(nodes), np.concatenate(weights), matvec, N, sizes,
                    tridiags if certifiable else None, scale, 0 if atoms is None else len(atoms), fprint)


def _slq_trace(nodes, weights, N, f):
    """Tr f(A) ≈ N · Σ w·f(node) for a harvested measure."""
    f, fam = _resolve_f(f)
    if fam in ("log", "sqrt") and nodes.size and float(nodes.min()) <= 0.0:
        warnings.warn(
            f"trace('{fam}'): the spectrum reaches <= 0 (min node "
            f"{float(nodes.min()):.3g}) — {fam} is not real there, the "
            "result will be NaN", RuntimeWarning, stacklevel=3)
    return float(N) * float(np.sum(weights * f(nodes)))
