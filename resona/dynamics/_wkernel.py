"""
resona.dynamics — the spectral Jacobian  W[i,j] = ∂λ_i/∂k_j  (Hellmann–Feynman).

The conjugate of the matrix-free response.  For a parametric operator
A(k) = A0 + Σ_j k_j B_j, perturbation theory gives the EXACT first-order
eigenvalue sensitivity (Hellmann–Feynman):

        ∂λ_i/∂k_j  =  v_iᵀ B_j v_i ,        v_i = eigenvector of λ_i.

W needs the eigenvectors (the "expensive" side of the program — O(N³) in general,
but only a few modes via Lanczos for the bottom/top of the spectrum), and in
return gives the exact spectral DESIGN map: predict how the spectrum shifts under
any parameter change, and INVERT it to choose k that hits a target spectrum.
This is the W-kernel that the FA program is built on, made a first-class primitive.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .._core.errors import DomainError, InvalidArgument, OperatorAccessError, ShapeError

__all__ = ["wkernel", "hessian", "design", "track", "kappa_w"]


def _clusters(lam, gap_tol):
    """Index groups of (near-)degenerate eigenvalues: chains of sorted values
    with consecutive gaps ≤ gap_tol.  Each group is in ascending λ order."""
    order = np.argsort(lam, kind="stable")
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if abs(lam[b] - lam[a]) <= gap_tol:
            cur.append(b)
        else:
            groups.append(cur); cur = [b]
    groups.append(cur)
    return [np.asarray(g) for g in groups if len(g) > 1]


def wkernel(eigvecs, perturbations: Sequence, eigvals=None,
            gap_tol: float = 1e-12) -> np.ndarray:
    """W[i,j] = v_iᵀ B_j v_i = ∂λ_i/∂k_j.

    eigvecs       : (N, m) array, columns are the eigenvectors of interest.
    perturbations : list of the B_j (each a dense/sparse matrix OR a matvec callable).
    eigvals       : optional (m,) eigenvalues of the columns.  When given,
                    (near-)degenerate groups |λ_i − λ_p| ≤ gap_tol are treated
                    by degenerate perturbation theory: the slopes of the
                    branches leaving the level along k_j are the eigenvalues
                    of the projected block V_degᴴ B_j V_deg, assigned in
                    ascending order to the group's members in ascending λ
                    (i.e. W[:, j] is the one-sided derivative at k_j = 0⁺ of
                    the ordered eigenvalues).  Without it the diagonal
                    v_iᵀ B_j v_i is returned, which inside a degenerate
                    eigenspace depends on the arbitrary basis chosen there
                    (e.g. [0, 0] instead of [−1, +1] for B = diag(1, −1) on
                    a doubly degenerate level).
    gap_tol       : degeneracy threshold used with ``eigvals``.
    returns       : (m, M) spectral Jacobian.
    """
    V = np.asarray(eigvecs)
    if not np.issubdtype(V.dtype, np.inexact):
        V = V.astype(float)
    if V.ndim != 2:
        raise ShapeError(f"eigvecs must be an (N, m) array; got shape {V.shape}")
    m = V.shape[1]
    groups = []
    if eigvals is not None:
        lam = np.asarray(eigvals, float).ravel()
        if lam.shape != (m,):
            raise InvalidArgument(f"eigvals must have one entry per eigenvector column ({m}); "
                             f"got {lam.size}")
        if not gap_tol >= 0.0:
            raise InvalidArgument(f"gap_tol must be non-negative; got {gap_tol}")
        if m > 1:
            groups = _clusters(lam, float(gap_tol))
    W = np.empty((m, len(perturbations)))
    for j, B in enumerate(perturbations):
        if callable(B):
            for i in range(m):
                v = V[:, i]
                W[i, j] = float(np.real(np.vdot(v, B(v))))
        else:                                   # one block product per B_j
            W[:, j] = np.real(np.einsum('ni,ni->i', V.conj(), B @ V))
        for g in groups:                        # degenerate levels: eigvalsh of the block
            Vg = V[:, g]
            BVg = (np.column_stack([np.asarray(B(Vg[:, c])) for c in range(len(g))])
                   if callable(B) else np.asarray(B @ Vg))
            Mg = Vg.conj().T @ BVg
            W[g, j] = np.linalg.eigvalsh(0.5 * (Mg + Mg.conj().T))
    return W


def _match(V, Vm):
    """Bijective mode matching old → new by maximal total squared overlap
    (Hungarian).  Row-wise argmax can send two old modes to the SAME new
    vector near a crossing and lose a branch for good; this cannot."""
    from .._core._krylov import linear_sum_assignment
    from .._core._backend import _host
    _, perm = linear_sum_assignment(-np.abs(_host(V.conj().T @ Vm)) ** 2)
    return perm


def hessian(eigvals, eigvecs, perturbations: Sequence, modes=None,
            gap_tol: float = 1e-12, A0=None, tol: float = 1e-12) -> np.ndarray:
    """H[i,j,l] = ∂²λ_i/∂k_j∂k_l — the SECOND-order spectral Jacobian
    (Rayleigh–Schrödinger), from the eigenbasis you already have:

        H[i,j,l] = 2 Re Σ_{p≠i} ⟨v_i|B_j|v_p⟩⟨v_p|B_l|v_i⟩ / (λ_i − λ_p).

    Where W = ∂λ/∂k vanishes (band extrema, symmetric points, the vertex of
    an avoided-crossing hyperbola) this is the leading response — the
    curvature `design`/`track` steps cannot see.  Zero extra eigensolves:
    one product Vᴴ B_j V per perturbation.

    eigvals, eigvecs : the FULL eigen-decomposition of A₀ (N values, N×N) —
                       the sum runs over every p ≠ i;  OR only the selected
                       m < N eigenpairs (N×m) together with ``A0`` (matrix,
                       sparse, LinearOperator or matvec callable): then each
                       first-order response is ONE Sternheimer solve
                       (I−P)(A₀−λ_i)(I−P) δv = −(I−P) B_l v_i  (MINRES, `tol`),
                       H[i,j,l] = 2 Re ⟨v_i|B_j|δv⟩ — matrix-free, no O(N³).
    perturbations    : the B_j (dense/sparse matrices or matvec callables), Hermitian.
    modes            : which i to return — None (all), an int m (the first m),
                       or a sequence of indices.
    Returns (m, M, M), symmetric in (j, l).

    Note: second-order theory needs λ_i SIMPLE; pairs closer than
    `gap_tol` are dropped from the sum (degenerate perturbation theory is a
    different object), so H is meaningless for a degenerate λ_i.
    """
    from .._core._backend import _asarray, _astype, _dtype_of, _host
    if not gap_tol >= 0.0:
        raise InvalidArgument(f"gap_tol must be non-negative; got {gap_tol}")
    if not tol >= 0.0:
        raise InvalidArgument(f"tol must be non-negative; got {tol}")
    lam = np.asarray(eigvals, float)
    V = _asarray(eigvecs)                                     # device eigenvectors stay on the device
    if not np.issubdtype(_dtype_of(V), np.inexact):
        V = _astype(V, float)
    N = len(lam)
    if V.ndim == 2 and V.shape[1] == N and V.shape[0] > N:
        if A0 is None:
            raise OperatorAccessError("hessian with a partial eigenbasis (N×m) needs A0 for the Sternheimer solves")
        return _hessian_sternheimer(lam, V, list(perturbations), modes, gap_tol, A0, tol)
    if V.shape != (N, N):
        raise InvalidArgument("hessian needs the FULL eigenbasis (N×N), or N×m eigenvectors plus A0")
    idx = (np.arange(N) if modes is None else
           np.arange(min(int(modes), N)) if np.ndim(modes) == 0 else np.asarray(modes, int))
    Bs = list(perturbations)
    BVs = [np.column_stack([_host(B(V[:, p])) for p in range(N)]) if callable(B) else _host(B @ V)
           for B in Bs]                                       # dense O(N³) path: products on V's device,
    V = _host(V)                                              # the sums over p on the host
    Vi = V[:, idx].conj().T                                   # (m, N)
    cplx = np.iscomplexobj(V) or any(np.iscomplexobj(BV) for BV in BVs)   # real V + imaginary B (a flux)
    Mj = np.empty((len(Bs), len(idx), N), complex if cplx else float)
    for j, BV in enumerate(BVs):
        Mj[j] = Vi @ BV                                       # ⟨v_i|B_j|v_p⟩
    d = lam[idx][:, None] - lam[None, :]
    inv = np.zeros_like(d)
    np.divide(1.0, d, out=inv, where=np.abs(d) > gap_tol)
    return 2.0 * np.real(np.einsum('jip,lip,ip->ijl', Mj, Mj.conj(), inv))


def _hessian_sternheimer(lam, V, Bs, modes, gap_tol, A0, tol):
    """Second-order Jacobian from m < N eigenpairs: Dalgarno–Lewis / Sternheimer."""
    from .._core._krylov import minres
    from .._core._backend import _asarray, _rvdot
    n, m = V.shape
    idx = (np.arange(m) if modes is None else
           np.arange(min(int(modes), m)) if np.ndim(modes) == 0 else np.asarray(modes, int))
    A = A0 if callable(A0) and not hasattr(A0, "shape") else (lambda x, M=A0: M @ x)
    Bmv = [B if callable(B) and not hasattr(B, "shape") else (lambda x, M=B: M @ x) for B in Bs]
    H = np.empty((len(idx), len(Bs), len(Bs)))
    for r, i in enumerate(idx):
        Q = V[:, np.abs(lam - lam[i]) <= gap_tol]                    # P_i: the (near-)degenerate block
        proj = lambda x: x - Q @ (Q.conj().T @ x)
        op = lambda x: proj(_asarray(A(proj(x))) - lam[i] * proj(x))
        BV = [_asarray(Bl(V[:, i])) for Bl in Bmv]
        dv = []
        for bv in BV:
            x, info = minres(op, -proj(bv), rtol=tol, maxiter=10 * n)
            if info != 0:
                import warnings
                warnings.warn(f"hessian: Sternheimer MINRES for mode {i} hit maxiter (rtol={tol:g}); "
                              "H[i] may be inaccurate", RuntimeWarning, stacklevel=2)
            dv.append(proj(x))
        for j in range(len(Bs)):
            for l in range(len(Bs)):
                H[r, j, l] = 2.0 * _rvdot(BV[j], dv[l])   # ⟨v_i|B_j|δv_l⟩ (B_j Hermitian)
    return H

def design(W, target_shift, reg: float = 0.0, rcond: float | None = None) -> np.ndarray:
    """Parameter step dk so that W·dk ≈ target_shift (λ_target − λ_0).

    One Hellmann–Feynman design step — no finite differences, no per-parameter
    eigensolve.  Iterate (recompute W at the new k) for nonlinear targets.

    reg > 0 adds TIKHONOV regularization (relative to the largest singular value²):
    dk = Σ s_i/(s_i²+reg·s_max²) (u_iᵀy) v_i.  This is the bias–variance dial of an
    ILL-POSED inverse (e.g. inverse spectral / conductivity): reg=0 is the exact
    least-squares step (machine-precise when well-posed, but blows up on
    rank-deficient / under-determined W); reg>0 is bounded and ROBUST, recovering a
    SMOOTHED solution — the trade-off a regularized full-response inverse makes.
    """
    if not (np.isfinite(reg) and reg >= 0.0):
        raise InvalidArgument(f"reg (Tikhonov weight) must be non-negative; got {reg}")
    W = np.asarray(W, float); y = np.asarray(target_shift, float)
    if W.ndim != 2:
        raise ShapeError(f"W must be a 2-D matrix, got shape {W.shape}")
    if y.ndim not in (1, 2) or y.shape[0] != W.shape[0]:
        raise ShapeError(f"target_shift must have shape ({W.shape[0]},) or ({W.shape[0]}, k), got {y.shape}")
    if reg <= 0:
        return np.linalg.lstsq(W, y, rcond=rcond)[0]
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        out_shape = (W.shape[1],) if y.ndim == 1 else (W.shape[1], y.shape[1])
        return np.zeros(out_shape, dtype=float)
    s0 = float(s[0])
    sn = s / s0
    filt = (sn / (sn ** 2 + reg)) / s0
    uty = U.T @ y
    if y.ndim == 2:
        return Vt.T @ (filt[:, None] * uty)
    return Vt.T @ (filt * uty)


def track(A0, perturbations: Sequence, path, steps: int = 1,
          modes="all", guard: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the spectral flow  dλ = W(k)·dk  along a parameter path —
    eigenvalues followed by EIGENVECTOR CONTINUATION, so crossings do not
    scramble them (sorted eigenvalues break by O(1) at a crossing; the
    tracked path stays exact — measured 8.9e-15 vs 3.3 in the source
    program's criterion C9).

    Family: wkernel owns ∂λ_i/∂k_j (Hellmann–Feynman); `track` is its line
    integral.  (`design` is the INVERSE step: target Δλ → Δk.)

    A0            : base matrix (the family is LINEAR: A(k) = A0 + Σ k_j B_j).
    perturbations : list of B_j (matrices or matvec callables).
    path          : (T, M) array of parameter points, k(0) … k(T−1).
    steps         : midpoint sub-steps per path segment.

    ``modes`` — the MATRIX-FREE dial:
        'all' (default) → ALL N eigenvalues, dense eigh per midpoint (O(N³));
        k>0  → track only the BOTTOM-k modes via `eigsh` (matrix-free, O(N·k) for
               sparse A0/B); k<0 → the TOP-|k|.  Returns lams of shape (T, |k|).
    ``guard`` (modes≠'all') — warn if a tracked mode is about to LEAVE the block
        (the gap to mode |k|+1 closes): selected-block continuation is exact only
        while the mode group stays spectrally isolated (measured 1e-15 when gapped,
        ~1e-3 when a mode crosses the boundary).  Raise |modes| or use 'all' then.

    Returns (lams, V): lams[(T, m)] — eigenvalues along the path in CONSISTENT
    order (m = N for 'all', else |modes|); V — eigenvectors at the final point.

    Notes: 'all' is dense (one eigh per midpoint — ~100× more accurate
    than frozen-W per eigh, 44–302× fewer eigh than finite-difference); frozen-W
    error grows as C_H·‖dk‖² between refreshes (Theorem E) — `kappa_w` is that dial.
    """
    if int(steps) < 1:
        raise InvalidArgument(f"steps (sub-steps per segment) must be >= 1; got {steps}")
    path = np.asarray(path, float)
    Bs = list(perturbations)

    if modes == "all":
        if any(callable(B) for B in Bs):
            raise OperatorAccessError("track needs explicit matrices for the linear family "
                             "A(k) = A0 + Σ k_j B_j (callables hide the domain)")
        A0_raw = np.asarray(A0)
        Bs_raw = [np.asarray(B) for B in Bs]
        is_cplx = np.iscomplexobj(A0_raw) or any(np.iscomplexobj(B) for B in Bs_raw)
        dt = np.complex128 if is_cplx else np.float64
        A0 = A0_raw.astype(dt, copy=False)
        if not np.allclose(A0, A0.conj().T, atol=1e-10):
            raise DomainError("track's verified domain is HERMITIAN linear families "
                             "(eigh-based continuation); A0 is not Hermitian — for "
                             "non-Hermitian spectra see resona.cloud")
        for j, B in enumerate(Bs_raw):
            if not np.allclose(B, B.conj().T, atol=1e-10):
                raise DomainError(f"track's verified domain is HERMITIAN linear families; "
                                  f"perturbation {j} is not Hermitian")
        Bstack = np.stack([B.astype(dt, copy=False) for B in Bs_raw])
        build = lambda k: A0 + np.tensordot(k, Bstack, axes=1)
        lam, V = np.linalg.eigh(build(path[0]))
        lams = [lam.copy()]
        for seg in range(1, len(path)):
            for s in range(steps):
                a = path[seg - 1] + (path[seg] - path[seg - 1]) * s / steps
                b = path[seg - 1] + (path[seg] - path[seg - 1]) * (s + 1) / steps
                _, Vm = np.linalg.eigh(build(0.5 * (a + b)))
                perm = _match(V, Vm)
                Vsel = Vm[:, perm]
                Wm = np.einsum('ni,mni->im', Vsel.conj(), Bstack @ Vsel).real
                lam = lam + Wm @ (b - a)
                V = Vsel
            lams.append(lam.copy())
        if len(path) > 1:
            _, Vend = np.linalg.eigh(build(path[-1]))
            V = Vend[:, _match(V, Vend)]
        return np.array(lams), V

    # ── MATRIX-FREE selected-block path ──────────────────────────────────────
    import warnings
    from .._core._krylov import eigsh
    from .._core._backend import _xp, _rvdot
    m = abs(int(modes)); top_modes = int(modes) < 0
    which = "LA" if top_modes else "SA"
    sparse_in = hasattr(A0, 'tocsr') and hasattr(A0, 'toarray')
    N = A0.shape[0]
    Mp = path.shape[1]
    kg = m + 1 if guard else m
    kg = min(kg, N)                                  # cannot ask for more modes than N
    host_cplx = (not sparse_in and _xp(A0) is None
                 and (np.iscomplexobj(A0) or any(not callable(B) and np.iscomplexobj(B) for B in Bs)))
    host_dt = np.complex128 if host_cplx else np.float64
    dense_host = not sparse_in and _xp(A0) is None and not any(callable(B) for B in Bs)
    A0_host = np.asarray(A0, host_dt) if dense_host else None
    Bs_host = [np.asarray(B, host_dt) for B in Bs] if dense_host else None

    def build(k):
        if sparse_in:
            return (A0 + sum(float(k[j]) * Bs[j] for j in range(Mp))).tocsc()
        if _xp(A0) is not None:                      # device family: assembled on the device
            return A0 + sum(float(k[j]) * Bs[j] for j in range(Mp))
        if dense_host:
            if Mp == 1:
                return A0_host + float(k[0]) * Bs_host[0]
            out = A0_host.copy()
            for j in range(Mp):
                out += float(k[j]) * Bs_host[j]
            return out
        return np.asarray(A0, host_dt) + sum(float(k[j]) * np.asarray(Bs[j], host_dt)
                                             for j in range(Mp))

    # eigsh start vector: deterministic first call (ARPACK's default v0 is
    # random → run-to-run drift), then the previous block (warm start)
    hint = [np.cos(np.arange(N) * 0.7) + 0.1]

    def block(k):
        """The kg extreme eigenpairs of build(k): eigsh on the large-N path,
        dense eigh when kg >= N (or small dense host N <= 64) — same selected block."""
        mat = build(k)
        if kg >= N or (dense_host and N <= 64):      # eigsh needs k<N; small dense host eigh is exact & 12x faster
            dense = mat.toarray() if hasattr(mat, 'toarray') else np.asarray(mat)
            if not np.issubdtype(dense.dtype, np.inexact):
                dense = dense.astype(float)
            w, Vf = np.linalg.eigh(dense)
            sel = np.arange(kg) if which == "SA" else np.arange(N - kg, N)
            return w[sel], Vf[:, sel]
        return eigsh(lambda x: mat @ x, N, k=kg, which=which, v0=hint[0])   # warns if unconverged

    def Bmv(j, v):
        B = Bs[j]; return B(v) if callable(B) else (B @ v)

    def _select_sorted(vals, vecs):
        o = np.argsort(vals)
        vals, vecs = vals[o], vecs[:, o]
        if top_modes:
            gap = (vals[-m] - vals[-m - 1]) if len(vals) > m else None
            return vals[-m:], vecs[:, -m:], gap, (vals[-1] - vals[0] if len(vals) else 0.0)
        gap = (vals[m] - vals[m - 1]) if len(vals) > m else None
        return vals[:m], vecs[:, :m], gap, (vals[-1] - vals[0] if len(vals) else 0.0)

    vals0, V0, _, _ = _select_sorted(*block(path[0]))
    V = V0; lam = vals0.copy(); lams = [lam.copy()]
    warned = False
    for seg in range(1, len(path)):
        for s in range(steps):
            a = path[seg - 1] + (path[seg] - path[seg - 1]) * s / steps
            b = path[seg - 1] + (path[seg] - path[seg - 1]) * (s + 1) / steps
            _, Vm, gap, span = _select_sorted(*block(0.5 * (a + b)))
            if guard and not warned and gap is not None and gap < 1e-3 * max(span, 1e-30):
                warnings.warn(f"track(modes={modes}): a mode is leaving the selected "
                              "block (boundary gap closing) — selected-block tracking "
                              "may lose accuracy; raise |modes| or use modes='all'.")
                warned = True
            perm = _match(V, Vm)
            Vsel = Vm[:, perm]
            Wm = np.array([[_rvdot(Vsel[:, i], Bmv(j, Vsel[:, i])) for j in range(Mp)]
                           for i in range(m)])
            lam = lam + Wm @ (b - a)
            V = Vsel
            hint[0] = V.sum(axis=1)
        lams.append(lam.copy())
    if len(path) > 1:
        _, Vend, _, _ = _select_sorted(*block(path[-1]))
        V = Vend[:, _match(V, Vend)]
    return np.array(lams), V


def _selected_W(A0, perturbations: Sequence, k, modes) -> np.ndarray:
    """W-block of the `modes` selected eigenvectors — MATRIX-FREE when modes≠'all'.

    modes : 'all'  → dense eigh, W over ALL eigenvectors (the original, O(N³));
            k>0    → the BOTTOM k eigenpairs via Lanczos shift (`eigsh`, which='SA');
            k<0    → the TOP |k| eigenpairs (which='LA').
    For the selected block this needs only matvecs (sparse A0/B → genuinely
    matrix-free, O(N·k) ≪ O(N³)).  Returns W = (m, M).
    """
    from .._core._krylov import eigsh
    from .._core._backend import _xp, _rvdot
    Bs = list(perturbations)
    M = len(k)
    if modes == "all":
        A0_raw = np.asarray(A0)
        Bs_raw = [np.asarray(B) for B in Bs]
        dt = np.complex128 if (np.iscomplexobj(A0_raw) or any(np.iscomplexobj(B) for B in Bs_raw)) else np.float64
        A0d = A0_raw.astype(dt, copy=False)
        Bstack = np.stack([B.astype(dt, copy=False) for B in Bs_raw])
        _, V = np.linalg.eigh(A0d + np.tensordot(k, Bstack, axes=1))
        return np.einsum('ni,mni->im', V.conj(), Bstack @ V).real
    m = abs(int(modes)); which = "SA" if modes > 0 else "LA"
    if hasattr(A0, 'tocsr') and hasattr(A0, 'toarray'):
        A = (A0 + sum(float(k[j]) * Bs[j] for j in range(M))).tocsc()
    elif _xp(A0) is not None:                        # device family: assembled on the device
        A = A0 + sum(float(k[j]) * Bs[j] for j in range(M))
    else:
        dt = np.complex128 if (np.iscomplexobj(A0) or any(not callable(B) and np.iscomplexobj(B) for B in Bs)) else np.float64
        A = np.asarray(A0, dt) + sum(float(k[j]) * np.asarray(Bs[j], dt)
                                     for j in range(M))
    _, V = eigsh(lambda x: A @ x, A.shape[0], k=m, which=which)
    def Bmv(j, v):
        B = Bs[j]; return B(v) if callable(B) else (B @ v)
    return np.array([[_rvdot(V[:, i], Bmv(j, V[:, i])) for j in range(M)]
                     for i in range(m)])


def kappa_w(A0, perturbations: Sequence, k0, eps: float = 1e-5, probes: int = 8,
            seed: int = 0, full: bool = False, modes="all"):
    """κ_W — the local Lipschitz slope of the spectral-flow kernel W:
    max over random unit directions of ‖W(k₀+εu) − W(k₀)‖_F / ε (a one-sided
    first difference).  Because W = ∂λ/∂k, this slope is the local CURVATURE of
    the eigenvalue flow λ(k) — the second-order term frozen-W prediction drops.

    WHAT IT PREDICTS (and the first thing to know): the ACCURACY of a
    frozen-W prediction over a step (Spearman ρ = 0.929 against measured
    frozen-W error, criterion C8).  WHAT IT DOES NOT PREDICT: global
    computational cost — on blind random families ρ(κ_W, cost) ≈ 0.05
    across fresh seeds; cost follows the PATH LENGTH, not the local
    curvature.  Use κ_W to size a trust region for `track`/`design` steps,
    never as a difficulty oracle.

    ``full=True`` → (max, values): the whole per-direction distribution.

    ``modes`` — the MATRIX-FREE dial (the conjugate W-side, completed):
        'all' (default) → curvature of the FULL spectral Jacobian (dense eigh, O(N³));
        k>0  → curvature of the BOTTOM-k modes' sub-Jacobian, MATRIX-FREE via `eigsh`
               (only matvecs — for SPARSE A0/B this is O(N·k), measured 9×→1913×
               vs dense at N=1k→8k with rel.err ~1e-9 on the same block);
        k<0  → the TOP-|k| modes.
    Note: modes=k reads κ_W of the SELECTED block — the right scope when you
    design/track only those modes — NOT the full-spectrum κ_W (a different number).
    The matrix-free win is real only for sparse/structured A0,B (cheap matvec);
    on a dense A0 `eigsh` still avoids the full spectrum but pays a denser solve.

    Family: wkernel owns W; this is W's local Lipschitz read.
    """
    if not eps > 0.0:
        raise InvalidArgument(f"eps (difference step) must be positive; got {eps}")
    if int(probes) <= 0:
        raise InvalidArgument(f"probes must be positive; got {probes}")
    k0 = np.asarray(k0, float)
    rng = np.random.default_rng(seed)
    W0 = _selected_W(A0, perturbations, k0, modes)
    vals = []
    for _ in range(probes):
        u = rng.standard_normal(len(k0)); u /= np.linalg.norm(u)
        Wu = _selected_W(A0, perturbations, k0 + eps * u, modes)
        vals.append(float(np.linalg.norm(Wu - W0) / eps))
    return (max(vals), np.array(vals)) if full else max(vals)
