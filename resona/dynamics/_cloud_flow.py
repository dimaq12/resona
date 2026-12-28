"""
resona.dynamics — the MOVE verb for the NON-HERMITIAN corner.

The biorthogonal spectral Jacobian and complex eigenvalue flow.  Where
`resona.wkernel` owns the Hermitian sensitivity  ∂λ_i/∂k_j = v_iᵀ B_j v_i
(one eigenvector, real spectrum), this module owns its non-self-adjoint
generalization, where the spectrum is COMPLEX and a single eigenvector is
not enough.  For a parametric family

        A(k) = A0 + Σ_j k_j B_j        (A0, B_j NOT assumed symmetric)

standard non-Hermitian (non-normal) perturbation theory gives the EXACT
first-order eigenvalue sensitivity in terms of the LEFT and RIGHT
eigenvectors (the biorthogonal pair):

        ∂λ_i/∂k_j  =  (u_i^* B_j v_i) / (u_i^* v_i),

    A v_i = λ_i v_i        (right eigenvector, column of V)
    u_i^* A = λ_i u_i^*    (left  eigenvector, i.e. A^H u_i = conj(λ_i) u_i)

For a Hermitian A this collapses to u_i = v_i and  u_i^* v_i = 1, recovering
`dynamics.response_kernel_from_eigenbasis` exactly.

THE NEW PHYSICS — exceptional points.  The denominator  u_i^* v_i  is the
(unnormalized) PHASE RIGIDITY.  At an EXCEPTIONAL POINT two eigenvalues and
their eigenvectors coalesce; there left ⊥ right, so  u_i^* v_i → 0  and the
sensitivity  ∂λ/∂k → ∞  (it diverges like ε^{-1/2} as a Puiseux series in the
distance ε to the EP).  That blow-up is not a bug: it is the defining feature
of a defective spectrum, and `phase_rigidity` / `exceptional_point` locate it
matrix-free.

Limits (read `operator.NonHermitianSpectrum` first).  Arnoldi Ritz vectors for a
non-normal operator are NOT reliable far from convergence — the cloud sits in
the numerical range, not on the spectrum.  For TARGETED interior eigenvalues
we therefore use shift-invert Arnoldi (`resona._krylov.eigs_shift_invert`)
and ALWAYS report the two-sided residuals ‖A v − λ v‖ and ‖u^H A − λ u^H‖.
Near an EP the biorthogonal formula legitimately diverges — that is the read,
not an error.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from .._core._funm import _solve_sylvester_tri, _swap_schur_1x1, complex_schur_hessenberg
from .._core.errors import InvalidArgument, NonFiniteInput, ShapeError

__all__ = [
    "biorthogonal_eigs",
    "cloud_wkernel",
    "cloud_track",
    "phase_rigidity",
    "exceptional_point",
]


# ──────────────────────────────────────────────────────────────────────────
# left+right eigenpairs near a target, with two-sided residuals
# ──────────────────────────────────────────────────────────────────────────
def _build(A0, Bs, k):
    """Assemble A(k) = A0 + Σ k_j B_j as a dense complex array (for ground
    truth / small problems) — Bs are dense or sparse matrices."""
    A = A0.toarray().astype(complex) if hasattr(A0, 'toarray') else np.array(A0, dtype=complex)
    for kj, B in zip(k, Bs):
        Bd = B.toarray() if hasattr(B, 'toarray') else np.asarray(B)
        A = A + kj * Bd
    return A


def _match_targets(vals, targets):
    """Greedy nearest-value matching of computed eigenvalues to `targets`
    (each target consumed once).  Returns the index array into `vals`."""
    vals = np.asarray(vals, complex)
    idx = []
    used = np.zeros(len(vals), bool)
    for t in np.atleast_1d(targets):
        d = np.abs(vals - t)
        d[used] = np.inf
        j = int(np.argmin(d))
        used[j] = True
        idx.append(j)
    return np.array(idx, int)


def _band_solver(M, s, n):
    """x ↦ (M − sI)⁻¹x for a sparse M with coordinates (`tocoo()`): banded LU with
    partial pivoting in LAPACK band storage — O(n·kl·(kl+ku)) time and memory."""
    C = M.tocoo()
    r, c, v = np.asarray(C.row), np.asarray(C.col), np.asarray(C.data, complex)
    kl = int(max((r - c).max(initial=0), 0)); ku = int(max((c - r).max(initial=0), 0))
    d = kl + ku                                      # row of the diagonal in band storage
    AB = np.zeros((2 * kl + ku + 1, n), complex)     # + kl rows of pivoting fill-in
    np.add.at(AB, (d + r - c, c), v)
    AB[d] -= s
    piv = np.arange(n)
    for j in range(n):
        lo = min(kl, n - 1 - j)
        cs = np.arange(j, min(n, j + d + 1))
        p = int(np.argmax(np.abs(AB[d:d + lo + 1, j]))); piv[j] = j + p
        if p:                                        # swap rows j and j+p in columns cs
            a, b = AB[d - (cs - j), cs].copy(), AB[d + p - (cs - j), cs].copy()
            AB[d - (cs - j), cs], AB[d + p - (cs - j), cs] = b, a
        if AB[d, j] == 0:                            # includes the last column (lo = 0)
            raise np.linalg.LinAlgError("shift-invert: M − σI is singular")
        if lo:
            l = AB[d + 1:d + 1 + lo, j] / AB[d, j]
            AB[d + 1:d + 1 + lo, j] = l
            I = (j + 1 + np.arange(lo))[:, None]; Cc = cs[None, 1:]
            AB[d + I - Cc, Cc] -= l[:, None] * AB[d + j - Cc, Cc]

    def solve(b):
        x = np.array(b, complex)
        for j in range(n):                           # L (row swaps applied in order)
            if piv[j] != j:
                x[j], x[piv[j]] = x[piv[j]], x[j]
            lo = min(kl, n - 1 - j)
            if lo:
                x[j + 1:j + 1 + lo] -= AB[d + 1:d + 1 + lo, j] * x[j]
        for j in range(n - 1, -1, -1):               # U, bandwidth kl + ku
            x[j] /= AB[d, j]
            t = max(0, j - d)
            if t < j:
                x[t:j] -= AB[d + t - j:d, j] * x[j]
        return x
    return solve


def biorthogonal_eigs(A0, Bs, targets, k=None, matrix_free: bool = False,
                      sigma=None, tol: float = 0.0) -> dict:
    """LEFT and RIGHT eigenvectors of A(k) for the eigenvalues nearest each
    target value, with two-sided residuals.

    A0, Bs   : the linear family  A(k) = A0 + Σ k_j B_j.
    targets  : complex values; the returned eigenpairs are the spectral
               eigenvalues NEAREST these (one each).
    k        : parameter point (default zeros → A(0) = A0).
    matrix_free : if True use shift-invert Arnoldi (targeted,
               for large/sparse A); else a dense `numpy.linalg.eig` (ground
               truth, exact biorthogonal pair).
    sigma    : shift for the matrix-free path (default: mean of targets).

    Returns dict with
        vals  (m,)        the targeted eigenvalues λ_i
        R     (N, m)      right eigenvectors v_i (columns)
        L     (N, m)      left  eigenvectors u_i (columns), so u_i^* A = λ_i u_i^*
        denom (m,)        u_i^* v_i  (the phase-rigidity numerator)
        res_r (m,)        ‖A v_i − λ_i v_i‖   (right residual)
        res_l (m,)        ‖u_i^H A − λ_i u_i^H‖ (left residual)
    """
    targets = np.atleast_1d(np.asarray(targets, complex))
    m = len(targets)
    if k is None:
        k = np.zeros(len(Bs))
    k = np.asarray(k, complex if np.iscomplexobj(k) else float)

    # ARPACK shift-invert needs 1 ≤ nev ≤ N−1 (here nev ≥ 1 only if N ≥ 3); at
    # N < 3 it cannot run, so fall back to the exact dense path (no information
    # lost — dense eig IS the ground truth at this size).
    n0 = A0.shape[0]
    if matrix_free and n0 < 3:
        matrix_free = False

    if not matrix_free:
        A = _build(A0, Bs, k)
        # right pairs
        w, V = np.linalg.eig(A)
        # left pairs from A^H:  A^H u = conj(λ) u  ⇒ u^* A = λ u^*
        wL, U = np.linalg.eig(A.conj().T)
        idxR = _match_targets(w, targets)
        vals = w[idxR]
        R = V[:, idxR]
        # match left eigvecs to the SAME eigenvalues (conjugate side)
        idxL = _match_targets(wL.conj(), vals)
        L = U[:, idxL]
        A_for_res = A
    else:
        from .._core._krylov import eigs_shift_invert
        if sigma is None:
            sigma = complex(np.mean(targets))
        kv = np.zeros(len(Bs)) if k is None else np.asarray(k)
        As = A0.astype(complex) if hasattr(A0, 'astype') else np.asarray(A0, complex)
        for kj, B in zip(kv, Bs):                     # sparse inputs stay sparse — never densified
            if kj != 0:
                As = As + kj * B
        n_ = As.shape[0]
        # number of eigenpairs to request around the shift
        nev = max(m + 2, 6)
        nev = min(nev, n_ - 2)

        def si(M, s_):                               # (M − s I)⁻¹, never densifying a sparse input
            if hasattr(M, 'tocsc'):
                if type(M).__module__.startswith("scipy"):   # scipy sparse: scipy is installed → sparse LU
                    from scipy.sparse.linalg import splu
                    from scipy.sparse import identity
                    lu = splu((M - s_ * identity(n_, dtype=complex, format='csc')).tocsc())
                    return lu.solve
                return _band_solver(M, s_, n_)       # any other sparse (COO-capable) matrix
            inv = np.linalg.inv(np.asarray(M, complex) - s_ * np.eye(n_))
            return lambda x: inv @ x
        AH = As.conj().T
        valsR, R_all = eigs_shift_invert(si(As, sigma), lambda x: As @ x, n_, sigma, nev,
                                         tol=max(tol, 1e-12) if tol else 1e-12, nconv=m)
        valsL, L_all = eigs_shift_invert(si(AH, np.conj(sigma)), lambda x: AH @ x, n_, np.conj(sigma), nev,
                                         tol=max(tol, 1e-12) if tol else 1e-12, nconv=m)
        idxR = _match_targets(valsR, targets)
        vals = valsR[idxR]
        R = R_all[:, idxR]
        idxL = _match_targets(valsL.conj(), vals)
        L = L_all[:, idxL]
        A_for_res = As

    # two-sided residuals
    res_r = np.empty(m)
    res_l = np.empty(m)
    denom = np.empty(m, complex)
    for i in range(m):
        v = R[:, i]
        u = L[:, i]
        v = v / np.linalg.norm(v)
        u = u / np.linalg.norm(u)
        R[:, i] = v
        L[:, i] = u
        Av = A_for_res @ v
        uA = A_for_res.conj().T @ u            # (u^H A)^H = A^H u
        res_r[i] = np.linalg.norm(Av - vals[i] * v)
        res_l[i] = np.linalg.norm(uA - np.conj(vals[i]) * u)
        denom[i] = np.vdot(u, v)               # u^* v = u^H v

    return dict(vals=vals, R=R, L=L, denom=denom, res_r=res_r, res_l=res_l)


# ──────────────────────────────────────────────────────────────────────────
# 1. the biorthogonal spectral Jacobian
# ──────────────────────────────────────────────────────────────────────────
def cloud_wkernel(A0, Bs, targets, k=None, matrix_free: bool = False,
                  sigma=None, return_pairs: bool = False):
    """W[i,j] = (u_i^* B_j v_i) / (u_i^* v_i) = ∂λ_i/∂k_j — the NON-HERMITIAN
    spectral Jacobian for the targeted COMPLEX eigenvalues of
    A(k) = A0 + Σ_j k_j B_j.

    The biorthogonal (left+right eigenvector) generalization of
    `dynamics.response_kernel_from_eigenbasis`; reduces to it exactly when A is Hermitian.

    A0, Bs   : the linear family.
    targets  : complex values; W is computed for the eigenvalues nearest them.
    k        : parameter point (default A(0)).
    matrix_free : shift-invert Arnoldi targeting (large/sparse) vs dense eig.
    return_pairs : also return the `biorthogonal_eigs` dict (eigvecs, residuals,
               phase rigidity) — recommended so the caller can check residuals.

    Returns W of shape (m, M)  (complex), or (W, info) if return_pairs.
    """
    info = biorthogonal_eigs(A0, Bs, targets, k=k, matrix_free=matrix_free,
                             sigma=sigma)
    R, L, denom, vals = info["R"], info["L"], info["denom"], info["vals"]
    m = R.shape[1]
    M = len(Bs)
    W = np.empty((m, M), complex)
    for j, B in enumerate(Bs):
        Bd = B
        for i in range(m):
            v = R[:, i]
            u = L[:, i]
            Bv = Bd @ v
            W[i, j] = np.vdot(u, Bv) / denom[i]      # (u^* B v)/(u^* v)
    return (W, info) if return_pairs else W


# ──────────────────────────────────────────────────────────────────────────
# 2. complex eigenvalue continuation
# ──────────────────────────────────────────────────────────────────────────
def cloud_track(A0, Bs, path, modes, matrix_free: bool = False, sigma=None,
                return_rigidity: bool = False):
    """Follow chosen COMPLEX eigenvalues λ(k) along a parameter path — the
    non-Hermitian analogue of `dynamics.track_branches`.

    At each path point we re-solve the eigenproblem near the CURRENT λ values
    (continuation in the complex plane): the eigenvalue is tracked by nearest
    -value matching from the previous point, so crossings / complex orbits do
    not scramble the labelling.

    A0, Bs   : the linear family  A(k) = A0 + Σ k_j B_j.
    path     : (T, M) array of parameter points  k(0) … k(T-1).
    modes    : complex target value(s) at path[0]; these eigenvalues are
               followed.  Scalar or length-m sequence.
    matrix_free : shift-invert targeting vs dense eig at each point.
    sigma    : base shift for the matrix-free path (default: tracks the values).
    return_rigidity : also return |u^* v| along the path (EP proximity).

    Returns lams (T, m)  — the tracked complex eigenvalues; or (lams, rig)
    with rig (T, m) = |u_i^* v_i| at each point if return_rigidity.

    Note: continuation assumes the step is small enough that nearest-value
    matching is unambiguous — near an EP, where two eigenvalues coalesce, the
    labelling and the sensitivity both legitimately break down (use the
    phase-rigidity read to detect it).
    """
    path = np.asarray(path, float)
    T = path.shape[0]
    cur = np.atleast_1d(np.asarray(modes, complex))
    m = len(cur)
    lams = np.empty((T, m), complex)
    rig = np.empty((T, m))
    for t in range(T):
        sig = sigma if (sigma is not None) else (complex(np.mean(cur)) if matrix_free else None)
        info = biorthogonal_eigs(A0, Bs, cur, k=path[t],
                                 matrix_free=matrix_free, sigma=sig)
        cur = info["vals"]
        lams[t] = cur
        rig[t] = np.abs(info["denom"])
    return (lams, rig) if return_rigidity else lams


# ──────────────────────────────────────────────────────────────────────────
# 3. phase rigidity & exceptional-point detector
# ──────────────────────────────────────────────────────────────────────────
def phase_rigidity(A0, Bs, targets, k=None, matrix_free: bool = False,
                   sigma=None) -> dict:
    """The PHASE RIGIDITY r_i = |u_i^* v_i| / (‖u_i‖ ‖v_i‖) of the targeted
    eigenvalues — the EP proximity gauge.

    For unit-normalized biorthogonal pairs r_i ∈ (0, 1]:  r_i = 1 for a normal
    eigenvalue, r_i → 0 as the eigenvalue approaches an EXCEPTIONAL POINT (left
    and right eigenvectors become orthogonal, the eigenvalue becomes defective,
    and ∂λ/∂k ~ r_i^{-1} diverges).

    Returns dict with  rigidity (m,), vals (m,), denom, res_r, res_l.
    """
    info = biorthogonal_eigs(A0, Bs, targets, k=k, matrix_free=matrix_free,
                             sigma=sigma)
    # R, L already unit-normalized in biorthogonal_eigs → |denom| IS the rigidity
    info["rigidity"] = np.abs(info["denom"])
    return info


def _complex_schur_full(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full unitary complex Schur decomposition ``A = Z @ T @ Z.conj().T`` (pure NumPy)."""
    H = np.array(A, dtype=np.complex128, copy=True)
    n = H.shape[0]
    if n <= 1:
        return H, np.eye(n, dtype=np.complex128)
    Q = np.eye(n, dtype=np.complex128)
    for j in range(n - 2):
        x = H[j + 1:, j]
        alpha = float(np.linalg.norm(x))
        if alpha == 0.0:
            continue
        ph = x[0] / abs(x[0]) if x[0] != 0 else (1.0 + 0.0j)
        v = x.copy()
        v[0] += ph * alpha
        nv = float(np.linalg.norm(v))
        if nv == 0.0:
            continue
        v /= nv
        H[j + 1:, j:] -= 2.0 * np.outer(v, v.conj() @ H[j + 1:, j:])
        H[:, j + 1:] -= 2.0 * np.outer(H[:, j + 1:] @ v, v.conj())
        Q[:, j + 1:] -= 2.0 * np.outer(Q[:, j + 1:] @ v, v.conj())
        H[j + 2:, j] = 0.0
    T, U_hess = complex_schur_hessenberg(H)
    Z = Q @ U_hess
    return T, Z


def _order_schur_nearest(T: np.ndarray, Z: np.ndarray, center: complex, q: int) -> None:
    """Reorder the ``q`` Schur diagonal entries of ``T`` closest to ``center`` into ``T[:q, :q]`` in-place."""
    n = T.shape[0]
    diag = np.diag(T)
    chosen = set(np.argsort(np.abs(diag - center))[:q].tolist())
    in_cluster = [i in chosen for i in range(n)]
    pos = 0
    for k in range(n):
        if in_cluster[k]:
            for s in range(k - 1, pos - 1, -1):
                _swap_schur_1x1(T, Z, s)
                in_cluster[s], in_cluster[s + 1] = in_cluster[s + 1], in_cluster[s]
            pos += 1


def _riesz_projector_schur(A: np.ndarray, center: complex, q: int):
    """Exact O(N^3) Riesz projector ``P = U_q @ Vh_q`` and orthonormal Schur basis ``U_q`` for ``q`` modes."""
    T, Z = _complex_schur_full(A)
    n = T.shape[0]
    _order_schur_nearest(T, Z, center, q)
    T11 = T[:q, :q].copy()
    U_q = Z[:, :q].copy()
    if q == n:
        Vh_q = U_q.conj().T
        sep = float("inf")
    else:
        T22 = T[q:, q:]
        T12 = T[:q, q:]
        d1 = np.diag(T11)
        d2 = np.diag(T22)
        sep = float(np.min(np.abs(d1[:, None] - d2[None, :])))
        anorm = max(float(np.linalg.norm(A, "fro")), 1.0)
        if sep <= 1e-13 * anorm:
            return None
        # T11 @ Y - Y @ T22 = T12 => P_schur = [[I_q, +Y], [0, 0]] commutes with T and satisfies P^2 = P!
        Y = _solve_sylvester_tri(T11, T22, T12)
        Vh_q = U_q.conj().T + Y @ Z[:, q:].conj().T
    P = U_q @ Vh_q
    return P, U_q, Vh_q, T11, sep


def _schur_cluster_invariants(
    A: np.ndarray,
    Bs_dense: Optional[list[np.ndarray]],
    q: int,
    center: complex,
):
    """Holomorphic Riesz-Schur cluster invariants ``(lam_bar, tau_2..tau_q)`` and analytic Jacobian ``J_tau``."""
    res = _riesz_projector_schur(A, center, q)
    if res is None:
        return None
    P, U_q, Vh_q, T11, sep = res
    lam_bar = complex(np.trace(T11) / q)
    Iq = np.eye(q, dtype=np.complex128)
    N_q = T11 - lam_bar * Iq
    N_pows = [Iq]
    for _ in range(1, q + 1):
        N_pows.append(N_pows[-1] @ N_q)
    tau_vec = np.array([np.trace(N_pows[m]) for m in range(2, q + 1)], dtype=np.complex128)

    if Bs_dense is None:
        return lam_bar, tau_vec, None, None, U_q, Vh_q, N_q, T11, P, sep

    M = len(Bs_dense)
    d_lambar = np.zeros(M, dtype=np.complex128)
    J_tau = np.zeros((q - 1, M), dtype=np.complex128)
    for j in range(M):
        B_tilde = Vh_q @ (Bs_dense[j] @ U_q)
        dl_j = complex(np.trace(B_tilde) / q)
        d_lambar[j] = dl_j
        for idx_m, m in enumerate(range(2, q + 1)):
            tau_prev = 0.0j if m == 2 else tau_vec[idx_m - 1]
            J_tau[idx_m, j] = m * np.trace(N_pows[m - 1] @ B_tilde) - m * tau_prev * dl_j

    return lam_bar, tau_vec, d_lambar, J_tau, U_q, Vh_q, N_q, T11, P, sep


def _tightest_q_cluster(eigs: np.ndarray, q: int) -> np.ndarray:
    """Return the ``q`` eigenvalues in ``eigs`` with smallest cluster diameter."""
    eigs = np.asarray(eigs, dtype=np.complex128)
    best_cluster = eigs[:q]
    best_diam = float("inf")
    for i in range(len(eigs)):
        near = eigs[np.argsort(np.abs(eigs - eigs[i]))[:q]]
        diam = float(np.max(np.abs(near[:, None] - near[None, :])))
        if diam < best_diam:
            best_diam = diam
            best_cluster = near
    return best_cluster


def _cluster_diameter(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=np.complex128)
    if vals.size < 2:
        return 0.0
    if vals.size == 2:
        return float(np.abs(vals[0] - vals[1]))
    return float(np.max(np.abs(vals[:, None] - vals[None, :])))


def _classify_schur_collision(tau_vec: np.ndarray, N_q: np.ndarray, A_norm: float, q: int) -> tuple[str, bool]:
    """Classify a converged Schur cluster into ``EP_{q}``, ``DP``, ``mixed_EP``, or ``near_EP``."""
    scale = max(float(A_norm), 1.0)
    coalesced = all(
        abs(tau_vec[m - 2]) <= 1e-7 * (scale ** m)
        for m in range(2, q + 1)
    )
    if not coalesced:
        return "near_EP", False
    sv = np.linalg.svd(N_q, compute_uv=False)
    rank_N = int(np.sum(sv > 1e-7 * scale))
    if rank_N == 0:
        return "DP", True
    if rank_N == q - 1:
        return f"EP_{q}", True
    return "mixed_EP", True


def _polish_ep_schur(
    A0_d: np.ndarray,
    Bs_d: list[np.ndarray],
    k_init: np.ndarray,
    q: int,
    center_init: complex,
    *,
    real_params: bool,
    active_cols: list[int],
    max_steps: int = 12,
    bounds_1d: Optional[tuple[float, float]] = None,
):
    """Damped holomorphic Gauss-Newton / Newton solver on Riesz-Schur trace invariants ``tau_2..tau_q = 0``."""
    n = A0_d.shape[0]
    k_cur = np.array(k_init, dtype=np.complex128, copy=True)
    center_cur = complex(center_init)

    def _assemble_dense(kv: np.ndarray) -> np.ndarray:
        out = A0_d.copy()
        for j, Bj in enumerate(Bs_d):
            if kv[j] != 0:
                out = out + kv[j] * Bj
        return out

    def _scaled_weights(A_mat: np.ndarray) -> tuple[np.ndarray, float]:
        anorm = max(float(np.linalg.norm(A_mat, "fro")), 1.0)
        s_unit = max(anorm / math.sqrt(n), 1.0)
        w = np.array([1.0 / (m * (s_unit ** m)) for m in range(2, q + 1)], dtype=float)
        return w, anorm

    A_cur = _assemble_dense(k_cur)
    inv_cur = _schur_cluster_invariants(A_cur, Bs_d, q, center_cur)
    if inv_cur is None:
        return None

    prev_dk: Optional[np.ndarray] = None
    for _ in range(max_steps):
        lam_bar, tau_vec, d_lambar, J_tau, U_q, Vh_q, N_q, T11, P, sep = inv_cur
        w_row, anorm = _scaled_weights(A_cur)
        r_scaled = w_row * tau_vec
        res_norm = float(np.linalg.norm(r_scaled))
        if res_norm <= 1e-15:
            break

        J_act = J_tau[:, active_cols]
        if real_params:
            Jr = np.vstack([(w_row[:, None] * J_act).real, (w_row[:, None] * J_act).imag])
            rr = np.concatenate([r_scaled.real, r_scaled.imag])
            U_s, sv, Vt_s = np.linalg.svd(Jr, full_matrices=False)
            if sv.size == 0 or sv[0] <= 1e-15:
                break
            keep = sv > 1e-12 * sv[0]
            dk_act = -(Vt_s[keep].T @ ((U_s[:, keep].T @ rr) / sv[keep])).astype(np.complex128)
        else:
            Jc = w_row[:, None] * J_act
            U_s, sv, Vh_s = np.linalg.svd(Jc, full_matrices=False)
            if sv.size == 0 or sv[0] <= 1e-15:
                break
            keep = sv > 1e-12 * sv[0]
            dk_act = -(Vh_s[keep].conj().T @ ((U_s[:, keep].conj().T @ r_scaled) / sv[keep]))

        if float(np.linalg.norm(dk_act)) <= 1e-15 * max(1.0, float(np.linalg.norm(k_cur))):
            break

        # Detect double-root geometric halving at a DP_2 (tau_2 ~ c*(k - k_dp)^2 => dk_new / dk_prev ~ 0.5)
        alphas = [1.0, 0.5, 0.25, 0.125, 0.0625]
        if (
            prev_dk is not None
            and len(active_cols) == 1
            and abs(prev_dk[0]) > 1e-14
            and abs(dk_act[0] / prev_dk[0] - 0.5) < 0.05
        ):
            alphas = [2.0] + alphas

        accepted = False
        for alpha in alphas:
            step_vec = alpha * dk_act
            k_trial = k_cur.copy()
            k_trial[active_cols] += step_vec
            if real_params:
                k_trial = k_trial.real.astype(np.complex128)
            if bounds_1d is not None:
                b_lo, b_hi = bounds_1d
                b_span = max(b_hi - b_lo, 1e-12)
                if not (b_lo - 0.5 * b_span <= k_trial[0].real <= b_hi + 0.5 * b_span):
                    continue
            center_trial = lam_bar + complex(d_lambar[active_cols] @ step_vec)
            A_trial = _assemble_dense(k_trial)
            inv_trial = _schur_cluster_invariants(A_trial, Bs_d, q, center_trial)
            if inv_trial is None:
                continue
            w_trial, _ = _scaled_weights(A_trial)
            res_trial = float(np.linalg.norm(w_trial * inv_trial[1]))
            if res_trial < res_norm * (1.0 - 1e-4 * min(alpha, 1.0)) or res_trial <= 1e-15:
                prev_dk = step_vec if alpha == 1.0 else None
                k_cur = k_trial
                A_cur = A_trial
                center_cur = inv_trial[0]
                inv_cur = inv_trial
                accepted = True
                break

        if not accepted:
            break

    lam_bar, tau_vec, d_lambar, J_tau, U_q, Vh_q, N_q, T11, P, sep = inv_cur
    anorm = max(float(np.linalg.norm(A_cur, "fro")), 1.0)
    collision_kind, coalesced = _classify_schur_collision(tau_vec, N_q, anorm, q)
    schur_cond = float(np.linalg.cond(U_q))
    tau_norm = float(np.linalg.norm(tau_vec))
    nilpotent_norm = float(np.linalg.norm(N_q, "fro"))
    return {
        "k_vec": k_cur,
        "lam_bar": lam_bar,
        "tau_vec": tau_vec,
        "U_q": U_q,
        "N_q": N_q,
        "T11": T11,
        "P": P,
        "schur_cond": schur_cond,
        "tau_norm": tau_norm,
        "nilpotent_norm": nilpotent_norm,
        "collision_kind": collision_kind,
        "coalesced": coalesced,
    }


def exceptional_point(A0, Bs, bracket=None, target_pair=None, n_scan: int = 201,
                      refine: bool = True, matrix_free: bool = False, *,
                      order: Optional[int] = None, k0=None, engine: str = "auto") -> Any:
    """Locate and polish an Exceptional Point ``EP_q`` (or classify a diagonalizable ``DP``).

    Supports three modes while preserving 100% backward compatibility with 1D scans:
    1. ``engine="exact"`` (1-parameter pencil ``len(Bs) == 1``): delegates to
       ``dynamics.exceptional_points_exact(A0, Bs[0])`` for a zero-bit-loss algebraic EP/DP atlas.
    2. 1D scan + holomorphic Riesz-Schur ``kappa = 1`` polishing (``bracket=(k_lo, k_hi)``):
       scans ``k_0`` across ``bracket``, tracks the coalescing eigenvalues, and under
       ``refine=True`` polishes the collision via single-valued Riesz-Schur trace invariants
       ``tau_m(k) = Tr(((A(k) - lam_bar I) P(k))^m) = 0`` (falling back to matrix-free golden
       section when ``matrix_free=True`` or ``N > 256`` or at avoided crossings).
    3. Multi-parameter ``M >= 1`` direct Riesz-Schur Newton solve (``bracket=None, k0=...``):
       converges quadratically onto higher-order ``EP_q`` (e.g. ``order=3`` ``EP_3``) with
       orthonormal Schur subspace condition number ``schur_cond == 1.0``.
    """
    if not isinstance(engine, str) or engine not in ("auto", "schur", "golden", "exact"):
        raise InvalidArgument(
            f"exceptional_point: engine must be one of 'auto', 'schur', 'golden', 'exact', got {engine!r}"
        )

    if not isinstance(Bs, (list, tuple)) or len(Bs) == 0:
        raise InvalidArgument("exceptional_point requires a non-empty list/tuple Bs of perturbation matrices")

    if engine == "exact":
        if len(Bs) != 1:
            raise InvalidArgument(
                f"exceptional_point(engine='exact') requires a 1-parameter pencil len(Bs) == 1, got {len(Bs)}"
            )
        from ._ep_exact import exceptional_points_exact
        return exceptional_points_exact(A0, Bs[0])

    if bracket is None and k0 is None:
        raise InvalidArgument(
            "exceptional_point requires bracket=(k_lo, k_hi), k0=..., or engine='exact'"
        )

    if order is not None:
        if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or int(order) < 2:
            raise InvalidArgument(f"exceptional_point: order must be an integer >= 2, got {order!r}")
        q = int(order)
    elif target_pair is not None:
        tp_init = np.atleast_1d(np.asarray(target_pair, complex))
        if tp_init.size < 2:
            raise InvalidArgument(
                "exceptional_point: target_pair must contain at least 2 eigenvalues when order is None"
            )
        q = int(tp_init.size)
    else:
        q = 2

    if not hasattr(A0, "shape") or len(A0.shape) != 2 or A0.shape[0] != A0.shape[1]:
        raise ShapeError("exceptional_point: A0 must be a 2D square matrix")
    N = int(A0.shape[0])
    if q > N:
        raise InvalidArgument(f"exceptional_point: cluster order q={q} exceeds matrix dimension N={N}")

    M = len(Bs)
    if engine == "schur" and matrix_free:
        raise InvalidArgument("exceptional_point: engine='schur' requires matrix_free=False")

    use_schur_dense = (engine in ("auto", "schur")) and (not matrix_free) and (N <= 256 or engine == "schur")

    # ── Mode A: Direct multi-parameter Riesz-Schur Newton from k0 (no 1D bracket scan) ──
    if bracket is None:
        if matrix_free or engine == "golden":
            raise InvalidArgument(
                "exceptional_point without bracket requires dense Schur engine (matrix_free=False, engine!='golden')"
            )
        k0_arr = np.atleast_1d(np.asarray(k0))
        if k0_arr.ndim != 1 or k0_arr.size != M:
            raise ShapeError(f"exceptional_point: k0 must have shape ({M},), got {k0_arr.shape}")
        if not np.all(np.isfinite(k0_arr)):
            raise NonFiniteInput("exceptional_point: k0 contains non-finite values")

        A0_d = A0.toarray().astype(np.complex128) if hasattr(A0, "toarray") else np.array(A0, dtype=np.complex128)
        Bs_d = [
            B.toarray().astype(np.complex128) if hasattr(B, "toarray") else np.array(B, dtype=np.complex128)
            for B in Bs
        ]
        if not np.all(np.isfinite(A0_d)) or any(not np.all(np.isfinite(Bd)) for Bd in Bs_d):
            raise NonFiniteInput("exceptional_point: A0 or Bs contains non-finite values")

        A_init = _build(A0_d, Bs_d, k0_arr)
        if target_pair is not None:
            tp_arr = np.atleast_1d(np.asarray(target_pair, complex))
            center_init = complex(np.mean(tp_arr))
        else:
            T0, _ = _complex_schur_full(A_init)
            center_init = complex(np.mean(_tightest_q_cluster(np.diag(T0), q)))

        if np.iscomplexobj(k0_arr):
            real_params = False
        else:
            complex_family = bool(
                np.any(A0_d.imag != 0) or any(np.any(Bd.imag != 0) for Bd in Bs_d)
            )
            real_params = (not complex_family) or (M >= 2 * (q - 1))

        schur_out = _polish_ep_schur(
            A0_d,
            Bs_d,
            k0_arr,
            q,
            center_init,
            real_params=real_params,
            active_cols=list(range(M)),
            max_steps=12 if refine else 0,
        )
        if (
            schur_out is not None
            and not schur_out["coalesced"]
            and refine
            and real_params
            and engine == "schur"
        ):
            # Allow complex parameter promotion when engine='schur' explicitly requested
            alt = _polish_ep_schur(
                A0_d,
                Bs_d,
                k0_arr,
                q,
                center_init,
                real_params=False,
                active_cols=list(range(M)),
                max_steps=12,
            )
            if alt is not None and alt["coalesced"]:
                schur_out = alt
                real_params = False

        if schur_out is None:
            k_final = k0_arr.astype(float if real_params else np.complex128)
            info_f = biorthogonal_eigs(A0_d, Bs_d, np.full(q, center_init, dtype=complex), k=k_final)
            rig_f = float(np.min(np.abs(info_f["denom"])))
            gap_f = _cluster_diameter(info_f["vals"])
            k0_out = float(np.real(k_final[0])) if abs(np.imag(k_final[0])) < 1e-11 else complex(k_final[0])
            return dict(
                k_ep=k0_out,
                k_vec=k_final,
                rig_min=rig_f,
                gap_min=gap_f,
                k_scan=np.empty(0, dtype=float),
                rig_scan=np.empty(0, dtype=float),
                gap_scan=np.empty(0, dtype=float),
                lambda_ep=complex(np.mean(info_f["vals"])),
                order=int(q),
                kind="near_EP",
                collision_kind="near_EP",
                schur_cond=float("nan"),
                tau_norm=float("nan"),
                nilpotent_norm=float("nan"),
            )

        k_vec_c = schur_out["k_vec"]
        if not np.iscomplexobj(k0_arr) and float(np.max(np.abs(k_vec_c.imag))) < 1e-11:
            k_vec_out: np.ndarray = k_vec_c.real.astype(float)
        else:
            k_vec_out = k_vec_c.copy()
        k_ep_scalar: float | complex = (
            float(np.real(k_vec_out[0]))
            if abs(np.imag(k_vec_out[0])) < 1e-11
            else complex(k_vec_out[0])
        )
        lam_ep = complex(schur_out["lam_bar"])
        info_f = biorthogonal_eigs(A0_d, Bs_d, np.diag(schur_out["T11"]), k=k_vec_out)
        rig_f = float(np.min(np.abs(info_f["denom"])))
        gap_f = _cluster_diameter(info_f["vals"])
        ckind = schur_out["collision_kind"]
        return dict(
            k_ep=k_ep_scalar,
            k_vec=k_vec_out,
            rig_min=rig_f,
            gap_min=gap_f,
            k_scan=np.empty(0, dtype=float),
            rig_scan=np.empty(0, dtype=float),
            gap_scan=np.empty(0, dtype=float),
            lambda_ep=lam_ep,
            order=int(q),
            kind=ckind,
            collision_kind=ckind,
            schur_cond=schur_out["schur_cond"],
            tau_norm=schur_out["tau_norm"],
            nilpotent_norm=schur_out["nilpotent_norm"],
        )

    # ── Mode B: 1D scan across bracket=(k_lo, k_hi) + Riesz-Schur / Golden refinement ──
    if isinstance(n_scan, (bool, np.bool_)) or not isinstance(n_scan, (int, np.integer)) or int(n_scan) < 2:
        raise InvalidArgument(f"exceptional_point: n_scan must be an integer >= 2, got {n_scan!r}")
    n_scan = int(n_scan)
    klo, khi = bracket

    if k0 is not None:
        k_base = np.atleast_1d(np.asarray(k0, dtype=float)).copy()
        if k_base.shape != (M,):
            raise ShapeError(f"exceptional_point: k0 must have shape ({M},), got {k_base.shape}")
    else:
        k_base = np.zeros(M, dtype=float)

    if target_pair is None:
        if matrix_free:
            raise InvalidArgument("exceptional_point: target_pair is required when matrix_free=True")
        k_start_v = k_base.copy()
        k_start_v[0] = klo
        T_start, _ = _complex_schur_full(_build(A0, Bs, k_start_v))
        last = _tightest_q_cluster(np.diag(T_start), q)
    else:
        tp_arr = np.atleast_1d(np.asarray(target_pair, complex))
        if tp_arr.size == 1 and not matrix_free:
            k_start_v = k_base.copy()
            k_start_v[0] = klo
            T_start, _ = _complex_schur_full(_build(A0, Bs, k_start_v))
            e0 = np.diag(T_start)
            last = e0[np.argsort(np.abs(e0 - tp_arr[0]))[:q]]
        else:
            last = tp_arr

    def _rig_and_gap(k0_val, pair):
        kv = k_base.copy()
        kv[0] = k0_val
        info = biorthogonal_eigs(A0, Bs, pair, k=kv, matrix_free=matrix_free)
        return (
            float(np.min(np.abs(info["denom"]))),
            _cluster_diameter(info["vals"]),
            info["vals"],
        )

    ks = np.linspace(klo, khi, n_scan)
    rigs = np.empty(n_scan)
    gaps = np.empty(n_scan)
    vals_scan = [None] * n_scan
    for i, k0_val in enumerate(ks):
        kv = k_base.copy()
        kv[0] = k0_val
        info = biorthogonal_eigs(A0, Bs, last, k=kv, matrix_free=matrix_free)
        rigs[i] = float(np.min(np.abs(info["denom"])))
        gaps[i] = _cluster_diameter(info["vals"])
        last = info["vals"]
        vals_scan[i] = last

    # When rigidity is completely flat across the scan (e.g. diagonalizable DP crossing), seed at minimum gap
    i0 = int(np.argmin(gaps)) if float(np.ptp(rigs)) <= 1e-10 else int(np.argmin(rigs))
    k_ep = float(ks[i0])
    rig_min = float(rigs[i0])
    gap_min = float(gaps.min())

    schur_diag = None
    polished_by_schur = False

    if refine and use_schur_dense:
        A0_d = A0.toarray().astype(np.complex128) if hasattr(A0, "toarray") else np.array(A0, dtype=np.complex128)
        Bs_d = [
            B.toarray().astype(np.complex128) if hasattr(B, "toarray") else np.array(B, dtype=np.complex128)
            for B in Bs
        ]
        k_seed = k_base.astype(np.complex128)
        k_seed[0] = ks[i0]
        center_seed = complex(np.mean(vals_scan[i0]))
        b_lo, b_hi = min(float(klo), float(khi)), max(float(klo), float(khi))
        schur_try = _polish_ep_schur(
            A0_d,
            Bs_d,
            k_seed,
            q,
            center_seed,
            real_params=True,
            active_cols=[0],
            max_steps=12,
            bounds_1d=(b_lo, b_hi),
        )
        if schur_try is not None and schur_try["coalesced"]:
            k_cand = float(np.real(schur_try["k_vec"][0]))
            rig_cand, gap_cand, _ = _rig_and_gap(k_cand, np.diag(schur_try["T11"]))
            k_ep = k_cand
            rig_min = rig_cand
            gap_min = gap_cand
            schur_diag = schur_try
            polished_by_schur = True

    if refine and not polished_by_schur and 0 < i0 < n_scan - 1:
        # Golden-section on phase rigidity over neighbouring coarse bracket
        a, b = ks[i0 - 1], ks[i0 + 1]
        gr = (np.sqrt(5) - 1) / 2
        pair0 = vals_scan[i0]

        def f(k0_val):
            return _rig_and_gap(k0_val, pair0)[0]

        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc, fd = f(c), f(d)
        for _ in range(60):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd = f(d)
            if abs(b - a) < 1e-12:
                break
        k_gs = float(0.5 * (a + b))
        rig_gs, gap_gs, _ = _rig_and_gap(k_gs, pair0)
        if rig_gs <= rig_min:
            k_ep = k_gs
            rig_min = float(rig_gs)
            gap_min = float(gap_gs)

    k_vec_final = k_base.copy()
    k_vec_final[0] = float(k_ep)

    if schur_diag is None and use_schur_dense:
        A0_d = A0.toarray().astype(np.complex128) if hasattr(A0, "toarray") else np.array(A0, dtype=np.complex128)
        Bs_d = [
            B.toarray().astype(np.complex128) if hasattr(B, "toarray") else np.array(B, dtype=np.complex128)
            for B in Bs
        ]
        A_ep_d = _build(A0_d, Bs_d, k_vec_final)
        center_ep = complex(np.mean(vals_scan[i0]))
        inv_ep = _schur_cluster_invariants(A_ep_d, None, q, center_ep)
        if inv_ep is not None:
            lam_bar, tau_vec, _, _, U_q, _, N_q, _, _, _ = inv_ep
            anorm = max(float(np.linalg.norm(A_ep_d, "fro")), 1.0)
            ckind, _ = _classify_schur_collision(tau_vec, N_q, anorm, q)
            schur_diag = {
                "lam_bar": lam_bar,
                "schur_cond": float(np.linalg.cond(U_q)),
                "tau_norm": float(np.linalg.norm(tau_vec)),
                "nilpotent_norm": float(np.linalg.norm(N_q, "fro")),
                "collision_kind": ckind,
            }

    if schur_diag is not None:
        lam_ep_out = complex(schur_diag["lam_bar"])
        ckind_out = schur_diag["collision_kind"]
        s_cond = float(schur_diag["schur_cond"])
        t_norm = float(schur_diag["tau_norm"])
        n_norm = float(schur_diag["nilpotent_norm"])
    else:
        _, _, v_at_ep = _rig_and_gap(k_ep, vals_scan[i0])
        lam_ep_out = complex(np.mean(v_at_ep))
        ckind_out = f"EP_{q}" if (rig_min < 1e-2 and gap_min < 1e-2) else ("DP" if gap_min < 1e-7 else "near_EP")
        s_cond = 1.0
        t_norm = float(gap_min ** 2)
        n_norm = float("nan")

    return dict(
        k_ep=float(k_ep),
        k_vec=k_vec_final,
        rig_min=float(rig_min),
        gap_min=float(gap_min),
        k_scan=ks,
        rig_scan=rigs,
        gap_scan=gaps,
        lambda_ep=lam_ep_out,
        order=int(q),
        kind=ckind_out,
        collision_kind=ckind_out,
        schur_cond=s_cond,
        tau_norm=t_norm,
        nilpotent_norm=n_norm,
    )


# ──────────────────────────────────────────────────────────────────────────
# __main__ demo — numbers vs dense ground truth
# ──────────────────────────────────────────────────────────────────────────
def _demo():
    rng = np.random.default_rng(0)
    print("=" * 70)
    print("MOVE — non-Hermitian spectral Jacobian & flow (cloud_flow)")
    print("=" * 70)

    # ---- 1. biorthogonal ∂λ/∂k vs finite difference on a NON-normal A0 ----
    N = 12
    # strongly non-normal: upper triangular + small random perturbation
    A0 = np.triu(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    A0 += 0.3 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    M = 3
    Bs = [rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
          for _ in range(M)]
    # pick a few well-separated eigenvalues as targets
    w0 = np.linalg.eigvals(A0)
    targets = w0[np.argsort(-w0.real)[:4]]

    W, info = cloud_wkernel(A0, Bs, targets, return_pairs=True)
    # central finite difference with eigenvalue continuation
    eps = 1e-6
    Wfd = np.empty_like(W)
    for j in range(M):
        kp = np.zeros(M); kp[j] = eps
        km = np.zeros(M); km[j] = -eps
        vp = biorthogonal_eigs(A0, Bs, info["vals"], k=kp)["vals"]
        vm = biorthogonal_eigs(A0, Bs, info["vals"], k=km)["vals"]
        Wfd[:, j] = (vp - vm) / (2 * eps)
    err = np.max(np.abs(W - Wfd))
    print(f"\n[1] biorthogonal ∂λ/∂k  vs finite difference (non-normal A0)")
    print(f"    targets (Re):     {np.round(targets.real, 3)}")
    print(f"    max |W - W_fd|  = {err:.3e}")
    print(f"    max right resid = {info['res_r'].max():.2e}, "
          f"max left resid = {info['res_l'].max():.2e}")
    print(f"    phase rigidity  = {np.round(np.abs(info['denom']), 3)}")

    # ---- 2. track a complex eigenvalue along a path vs dense eig ----
    T = 9
    path = np.zeros((T, M))
    path[:, 0] = np.linspace(0, 1.0, T)
    path[:, 1] = np.linspace(0, 0.5, T)
    mode0 = targets[0]
    lams = cloud_track(A0, Bs, path, modes=mode0)
    # dense ground truth via independent continuation
    truth = np.empty(T, complex)
    cur = mode0
    for t in range(T):
        A = _build(A0, Bs, path[t])
        w = np.linalg.eigvals(A)
        cur = w[np.argmin(np.abs(w - cur))]
        truth[t] = cur
    terr = np.max(np.abs(lams[:, 0] - truth))
    print(f"\n[2] complex eigenvalue continuation along path (T={T})")
    print(f"    λ start = {mode0:.4f}   λ end = {lams[-1,0]:.4f}")
    print(f"    max |track - dense eig| = {terr:.3e}")

    # ---- 3. EP demo: [[0,1],[k,0]] → λ = ±√k, EP at k=0 ----
    A0_ep = np.array([[0., 1.], [0., 0.]], complex)
    B_ep = np.array([[0., 0.], [1., 0.]], complex)
    # at k = k0 eigenvalues are ±√k0; pick a starting pair away from EP
    k_start = 1.0
    pair = np.array([np.sqrt(k_start), -np.sqrt(k_start)], complex)
    out = exceptional_point(A0_ep, [B_ep], bracket=(1.0, -1e-9),
                            target_pair=pair, n_scan=401)
    # sensitivity blow-up: W at small k
    kspots = [1.0, 1e-2, 1e-4, 1e-6]
    print(f"\n[3] exceptional point of [[0,1],[k,0]] (λ=±√k, EP at k=0)")
    print(f"    located k_ep   = {out['k_ep']:.3e}  "
          f"(true EP at k=0)")
    print(f"    min |u*v|      = {out['rig_min']:.3e}  (→0 at EP)")
    print(f"    min |λ1-λ2|    = {out['gap_min']:.3e}  (→0 at EP)")
    print(f"    |∂λ/∂k| blow-up as k→0:")
    for ks in kspots:
        W = cloud_wkernel(A0_ep, [B_ep], np.array([np.sqrt(ks)]),
                          k=np.array([ks]))
        # analytic ∂(√k)/∂k = 1/(2√k)
        print(f"      k={ks:8.0e} : |W|={abs(W[0,0]):11.3e}  "
              f"theory 1/(2√k)={1/(2*np.sqrt(ks)):11.3e}")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    _demo()
