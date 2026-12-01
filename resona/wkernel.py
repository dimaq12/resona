"""
resona.wkernel — the spectral Jacobian  W[i,j] = ∂λ_i/∂k_j  (Hellmann–Feynman).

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

__all__ = ["wkernel", "hessian", "design", "track", "kappa_w"]


def wkernel(eigvecs, perturbations: Sequence) -> np.ndarray:
    """W[i,j] = v_iᵀ B_j v_i = ∂λ_i/∂k_j.

    eigvecs       : (N, m) array, columns are the eigenvectors of interest.
    perturbations : list of the B_j (each a dense/sparse matrix OR a matvec callable).
    returns       : (m, M) spectral Jacobian.
    """
    V = np.asarray(eigvecs)
    if not np.issubdtype(V.dtype, np.inexact):
        V = V.astype(float)
    m = V.shape[1]
    W = np.empty((m, len(perturbations)))
    for j, B in enumerate(perturbations):
        if callable(B):
            for i in range(m):
                v = V[:, i]
                W[i, j] = float(np.real(np.vdot(v, B(v))))
        else:                                   # one block product per B_j
            W[:, j] = np.real(np.einsum('ni,ni->i', V.conj(), B @ V))
    return W


def _match(V, Vm):
    """Bijective mode matching old → new by maximal total squared overlap
    (Hungarian).  Row-wise argmax can send two old modes to the SAME new
    vector near a crossing and lose a branch for good; this cannot."""
    from scipy.optimize import linear_sum_assignment
    _, perm = linear_sum_assignment(-np.abs(V.conj().T @ Vm) ** 2)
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

    HONEST: second-order theory needs λ_i SIMPLE; pairs closer than
    `gap_tol` are dropped from the sum (degenerate perturbation theory is a
    different object), so H is meaningless for a degenerate λ_i.
    """
    lam = np.asarray(eigvals, float)
    V = np.asarray(eigvecs)
    if not np.issubdtype(V.dtype, np.inexact):
        V = V.astype(float)
    N = len(lam)
    if V.ndim == 2 and V.shape[1] == N and V.shape[0] > N:
        if A0 is None:
            raise ValueError("hessian with a partial eigenbasis (N×m) needs A0 for the Sternheimer solves")
        return _hessian_sternheimer(lam, V, list(perturbations), modes, gap_tol, A0, tol)
    if V.shape != (N, N):
        raise ValueError("hessian needs the FULL eigenbasis (N×N), or N×m eigenvectors plus A0")
    idx = (np.arange(N) if modes is None else
           np.arange(min(int(modes), N)) if np.ndim(modes) == 0 else np.asarray(modes, int))
    Bs = list(perturbations)
    Vi = V[:, idx].conj().T                                   # (m, N)
    BVs = [np.column_stack([np.asarray(B(V[:, p])) for p in range(N)]) if callable(B) else np.asarray(B @ V)
           for B in Bs]
    cplx = np.iscomplexobj(V) or any(np.iscomplexobj(BV) for BV in BVs)   # real V + imaginary B (a flux)
    Mj = np.empty((len(Bs), len(idx), N), complex if cplx else float)
    for j, BV in enumerate(BVs):
        Mj[j] = Vi @ BV                                       # ⟨v_i|B_j|v_p⟩
    d = lam[idx][:, None] - lam[None, :]
    inv = np.zeros_like(d)
    np.divide(1.0, d, out=inv, where=np.abs(d) > gap_tol)
    return 2.0 * np.real(np.einsum('jip,lip,ip->ijl', Mj, Mj.conj(), inv))


def _minres_herm(op, b, tol, maxit):
    """MINRES (Paige–Saunders) for a Hermitian, possibly indefinite operator, with
    CONJUGATED inner products — complex right-hand sides are exact (no preconditioner)."""
    n = len(b); x = np.zeros(n, complex if np.iscomplexobj(b) else float)
    beta1 = np.linalg.norm(b)
    if beta1 == 0:
        return x
    v_old = np.zeros_like(x); v = b / beta1; beta = beta1
    w_old = np.zeros_like(x); w = np.zeros_like(x)
    c_old = c = 1.0; s_old = s = 0.0; eta = beta1
    for _ in range(maxit):
        Av = op(v); alpha = float(np.real(np.vdot(v, Av)))
        u = Av - alpha * v - beta * v_old
        beta_new = np.linalg.norm(u)
        d0 = c * alpha - c_old * s * beta                     # previous rotations applied to the new column
        d1 = np.hypot(d0, beta_new)
        d2 = s * alpha + c_old * c * beta
        d3 = s_old * beta
        c_new, s_new = (d0 / d1, beta_new / d1) if d1 != 0 else (1.0, 0.0)
        w_new = (v - d3 * w_old - d2 * w) / d1 if d1 != 0 else np.zeros_like(x)
        x = x + c_new * eta * w_new
        eta = -s_new * eta
        if abs(eta) <= tol * beta1:
            break
        v_old, v = v, (u / beta_new if beta_new != 0 else u)
        beta = beta_new; w_old, w = w, w_new
        c_old, c = c, c_new; s_old, s = s, s_new
    return x


def _hessian_sternheimer(lam, V, Bs, modes, gap_tol, A0, tol):
    """Second-order Jacobian from m < N eigenpairs: Dalgarno–Lewis / Sternheimer."""
    n, m = V.shape
    idx = (np.arange(m) if modes is None else
           np.arange(min(int(modes), m)) if np.ndim(modes) == 0 else np.asarray(modes, int))
    A = A0 if callable(A0) and not hasattr(A0, "shape") else (lambda x, M=A0: M @ x)
    Bmv = [B if callable(B) and not hasattr(B, "shape") else (lambda x, M=B: M @ x) for B in Bs]
    H = np.empty((len(idx), len(Bs), len(Bs)))
    for r, i in enumerate(idx):
        Q = V[:, np.abs(lam - lam[i]) <= gap_tol]                    # P_i: the (near-)degenerate block
        proj = lambda x: x - Q @ (Q.conj().T @ x)
        op = lambda x: proj(np.asarray(A(proj(x))) - lam[i] * proj(x))
        BV = [np.asarray(Bl(V[:, i])) for Bl in Bmv]
        dv = [proj(_minres_herm(op, -proj(bv), tol, 10 * n)) for bv in BV]
        for j in range(len(Bs)):
            for l in range(len(Bs)):
                H[r, j, l] = 2.0 * np.real(np.vdot(BV[j], dv[l]))   # ⟨v_i|B_j|δv_l⟩ (B_j Hermitian)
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
    W = np.asarray(W, float); y = np.asarray(target_shift, float)
    if reg <= 0:
        return np.linalg.lstsq(W, y, rcond=rcond)[0]
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    return Vt.T @ ((s / (s ** 2 + reg * s[0] ** 2)) * (U.T @ y))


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

    HONEST LIMITS: 'all' is dense (one eigh per midpoint — ~100× more accurate
    than frozen-W per eigh, 44–302× fewer eigh than finite-difference); frozen-W
    error grows as C_H·‖dk‖² between refreshes (Theorem E) — `kappa_w` is that dial.
    """
    import scipy.sparse as sp
    path = np.asarray(path, float)
    Bs = list(perturbations)

    if modes == "all":
        A0 = np.asarray(A0, float)
        if not np.allclose(A0, A0.T, atol=1e-10):
            raise ValueError("track's verified domain is SYMMETRIC linear families "
                             "(eigh-based continuation); A0 is not symmetric — for "
                             "non-Hermitian spectra see resona.cloud")
        if any(callable(B) for B in Bs):
            raise ValueError("track needs explicit matrices for the linear family "
                             "A(k) = A0 + Σ k_j B_j (callables hide the domain)")
        Bstack = np.stack([np.asarray(B, float) for B in Bs])
        build = lambda k: A0 + np.tensordot(k, Bstack, axes=1)
        lam, V = np.linalg.eigh(build(path[0]))
        lams = [lam.copy()]
        for seg in range(1, len(path)):
            for s in range(steps):
                a = path[seg - 1] + (path[seg] - path[seg - 1]) * s / steps
                b = path[seg - 1] + (path[seg] - path[seg - 1]) * (s + 1) / steps
                _, Vm = np.linalg.eigh(build(0.5 * (a + b)))
                perm = _match(V, Vm)
                Wm = np.einsum('ni,mni->im', Vm[:, perm], Bstack @ Vm[:, perm])
                lam = lam + Wm @ (b - a)
                V = Vm[:, perm]
            lams.append(lam.copy())
        return np.array(lams), V

    # ── MATRIX-FREE selected-block path ──────────────────────────────────────
    import warnings
    from scipy.sparse.linalg import eigsh
    m = abs(int(modes)); which = "SA" if modes > 0 else "LA"
    sparse_in = sp.issparse(A0)
    N = A0.shape[0]
    Mp = path.shape[1]
    kg = m + 1 if guard else m
    kg = min(kg, N)                                  # cannot ask for more modes than N

    def build(k):
        if sparse_in:
            return (A0 + sum(float(k[j]) * Bs[j] for j in range(Mp))).tocsc()
        return np.asarray(A0, float) + sum(float(k[j]) * np.asarray(Bs[j], float)
                                           for j in range(Mp))

    # eigsh start vector: deterministic first call (ARPACK's default v0 is
    # random → run-to-run drift), then the previous block (warm start)
    hint = [np.cos(np.arange(N) * 0.7) + 0.1]

    def block(k):
        """The kg extreme eigenpairs of build(k): eigsh on the large-N path,
        dense eigh when kg >= N (eigsh requires k < N) — same selected block."""
        mat = build(k)
        if kg >= N:                                  # eigsh needs k<N → dense fallback
            dense = mat.toarray() if sp.issparse(mat) else np.asarray(mat, float)
            w, Vf = np.linalg.eigh(dense)
            sel = np.arange(kg) if which == "SA" else np.arange(N - kg, N)
            return w[sel], Vf[:, sel]
        try:
            return eigsh(mat, k=kg, which=which, v0=hint[0])
        except Exception as e:                       # non-convergence → a clear error
            raise RuntimeError(
                f"track: eigsh failed to converge for the bottom/top-{kg} block "
                f"(N={N}, which={which}); raise |modes|, use modes='all', or "
                f"precondition the family.") from e

    def Bmv(j, v):
        B = Bs[j]; return B(v) if callable(B) else (B @ v)

    vals0, V0 = block(path[0])
    o = np.argsort(vals0); vals0, V0 = vals0[o], V0[:, o]
    V = V0[:, :m]; lam = vals0[:m].copy(); lams = [lam.copy()]
    warned = False
    for seg in range(1, len(path)):
        for s in range(steps):
            a = path[seg - 1] + (path[seg] - path[seg - 1]) * s / steps
            b = path[seg - 1] + (path[seg] - path[seg - 1]) * (s + 1) / steps
            vm, Vm = block(0.5 * (a + b))
            o = np.argsort(vm); vm, Vm = vm[o], Vm[:, o]
            if guard and not warned and m < len(vm) and (vm[m] - vm[m - 1]) < 1e-3 * max(vm[-1] - vm[0], 1e-30):
                warnings.warn(f"track(modes={modes}): a mode is leaving the selected "
                              "block (boundary gap closing) — selected-block tracking "
                              "may lose accuracy; raise |modes| or use modes='all'.")
                warned = True
            Vm = Vm[:, :m]
            perm = _match(V, Vm)
            Vsel = Vm[:, perm]
            Wm = np.array([[float(Vsel[:, i] @ Bmv(j, Vsel[:, i])) for j in range(Mp)]
                           for i in range(m)])
            lam = lam + Wm @ (b - a)
            V = Vsel
            hint[0] = V.sum(axis=1)
        lams.append(lam.copy())
    return np.array(lams), V


def _selected_W(A0, perturbations: Sequence, k, modes) -> np.ndarray:
    """W-block of the `modes` selected eigenvectors — MATRIX-FREE when modes≠'all'.

    modes : 'all'  → dense eigh, W over ALL eigenvectors (the original, O(N³));
            k>0    → the BOTTOM k eigenpairs via Lanczos shift (`eigsh`, which='SA');
            k<0    → the TOP |k| eigenpairs (which='LA').
    For the selected block this needs only matvecs (sparse A0/B → genuinely
    matrix-free, O(N·k) ≪ O(N³)).  Returns W = (m, M).
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    Bs = list(perturbations)
    M = len(k)
    if modes == "all":
        A0d = np.asarray(A0, float)
        Bstack = np.stack([np.asarray(B, float) for B in Bs])
        _, V = np.linalg.eigh(A0d + np.tensordot(k, Bstack, axes=1))
        return np.einsum('ni,mni->im', V, Bstack @ V)
    m = abs(int(modes)); which = "SA" if modes > 0 else "LA"
    if sp.issparse(A0):
        A = (A0 + sum(float(k[j]) * Bs[j] for j in range(M))).tocsc()
    else:
        A = np.asarray(A0, float) + sum(float(k[j]) * np.asarray(Bs[j], float)
                                        for j in range(M))
    _, V = eigsh(A, k=m, which=which)
    def Bmv(j, v):
        B = Bs[j]; return B(v) if callable(B) else (B @ v)
    return np.array([[float(V[:, i] @ Bmv(j, V[:, i])) for j in range(M)]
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
    HONEST: modes=k reads κ_W of the SELECTED block — the right scope when you
    design/track only those modes — NOT the full-spectrum κ_W (a different number).
    The matrix-free win is real only for sparse/structured A0,B (cheap matvec);
    on a dense A0 `eigsh` still avoids the full spectrum but pays a denser solve.

    Family: wkernel owns W; this is W's local Lipschitz read.
    """
    k0 = np.asarray(k0, float)
    rng = np.random.default_rng(seed)
    W0 = _selected_W(A0, perturbations, k0, modes)
    vals = []
    for _ in range(probes):
        u = rng.standard_normal(len(k0)); u /= np.linalg.norm(u)
        Wu = _selected_W(A0, perturbations, k0 + eps * u, modes)
        vals.append(float(np.linalg.norm(Wu - W0) / eps))
    return (max(vals), np.array(vals)) if full else max(vals)
