"""
resona.free — the COMPOSE / plane-READ verb for the non-Hermitian corner: the
BROWN MEASURE (Haagerup–Larsen / Girko).

`operator.probe(..., hermitian=False)` gives the Arnoldi Ritz cloud of a non-normal operator —
labelled as an UNRELIABLE read (the Ritz values sit in the numerical
range, not on the spectrum; the gap IS the pseudospectrum).  This module gives
the RELIABLE 2-D law that the cloud only hints at: the BROWN MEASURE μ_A, the
right notion of "eigenvalue distribution in the complex plane" for a
non-self-adjoint operator.

THE MATH
--------
For a non-normal A the eigenvalues fill a 2-D region of the plane.  The Brown
measure is built by HERMITIZATION:

    H(z) = [[0,        A − zI],
            [(A−zI)*,  0      ]]            (Hermitian, size 2N)

whose eigenvalues are ±σ_i(A − zI), the singular values of A − zI.  From the
symmetrized singular-value distribution one reads the LOG-POTENTIAL

    S(z) = (1/N) log|det(A − zI)| = (1/N) Σ_i log σ_i(A − zI),

and the Brown measure is its (distributional) Laplacian over the plane z=x+iy:

    μ_A = (1/2π) Δ_z S(z).

MATRIX-FREE S(z)
----------------
    S(z) = (1/2N) · Tr log( (A − zI)*(A − zI) ),

a matrix-free log-det of the Hermitian PSD operator (A−z)*(A−z) — exactly
resona's SLQ Tr(log(·)) territory (`operator.probe(matvec, N).trace(np.log)`).

We REALIFY the complex operator (A−z) to a real operator on R^{2N}: a complex
vector w = u + i v is carried as [u; v] ∈ R^{2N}, and the *complex* action
A·(u+iv) = A u + i A v is read through real probes (Re / Im of A applied to the
real sub-blocks).  The realified (A−z)^T(A−z) is real-symmetric PSD and its 2N
eigenvalues are the N values σ_i² EACH DOUBLED, so

    Tr log( realified (A−z)^T(A−z) )  =  2 Σ_i log σ_i²  =  4 Σ_i log σ_i,

and therefore  S(z) = Tr_log / (4N).  μ_A then follows from a 5-point numerical
Laplacian of S on a complex grid.

(The same realified operator `_realified_AHA` also drives `defect.smallest_singular_value`.)

A REGULARISER η.  Right on supp μ_A the smallest singular value σ_min(A−z) → 0,
so log σ is singular and the SLQ estimate is ill-conditioned.  We optionally
compute  S_η(z) = (1/2N) Tr log( (A−z)*(A−z) + η² ); η = 0 is the bare
log-potential.  The η used is reported by the caller.

Scope.  The Brown measure equals the empirical eigenvalue
distribution of A only under conditions; for a non-normal A the eigenvalues are
pseudospectrally UNSTABLE (a tiny perturbation moves them a lot), so eig(A) is
itself an unreliable "ground truth".  μ_A is the STABLE object.  The SLQ
Tr(log) is a STOCHASTIC estimate — never exact — and log is ill-conditioned
exactly at the σ_min → 0 ridge (on supp μ_A), where more probes / Lanczos steps
(and an η) are needed.  The CIRCULAR LAW (clean and analytically known) is the
primary check.
"""
from __future__ import annotations

from .._core.errors import InvalidArgument, NonFiniteInput, OperatorAccessError, ShapeError

import math
import warnings

import numpy as np

from .._core._backend import _realified_AHA

# numpy 2.0 renamed np.trapz → np.trapezoid (and removed the old name); support both.
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

__all__ = ["log_potential", "brown_measure", "brown_boxplus"]


def _coerce(A, N, rmatvec, assume_self_adjoint=False):
    """Return (matvec, rmatvec, N) for a dense array or matvec+rmatvec pair.

    The matvecs are wrapped so they ALWAYS receive a complex input and return a
    complex ndarray (the realification reads Re/Im of the output).

    For a CALLABLE operator the adjoint cannot be derived from the black box, so
    one of `rmatvec=A^*·x` or `assume_self_adjoint=True` (a genuinely Hermitian
    A, where A^* = A) is required — using A as its own adjoint silently is the
    classic non-Hermitian trap and is refused.
    """
    from .._core._backend import _astype, _xp
    if callable(A):
        if N is None:
            raise OperatorAccessError("brown: a matvec needs N (and rmatvec = A^*·x for a "
                             "non-symmetric / non-Hermitian operator)")
        if rmatvec is None and not assume_self_adjoint:
            raise OperatorAccessError(
                "brown: a non-dense operator needs rmatvec=A^*·x; pass the "
                "adjoint, or assume_self_adjoint=True for a genuinely "
                "self-adjoint A")
        rmv = rmatvec if rmatvec is not None else A     # self-adjoint: A^* = A
        mv_c = lambda x, f=A: (np.asarray(f(np.asarray(x, complex)), complex)
                               if _xp(x) is None else f(x))     # device x: AHA complexifies
        rmv_c = lambda x, f=rmv: (np.asarray(f(np.asarray(x, complex)), complex)
                                  if _xp(x) is None else f(x))
        return mv_c, rmv_c, int(N)
    if _xp(A) is not None:                              # device matrix: stays on its device
        from .._core._backend import _cdt
        M = _astype(A, _cdt(A)); Mc = M.conj().T
        return (lambda x: M @ x), (lambda x: Mc @ x), M.shape[0]
    M = np.asarray(A, complex)
    n = M.shape[0]
    Mc = M.conj().T
    return (lambda x: M @ np.asarray(x, complex)), \
           (lambda x: Mc @ np.asarray(x, complex)), n


def log_potential(A, z, N: int | None = None, rmatvec=None, k: int = 64,
                  probes: int = 16, seed: int = 0, eta: float = 0.0,
                  exact: bool = False, assume_self_adjoint: bool = False):
    """The log-potential  S(z) = (1/N) Σ_i log σ_i(A − zI)  at one or many z.

    A        : dense square ndarray, OR a matvec callable (then pass N, and
               rmatvec = A^*·x for a non-symmetric/non-Hermitian operator, or
               assume_self_adjoint=True for a genuinely self-adjoint A).
    z        : scalar or array of complex grid points.
    eta      : regulariser; returns (1/2N) Tr log((A−z)^*(A−z) + η²).  η = 0 is
               the bare log-potential.  Raise η near the σ_min→0 ridge.
    exact    : if True and A is dense, use the exact SVD per z (ground truth);
               otherwise the matrix-free SLQ Tr(log) estimate.

    Returns S(z) (float for scalar z, ndarray matching z otherwise).

    Note: the SLQ path is STOCHASTIC (a Hutchinson/Lanczos-quadrature estimate
    of Tr log), and log is ill-conditioned where σ_min(A−z) → 0 — i.e. ON the
    support of the Brown measure.  Raise `probes`/`k`/`eta` there; the exact
    path is the per-z dense ground truth.
    """
    z_arr = np.asarray(z, complex)
    scalar = z_arr.ndim == 0
    orig_shape = z_arr.shape
    zs = z_arr.ravel()
    eta_abs = abs(float(eta))

    if exact:
        if callable(A):
            raise OperatorAccessError("log_potential(exact=True) needs a dense array A")
        M = np.asarray(A, complex)
        if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] == 0:
            raise ShapeError(f"log_potential: expected non-empty square matrix A, got shape {M.shape}")
        if not np.all(np.isfinite(M)):
            raise NonFiniteInput("log_potential: matrix A must be finite")
        n = M.shape[0]
        if eta_abs == 0.0:                       # S(z) = (1/N) log|det(M − z)|, O(N²) per z
            out = _hessenberg_logabsdet(M, zs) / n
            return float(out[0]) if scalar else out.reshape(orig_shape)
        I = np.eye(n)
        out = np.empty(len(zs))
        s_m = float(np.max(np.abs(M))) if M.size else 0.0
        # batched LAPACK: chunks of shifted copies (≤ ~256 MB per chunk)
        batch = max(1, min(len(zs), (1 << 28) // max(1, 16 * n * n)))
        for s0 in range(0, len(zs), batch):
            zb = zs[s0:s0 + batch]
            s_q = np.maximum(max(s_m, eta_abs), np.abs(zb))
            extreme = (s_q > 0.0) & ((s_q < 1e-100) | (s_q > 1e100)) | ~np.isfinite(s_q)
            if not np.any(extreme):
                B_blk = M[None] - zb[:, None, None] * I[None]
                sig = np.linalg.svd(B_blk, compute_uv=False)
                out[s0:s0 + len(zb)] = np.mean(np.log(np.hypot(sig, eta_abs)), axis=1)
            else:
                norm_idx = np.flatnonzero(~extreme)
                if norm_idx.size:
                    zn = zb[norm_idx]
                    B_blk = M[None] - zn[:, None, None] * I[None]
                    sig = np.linalg.svd(B_blk, compute_uv=False)
                    out[s0 + norm_idx] = np.mean(np.log(np.hypot(sig, eta_abs)), axis=1)
                for qi in np.flatnonzero(extreme):
                    zq = zb[qi]
                    sq = float(s_q[qi])
                    if not np.isfinite(sq):
                        out[s0 + qi] = np.inf if (np.isinf(zq.real) or np.isinf(zq.imag)) and not (np.isnan(zq.real) or np.isnan(zq.imag)) else np.nan
                        continue
                    exp_q = min(max(math.frexp(sq)[1], -1022), 1023)
                    Mq = (np.ldexp(M.real, -exp_q) + 1j * np.ldexp(M.imag, -exp_q))
                    zqq = complex(math.ldexp(zq.real, -exp_q), math.ldexp(zq.imag, -exp_q))
                    eta_q = math.ldexp(eta_abs, -exp_q)
                    sig_q = np.linalg.svd(Mq - zqq * I, compute_uv=False)
                    out[s0 + qi] = float(np.mean(np.log(np.hypot(sig_q, eta_q)))) + exp_q * math.log(2.0)
        return float(out[0]) if scalar else out.reshape(orig_shape)

    from .._core._lanczos import _slq_harvest, _slq_trace
    matvec, rmv, n = _coerce(A, N, rmatvec, assume_self_adjoint)
    eta2 = eta_abs ** 2
    f = np.log if eta2 == 0.0 else (lambda x: np.log(x + eta2))
    out = np.empty(len(zs))
    for i, zz in enumerate(zs):
        AHA = _realified_AHA(matvec, rmv, n, zz)
        s = _slq_harvest(AHA, 2 * n, k=k, probes=probes, seed=seed)
        trlog = _slq_trace(s.nodes, s.weights, s.N, f)   # Tr log = 4 Σ_i log σ_i (η=0)
        out[i] = trlog / (4.0 * n)
    return float(out[0]) if scalar else out.reshape(orig_shape)



def _eval_hessenberg_batch(H, zs, chunk: int = 4096):
    """Run C99 or vectorised NumPy Hessenberg log|det(H − z I)| on pre-scaled (H, zs)."""
    from .._core import _backend
    n = H.shape[0]
    out = np.empty(len(zs), dtype=float)
    if len(zs) == 0:
        return out
    accel = _backend._ACCEL
    if accel is not None:                        # C99: same pivoting, one z at a time without the GIL
        accel.hessenberg_logabsdet(np.ascontiguousarray(H), np.ascontiguousarray(zs), out)
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        for s0 in range(0, len(zs), chunk):
            z = zs[s0:s0 + chunk][:, None]
            r = np.broadcast_to(H[0], (len(z), n)).copy(); r[:, 0] -= z[:, 0]
            acc = np.zeros(len(z))
            for j in range(n - 1):
                nxt = np.broadcast_to(H[j + 1], (len(z), n)).copy(); nxt[:, j + 1] -= z[:, 0]
                a, b = r[:, j], nxt[:, j]
                sw = np.abs(b) > np.abs(a)
                piv = np.where(sw[:, None], nxt, r); oth = np.where(sw[:, None], r, nxt)
                pj = piv[:, j]
                acc += np.log(np.abs(pj))
                f = np.divide(oth[:, j], pj, out=np.zeros_like(pj), where=pj != 0)
                r = oth - f[:, None] * piv
            acc += np.log(np.abs(r[:, n - 1]))
            out[s0:s0 + len(z)] = acc
    return out


def _hessenberg_logabsdet(M, zs, chunk: int = 4096):
    """log|det(M − z I)| for many z at once with per-query outlier scaling.

    One unitary reduction H = Q^* M Q (O(N³), once) preserves every |det(M − z)|
    exactly.  M is scaled only by its own norm (never by max|zs| across the whole
    batch, so an extreme query like z = 1e200 cannot underflow H at z = 0); any
    individual query point with |z_q| > 1e100 is scaled independently.
    """
    from .._core._krylov import hessenberg
    M_arr = np.asarray(M, complex)
    zs = np.asarray(zs, complex).ravel()
    n = M_arr.shape[0]
    if len(zs) == 0:
        return np.empty(0, dtype=float)
    s_m = float(np.max(np.abs(M_arr))) if M_arr.size else 0.0
    if s_m > 0.0 and (s_m < 1e-100 or s_m > 1e100):
        exp_m = min(max(math.frexp(s_m)[1], -1022), 1023)
        M_scaled = np.ldexp(M_arr.real, -exp_m) + 1j * np.ldexp(M_arr.imag, -exp_m)
        with np.errstate(over="ignore", under="ignore"):
            zs_scaled = np.ldexp(zs.real, -exp_m) + 1j * np.ldexp(zs.imag, -exp_m)
        base_shift = n * exp_m * math.log(2.0)
    else:
        M_scaled = M_arr
        zs_scaled = zs
        base_shift = 0.0
    H = hessenberg(M_scaled)
    abs_z = np.abs(zs_scaled)
    extreme = (abs_z > 1e100) | ~np.isfinite(abs_z)
    if not np.any(extreme):
        out = _eval_hessenberg_batch(H, zs_scaled, chunk=chunk)
        return out + base_shift if base_shift != 0.0 else out

    out = np.empty(len(zs_scaled), dtype=float)
    norm_idx = np.flatnonzero(~extreme)
    if norm_idx.size:
        out[norm_idx] = _eval_hessenberg_batch(H, zs_scaled[norm_idx], chunk=chunk)
    for qi in np.flatnonzero(extreme):
        zq = zs_scaled[qi]
        az = float(abs_z[qi])
        if not np.isfinite(az):
            out[qi] = (np.inf if (np.isinf(zq.real) or np.isinf(zq.imag))
                       and not (np.isnan(zq.real) or np.isnan(zq.imag)) else np.nan)
            continue
        exp_q = min(math.frexp(az)[1], 1023)
        Hq = np.ldexp(H.real, -exp_q) + 1j * np.ldexp(H.imag, -exp_q)
        zqq = np.array([complex(math.ldexp(zq.real, -exp_q), math.ldexp(zq.imag, -exp_q))])
        out[qi] = float(_eval_hessenberg_batch(Hq, zqq, chunk=1)[0]) + n * exp_q * math.log(2.0)
    return out + base_shift if base_shift != 0.0 else out

def _grid(grid):
    """Normalize the `grid` argument → (X, Y, Z, hx, hy) on a regular mesh.

    `grid` may be (xmin, xmax, ymin, ymax, n)  — a square n×n mesh, or
            (xs, ys)                            — two 1-D coordinate arrays.
    Both ascending and descending uniform coordinate axes are supported; cell
    areas integrate against |hx · hy| > 0.
    """
    if len(grid) == 5:
        xmin, xmax, ymin, ymax, n = grid
        xs = np.linspace(xmin, xmax, int(n))
        ys = np.linspace(ymin, ymax, int(n))
    elif len(grid) == 2:
        xs, ys = np.asarray(grid[0], float), np.asarray(grid[1], float)
    else:
        raise ShapeError("grid = (xmin,xmax,ymin,ymax,n) or (xs, ys)")
    if xs.ndim != 1 or ys.ndim != 1:
        raise ShapeError("brown: grid coordinate arrays xs, ys must be 1-D")
    if len(xs) < 3 or len(ys) < 3:
        raise ShapeError(
            "brown: grid needs ≥3 points per axis (the 5-point Laplacian has an "
            f"empty interior otherwise); got {len(xs)}×{len(ys)}")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise NonFiniteInput("brown: grid coordinates must be finite")
    dx, dy = np.diff(xs), np.diff(ys)
    if not ((np.all(dx > 0) or np.all(dx < 0)) and (np.all(dy > 0) or np.all(dy < 0))):
        raise InvalidArgument("brown: grid axes must be strictly monotonic")
    if not (np.allclose(dx, dx[0], rtol=1e-7, atol=1e-12 * max(1.0, float(np.max(np.abs(xs)))))
            and np.allclose(dy, dy[0], rtol=1e-7, atol=1e-12 * max(1.0, float(np.max(np.abs(ys)))))):
        raise InvalidArgument("brown: grid axes must be uniformly spaced for 5-point Laplacian")
    X, Y = np.meshgrid(xs, ys)                   # X[i,j]=xs[j], Y[i,j]=ys[i]
    Z = X + 1j * Y
    hx = float(xs[1] - xs[0])
    hy = float(ys[1] - ys[0])
    return X, Y, Z, hx, hy


def brown_measure(A, N: int | None = None, grid=(-1.6, 1.6, -1.6, 1.6, 41),
                  rmatvec=None, k: int = 64, probes: int = 16, seed: int = 0,
                  eta: float = 0.0, exact: bool = False,
                  assume_self_adjoint: bool = False) -> dict:
    """The Brown measure μ_A on a complex grid — the matrix-free eigenvalue
    DENSITY in the plane.

    Computes the log-potential S(z) = (1/N) Σ log σ_i(A − zI) on the grid
    (matrix-free SLQ Tr(log), or exact SVD with `exact=True` on a dense A), then

        μ_A = (1/2π) Δ S            (5-point numerical Laplacian over the plane).

    A      : dense square ndarray, OR a matvec callable (pass N and rmatvec=A^*·x).
    grid   : (xmin,xmax,ymin,ymax,n) for a square mesh, or (xs, ys) coordinates.
    eta    : log-potential regulariser (see `log_potential`).
    exact  : per-z exact SVD ground truth (dense A only).

    Returns a dict:
        'X','Y'  — the mesh (meshgrid form);
        'Z'      — X + iY;
        'S'      — the log-potential on the grid;
        'mu'     — μ_A density (clipped ≥ 0; the raw Laplacian can dip slightly
                   negative from SLQ noise / discretization — that dip is the
                   an error bar, not a measure);
        'mu_raw' — the unclipped Laplacian (1/2π)ΔS, for diagnostics;
        'mass'   — ∫ mu dx dy over the grid (≈ 1 if the support is inside the
                   box; < 1 means the box clipped the support).

    Note: μ_A is the STABLE eigenvalue law; for a non-normal A the dense
    eig(A) is pseudospectrally unstable and is NOT a trustworthy ground truth.
    The SLQ S(z) is stochastic and log-singular on supp μ_A — read `mu` as a
    density estimate with the noise its own caveat.  Use the circular law as the
    clean check.
    """
    X, Y, Z, hx, hy = _grid(grid)
    flatZ = Z.ravel()
    S = log_potential(A, flatZ, N=N, rmatvec=rmatvec, k=k, probes=probes,
                      seed=seed, eta=eta, exact=exact,
                      assume_self_adjoint=assume_self_adjoint).reshape(Z.shape)

    S_lap = S
    if not np.all(np.isfinite(S)):
        # When eta == 0 lands directly on an exact eigenvalue at a grid node,
        # S(z_0) = -inf is the true bare potential, while (-inf) - (-inf) in the
        # 5-point stencil would produce NaN mass.  Evaluate the lattice-scale
        # Green regulariser eta_sing = 0.25·min(|hx|, |hy|) only at those singular
        # vertices (where log(0.25·h) matches the discrete fundamental solution).
        sing = ~np.isfinite(S)
        eta_sing = max(abs(float(eta)), 0.25 * min(abs(hx), abs(hy)))
        S_lap = S.copy()
        S_lap[sing] = log_potential(
            A, flatZ[sing.ravel()], N=N, rmatvec=rmatvec, k=k, probes=probes,
            seed=seed, eta=eta_sing, exact=exact,
            assume_self_adjoint=assume_self_adjoint,
        )

    # 5-point Laplacian  ΔS ≈ (S_xx + S_yy); interior only, edges → 0.
    lap = np.zeros_like(S_lap)
    lap[1:-1, 1:-1] = (
        (S_lap[1:-1, 2:] - 2 * S_lap[1:-1, 1:-1] + S_lap[1:-1, :-2]) / hx ** 2 +   # ∂²/∂x²
        (S_lap[2:, 1:-1] - 2 * S_lap[1:-1, 1:-1] + S_lap[:-2, 1:-1]) / hy ** 2)    # ∂²/∂y²
    mu_raw = lap / (2.0 * np.pi)
    mu = np.maximum(mu_raw, 0.0)
    # mass integrates the SIGNED density (mu_raw) against positive cell area |hx·hy|:
    # clipping SLQ-noise undershoot to 0 would inflate the reported mass.
    mass = float(mu_raw.sum() * abs(hx * hy))
    return {"X": X, "Y": Y, "Z": Z, "S": S, "mu": mu, "mu_raw": mu_raw,
            "mass": mass}


# ─────────────────────────────────────────────────────────────────────────────
# brown_boxplus — the Brown measure of a *-FREE sum A + B in the plane.
#
# For *-free A, B the symmetrized singular distribution of (A+B)−z is obtained by
# HERMITIZING both operands at the SAME z and freely ADDING the two Hermitian
# 2N×2N hermitizations H_A(z) ⊞ H_B(z) (Hermitian free additive convolution).
# From the free-sum density of states ρ we read S_{A+B}(z) = ∫ log|t| ρ(t) dt,
# and μ_{A+B} = (1/2π) Δ S as before.  ρ is computed by the Belinschi–Bercovici
# subordination fixed point on the two SLQ singular measures (no matrix formed).
# ─────────────────────────────────────────────────────────────────────────────
def _signed_sv_measure(matvec, rmatvec, N, z, k, probes, seed):
    """SLQ symmetrized signed-singular measure (t, w) of (A − zI).

    The hermitization eigenvalues are ±σ_i.  We read the SLQ measure of the
    realified (A−z)^*(A−z) (nodes ≈ σ², each doubled) and map σ² → ±σ, splitting
    each weight in half — giving the symmetric measure ν_{A−z} on the real line.
    """
    from .._core._lanczos import _slq_harvest
    AHA = _realified_AHA(matvec, rmatvec, N, z)
    s = _slq_harvest(AHA, 2 * N, k=k, probes=probes, seed=seed)
    sig = np.sqrt(np.clip(np.asarray(s.nodes, float), 0.0, None))
    w = np.asarray(s.weights, float)
    t = np.concatenate([sig, -sig])
    ww = np.concatenate([w, w]) * 0.5
    return t, ww / ww.sum()


def _free_add_dos(tA, wA, tB, wB, xs, eta, iters=600, tol=1e-12, warn_tol=1e-4):
    """Density of states of the free additive convolution μ_A ⊞ μ_B on `xs`.

    Belinschi–Bercovici subordination fixed point: there are ω_A(z), ω_B(z) in
    the upper half-plane with
        G_{A⊞B}(z) = G_A(ω_A(z)) = G_B(ω_B(z)),
        ω_A(z) + ω_B(z) = z + 1/G_{A⊞B}(z),
    equivalently, with h_X = 1/G_X − id,
        ω_A = z + h_B(ω_B),   ω_B = z + h_A(ω_A).
    Solved by a fixed-point iteration on (ω_A, ω_B), VECTORIZED over the whole
    frequency grid (each Cauchy transform is an outer sum over atoms): plain
    steps while the residual keeps falling (measured fastest — median 100
    vs 165 iterations damped), switching to ½-damping (Krasnoselskii–Mann)
    for good once it stalls or oscillates for 5 steps.
    ρ(x) = −Im G_A(ω_A(x + iη)) / π.
    """
    tA = np.asarray(tA, float); wA = np.asarray(wA, float)
    tB = np.asarray(tB, float); wB = np.asarray(wB, float)

    def GA(zc):
        return (wA[None, :] / (zc[:, None] - tA[None, :])).sum(1)

    def GB(zc):
        return (wB[None, :] / (zc[:, None] - tB[None, :])).sum(1)

    z = np.asarray(xs, float) + 1j * eta
    wAo = z.copy()
    wBo = z.copy()
    res = np.inf
    converged = False
    alpha, best, stall = 1.0, np.inf, 0
    act = np.ones(len(z), bool)                       # points still iterating
    for _ in range(iters):
        za, a_, b_ = z[act], wAo[act], wBo[act]
        nA = za + (1.0 / GB(b_) - b_)                 # z + h_B(ω_B)
        nA = nA.real + 1j * np.maximum(nA.imag, eta)  # keep in upper half-plane
        nB = za + (1.0 / GA(nA) - nA)                 # z + h_A(ω_A)
        nB = nB.real + 1j * np.maximum(nB.imag, eta)
        r = np.abs(nA - a_) + np.abs(nB - b_)
        res = float(r.max())
        done = r < tol
        if res < best:
            best, stall = res, 0
        else:
            stall += 1
            if stall >= 5:
                alpha = 0.5                           # oscillating → damp
        a_ = np.where(done, nA, (1.0 - alpha) * a_ + alpha * nA)
        b_ = np.where(done, nB, (1.0 - alpha) * b_ + alpha * nB)
        wAo[act], wBo[act] = a_, b_
        idx = np.flatnonzero(act)
        act[idx[done]] = False                        # converged points freeze
        if not act.any():
            converged = True
            break
    # The damped iteration plateaus a little above `tol` for an η-broadened DOS;
    # only a residual still above `warn_tol` signals a GENUINE failure (a stalled
    # or wrong-branch fixed point that would read as a silent biased ρ).
    if not converged and res > warn_tol:
        warnings.warn(
            f"brown._free_add_dos: subordination fixed point did not converge in "
            f"{iters} iters (residual {res:.2e} > warn_tol {warn_tol:.1e}); "
            f"ρ may be biased",
            RuntimeWarning, stacklevel=2)
    G = GA(wAo)
    return np.maximum(-G.imag / np.pi, 0.0)


def _bin_atoms(t, w, nbins=80):
    """Collapse an atomic measure (t, w) to ≤nbins weighted bins — the per-z free
    convolution cost is O(nfreq · #atoms), so binning 2N atoms → ~80 is a ~Nx win
    with no measurable loss (the DOS is η-broadened anyway)."""
    t = np.asarray(t, float); w = np.asarray(w, float)
    if len(t) <= nbins:
        return t, w
    lo, hi = float(t.min()), float(t.max())
    if hi <= lo:
        return np.array([lo]), np.array([w.sum()])
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nbins - 1)
    wb = np.zeros(nbins); tb = np.zeros(nbins)
    np.add.at(wb, idx, w)
    np.add.at(tb, idx, t * w)
    m = wb > 0
    return tb[m] / wb[m], wb[m]


def _sv_measure_dense(Ad, z, N):
    """Symmetrized singular measure ν_{A−z} (atoms ±σ_i) by a direct dense SVD —
    fast for small N, the clean ground-truth path (no SLQ stochasticity)."""
    sig = np.linalg.svd(Ad - z * np.eye(N), compute_uv=False)
    t = np.concatenate([sig, -sig])
    w = np.full(2 * N, 0.5 / N)
    return t, w


def _make_m2_resolvent_dense(Xd, seed_q: int, nbins: int):
    """Build batched M_2(C)-hermitized Cauchy evaluator (α_X, β_X) for dense Xd.

    For Ω = [[i u, w], [w̄, i u]] ∈ H_+(M_2(C)), with D = w I − X and
    R = (u² I + D^* D)^{-1}:
        G_{X̃}(Ω) = [[-i u α, β], [β̄, -i u α]],
        α(w, u) = τ(R) > 0,   β(w, u) = τ((w I − X) R) ∈ C.
    Returns (eval_fn, mu_X, var_X, is_exact_fast):
      • Normal / Hermitian / scalar Xd: diagonalised once → O(N) exact vector ops.
      • Small non-normal Xd (N ≤ 40): exact batched N×N inverse.
      • Larger non-normal Xd (N > 40): isometric Haar subspace block Q (Q^* Q = I_m)
        solved via batched LAPACK LU, preserving exact scalar identity traces and
        positivity while running in O(N² m) per point.
    """
    Xd = np.asarray(Xd, dtype=complex)
    if Xd.ndim != 2 or Xd.shape[0] != Xd.shape[1] or Xd.shape[0] == 0:
        raise ShapeError(f"brown_boxplus: expected square matrix, got shape {Xd.shape}")
    if not np.all(np.isfinite(Xd)):
        raise NonFiniteInput("brown_boxplus: dense operators A and B must be finite")
    n = Xd.shape[0]
    mu_x = complex(np.trace(Xd) / n)
    norm2 = float(np.real(np.vdot(Xd, Xd)))
    var_x = max(0.0, norm2 / n - abs(mu_x) ** 2)

    comm = float(np.linalg.norm(Xd @ Xd.conj().T - Xd.conj().T @ Xd))
    if norm2 == 0.0 or comm <= 1e-11 * norm2:
        if norm2 == 0.0 or float(np.linalg.norm(Xd - Xd.conj().T)) <= 1e-12 * math.sqrt(norm2):
            lam = np.linalg.eigvalsh(Xd).astype(complex)
        else:
            lam = np.linalg.eigvals(Xd)

        def _ev_normal(w, u):
            d = w[:, None] - lam[None, :]
            inv = 1.0 / (u[:, None] ** 2 + d.real ** 2 + d.imag ** 2)
            return inv.mean(axis=1), (d * inv).mean(axis=1)

        return _ev_normal, mu_x, var_x, True

    P = Xd.conj().T @ Xd
    Xc = Xd.conj().T
    I = np.eye(n, dtype=complex)

    if n <= 40:
        bsz = max(1, min(64, (1 << 22) // max(1, 16 * n * n)))

        def _ev_small(w, u):
            K = len(w)
            alpha = np.empty(K, dtype=float)
            beta = np.empty(K, dtype=complex)
            for s0 in range(0, K, bsz):
                wb, ub = w[s0:s0 + bsz], u[s0:s0 + bsz]
                c0 = ub ** 2 + wb.real ** 2 + wb.imag ** 2
                H = (c0[:, None, None] * I[None] + P[None]
                     - wb.conj()[:, None, None] * Xd[None]
                     - wb[:, None, None] * Xc[None])
                R = np.linalg.inv(H)
                trR = np.real(np.trace(R, axis1=1, axis2=2)) / n
                trXR = np.einsum("ij,bji->b", Xd, R) / n
                alpha[s0:s0 + bsz] = trR
                beta[s0:s0 + bsz] = wb * trR - trXR
            return alpha, beta

        return _ev_small, mu_x, var_x, True

    m = min(n, max(20, min(32, int(nbins) // 2)))
    rq = np.random.default_rng(seed_q)
    G = rq.standard_normal((n, m)) + 1j * rq.standard_normal((n, m))
    Q, _ = np.linalg.qr(G)
    Qc = Q.conj()
    XQ_c = (Xc @ Q).conj()
    bsz = max(1, min(64, (1 << 23) // max(1, 16 * n * n)))

    def _ev_subspace(w, u):
        K = len(w)
        alpha = np.empty(K, dtype=float)
        beta = np.empty(K, dtype=complex)
        for s0 in range(0, K, bsz):
            wb, ub = w[s0:s0 + bsz], u[s0:s0 + bsz]
            L = len(wb)
            c0 = ub ** 2 + wb.real ** 2 + wb.imag ** 2
            H = (c0[:, None, None] * I[None] + P[None]
                 - wb.conj()[:, None, None] * Xd[None]
                 - wb[:, None, None] * Xc[None])
            Sol = np.linalg.solve(H, np.broadcast_to(Q, (L, n, m)))
            trR = np.real(np.einsum("im,bim->b", Qc, Sol)) / m
            trXR = np.einsum("im,bim->b", XQ_c, Sol) / m
            alpha[s0:s0 + bsz] = trR
            beta[s0:s0 + bsz] = wb * trR - trXR
        return alpha, beta

    return _ev_subspace, mu_x, var_x, False


def _make_m2_resolvent_matrixfree(matvec, rmatvec, n: int, k: int, probes: int, seed_q: int):
    """Matrix-free M_2(C)-hermitized Cauchy evaluator via block Conjugate Gradient
    on (u² I + (w I − X)^*(w I − X)) Y = Q with isometric probe basis Q."""
    from .._core._backend import _supports_block
    m = min(n, max(2, int(probes)))
    rq = np.random.default_rng(seed_q)
    G = rq.standard_normal((n, m)) + 1j * rq.standard_normal((n, m))
    Q, _ = np.linalg.qr(G)
    Qc = Q.conj()

    blk_mv = _supports_block(matvec, n)
    blk_rmv = _supports_block(rmatvec, n)

    def _apply_mv(V):
        if blk_mv:
            return np.asarray(matvec(V), dtype=complex)
        return np.column_stack([np.asarray(matvec(V[:, j]), dtype=complex) for j in range(V.shape[1])])

    def _apply_rmv(V):
        if blk_rmv:
            return np.asarray(rmatvec(V), dtype=complex)
        return np.column_stack([np.asarray(rmatvec(V[:, j]), dtype=complex) for j in range(V.shape[1])])

    XQ = _apply_mv(Q)
    XcQ = _apply_rmv(Q)
    XcQ_c = XcQ.conj()
    mu_x = complex(np.sum(Qc * XQ) / m)
    var_x = max(0.0, float(np.real(np.vdot(XQ, XQ)) / m - abs(mu_x) ** 2))
    max_cg = max(8, min(int(k), n, 48))

    def _ev_mf(w, u):
        K = len(w)
        alpha = np.empty(K, dtype=float)
        beta = np.empty(K, dtype=complex)
        for idx in range(K):
            wj = complex(w[idx])
            uj2 = float(u[idx]) ** 2
            Y = np.zeros((n, m), dtype=complex)
            R = Q.copy()
            P_dir = R.copy()
            rs_old = np.real(np.sum(R.conj() * R, axis=0))
            tol2 = (1e-5 ** 2) * np.maximum(rs_old, 1e-300)
            for _ in range(max_cg):
                if np.all(rs_old <= tol2):
                    break
                DP = wj * P_dir - _apply_mv(P_dir)
                AP = uj2 * P_dir + (wj.conjugate() * DP - _apply_rmv(DP))
                pAp = np.maximum(np.real(np.sum(P_dir.conj() * AP, axis=0)), 1e-300)
                step = np.where(rs_old > tol2, rs_old / pAp, 0.0)
                Y += P_dir * step[None, :]
                R -= AP * step[None, :]
                rs_new = np.real(np.sum(R.conj() * R, axis=0))
                beta_cg = np.where(rs_old > tol2, rs_new / np.maximum(rs_old, 1e-300), 0.0)
                P_dir = R + P_dir * beta_cg[None, :]
                rs_old = rs_new
            trR = max(float(np.real(np.sum(Qc * Y)) / m), 1e-300)
            trXR = complex(np.sum(XcQ_c * Y) / m)
            alpha[idx] = trR
            beta[idx] = wj * trR - trXR
        return alpha, beta

    return _ev_mf, mu_x, var_x, False


def _solve_m2_subordination(evA, evB, muA: complex, muB: complex, Zq, u_schedule,
                            tol_rel: float = 1e-10, max_it: int = 80, warn_tol: float = 5e-2):
    """Belinschi–Śniady–Speicher M_2(C)-amalgamated subordination fixed point
    along a descending positive schedule ``u_schedule`` (continuation from ∞ → η).

    In the symmetric quaternion half-plane Ω = Λ(w, η) = [[iη, w], [w̄, iη]] ∈ H_+(M_2(C)),
    h_{X̃}(Λ(w, η)) = G_{X̃}(Λ(w, η))⁻¹ − Λ(w, η) = Λ(h_{w,X}, h_{η,X}) with
        Δ_X = η² α_X² + |β_X|² ≤ α_X,
        h_{w,X}(w, η) = β_X / Δ_X − w,
        h_{η,X}(w, η) = η · (α_X / Δ_X − 1) ≥ 0,
    and subordination equations at Λ(z, u):
        (w_2, η_2) = (z + h_{w,A}(w_1, η_1), u + h_{η,A}(w_1, η_1)),
        (w_1, η_1) = (z + h_{w,B}(w_2, η_2), u + h_{η,B}(w_2, η_2)).
    """
    Zq = np.asarray(Zq, dtype=complex)
    K = len(Zq)
    u0 = float(u_schedule[0])
    w1 = Zq - muB
    e1 = np.full(K, u0, dtype=float)
    w2 = Zq - muA
    e2 = np.full(K, u0, dtype=float)
    g11_list = []
    g12_list = []
    last_res = 0.0
    last_converged = True

    for u_val in u_schedule:
        u_f = float(u_val)
        e1 = np.maximum(e1, u_f)
        e2 = np.maximum(e2, u_f)
        act = np.ones(K, dtype=bool)
        prev_err = np.full(K, np.inf)
        damp = np.ones(K, dtype=float)
        last_converged = False
        for _ in range(max_it):
            idx = np.flatnonzero(act)
            if idx.size == 0:
                last_converged = True
                break
            aA, bA = evA(w1[idx], e1[idx])
            dA = np.maximum(e1[idx] ** 2 * aA ** 2 + (bA.real ** 2 + bA.imag ** 2), 1e-300)
            nw2 = Zq[idx] + (bA / dA - w1[idx])
            ne2 = u_f + np.maximum(e1[idx] * (aA / dA - 1.0), 0.0)

            aB, bB = evB(nw2, ne2)
            dB = np.maximum(ne2 ** 2 * aB ** 2 + (bB.real ** 2 + bB.imag ** 2), 1e-300)
            nw1 = Zq[idx] + (bB / dB - nw2)
            ne1 = u_f + np.maximum(ne2 * (aB / dB - 1.0), 0.0)

            err = (np.abs(nw1 - w1[idx]) + np.abs(ne1 - e1[idx])
                   + np.abs(nw2 - w2[idx]) + np.abs(ne2 - e2[idx]))
            scale_z = np.maximum(u_f + np.abs(Zq[idx]), 1e-300)
            rel_err = err / scale_z
            last_res = float(np.max(rel_err))
            damp[idx] = np.where(err >= 0.95 * prev_err[idx], 0.5, damp[idx])
            prev_err[idx] = err
            al = damp[idx]
            done = rel_err <= tol_rel
            w1[idx] = np.where(done, nw1, (1.0 - al) * w1[idx] + al * nw1)
            e1[idx] = np.where(done, ne1, (1.0 - al) * e1[idx] + al * ne1)
            w2[idx] = np.where(done, nw2, (1.0 - al) * w2[idx] + al * nw2)
            e2[idx] = np.where(done, ne2, (1.0 - al) * e2[idx] + al * ne2)
            act[idx[done]] = False
            if not np.any(act):
                last_converged = True
                break

        aA_all, bA_all = evA(w1, e1)
        g11_list.append(e1 * aA_all)
        g12_list.append(bA_all)

    if not last_converged and last_res > warn_tol:
        warnings.warn(
            f"brown.brown_boxplus: M_2(C) subordination fixed point did not "
            f"converge in {max_it} iters (relative residual {last_res:.2e} > {warn_tol:.1e})",
            RuntimeWarning, stacklevel=3,
        )
    return g11_list, g12_list


def _reconstruct_potential_from_gradient(gx, gy, hx: float, hy: float, anchor_val: float):
    """Symmetric 4-corner trapezoidal reconstruction of S(x, y) from exact first
    partials (∂S/∂x, ∂S/∂y) = (Re g_12, Im g_12), anchored at S[0, 0] = anchor_val."""
    ny, nx = gx.shape
    ix = np.zeros((ny, nx), dtype=float)
    ix[:, 1:] = np.cumsum(0.5 * (gx[:, :-1] + gx[:, 1:]) * hx, axis=1)
    iy = np.zeros((ny, nx), dtype=float)
    iy[1:, :] = np.cumsum(0.5 * (gy[:-1, :] + gy[1:, :]) * hy, axis=0)

    p_tl = ix[0:1, :] + iy
    p_bl = iy[:, 0:1] + ix
    p_tr = ix[0, -1] + iy[:, -1:] + (ix - ix[:, -1:])
    p_br = iy[-1, 0] + ix[-1:, :] + (iy - iy[-1:, :])
    S = 0.25 * (p_tl + p_bl + p_tr + p_br)
    S += (anchor_val - float(S[0, 0]))
    return S


def brown_boxplus(A, B, N: int | None = None, grid=(-2.2, 2.2, -2.2, 2.2, 21),
                  rmatvecA=None, rmatvecB=None, k: int = 64, probes: int = 16,
                  seed: int = 0, eta_free: float = 1e-2,
                  sigma_floor: float = 1e-3, span_pad: float = 0.5,
                  nfreq: int = 121, exact: bool = False, nbins: int = 80,
                  assume_self_adjoint: bool = False) -> dict:
    """The Brown measure and log-potential of a *-FREE sum A + B via
    Belinschi–Śniady–Speicher M_2(C)-amalgamated operator-valued subordination.

    For *-free A, B ∈ (M, τ), their Feinberg–Zee Hermitian dilations
        Ã = [[0, A], [A^*, 0]],   B̃ = [[0, B], [B^*, 0]]
    are free with amalgamation over M_2(C) with respect to E = id_{M_2} ⊗ τ
    (Belinschi, Śniady & Speicher, Compos. Math. 154, 2018).  Solving the
    M_2(C)-valued subordination system at Λ(z, u) = [[i u, z], [z̄, i u]] retains
    both the singular-value moduli AND the off-diagonal complex operator phase
    β_X = τ((w I − X)(u² I + (w I − X)^*(w I − X))⁻¹), recovering:
      • S_{A+B}(z, η) = ½ ln(η² + |z − μ₁|² + σ²_{AB})
                        + ∫_η^∞ (u / (u² + |z − μ₁|² + σ²_{AB}) − g₁₁(z, u)) du
        (where the 2-moment matched reference cancels both O(u⁻¹) and O(u⁻³) tails
        to O(u⁻⁵), integrated by Gauss–Legendre quadrature without `sigma_floor`),
      • ∂_x S_{A+B}(z, η) + i ∂_y S_{A+B}(z, η) = g₁₂(z, η),
      • μ_{A+B} = (1/2π) Δ S.

    Returns the same dict as `brown_measure`: {'X', 'Y', 'Z', 'S', 'mu', 'mu_raw', 'mass'}.
    """
    matA, rmvA, n = _coerce(A, N, rmatvecA, assume_self_adjoint)
    matB, rmvB, nB = _coerce(B, N, rmatvecB, assume_self_adjoint)
    if n != nB:
        raise ShapeError(f"A and B must act on the same dimension ({n} vs {nB})")
    if exact and (callable(A) or callable(B)):
        raise OperatorAccessError("brown_boxplus(exact=True) needs dense arrays A and B")

    X, Y, Z, hx, hy = _grid(grid)
    flatZ = Z.ravel()

    if exact:
        evA, muA, varA, fastA = _make_m2_resolvent_dense(A, seed + 101, nbins)
        evB, muB, varB, fastB = _make_m2_resolvent_dense(B, seed + 202, nbins)
    else:
        evA, muA, varA, fastA = _make_m2_resolvent_matrixfree(matA, rmvA, n, k, probes, seed)
        evB, muB, varB, fastB = _make_m2_resolvent_matrixfree(matB, rmvB, n, k, probes, seed + 1)

    mu1 = muA + muB
    sigAB2 = varA + varB
    z_span = float(np.max(np.abs(flatZ - mu1))) if flatZ.size else 0.0
    prob_scale = max(float(np.max(np.abs(flatZ))) if flatZ.size else 0.0,
                     abs(mu1), math.sqrt(sigAB2), z_span, 1e-150)
    eta = max(abs(float(eta_free)), 1e-12 * prob_scale)
    s0 = max(eta, math.sqrt(sigAB2 + z_span * z_span), 1e-150)

    pointwise_quad = (fastA and fastB) or (len(flatZ) <= 36)
    nq = 12 if (fastA and fastB) else 8
    gx_q, gw_q = np.polynomial.legendre.leggauss(nq)
    u_nodes = eta + s0 * (1.0 + gx_q) / (1.0 - gx_q)
    du_weights = gw_q * (2.0 * s0 / (1.0 - gx_q) ** 2)
    ord_q = np.argsort(u_nodes)[::-1]
    u_nodes = u_nodes[ord_q]
    du_weights = du_weights[ord_q]

    if pointwise_quad:
        tol_q = 1e-11 if (fastA and fastB) else 2e-4
        max_it_q = 100 if (fastA and fastB) else 35
        g11_list, _ = _solve_m2_subordination(
            evA, evB, muA, muB, flatZ, u_nodes, tol_rel=tol_q, max_it=max_it_q
        )
        r2 = np.abs(flatZ - mu1) ** 2 + sigAB2
        S_flat = 0.5 * np.log(eta ** 2 + r2)
        for u_val, w_quad, g11 in zip(u_nodes, du_weights, g11_list):
            g_ref = float(u_val) / (float(u_val) ** 2 + r2)
            S_flat = S_flat + float(w_quad) * (g_ref - g11)
        S = S_flat.reshape(Z.shape)
    else:
        # Anchor S[0, 0] by full Gauss–Legendre u-quadrature (O(u^-5) remainder),
        # then evaluate exact Wirtinger gradient g_12(z, η) = ∂_x S + i ∂_y S across
        # the 2-D mesh via 2-step continuation in u.
        z_anc = flatZ[0:1]
        g11_anc, _ = _solve_m2_subordination(
            evA, evB, muA, muB, z_anc, u_nodes, tol_rel=1e-7, max_it=50
        )
        r2_anc = float(abs(z_anc[0] - mu1) ** 2 + sigAB2)
        S_anc = 0.5 * math.log(eta ** 2 + r2_anc) + sum(
            float(wq) * (float(uq) / (float(uq) ** 2 + r2_anc) - float(g11[0]))
            for uq, wq, g11 in zip(u_nodes, du_weights, g11_anc)
        )
        u_warm = max(0.5 * s0, 10.0 * eta)
        u_sched = [u_warm, eta] if u_warm > 1.5 * eta else [eta]
        _, g12_list = _solve_m2_subordination(
            evA, evB, muA, muB, flatZ, u_sched, tol_rel=2e-4, max_it=30
        )
        g12 = g12_list[-1].reshape(Z.shape)
        S = _reconstruct_potential_from_gradient(g12.real, g12.imag, hx, hy, S_anc)

    lap = np.zeros_like(S)
    lap[1:-1, 1:-1] = (
        (S[1:-1, 2:] - 2 * S[1:-1, 1:-1] + S[1:-1, :-2]) / hx ** 2 +
        (S[2:, 1:-1] - 2 * S[1:-1, 1:-1] + S[:-2, 1:-1]) / hy ** 2)
    mu_raw = lap / (2.0 * np.pi)
    mu = np.maximum(mu_raw, 0.0)
    mass = float(mu_raw.sum() * abs(hx * hy))
    return {"X": X, "Y": Y, "Z": Z, "S": S, "mu": mu, "mu_raw": mu_raw,
            "mass": mass}


# ─────────────────────────────────────────────────────────────────────────────
# Demo / self-check — run:  PYTHONPATH=. python3 -m resona.brown
# ─────────────────────────────────────────────────────────────────────────────
def _demo():

    def ginibre(N, seed=0):
        rng = np.random.default_rng(seed)
        return (rng.standard_normal((N, N))
                + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)

    print("=" * 72)
    print("resona.brown — Brown measure / circular-law demo")
    print("=" * 72)

    # --- matrix-free S(z) vs dense ground truth ---
    N = 80
    A = ginibre(N, seed=1)
    zs = np.array([0.0, 0.3 + 0.2j, -0.5 + 0.4j, 0.9 + 0.0j, 1.3 + 0.0j])
    S_dense = log_potential(A, zs, exact=True)
    S_mf = log_potential(A, zs, k=80, probes=24, seed=3, eta=1e-3)
    err = np.abs(S_mf - S_dense)
    print("\n[matrix-free S(z) vs dense]  (k=80, probes=24, eta=1e-3)")
    for zz, sd, sm, e in zip(zs, S_dense, S_mf, err):
        print(f"   z={zz:+.2f}  dense={sd:+.4f}  mf={sm:+.4f}  |err|={e:.3e}")
    print(f"   max abs err = {err.max():.3e}")

    # --- circular law (exact path = clean ground truth) ---
    print("\n[CIRCULAR LAW]  Ginibre N=200, exact per-z SVD log-potential")
    A2 = ginibre(200, seed=5)
    res = brown_measure(A2, grid=(-1.6, 1.6, -1.6, 1.6, 65), exact=True)
    X, Y, mu, mass = res["X"], res["Y"], res["mu"], res["mass"]
    R = np.hypot(X, Y)
    cell = (X[0, 1] - X[0, 0]) ** 2
    mu_in = mu[R < 0.8].mean()
    mu_out = mu[R > 1.25].mean()
    mass_in = float(mu[R < 1.0].sum() * cell)
    mass_out = float(mu[R > 1.0].sum() * cell)
    ev = np.linalg.eigvals(A2)
    print(f"   interior density mu_in  = {mu_in:.4f}  (target 1/pi = {1/np.pi:.4f})")
    print(f"   exterior density mu_out = {mu_out:.4f}  (target 0)")
    print(f"   total mass = {mass:.4f}   mass inside disk = {mass_in:.4f}   "
          f"outside = {mass_out:.4f}")
    print(f"   spectral radius max|eig(A)| = {np.max(np.abs(ev)):.4f}  (target 1)")

    # --- matrix-free circular law ---
    print("\n[CIRCULAR LAW — matrix-free SLQ]  Ginibre N=120")
    A3 = ginibre(120, seed=7)
    resm = brown_measure(A3, grid=(-1.6, 1.6, -1.6, 1.6, 41),
                         k=70, probes=20, seed=4, eta=1e-2)
    Rm = np.hypot(resm["X"], resm["Y"])
    print(f"   mf interior density = {resm['mu'][Rm < 0.7].mean():.4f}  "
          f"(target {1/np.pi:.4f})")
    print(f"   mf exterior density = {resm['mu'][Rm > 1.3].mean():.4f}")
    print(f"   mf total mass = {resm['mass']:.4f}")

    print("\n" + "=" * 72)


if __name__ == "__main__":
    _demo()
