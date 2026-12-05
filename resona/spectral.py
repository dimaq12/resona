"""
resona.spectral — the response transform: matrix-free operator spectroscopy.

`Spectral.of(A)` takes an operator (black-box matvec) to its spectral measure
(stochastic Lanczos / Gauss quadrature) — matrix-free — and every spectral
functional is read from it.  The Fourier analogy, stated precisely: as the
characteristic function's logarithm makes convolution of INDEPENDENT variables
additive, Voiculescu's R- and S-transforms make free convolution of FREE
operators additive / multiplicative (R_{A⊞B} = R_A + R_B, S_{A⊠B} = S_A·S_B),
solved by Biane–Pastur subordination — so A+B and A·B are read unformed.

One object.  Three verbs:
    s = Spectral.of(matvec, N)     # PROBE   — harvest the field   (like fft)
    s + t   ;   s @ t              # COMPOSE — A+B, A·B  (never formed, never eig'd)
    s.trace(f) ; s.density(x) ; s.extreme() ; s.moment(p)   # READ   (like ifft)

Everything else is read off the same object:
    s.boxplus(t)                   # A ⊞ B at the measure level (no joint matvec)
    s.cauchy(z) ; s.r(w) ; s.s(w) ; s.cumulants()   # the lifted coordinates
    s.flow(t, xs) ; s.shock_time()                  # free heat flow / disorder average
    s.levels(N)                    # whole spectrum from 4 numbers (Beta closure)
    s.effective_rank() ; s.condition()              # the cost and conditioning dials
"""
from __future__ import annotations
import warnings
from typing import Any, Callable, Optional, Sequence, Tuple, Union
import numpy as np

# `from __future__ import annotations` makes every annotation below a string —
# they are never evaluated at runtime, so these aliases are documentation only.
Operator = Any                                    # callable matvec / LinearOperator / sparse / dense
Func = Union[Callable[[np.ndarray], np.ndarray], str]   # callable or family name ('log', ...)
ArrayLike = Any                                   # ndarray / device array / sequence

__all__ = ["Spectral", "apply", "quadform", "grad_trace", "local_spectrum", "local_density",
           "from_measure", "from_eigenbasis", "synthesize"]



try:                                   # optional C99 kernels (setup.py builds them when a compiler exists)
    from . import _accel as _ACCEL
except ImportError:                    # pure-numpy fallback: same results
    _ACCEL = None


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


def _check_finite(*arrays):
    """Refuse NaN / Inf in harvested recurrence coefficients (host arrays)."""
    for a in arrays:
        if a is not None and not np.all(np.isfinite(np.asarray(a))):
            raise ValueError("operator produced non-finite values")


def _finite_tridiags(tridiags):
    """The per-probe (α, β[, V]) list, after refusing any non-finite coefficient."""
    for t in tridiags:
        _check_finite(t[0], t[1])
    return tridiags


def _supports_block(matvec, N):
    """True iff `matvec` correctly maps an (N, m) block column-wise.

    Verified, not assumed: one block call on a 2-column test block must return
    shape (N, 2) with column 0 equal to the single-vector result.  Costs 2 extra
    matvecs — negligible next to the k·probes harvest, and it buys BLAS-3.
    """
    x = np.cos(np.arange(N) * 0.7) + 0.1            # deterministic, generic test vectors
    X = np.column_stack([x, np.sin(np.arange(N) * 0.3) - 0.2])
    try:
        Y = np.asarray(matvec(X.copy()))
        if Y.shape != X.shape or not np.issubdtype(Y.dtype, np.number):
            return False
        y0 = np.asarray(matvec(x.copy()))
        return y0.shape == (N,) and np.allclose(Y[:, 0], y0, rtol=1e-10, atol=1e-300)
    except Exception:
        return False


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


def _is_complex_operator(matvec, N):
    """One deterministic matvec: does the operator live on C^N?"""
    return _probe_operator(matvec, N)[0]


# ── array-namespace dispatch: invisible GPU/device support ───────────────────
# A matvec that consumes and returns torch / cupy / array-API arrays runs the
# SAME recurrences on its own device — zero new API.  Dispatch happens strictly
# BEFORE any arithmetic: numpy inputs take the exact code paths elsewhere in
# this file, bit-identically.  torch/cupy are referenced only here, and only
# when the user's arrays already are torch/cupy (so the import is a dict
# lookup, never a new dependency).

def _xp(x):
    """The array-namespace adapter for x, or None when x is numpy's business."""
    if isinstance(x, (np.ndarray, type)) or not hasattr(x, "shape"):
        return None
    ns = getattr(x, "__array_namespace__", None)
    if ns is not None:
        mod = ns()
        return None if mod is np else _XP(mod)   # numpy scalars carry it too
    mod = type(x).__module__.partition(".")[0]
    if mod in ("torch", "cupy"):                 # tensors predate the standard
        return _XP(__import__(mod))
    return None


class _XP:
    """The handful of operations the device-side recurrences need, expressed
    once over any array-API-style namespace (torch, cupy, array_api_strict…).
    Vectors live on the device; each method returning a Python scalar is a
    deliberate, tiny device→host sync — exactly the (α, β) coefficients."""

    def __init__(self, mod):
        self.mod = mod

    def _make(self, fn, x, dtype, like):
        try:
            return fn(x, dtype=dtype, device=like.device)
        except TypeError:                        # namespaces without device=
            return fn(x, dtype=dtype)

    def iscomplex(self, x):
        m = self.mod
        return x.dtype == getattr(m, "complex64", None) or x.dtype == m.complex128

    def cdtype(self, like):
        m = self.mod
        if self.iscomplex(like):
            return like.dtype
        return m.complex64 if like.dtype == m.float32 else m.complex128

    def asarray(self, x, like):
        """Host (numpy) → like's device; dtype follows `like` (fp32 stays fp32)."""
        dt = self.cdtype(like) if np.iscomplexobj(x) else like.dtype
        return self._make(self.mod.asarray, x, dtype=dt, like=like)

    def zeros(self, shape, like):
        return self._make(self.mod.zeros, shape, dtype=like.dtype, like=like)

    def as_complex(self, x):
        if self.iscomplex(x):
            return x
        dt, astype = self.cdtype(x), getattr(self.mod, "astype", None)
        if astype is not None:                   # array API
            return astype(x, dt)
        return x.to(dt) if hasattr(x, "to") else x.astype(dt)   # torch / cupy

    def conj(self, x):
        return self.mod.conj(x) if self.iscomplex(x) else x

    def norm(self, x):
        """‖x‖₂ → Python float."""
        try:
            return float(self.mod.linalg.vector_norm(x))
        except (AttributeError, TypeError):
            return float(self.mod.sum(self.mod.abs(x) ** 2)) ** 0.5

    def rdot(self, q, w):
        """Re⟨q, w⟩ → Python float."""
        s = self.mod.sum(self.conj(q) * w)
        return float(self.mod.real(s)) if self.iscomplex(s) else float(s)

    def vdot(self, q, w):
        """⟨q, w⟩ (conjugate-linear in q) → Python complex."""
        return complex(self.mod.sum(self.conj(q) * w))

    def host(self, x):
        """Small array → host numpy (the k×k eigh and (α, β) live on the host)."""
        if hasattr(x, "get"):                    # cupy
            return np.asarray(x.get())
        if hasattr(x, "detach"):                 # torch (also under autograd)
            x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
        try:
            return np.asarray(x)
        except Exception:
            return np.from_dlpack(x)

    def colsum(self, X):
        """Σ over axis 0 → host numpy (one (p,)-sized sync per Lanczos step)."""
        return self.host(self.mod.sum(X, axis=0))

    def colnorms(self, X):
        return np.sqrt(self.colsum(self.mod.real(self.conj(X) * X)))

    def npdt(self, dt):
        """The numpy dtype of a namespace dtype (torch.float64 → float64)."""
        return dt if isinstance(dt, np.dtype) else np.dtype(str(dt).rpartition(".")[2])

    def dtype(self, npdt):
        """The namespace dtype of a numpy dtype (float64 → torch.float64)."""
        return getattr(self.mod, np.dtype(npdt).name)


def _host(x):
    """Device array → host numpy; host values pass through unchanged."""
    xp = _xp(x)
    return x if xp is None else xp.host(x)


def _asarray(x):
    """np.asarray that leaves device arrays where they are."""
    return x if _xp(x) is not None else np.asarray(x)


def _put(a, ref):
    """Host array → ref's device with its own dtype (identity when ref is None
    or a host array).  NumPy-protocol arrays (CuPy) go through ``like=``."""
    if ref is None or _xp(ref) is None:
        return a
    if hasattr(ref, "__array_function__"):
        return np.asarray(a, like=ref)
    return _xp(ref).asarray(a, like=ref)


# ── array helpers over numpy AND device arrays.  A numpy argument takes exactly
# the numpy call (bit-identical host path); a device array stays on its device.
# Scalars and per-column reads come back to the host (tiny syncs by design).

def _dtype_of(x):
    """numpy dtype of any array (torch.complex64 → complex64)."""
    xp = _xp(x)
    return np.asarray(x).dtype if xp is None else xp.npdt(x.dtype)


def _astype(x, dt, copy=True):
    """x cast to the NUMPY dtype dt, on x's device."""
    xp = _xp(x)
    if xp is None:
        return np.asarray(x).astype(dt, copy=copy)
    if hasattr(x, "to") and not hasattr(x, "get"):         # torch
        return x.to(xp.dtype(dt), copy=copy)
    if hasattr(x, "astype"):                               # cupy
        return x.astype(xp.dtype(dt), copy=copy)
    return xp.mod.astype(x, xp.dtype(dt))                  # array API


def _zeros(shape, dt, like):
    """np.zeros(shape, dt) on like's device."""
    xp = _xp(like)
    if xp is None:
        return np.zeros(shape, dt)
    return xp._make(xp.mod.zeros, shape, dtype=xp.dtype(dt), like=like)


def _norm(x):
    """‖x‖₂ → Python float."""
    xp = _xp(x)
    return float(np.linalg.norm(x)) if xp is None else xp.norm(x)


def _colnorms(X):
    """Column 2-norms → host numpy."""
    xp = _xp(X)
    return np.linalg.norm(X, axis=0) if xp is None else xp.colnorms(X)


def _cdots(X, Y):
    """Column-wise ⟨x_p, y_p⟩ (conjugate-linear in X) → host numpy."""
    xp = _xp(X)
    if xp is None:
        return np.einsum('np,np->p', X.conj(), Y)
    return xp.host(xp.mod.sum(xp.conj(X) * Y, axis=0))


def _copy(x):
    xp = _xp(x)
    return x.copy() if xp is None or not hasattr(x, "clone") else x.clone()


def _iscomplex(x):
    return np.issubdtype(_dtype_of(x), np.complexfloating)


def _rvdot(a, b):
    """Re⟨a, b⟩ → Python float."""
    xp = _xp(a)
    return float(np.real(np.vdot(a, b))) if xp is None else xp.rdot(a, b)


def _eye(n, like):
    """np.eye(n) on like's device, like's dtype."""
    xp = _xp(like)
    return np.eye(n) if xp is None else _to(np.eye(n), like) if xp.mod.__name__ == "cupy" else \
        xp._make(xp.mod.eye, n, dtype=like.dtype, like=like)


def _svdvals(M):
    """Singular values (descending; batched over leading axes) → host numpy."""
    xp = _xp(M)
    if xp is None:
        return np.linalg.svd(M, compute_uv=False)
    sv = getattr(xp.mod.linalg, "svdvals", None)
    return xp.host(sv(M) if sv is not None else xp.mod.linalg.svd(M, compute_uv=False))


def _mean0(Y):
    """Column means as a (1, n) row, on Y's device."""
    if _xp(Y) is not None and hasattr(Y, "clone"):           # torch spells it dim/keepdim
        return Y.mean(0, keepdim=True)
    return Y.mean(axis=0, keepdims=True)


def _colstack(cols):
    """np.column_stack for host OR device columns."""
    xp = _xp(cols[0])
    return np.column_stack(cols) if xp is None else xp.mod.stack(cols, 1)


def _concat0(parts):
    """np.concatenate(parts, axis=0) for host OR device arrays."""
    xp = _xp(parts[0])
    if xp is None:
        return np.concatenate(parts, axis=0)
    return (xp.mod.cat if hasattr(xp.mod, "cat") else xp.mod.concatenate)(parts, 0)


def _to(a, like):
    """Host array → like's device AND like's exact dtype (identity on the host)."""
    if _xp(like) is None:
        return a
    return _astype(_put(np.asarray(a), like), _dtype_of(like), copy=False)


def _device_ref(matvec, N, *arrays):
    """A device array fixing where a solver's vectors live — the first device
    array among `arrays`, else the operator's output on a test vector — or None
    on the host path."""
    for a in arrays:
        if a is not None and _xp(a) is not None:
            return a
    _, xp, ref = _probe_operator(matvec, N)
    return ref if xp is not None else None


def _device_hint(f, depth=2):
    """A device array the callable is built from — set by `_as_operator`, the
    tensor behind a bound method (``M.__matmul__``), or one captured by a closure,
    a default argument or a module global it names (``lambda x: M @ x``),
    searched `depth` wrappers deep — else None.  Only a hint: the probe below
    still verifies it with a matvec."""
    for t in (getattr(f, "_resona_ref", None), getattr(f, "__self__", None)):
        if t is not None and _xp(t) is not None:
            return t
    cells = []
    for c in getattr(f, "__closure__", None) or ():
        try:
            cells.append(c.cell_contents)
        except ValueError:                       # empty cell
            pass
    cells += list(getattr(f, "__defaults__", None) or ())
    code, glb = getattr(f, "__code__", None), getattr(f, "__globals__", None)
    if code is not None and glb is not None:
        cells += [glb[n] for n in code.co_names if n in glb]
    cells += [v for c in cells if isinstance(c, dict) for v in c.values()]
    for c in cells:
        if _xp(c) is not None:
            return c
    if depth > 0:
        for c in cells:
            if callable(c) and not isinstance(c, type):
                t = _device_hint(c, depth - 1)
                if t is not None:
                    return t
    return None


def _probe_vec(xp, N, like, cplx=False, second=False):
    """The deterministic probe vector cos(0.7·i) + 0.1 (``second``: sin(0.3·i) − 0.2)
    made on like's device (no host allocation), real in like's precision
    (complex on request)."""
    m = xp.mod
    single = like.dtype in (getattr(m, "float32", None), getattr(m, "complex64", None))
    dt = m.float32 if single else m.float64
    if not all(hasattr(m, f) for f in ("arange", "cos", "sin")):   # minimal namespace: via the host
        i = np.arange(N)
        x = xp._make(m.asarray, np.sin(i * 0.3) - 0.2 if second else np.cos(i * 0.7) + 0.1,
                     dtype=dt, like=like)
        return xp.as_complex(x) if cplx else x
    try:
        i = m.arange(N, dtype=dt, device=like.device)
    except TypeError:                            # namespaces without device=
        i = m.arange(N, dtype=dt)
    x = m.sin(i * 0.3) - 0.2 if second else m.cos(i * 0.7) + 0.1
    return xp.as_complex(x) if cplx else x


def _probe_operator(matvec, N, fp=None):
    """One deterministic matvec: is the operator complex, and on which array
    namespace does it live?  Returns (is_complex, xp, ref); xp is None on the
    numpy path (then everything downstream is today's exact code) and ref is a
    sample output carrying the operator's device and dtype.

    A device array the operator is built from (`_device_hint`) fixes the
    device up front: the probe vector is made there, one matvec, zero host
    allocation.  Otherwise a numpy vector is tried first, then the devices of
    any already-loaded torch / cupy (`_device_probe`).

    ``fp`` (a list): the (probe vector, its image) pair of the matvec that
    decided is appended — the operator's fingerprint at zero extra cost."""
    rec = (lambda x, y: fp.append((x, y))) if fp is not None else (lambda x, y: None)
    hint = _device_hint(matvec)
    if hint is not None:
        hx = _xp(hint)
        for cplx in (False, True):               # a complex operator may reject a real vector
            try:
                x = _probe_vec(hx, N, hint, cplx)
                y = matvec(x)
            except Exception:
                continue
            xp = _xp(y)
            if xp is not None:
                rec(x, y)
                return xp.iscomplex(y), xp, y
            break                                # host output: the numpy path decides
    x = np.cos(np.arange(N) * 0.7) + 0.1
    try:
        y = matvec(x)
    except Exception:
        y = _device_probe(matvec, x, rec)
        xp = None if y is None else _xp(y)
        if xp is None:
            return True, None, None  # real test vector rejected → assume complex domain
        return xp.iscomplex(y), xp, y
    xp = _xp(y)
    if xp is None:
        rec(x, y)
        return bool(np.iscomplexobj(y)), None, None
    # confirm on-device: a numpy probe can be silently PROMOTED (a float32
    # torch matrix @ float64 numpy vector yields float64 — but the same matrix
    # rejects a float64 tensor), so re-run the test vector as a device array
    # and let the output fix the operator's true dtype/device.
    try:
        xd = xp.asarray(x, like=y)
        y = matvec(xd)
        rec(xd, y)
    except Exception:
        y = _device_probe(matvec, x, rec)
        if y is None or _xp(y) is None:
            return True, None, None
        xp = _xp(y)
    return xp.iscomplex(y), xp, y


def _device_probe(matvec, x, rec=None):
    """The numpy test vector was rejected: if torch/cupy is ALREADY loaded the
    matvec may simply insist on its own array type — retry on each of that
    library's devices (torch: an available CUDA / MPS device first, then CPU).
    Single precision is tried first: the operator's OUTPUT fixes the precision
    (a float64 operator promotes or rejects a float32 probe; a float32 one
    would be silently promoted by a float64 probe)."""
    import sys
    for name in ("torch", "cupy"):
        mod = sys.modules.get(name)
        if mod is None:
            continue
        devices = [None]
        if name == "torch":
            devices = (["cuda"] if mod.cuda.is_available() else []) + \
                (["mps"] if getattr(getattr(mod.backends, "mps", None), "is_available", lambda: False)()
                 else []) + ["cpu"]
        for dev in devices:
            for dt in (getattr(mod, "float32", None), getattr(mod, "float64", None),
                       getattr(mod, "complex64", None), getattr(mod, "complex128", None)):
                try:
                    xd = mod.asarray(x, dtype=dt) if dev is None else mod.asarray(x, dtype=dt, device=dev)
                    y = matvec(xd)
                    if rec is not None:
                        rec(xd, y)
                    return y
                except Exception:
                    pass
    return None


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


def _supports_block_xp(matvec, N, xp, ref):
    """`_supports_block` with the test block made on ref's device (no host copy)."""
    try:
        x = _astype(_probe_vec(xp, N, ref), _dtype_of(ref), copy=False)
        X = _zeros((N, 2), _dtype_of(ref), ref)
        X[:, 0] = x
        X[:, 1] = _astype(_probe_vec(xp, N, ref, second=True), _dtype_of(ref), copy=False)
        Y = matvec(X)
        if tuple(getattr(Y, "shape", ())) != (N, 2):
            return False
        y0 = matvec(x)
        return tuple(y0.shape) == (N,) and \
            xp.norm(Y[:, 0] - y0) <= max(1e-10, 10.0 * float(np.finfo(
                np.result_type(xp.npdt(y0.dtype), np.float32)).eps)) * xp.norm(y0)
    except Exception:
        return False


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


def _complexified(matvec, xp):
    """The matvec on complex device vectors.  Some backends (torch) refuse a
    real operator on a complex vector; linearity fixes it at the cost of two
    matvecs per step: A(x + iy) = A·x + i·A·y.  Probed once, on first use."""
    accepts_complex = []
    def mvc(u):
        if not accepts_complex:
            try:
                w = matvec(u)
                accepts_complex.append(True)
                return w
            except Exception:
                accepts_complex.append(False)
        elif accepts_complex[0]:
            return matvec(u)
        return matvec(xp.mod.real(u)) + 1j * matvec(xp.mod.imag(u))
    return mvc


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
    raise ValueError(f"unknown f family {f!r}; use a callable or one of {list(_FAMS)}")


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
        raise ValueError("certified bounds need k >= 3 Lanczos steps")
    g, th_lo, th_hi = _gauss_value(al, be, func)
    a, b = (support if support is not None else (None, None))
    if which == "a":
        if a is None:
            raise ValueError(f"f={fam!r} needs support=(a, ...) with a <= λ_min "
                             "(e.g. a known shift/regularizer)")
        if a >= th_lo or (fam in ("log", "sqrt", "inv") and a <= 0):
            raise ValueError(f"support endpoint a={a} is not strictly below the "
                             f"observed spectrum (Ritz min {th_lo:.6g}) and positive")
        r = _radau_value(al, be, func, a)
    else:
        if b is None:
            raise ValueError(f"f={fam!r} needs support=(..., b) with b >= λ_max")
        if b <= th_hi:
            raise ValueError(f"support endpoint b={b} is not strictly above the "
                             f"observed spectrum (Ritz max {th_hi:.6g})")
        r = _radau_value(al, be, func, b)
    return (min(g, r), max(g, r))


def _as_operator(A, N=None):
    """(matvec, N) from whatever the caller has: a bare matvec callable, a
    scipy.sparse.linalg.LinearOperator, a scipy sparse matrix, or an ndarray.

    The ONE interop shim (1.4.x): anything with a `.shape` is treated as an
    operator object and applied via `.matvec`/`@`; a bare callable stays the
    bare callable it always was (bit-identical path) and needs N.  An object
    whose shape is not 2-D square (a 1-D vector, a (B, n, n) stack, an m×n
    matrix) is refused with a ValueError naming the shape."""
    if callable(A) and not hasattr(A, "shape"):
        if N is None:
            raise ValueError("a bare matvec callable needs N (the dimension); "
                             "operator objects (LinearOperator / sparse / "
                             "ndarray) carry it in .shape")
        return A, int(N)
    shp = tuple(int(d) for d in A.shape)
    if len(shp) != 2 or shp[0] != shp[1]:
        raise ValueError(f"expected a 2-D square matrix, got shape {shp}")
    n = shp[0]
    if N is not None and int(N) != n:
        raise ValueError(f"N={N} contradicts the operator's shape {A.shape}")
    if hasattr(A, "matvec"):
        return A.matvec, n
    mv = lambda v, A=A: A @ v
    if _xp(A) is not None:
        mv._resona_ref = A               # device matrix: the probe starts on its device
    return mv, n


def _positive(name, value):
    """Refuse a non-positive (or NaN) real parameter with a clear message."""
    if not (np.ndim(value) == 0 and float(value) > 0.0):
        raise ValueError(f"{name} must be positive; got {value!r}")


def _count(name, value, lo=1):
    """Refuse an integer parameter below ``lo``."""
    if int(value) < lo:
        raise ValueError(f"{name} must be >= {lo}; got {value!r}")


def _snapshot(A):
    """A private copy of an explicit dense array (numpy, or a torch / cupy /
    array-API array on its own device), so that a later in-place change of the
    caller's array cannot alter an object already built from it.  Operator
    objects, sparse matrices and callables are returned unchanged."""
    if isinstance(A, np.ndarray):
        return A.copy()
    if _xp(A) is not None:
        if hasattr(A, "clone"):                       # torch
            return A.clone()
        if hasattr(A, "copy"):                        # cupy / array-API
            return A.copy()
    return A


def _fingerprint(pair):
    """The stored fingerprint (probe, copy of its image, ‖image‖) of a
    (probe, image) pair from `_probe_operator`; a non-finite image is refused."""
    x, y = pair
    y = _asarray(y)
    ny = _norm(y)
    if not np.isfinite(ny):
        raise ValueError("operator produced non-finite values")
    try:
        yc = _copy(y)
    except Exception:                       # minimal array types: arithmetic makes the copy
        yc = y * 1
    return x, yc, ny


def _fingerprint_moved(matvec, fp, fresh=None):
    """True iff `matvec` no longer maps the stored probe to the stored image.

    ``fresh`` is a (probe, image) pair just produced by `_probe_operator`; when
    its probe is the stored one it is reused (no matvec).  The tolerance is
    relative to the image norm and to the working precision, so rounding
    differences of a re-run (threaded or GPU reductions, float32) never trip
    it, while a rescaled or rewritten operator does."""
    x, y, ny = fp
    try:
        y2 = None
        if fresh is not None:
            x2, y_new = fresh
            if tuple(x2.shape) == tuple(x.shape) and _dtype_of(x2) == _dtype_of(x) \
                    and _norm(x2 - x) == 0.0:
                y2 = y_new
        if y2 is None:
            y2 = matvec(x)
        y2 = _asarray(y2)
        if tuple(y2.shape) != tuple(np.shape(y) if _xp(y) is None else y.shape):
            return True
        d, n2 = _norm(y2 - y), _norm(y2)
    except Exception:
        return True
    eps = float(np.finfo(np.result_type(_dtype_of(y), np.float32)).eps)
    rtol = max(1e-8, 1e4 * eps)
    return not d <= rtol * max(ny, n2)


_MUTATED = "operator mutated since Spectral.of; rebuild with Spectral.of"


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
            raise ValueError("probe/seed vector is (near) zero")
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
        raise ValueError("probe/seed vector is (near) zero")
    al, be = _lanczos_xp(matvec, v, k, xp)
    _check_finite(al, be)
    return al, be, nv2


def quadform(matvec: Operator, f: Func, v: ArrayLike, k: int = 48,
             certified: bool = False,
             support: Optional[Tuple[float, Optional[float]]] = None):
    """vᵀ f(A) v — the quadratic-form read (one Lanczos from v, matrix-free).

    `matvec` may be a callable, a scipy LinearOperator, a sparse matrix, or a
    dense array — anywhere resona takes an operator, all four work.

    The certified twin of `apply`: with ``certified=True`` and f given as a
    family name ('log', 'inv', 'sqrt', 'exp'), returns a RIGOROUS bracket
    (lo, hi) via Gauss–Radau (Golub–Meurant) — and since a quadratic form has
    NO stochastic probes, the bracket is an unconditional certificate, subject
    only to the stated support endpoint (a <= λ_min for log/inv/sqrt — often
    known structurally, e.g. a regularizer; b >= λ_max for exp).

    Money case: GP posterior variance kᵀ(K+σ²I)⁻¹k with support=(σ², None).
    """
    _count("k", k)
    func, fam = _resolve_f(f)
    matvec, _ = _as_operator(matvec, int(np.shape(v)[0]) if _xp(v) is None else int(v.shape[0]))
    al, be, nv2 = _lanczos_at(matvec, v, k)
    if not certified:
        val, _, _ = _gauss_value(al, be, func)
        return nv2 * val
    if fam is None:
        raise ValueError("certified=True needs f as a family name "
                         f"({list(_FAMS)}), not a callable — derivative signs "
                         "must be known for the bracket to be a theorem")
    lo, hi = _bracket(al, be, fam, support)
    return nv2 * lo, nv2 * hi


class Spectral:
    """The response of an operator: Ritz nodes (the 'frequencies') and quadrature
    weights (the 'amplitudes'), harvested matrix-free by stochastic Lanczos
    quadrature.  Carries an optional matvec so compositions stay matrix-free.
    """

    def __init__(self, nodes: ArrayLike, weights: ArrayLike,
                 matvec: Operator = None, N: Optional[int] = None,
                 probe_sizes: Optional[Sequence[int]] = None) -> None:
        nd = np.asarray(nodes)
        if np.iscomplexobj(nd) and np.any(nd.imag != 0):
            raise ValueError("Spectral nodes must be real (a self-adjoint spectrum); "
                             "for complex Ritz values of a non-Hermitian operator "
                             "use resona.cloud / resona.Cloud")
        self.nodes = np.asarray(nd.real if np.iscomplexobj(nd) else nd, float)
        self.weights = np.asarray(weights, float)
        self.matvec = matvec
        self.N = N
        self.probe_sizes = probe_sizes      # per-probe node counts (error bars)
        self._tridiags = None               # per-probe (α, β) when built by of()
        self._slq_scale = 1.0               # complement mass (deflate)
        self._n_atoms = 0                   # exact deflated atoms at the tail
        self._fp = None                     # operator fingerprint (built by of())

    # ── what this instance can do (it depends on how it was built) ──────────
    @property
    def has_matvec(self) -> bool:
        """True iff a live operator is attached (enables +, @, zoom, condition(polish=True))."""
        return self.matvec is not None

    @property
    def has_error_bars(self) -> bool:
        """True iff built from ≥ 2 independent probes (enables ``with_err=True``)."""
        return bool(self.probe_sizes and len(self.probe_sizes) >= 2)

    @property
    def is_certifiable(self) -> bool:
        """True iff the Lanczos Jacobi matrices are kept (enables `trace_certified`)."""
        return bool(self._tridiags)

    @property
    def capabilities(self) -> Tuple[str, ...]:
        """The active subset of ('matvec', 'err', 'certified').  `of()` (Lanczos,
        ≥2 probes) has all three; engine='kpm' and `zoom` drop 'certified';
        a measure built by hand or by ``boxplus(as_spectral=True)`` has none."""
        return tuple(c for c, ok in (("matvec", self.has_matvec),
                                     ("err", self.has_error_bars),
                                     ("certified", self.is_certifiable)) if ok)

    def _per_probe(self):
        """The p single-probe measures (each probe's block ×p plus any exact
        deflated atoms) — what every ``with_err`` read propagates through."""
        sizes, _ = self._probe_blocks()
        p, used = len(sizes), int(np.sum(sizes))
        out, i = [], 0
        for sz in sizes:
            out.append(Spectral(np.r_[self.nodes[i:i + sz], self.nodes[used:]],
                                np.r_[self.weights[i:i + sz] * p, self.weights[used:]],
                                N=self.N))
            i += sz
        return out

    def _with_err(self, read, x):
        val = read(self, x)
        per = np.array([read(t, x) for t in self._per_probe()])
        se = np.std(per, axis=0, ddof=1) / np.sqrt(len(per))
        return val, (float(se) if np.ndim(se) == 0 else se)

    # ── PROBE (forward transform) ────────────────────────────────────────────
    @classmethod
    def of(cls, matvec: Operator, N: Optional[int] = None, k: int = 48,
           probes: int = 8, seed: int = 0, engine: str = "lanczos",
           deflate: int = 0, reorth: bool = True) -> "Spectral":
        """Harvest the response of the operator given by `matvec` (acts on R^N,
        or on C^N for a complex HERMITIAN operator — detected automatically;
        complex probes are used and the read side is unchanged).

        `matvec` may equally be a scipy LinearOperator, a sparse matrix, or a
        dense array — then N is read off `.shape` and may be omitted
        (``resona.of(L)``).  A bare callable still needs N.  An explicit dense
        array (numpy, torch, cupy) is copied once on its own device, so the
        returned object is immune to later in-place changes of the caller's
        array (``A *= 2``); callables and operator objects are kept as given.

        Stochastic Lanczos quadrature: `probes` random vectors, `k` Lanczos steps
        each.  Cost O(probes * k) matvecs.  No matrix is formed, no eig is called.

        If `matvec` also maps (N, m) blocks column-wise (verified automatically,
        e.g. a dense/sparse ``A @ x``), all probes advance in ONE block matvec
        per step — BLAS-3, ~3× faster, the same probe vectors and the same math.

        ``deflate=K`` (Hutch++ at the measure level): the top-K Ritz pairs are
        captured EXACTLY (one padded Lanczos) and enter as atoms; the probes are
        projected onto the complement.  For spiked operators and top-weighted f
        the trace variance collapses (measured: 63× on Tr A², 724× on Tr e^A);
        for f that flattens the top (log) the gain is ~1 — `effective_rank` is
        the dial that predicts it.  Real symmetric operators only.

        ``engine="kpm"``: Chebyshev/Jackson harvest — no reorthogonalization
        (the O(N·k²) term vanishes), 4·k moments, the same `Spectral` out (the
        measure's own recurrence via `from_measure`).  Wins at HIGH resolution
        (k ≳ 200, measured 2.7× at k=256 with equal-or-better moments); edges
        are smoothed by ~span/(4k) (Jackson) — certificates and `extreme` near
        sharp edges want the default engine.  Real symmetric only.

        GPU / device arrays are invisible: if `matvec` consumes and returns
        torch / cupy / array-API arrays (detected from its output on one test
        vector), the same probe draws are moved to that device once and the
        whole recurrence runs there — zero new API, and the returned object is
        the usual host-side Spectral (so `trace(certified=)` works as usual).
        Device coverage: every engine and `deflate`, and the reads that carry
        the matvec (`zoom`), as well as `apply`, `quadform`, `local_spectrum`
        and `local_density`.  Precision note:
        float32-default backends (torch's default dtype) give SLQ only ~2–3
        significant digits; build the operator on float64 tensors for the
        usual accuracy (measured: a float64 torch matvec agrees with the numpy
        path to ~1e-12).  The numpy path itself is untouched, bit-identically.

        Memory: the default engine stores each probe's k Krylov vectors (full
        reorthogonalization).  Probes are harvested in chunks so these bases
        stay under 1 GiB (same draws, same per-probe math).  ``reorth=False``
        runs the bare three-term recurrence instead: O(probes·N) memory, no
        O(N·k²) reorthogonalization, and — for traces — the same per-probe Gauss
        quadrature to rounding (measured 1e-12 against exact quadratic forms on
        a stiff spectrum, tests/test_reorth.py).  The price is the loss of
        orthogonality: a converged eigenvalue reappears as near-identical copies
        that split its weight; they are merged (`_coalesce`), and the measure
        is not certifiable (Golub–Meurant brackets assume an exact recurrence).
        """
        if k < 1:
            raise ValueError("k must be >= 1")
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
                raise ValueError("deflate requires the lanczos engine")
            if is_c:
                raise ValueError("deflate: real symmetric operators only (for now)")
            lam, W = _topk_pairs(matvec, N, deflate, seed=seed, xp=xp, ref=ref)
            proj = lambda X: X - W @ (W.T @ X)
            mv = lambda X: proj(matvec(proj(X)))
            atoms, scale = lam, (N - deflate) / N
        certifiable = True
        if engine == "kpm":
            if is_c:
                raise ValueError("engine='kpm': real symmetric operators only")
            block = (_supports_block(mv, N) if xp is None
                     else _supports_block_xp(mv, N, xp, ref))
            tridiags = _kpm_tridiags(mv, N, k, probes, rng, block, xp=xp, ref=ref)
            certifiable = False                # KPM recurrences describe the
        elif engine != "lanczos":              # SMOOTHED measure — no theorems
            raise ValueError(f"unknown engine {engine!r}: 'lanczos' or 'kpm'")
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
        obj = cls(np.concatenate(nodes), np.concatenate(weights), matvec, N,
                  probe_sizes=sizes)
        obj._tridiags = tridiags if certifiable else None    # certificates, zoom
        obj._slq_scale = scale
        obj._n_atoms = 0 if atoms is None else len(atoms)
        obj._fp = fprint
        return obj

    # ── COMPOSE (the free-convolution theorem: hard op → linear, matrix-free) ──
    def __add__(self, other: "Spectral") -> "Spectral":
        """A + B — never forms A+B, never diagonalizes; uses (A+B)x = Ax + Bx.

        What makes this legitimate is the CLOSURE THEOREM of the response
        algebra: every moment of A+B is a finite combination of joint moments
        of (A, B) — the algebra of responses is closed under +, verified to
        machine precision (1.6e-14) in the source program.  The spectrum
        alone does NOT compose (Horn's problem); the response does.
        """
        self._require_matvec(other)
        return Spectral.of(lambda x: self.matvec(x) + other.matvec(x), self.N)

    def __matmul__(self, other: "Spectral") -> "Spectral":
        """A · B — composition of the actions."""
        self._require_matvec(other)
        return Spectral.of(lambda x: self.matvec(other.matvec(x)), self.N)

    def reprobe(self, g_matvec) -> "Spectral":
        """f(A): supply a matvec for f(A) (shift, power, etc.) — the pushforward.

        (Distinct from ``resona.apply(matvec, f, v)``, which computes f(A)·v on a
        single vector; this re-harvests the whole response of the new operator.)

        Raises ValueError if the carried operator was changed in place since
        `of` (e.g. ``A *= 2`` under ``lambda v: A @ v``): this object no
        longer describes it.
        """
        fp = getattr(self, "_fp", None)
        if self.matvec is not None and fp is not None and _fingerprint_moved(self.matvec, fp):
            raise ValueError(_MUTATED)
        return Spectral.of(g_matvec, self.N)

    apply = reprobe          # back-compat alias; prefer `reprobe`

    def boxplus(self, other: "Spectral", order: int = 6, as_spectral: bool = False):
        """A ⊞ B — free additive convolution at the MEASURE level: moments of the
        sum from the two spectra alone, no joint matvec (κ_n add).  Exact when
        A, B are free; with noisy SLQ moments keep order ≲ 4.  Returns moments
        m_1..m_order; with ``as_spectral=True``, the Gauss-quadrature `Spectral`
        those moments determine (Golub–Welsch: an ⌊order/2⌋-point measure that
        reproduces m_1..m_{order-1} exactly, the top moment entering only the
        construction — the content the data supports; its `extreme()` are
        inner quadrature nodes, which UNDERSHOOT the true support edges).
        For the matvec-level composition use
        ``s + t`` (re-probes the actual sum — exact regardless of freeness)."""
        from .lift import free_convolution
        m = free_convolution(self, other, order=order)
        if not as_spectral:
            return m
        nodes, weights = _gauss_from_moments(m)
        return Spectral(nodes, weights, matvec=None, N=self.N or other.N)

    # ── READ (inverse transform: any spectral functional) ─────────────────────
    def trace(self, f: Func, with_err: bool = False):
        """Tr f(A) = N · E[f(λ)] = N · Σ w·f(node).

        f may be a CALLABLE (``s.trace(np.log)``) or a family NAME
        (``s.trace("log")`` — identical here; family names matter for
        `trace_certified`, where derivative signs must be theorems).

        ``with_err=True`` → (value, stderr): the standard error of the
        stochastic estimate, read from the scatter of the independent probes
        (free — no extra matvecs).  The estimate with its ±.
        For the PROVABLE k-truncation bracket see `trace_certified` (2.0:
        the old ``trace(certified=True)`` spelling is removed — one name
        per return shape).
        """
        f, fam = _resolve_f(f)
        if self.N is None:
            raise ValueError("Spectral.trace needs N (the operator dimension): pass "
                             "N to Spectral(...), or read the unit-mass expectation "
                             "np.sum(s.weights * f(s.nodes))")
        if fam in ("log", "sqrt") and self.nodes.size and float(self.nodes.min()) <= 0.0:
            warnings.warn(
                f"trace('{fam}'): the spectrum reaches <= 0 (min node "
                f"{float(self.nodes.min()):.3g}) — {fam} is not real there, the "
                "result will be NaN", RuntimeWarning, stacklevel=2)
        vals = self.weights * f(self.nodes)
        total = float(self.N) * float(np.sum(vals))
        if not with_err:
            return total
        if not self.probe_sizes or len(self.probe_sizes) < 2:
            raise ValueError("error bars need the probe structure from "
                             "Spectral.of with probes >= 2")
        p = len(self.probe_sizes)
        ests, i = [], 0
        for sz in self.probe_sizes:
            ests.append(float(self.N) * p * float(np.sum(vals[i:i + sz])))
            i += sz
        atom_part = float(self.N) * float(np.sum(vals[i:]))   # deflate atoms:
        ests = [e + atom_part for e in ests]                  # exact, zero scatter
        stderr = float(np.std(ests, ddof=1) / np.sqrt(p))
        return total, stderr

    def trace_certified(self, f: Func,
                        support: Optional[Tuple[float, Optional[float]]] = None
                        ) -> Tuple[float, float]:
        """(lo, hi) — the Gauss–Radau bracket (Golub–Meurant) of Tr f(A)'s
        K-TRUNCATION error: the fully-converged SLQ value of these same
        probes provably lies inside.

        f must be a family NAME ('log', 'inv', 'sqrt', 'exp') — derivative
        signs must be known for the bracket to be a theorem — plus
        ``support=(a, b)`` with the needed endpoint (a ≤ λ_min for
        log/inv/sqrt, b ≥ λ_max for exp; often known structurally, e.g. a
        jitter).  It does NOT certify the Monte-Carlo probe scatter — that
        is a separate error source, reported by ``trace(f, with_err=True)``;
        the two are stated apart by design.  For an unconditional
        certificate of a probe-free quantity, see `quadform`."""
        f, fam = _resolve_f(f)
        if fam is None:
            raise ValueError("trace_certified needs f as a family name "
                             f"({list(_FAMS)}), not a callable — derivative "
                             "signs must be known for the bracket to be a "
                             "theorem")
        if not self._tridiags:
            raise ValueError("certificates need the probe recurrences: "
                             "build this object with Spectral.of "
                             "(lanczos engine — KPM's recurrences describe "
                             "the smoothed measure, no theorems there)")
        los, his = zip(*(_bracket(al, be, fam, support)
                         for al, be in self._tridiags))
        n_at = getattr(self, "_n_atoms", 0)
        scale = getattr(self, "_slq_scale", 1.0)
        atom_part = (float(self.N) * float(np.sum(
            self.weights[-n_at:] * f(self.nodes[-n_at:]))) if n_at else 0.0)
        return (float(self.N) * scale * float(np.mean(los)) + atom_part,
                float(self.N) * scale * float(np.mean(his)) + atom_part)

    def moment(self, p: int, with_err: bool = False):
        """Tr(A^p).  ``with_err=True`` → (value, stderr), see `trace`."""
        return self.trace(lambda x: x ** p, with_err=with_err)

    def _probe_blocks(self):
        """(sizes, n_atoms) — the per-probe node-block structure, validated."""
        if not self.probe_sizes or len(self.probe_sizes) < 2:
            raise ValueError("error bars need the probe structure from "
                             "Spectral.of with probes >= 2")
        used = int(np.sum(self.probe_sizes))
        return list(self.probe_sizes), len(self.nodes) - used

    def density(self, xs: ArrayLike, eta: Optional[float] = 0.1, with_err: bool = False):
        """Density of states ρ(x), Lorentzian-broadened by `eta`.

        ``eta=None`` picks the width from the measure itself: 0.1 × its
        standard deviation (0.1 for a unit-variance spectrum such as the
        semicircle on [−2, 2]), so the read is scale covariant,
        ρ_{cA}(c·x) = ρ_A(x)/c for every c > 0.  The numeric default 0.1 is
        an absolute width (in the units of x), kept for compatibility.

        ``with_err=True`` → (rho, stderr): the per-x standard error from the
        independent-probe scatter (same epistemics as `trace`; deflate atoms
        are exact and contribute no scatter)."""
        if eta is None:
            eta = self._auto_eta()
        _positive("eta", eta)
        xs = np.atleast_1d(np.asarray(xs, float))
        ker = (self.weights[None, :] * (eta / np.pi)
               / ((xs[:, None] - self.nodes[None, :]) ** 2 + eta ** 2))
        rho = ker.sum(1)
        if not with_err:
            return rho
        sizes, _ = self._probe_blocks()
        p = len(sizes)
        ests, i = [], 0
        for sz in sizes:
            ests.append(p * ker[:, i:i + sz].sum(1))
            i += sz
        atom = ker[:, i:].sum(1)                              # exact, zero scatter
        ests = np.stack([e + atom for e in ests])
        return rho, np.std(ests, axis=0, ddof=1) / np.sqrt(p)

    def _auto_eta(self) -> float:
        """0.1 × the measure's standard deviation (then 0.1·max|node|, then 0.1)."""
        w = np.asarray(self.weights, float); x = np.asarray(self.nodes, float)
        tot = float(w.sum())
        if tot > 0.0 and len(x):
            mu = float(w @ x) / tot
            sd = float(np.sqrt(max(float(w @ (x - mu) ** 2) / tot, 0.0)))
            for cand in (sd, float(np.abs(x).max())):
                if np.isfinite(cand) and cand > 0.0:
                    return 0.1 * cand
        return 0.1

    def extreme(self, with_err: bool = False):
        """Extreme eigenvalues (Lanczos resolves these first / most reliably).

        Always an INNER estimate — Ritz values lie in the spectral hull, so
        deterministically lo ≥ λ_min and hi ≤ λ_max (Rayleigh–Ritz); the
        approach is from inside as k grows.

        ``with_err=True`` → ((lo, hi), (lo_err, hi_err)): the standard error
        of the per-probe extreme reads — a REPRODUCIBILITY bar (how much the
        read moves probe to probe), not a certified enclosure."""
        lo, hi = float(self.nodes.min()), float(self.nodes.max())
        if not with_err:
            return lo, hi
        sizes, _ = self._probe_blocks()
        p = len(sizes)
        atoms = self.nodes[int(np.sum(sizes)):]
        mins, maxs, i = [], [], 0
        for sz in sizes:
            blk = self.nodes[i:i + sz]
            cand = np.concatenate([blk, atoms]) if len(atoms) else blk
            mins.append(float(cand.min())); maxs.append(float(cand.max()))
            i += sz
        return (lo, hi), (float(np.std(mins, ddof=1) / np.sqrt(p)),
                          float(np.std(maxs, ddof=1) / np.sqrt(p)))

    # ── TRANSFORMS (the lifted coordinates, read off the measure) ─────────────
    def cauchy(self, z, with_err: bool = False):
        """Stieltjes/Cauchy transform G(z) = Σ w_i/(z − λ_i); z scalar or array.
        ``with_err=True`` → (value, stderr) from the per-probe scatter (the
        transform recomputed on each probe's measure, as in `cumulants`)."""
        from .lift import cauchy
        if with_err:
            return self._with_err(lambda t, x: cauchy(t, x), z)
        return cauchy(self, z)

    def r(self, w, with_err: bool = False):
        """R-transform R(w) = G⁻¹(w) − 1/w — linearizes ⊞: R_{A⊞B} = R_A + R_B
        (the Cole–Hopf of free probability).  Scalar or array w > 0.
        ``with_err=True`` → (value, stderr), per-probe scatter."""
        from .lift import r_transform
        if with_err:
            return self._with_err(lambda t, x: r_transform(t, x), w)
        return r_transform(self, w)

    def s(self, w, with_err: bool = False):
        """S-transform — linearizes ⊠: S_{A⊠B} = S_A · S_B (positive spectrum).
        Scalar or array w > 0.  (`s.s(w)` reads oddly on a variable named `s` —
        `s_transform` is the same method under its full name.)
        ``with_err=True`` → (value, stderr), per-probe scatter."""
        from .lift import s_transform
        if with_err:
            return self._with_err(lambda t, x: s_transform(t, x), w)
        return s_transform(self, w)

    r_transform = r          # full-name aliases (same methods; pick what reads
    s_transform = s          # better at the call site)

    def cumulants(self, order: int = 6, with_err: bool = False):
        """Free cumulants κ_1..κ_order — the canonical coordinates in which
        composition is ADDITION (κ_n(A⊞B) = κ_n(A) + κ_n(B)).

        ``with_err=True`` → (kappa, stderr): per-cumulant standard error from
        the independent-probe scatter (each probe's moments → its cumulants;
        the nonlinearity is propagated by recomputation, not linearization)."""
        from .free import free_cumulants
        m = [self.moment(p) / self.N for p in range(1, order + 1)]
        kappa = free_cumulants(m)
        if not with_err:
            return kappa
        sizes, _ = self._probe_blocks()
        sizes = np.asarray(sizes, int); p = len(sizes); S = int(sizes.sum())
        V = self.weights[:, None] * self.nodes[:, None] ** np.arange(1, order + 1)   # (n, order), once
        blk = np.add.reduceat(V[:S], np.concatenate([[0], np.cumsum(sizes)[:-1]]), axis=0) * p
        per_probe = [free_cumulants(list(row)) for row in blk + V[S:].sum(axis=0)]
        return kappa, np.std(np.stack(per_probe), axis=0, ddof=1) / np.sqrt(p)

    # ── FLOW / DISORDER (the resolvent fixed point, vectorized) ───────────────
    def flow(self, t, xs, eta: float = 1e-3, g0=None):
        """Density of μ_t = μ_0 ⊞ semicircle(variance t) — the free heat flow,
        equivalently the disorder average of A + √t·GOE.  Closed form via the
        Pastur fixed point; a shock = a spectral edge / band merger.
        t is a variance (t >= 0) and eta > 0."""
        if not float(t) >= 0.0:
            raise ValueError(f"t (semicircle variance) must be >= 0; got {t!r}")
        _positive("eta", eta)
        from .flow import burgers_density
        return burgers_density(self, t, xs, eta=eta, g0=g0)

    def shock_time(self, **kw):
        """The band-merger / shock time t_c of the free heat flow (None if the
        gap never fills before t_max)."""
        from .flow import shock_time
        return shock_time(self, **kw)

    def zoom(self, a: float, b: float, k: int = 48, probes: int = 8,
             degree: int = 200, seed: int = 0) -> "Spectral":
        """The spectral measure INSIDE the window [a, b] — interior eigenvalues
        at full resolution, matrix-free (needs the carried matvec).

        Chebyshev spectrum slicing: probes are filtered by a Jackson-damped
        polynomial approximation p(A) of the window indicator (`degree`
        matvecs per probe, applied by the bare three-term recurrence — no
        inner Lanczos), then the standard Lanczos harvest runs from the
        filtered probes, so its k-resolution is spent INSIDE the window
        instead of on the global extremes.

        Returns a `Spectral` whose weights carry the window measure, normalized
        by the filter's exactly-known in-window p² gain — so
        ``N * z.weights[(a<=z.nodes)&(z.nodes<=b)].sum()`` estimates the
        EIGENVALUE COUNT in the window.  Polish individual nodes with
        `solve.rayleigh_polish` for machine precision.

        Note: the filter has a transition band of width
        ~(λmax−λmin)·π/degree around each edge — eigenvalues there enter with
        partial weight; raise `degree` to sharpen.
        """
        if self.matvec is None:
            raise ValueError("zoom needs the carried matvec")
        _count("k", k)
        _count("probes", probes)
        _count("degree", degree)
        if not (a < b):
            raise ValueError(f"zoom window needs a < b (got a={a}, b={b})")
        lo, hi = self.extreme()
        pad = 0.05 * (hi - lo) + (1e-12 * max(abs(lo), abs(hi)) or 1e-12)
        lo, hi = lo - pad, hi + pad
        c, w_half = 0.5 * (hi + lo), 0.5 * (hi - lo)
        # Chebyshev coefficients of the indicator of [a, b], Jackson-damped
        # (exact: c_j = (2/πj)(sin jθ_hi − sin jθ_lo), c_0 = (θ_hi − θ_lo)/π — no quadrature error at the jumps)
        th = np.linspace(0.0, np.pi, 4096)
        x = np.cos(th)
        ind = ((c + w_half * x >= a) & (c + w_half * x <= b)).astype(float)
        j = np.arange(degree + 1)
        t_hi = np.arccos(np.clip((a - c) / w_half, -1.0, 1.0))
        t_lo = np.arccos(np.clip((b - c) / w_half, -1.0, 1.0))
        jj_ = np.maximum(j, 1)
        coef = np.where(j == 0, (t_hi - t_lo) / np.pi,
                        2.0 / (np.pi * jj_) * (np.sin(jj_ * t_hi) - np.sin(jj_ * t_lo)))
        g = ((degree - j + 1) * np.cos(np.pi * j / (degree + 1))
             + np.sin(np.pi * j / (degree + 1)) / np.tan(np.pi / (degree + 1)))
        coef *= g / (degree + 1)                                  # Jackson kernel
        p_grid = np.polynomial.chebyshev.chebval(x, coef)         # the filter, exactly
        in_win = ind > 0
        if not in_win.any():
            raise ValueError("zoom window contains no spectrum")
        gain = float(np.mean(p_grid[in_win] ** 2))                # in-window p² mass

        Amv = self.matvec
        fresh = []
        _, xp, ref = _probe_operator(Amv, self.N, fp=fresh)       # device operator → device filter
        fp = getattr(self, "_fp", None)
        if fp is not None and _fingerprint_moved(Amv, fp, fresh[-1] if fresh else None):
            raise ValueError(_MUTATED)                            # in-place change since of()
        put = (lambda a: a) if xp is None else (lambda a: xp.asarray(a, like=ref))
        tilde = lambda v: (Amv(v) - c * v) / w_half               # map to [-1, 1]
        rng = np.random.default_rng(seed)
        nodes, weights, sizes = [], [], []
        for _ in range(probes):
            v = rng.standard_normal(self.N)
            vv = float(v @ v); v = put(v)
            t0, t1 = v, tilde(v)
            wf = coef[0] * t0 + coef[1] * t1
            for jj in range(2, degree + 1):                       # T_{j+1} = 2ÃT_j − T_{j−1}
                t0, t1 = t1, 2.0 * tilde(t1) - t0
                wf = wf + coef[jj] * t1
            mass = float(wf @ wf) / vv                            # ≈ ∫p² dμ
            al, be = _lanczos(Amv, wf, k)
            kk = len(al)
            theta, S = _eigh_tridiag(al, be[:kk - 1])
            nodes.append(theta)
            weights.append(S[0, :] ** 2 * (mass / gain) / probes)
            sizes.append(len(theta))
        out = Spectral(np.concatenate(nodes), np.concatenate(weights),
                       self.matvec, self.N, probe_sizes=sizes)
        out._fp = getattr(self, "_fp", None)
        # the filtered/reweighted window measure is NOT a unit-mass trace
        # measure, so its (α, β) would make trace_certified emit a meaningless
        # degenerate bracket (scale=1, n_atoms=0) — withhold them.
        out._tridiags = None
        return out

    # ── CLOSURE (whole spectrum from a few numbers) ────────────────────────────
    def levels(self, N: Optional[int] = None):
        """All N eigenvalues from FOUR numbers — support + first two moments —
        via the maximum-entropy Beta closure (smooth/local operators).  O(N),
        two factors of N below dense diagonalization."""
        from .beta import beta_from
        return beta_from(self, N)

    # ── COST dial (the harvestable structure) ─────────────────────────────────
    def condition(self, polish: bool = False) -> float:
        """Condition number κ = λ_max/λ_min for a POSITIVE-definite operator.

        Read from `extreme()` — so it is a LOWER BOUND on the true κ, and the
        gap can be large: when λ_min hides in a dense near-singular tail the
        Ritz value lands far above the true edge (a 1e9-conditioned Wishart
        reads as ~1e3), and NO local refinement can recover an edge Lanczos
        never saw.  Trustworthy for well-separated edges.  ``polish=True``
        (needs the carried matvec) refines both Ritz edges to true nearby
        eigenvalues via `solve.rayleigh_polish` — exact for an isolated small
        edge, still a lower bound for a tail.  Returns inf if the spectrum
        touches 0.
        """
        lo, hi = self.extreme()
        if polish:
            if self.matvec is None:
                raise ValueError("condition(polish=True) needs the carried matvec")
            from .solve import rayleigh_polish
            hi = max(hi, rayleigh_polish(self.matvec, hi, N=self.N))
            lo_p = rayleigh_polish(self.matvec, lo, N=self.N)
            if 0.0 < lo_p:
                lo = min(lo, lo_p)
        return float(hi / lo) if lo > 0 else float("inf")

    def effective_rank(self, with_err: bool = False):
        """Φ₁ = Tr(A)² / Tr(A²) — participation ratio / effective number of modes,
        for POSITIVE-SEMIDEFINITE operators (covariance, kernel, Hessian).  Low Φ₁
        ⇒ structured/cheap; high ⇒ near the genuine frontier.  (Computed from the
        trace moments, which SLQ estimates robustly.)

        ``with_err=True`` → (value, stderr): Φ₁ is a STOCHASTIC estimate like
        any trace read — the bar is the scatter of per-probe Φ₁ values."""
        m1, m2 = self.moment(1), self.moment(2)
        val = float(m1 * m1 / m2) if m2 > 0 else 1.0
        if not with_err:
            return val
        if not self.probe_sizes or len(self.probe_sizes) < 2:
            raise ValueError("error bars need the probe structure from "
                             "Spectral.of with probes >= 2")
        p = len(self.probe_sizes)
        used = int(np.sum(self.probe_sizes))             # deflate atoms (if any)
        nd_at, wt_at = self.nodes[used:], self.weights[used:]   # live past the probes
        m1_atom = float(self.N) * float(np.sum(wt_at * nd_at))  # exact, zero scatter —
        m2_atom = float(self.N) * float(np.sum(wt_at * nd_at ** 2))  # added to every probe
        ests, i = [], 0
        for sz in self.probe_sizes:
            nd, wt = self.nodes[i:i + sz], self.weights[i:i + sz] * p
            mm1 = float(self.N) * float(np.sum(wt * nd)) + m1_atom
            mm2 = float(self.N) * float(np.sum(wt * nd ** 2)) + m2_atom
            ests.append(mm1 * mm1 / mm2 if mm2 > 0 else 1.0)
            i += sz
        return val, float(np.std(ests, ddof=1) / np.sqrt(p))

    # ── internals ─────────────────────────────────────────────────────────────
    def _require_matvec(self, other):
        if self.matvec is None or other.matvec is None or self.N != other.N:
            raise ValueError("composition needs both operands' matvecs on the same R^N")

    def __repr__(self) -> str:
        if self.nodes.size == 0:
            return f"Spectral(N={self.N}, empty)"
        lo, hi = self.extreme()
        caps = ",".join(self.capabilities) or "measure-only"
        if self.N is None:
            return (f"Spectral(N=None, support=[{lo:.3g}, {hi:.3g}], "
                    f"nodes={self.nodes.size}, caps={caps})")
        return (f"Spectral(N={self.N}, support=[{lo:.3g}, {hi:.3g}], "
                f"eff_rank={self.effective_rank():.1f}, caps={caps})")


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
    raise ValueError("moments do not determine a positive measure")


# ── APPLY (matrix function on a vector — the universal solve/evolve engine) ───
def apply(matvec: Operator, f: Func, v: ArrayLike, k: int = 48,
          hermitian: bool = True) -> ArrayLike:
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
    device and the result is returned there (float32 caveat: see `Spectral.of`).
    `matvec` may be a callable, LinearOperator, sparse matrix, or ndarray.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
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
        raise ValueError("probe/seed vector is (near) zero")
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
        raise ValueError("probe/seed vector is (near) zero")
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


def grad_trace(matvec: Operator, dmatvecs: Any,
               fprime: Callable[[np.ndarray], np.ndarray],
               N: Optional[int] = None, k: int = 48, probes: int = 16,
               seed: int = 0, with_err: bool = False):
    """∂/∂θ_j Tr f(A(θ)) — DIFFERENTIABLE spectral reads, matrix-free.

    For a smooth parametric symmetric family A(θ), the exact identity
        d/dθ_j Tr f(A) = Tr( f'(A) · ∂A/∂θ_j )
    is estimated by Hutchinson probes shared across ALL parameters: per probe
    z, ONE Krylov chain u = f'(A)z (`apply`), then every component is the
    cheap inner product u·(∂A/∂θ_j z).  Cost: probes × (one apply + one
    matvec per parameter).

    matvec    : A(θ) at the current θ (callable / LinearOperator / sparse /
                dense — the usual four).
    dmatvecs  : ∂A/∂θ_j as ONE operator or a LIST of them (same four forms).
    fprime    : the DERIVATIVE f' as a callable on eigenvalues — you state
                what you differentiate (e.g. f=log → fprime=lambda x: 1/x:
                the log-det gradient; f=x² → 2x: a sharpness regularizer).
    with_err=True → (grad, stderr) per component, the probe scatter.

    This is the socket that makes spectral REGULARIZERS trainable: penalize
    log-det / sharpness / effective rank during optimization by feeding this
    gradient to the optimizer (wrap in torch.autograd.Function for autograd;
    the estimator itself is framework-agnostic).

    Note: stochastic like any trace read — the SAME probes are reused
    across parameters, so component errors are correlated (a common scale,
    harmless for descent directions); raise `probes` to tighten.
    """
    _count("k", k)
    _count("probes", probes)
    matvec, N = _as_operator(matvec, N)
    single = callable(dmatvecs) or hasattr(dmatvecs, "shape")
    dms = [dmatvecs] if single else list(dmatvecs)
    dms = [_as_operator(d, N)[0] for d in dms]
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((probes, N)).T           # same draws as a per-probe loop
    _, xp, ref = _probe_operator(matvec, N)
    if xp is not None:                               # device operator: probes moved once
        Z = xp.asarray(Z, like=ref)
    U = apply(matvec, fprime, Z, k=k) if probes > 1 else \
        apply(matvec, fprime, Z[:, 0], k=k)[:, None]  # ONE block Krylov chain
    ests = np.empty((probes, len(dms)))
    for j, dm in enumerate(dms):
        if xp is not None:
            ests[:, j] = (_cdots(U, dm(Z)).real if probes > 1 and _supports_block_xp(dm, N, xp, ref)
                          else [_rvdot(U[:, r], dm(Z[:, r])) for r in range(probes)])
        elif probes > 1 and _supports_block(dm, N):
            ests[:, j] = np.einsum('np,np->p', U, np.asarray(dm(Z)))
        else:
            for r in range(probes):
                ests[r, j] = float(U[:, r] @ np.asarray(dm(Z[:, r])))
    g = ests.mean(axis=0)
    if with_err:
        se = ests.std(axis=0, ddof=1) / np.sqrt(probes)
        return (float(g[0]), float(se[0])) if single else (g, se)
    return float(g[0]) if single else g


# ── LOCAL response (probe the operator from a CHOSEN vector, not random) ──────
def local_spectrum(matvec: Operator, v: ArrayLike, k: int = 48
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """The local spectral measure seen from vector v:  μ_v = Σ_i |⟨v|ψ_i⟩|² δ(λ_i).

    One Lanczos from v → Ritz nodes + first-component² weights.  This is the
    vector-resolved response; with v = e_i it is the LOCAL density of states
    (LDOS) at site i.  ``Spectral.of`` averages this over random v (→ the trace);
    here you choose v.  Returns (nodes, weights), weights summing to ‖v‖²-norm 1.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if hasattr(matvec, "shape"):        # LinearOperator / sparse / ndarray
        matvec, _ = _as_operator(matvec)
    al, be, _ = _lanczos_at(matvec, v, k)
    kk = len(al)
    theta, S = _eigh_tridiag(al, be[:kk - 1])
    return theta, S[0, :] ** 2


def local_density(matvec: Operator, v: ArrayLike, xs: ArrayLike, k: int = 48,
                  eta: float = 0.1, typical: bool = False) -> np.ndarray:
    """LDOS / vector-resolved density  ρ_v(x) = Σ_i |⟨v|ψ_i⟩|² · L_η(x − λ_i),
    a Lorentzian-smoothed local_spectrum (matrix-free, one Lanczos from v).

    v may be a BLOCK (N, S) of probe vectors (e.g. sites: ``np.eye(N)[:, sites]``):
    the S local densities are harvested together (one block Lanczos when the
    operator is real symmetric and block-capable) and AVERAGED — the arithmetic
    mean by default; ``typical=True`` → the GEOMETRIC mean
        ρ_typ(x) = exp( mean_s ln ρ_s(x) ),
    the typical LDOS, Anderson localization's order parameter: it tracks the
    mean in an extended phase and collapses where states localize (the
    ratio ∫ρ_typ/∫ρ_mean is the dial).  Note: η sets a floor — ρ_typ cannot
    fall below the Lorentzian tails, so resolve the localized phase with η
    below the local level spacing (and k large enough to resolve it).
    """
    _positive("eta", eta)
    _count("k", k)
    xs = np.asarray(xs, float)
    lor = lambda th, w: (w[None, :] * (eta / np.pi)
                         / ((xs[:, None] - th[None, :]) ** 2 + eta ** 2)).sum(1)
    xv = _xp(v)
    V = v if xv is not None else np.asarray(v)
    if len(V.shape) == 1:
        if typical:
            raise ValueError("typical=True needs a block of probe vectors (N, S)")
        return lor(*local_spectrum(matvec, V, k))
    if len(V.shape) != 2 or V.shape[1] < 1:
        raise ValueError("v must be a vector (N,) or a block (N, S)")
    if hasattr(matvec, "shape"):
        matvec, _ = _as_operator(matvec)
    N, S = V.shape
    if np.any((xv.colnorms(V) if xv is not None else np.linalg.norm(V, axis=0)) < 1e-15):
        raise ValueError("probe/seed vector is (near) zero")
    is_c, xp, ref = _probe_operator(matvec, N)
    xp = xv or xp
    if xp is not None:                                       # device block → device recurrence
        Vd = V if xv is not None else xp.asarray(V, like=ref)
        if S > 1 and not is_c and not xp.iscomplex(Vd) and _supports_block_xp(matvec, N, xp, Vd):
            rules = _gauss_rules(_finite_tridiags(_lanczos_block_xp(matvec, Vd, k, xp)))
        else:
            rules = [local_spectrum(matvec, Vd[:, s], k) for s in range(S)]
    elif (S > 1 and not np.iscomplexobj(V) and not is_c
            and _supports_block(matvec, N)):
        rules = _gauss_rules(_finite_tridiags(_lanczos_block(matvec, np.asarray(V, float), k)))
    else:
        rules = [local_spectrum(matvec, V[:, s], k) for s in range(S)]
    rho = np.array([lor(th, w) for th, w in rules])          # (S, len(xs))
    if typical:
        return np.exp(np.mean(np.log(np.maximum(rho, 1e-300)), axis=0))
    return rho.mean(axis=0)


def from_measure(nodes: ArrayLike, weights: ArrayLike, k: Optional[int] = None,
                 ref_measure: Optional[Tuple[ArrayLike, ArrayLike]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """The INVERSE response transform: a spectral measure (nodes, weights) → the
    Jacobi (tridiagonal) operator whose e₀-measure it is, as (α, β) — diagonal and
    POSITIVE off-diagonal.

    Run Lanczos on diag(nodes) from the start vector √weights — the exact
    inverse of the e₀-MEASURE read (the Stieltjes / Gauss-quadrature
    construction: `from_measure(*local_spectrum(J, e0))` recovers (α, β)).
    `Spectral.of`'s random-probe average recovers the NODES of J but pushes
    weights toward 1/N — it is not the inverse for non-uniform weights;
    `local_spectrum` is.  Recovers a
    well-conditioned / smooth operator to ~machine precision; the long recurrence
    is genuinely ill-conditioned when the weights span many orders of magnitude
    (sharp operators) — the inverse spectral problem's intrinsic difficulty.

    ``ref_measure=(nodes0, weights0)`` — a TRUNCATED measure: (nodes, weights)
    are only the lowest M atoms of the operator, and ref is the full measure
    of a known reference operator H₀ (e.g. the free Laplacian of a
    Sturm–Liouville / Jacobi problem H = H₀ + diag(q)).  The tail is
    completed from the reference, shifted by the Weyl mean
    B̂ = mean(λ[n] − λ₀[n]) over the upper half of the observed window, with
    the reference tail weights rescaled to the missing mass 1 − Σw.  Without
    it the recursion breaks down after M steps (rank M); an unshifted tail
    leaves an O(B) step at mode M.
    Note: the completion assumes the high modes differ from H₀ by a
    constant shift (the leading Weyl correction) — exact for the mean of q,
    blind to its higher Fourier content beyond the observed window.
    """
    lam = np.asarray(nodes, float); w = np.asarray(weights, float)
    if ref_measure is not None:
        o = np.argsort(lam); lam, w = lam[o], w[o]
        l0 = np.asarray(ref_measure[0], float); w0 = np.asarray(ref_measure[1], float)
        o0 = np.argsort(l0); l0, w0 = l0[o0], w0[o0]
        M = len(lam)
        if len(l0) <= M:
            raise ValueError(f"ref_measure needs more atoms ({len(l0)}) than the "
                             f"observed prefix ({M}) to complete a tail")
        B = float(np.mean(lam[M // 2:] - l0[M // 2:M]))
        tail = w0[M:].sum()
        scale = max(1e-8, 1.0 - float(w.sum())) / tail if tail > 0 else 0.0
        lam = np.concatenate([lam, l0[M:] + B])
        w = np.concatenate([w, w0[M:] * scale])
    return _lanczos(lambda x: lam * x, np.sqrt(np.clip(w, 0.0, None)), k or len(lam))


def synthesize(nodes: ArrayLike, weights: ArrayLike, k: Optional[int] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
    """CONSTRUCT an operator with the prescribed spectral measure — the
    discoverable verb (1.4+) for `from_measure` (the same function; both
    names stay, `from_measure` remains the precise synonym)."""
    return from_measure(nodes, weights, k=k)


def from_eigenbasis(eigenvalues: ArrayLike, eigenvectors: ArrayLike
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct a Jacobi (tridiagonal) operator's band from its FULL
    eigendecomposition A = V·diag(λ)·Vᵀ — EXACT (machine precision) for ANY
    operator, sharp or smooth, because it reads the tridiagonal entries of VΛVᵀ
    directly:

        diag_j = Σ_i λ_i v_i[j]² ,    off_j = Σ_i λ_i v_i[j] v_i[j+1].

    Unlike `from_measure` (ONE boundary probe — compressed, but ill-conditioned
    for sharp operators because far-from-boundary modes are invisible), this uses
    the FULL eigenbasis (every eigenvector component), so it is well-conditioned
    everywhere — at the cost of needing the whole spectral data, not just the
    boundary measure.  Returns (diag, off-diagonal).
    """
    lam = np.asarray(eigenvalues, float); V = np.asarray(eigenvectors, float)
    return (V * V) @ lam, (V[:-1, :] * V[1:, :]) @ lam
