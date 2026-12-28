"""Public 6.0 entry points of the algebra subsystem that are new in 6.0."""
from __future__ import annotations

import math

import numpy as np

from .._core._backend import _host, _put, _xp, _iscomplex, _dtype_of, _astype, namespace
from .._core._cgs2 import cgs2
from .._core._freivalds import (FREIVALDS_K, FREIVALDS_SEED, FreivaldsCertificate, unit_roundoff, freivalds,
                                freivalds_identity, _certify_polar_device, _witness_checks)
from .._core._shrink import _mp_fit, _mp_median, shrink_weights
from .._core.errors import (InvalidArgument, NonFiniteInput, OperatorAccessError, ShapeError,
                            UnsupportedType)
from ._records import JointDiagResult, PolarResult, ProcrustesResult, StreamingSVDResult
from ._solve_v5 import (_all_finite, _float_dtype, _gd_weights, _joint_diag_run, _mH, _ns, _orth_correct,
                        _real_dt, _reshape, _stack_ops, polar as _polar_v5)

__all__ = ["polar", "joint_diag", "hermitian_dilation", "procrustes", "subspace_angles", "orthogonal_projector",
           "streaming_svd"]


# ───────────────────────────────────────────────────────────────── helpers
def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _is_real_scalar(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _as_matrix_stack(X, name):
    """X as a floating array (..., m, n) of its own namespace; refuses callables,
    vectors, non-numeric data and non-finite entries."""
    if (callable(X) and not hasattr(X, "shape")) or (hasattr(X, "matvec") and not hasattr(X, "__array__")):
        raise OperatorAccessError(f"{name} needs an explicit array (..., m, n), not a callable or "
                                  "matrix-free operator")
    X = X if _xp(X) is not None else np.asarray(X)
    dt = _dtype_of(X)
    if dt == object or not (np.issubdtype(dt, np.number) or dt == np.bool_):
        raise UnsupportedType(f"{name} needs a numeric array, got dtype {dt}")
    if X.ndim < 2:
        raise ShapeError(f"{name} needs a matrix (..., m, n), got shape {tuple(X.shape)}")
    if 0 in tuple(X.shape):
        raise ShapeError(f"{name} needs a non-empty array, got shape {tuple(X.shape)}")
    X = _float_dtype(X)
    if not _all_finite(X):
        raise NonFiniteInput(f"{name}: the input contains non-finite entries")
    return X


def _svd(X):
    """Compact SVD in X's namespace (batched)."""
    return _ns(X).linalg.svd(X, full_matrices=False)


def _rev(x, axis):
    """x reversed along `axis` (numpy view / device flip)."""
    if _xp(x) is None:
        idx = [slice(None)] * x.ndim
        idx[axis] = slice(None, None, -1)
        return x[tuple(idx)]
    return _ns(x).flip(x, (axis,))


def _host64(x):
    return np.asarray(_host(x)).astype(np.float64)


def _cat1(parts):
    mod = _ns(parts[0])
    return (mod.concatenate if _xp(parts[0]) is None else getattr(mod, "cat", None) or mod.concat)(parts, 1)


def _merge_certificates(certs, k=FREIVALDS_K, seed=FREIVALDS_SEED):
    """One verdict for a batch: accept iff every member accepts; worst ratio per check."""
    ratios = {}
    for c in certs:
        for key, v in c.ratios.items():
            ratios[key] = max(ratios.get(key, 0.0), float(v))
    scope = certs[0].scope if certs else "polar_factorization_identity_psd_and_partial_isometry"
    return FreivaldsCertificate(accept=all(c.accept for c in certs), ratios=ratios, k=int(k), seed=int(seed),
                                scope=scope)


# ───────────────────────────────────────────────────────────────── polar
_DENOISE = ("optshrink", "gavish_donoho", "bulk_filter")
_SOLVERS = ("auto", "svd", "randomized", "polynomial")
# the admissible (estimator → algorithm) cells; the first entry is what 'auto' picks
_CELLS = {"none": ("svd",), "gavish_donoho": ("svd",), "bulk_filter": ("polynomial",),
          "optshrink": ("svd", "randomized")}


def _gd_weight_condition(sh, m, n):
    """Relative sensitivity κ_i of the Gavish–Donoho weights to the singular values,
    per unit of u·s₁: |Δw_i|/w_i ≤ κ_i·u·s₁ when every singular value moves by
    at most u·s₁·max(1, s₁/s_j) (a compact SVD, or the Gram eigendecomposition the
    5.x kernel uses for κ ≤ ε^(−1/4), whose s_j carry u·s₁²/s_j).

    w = √q/y², q = (y² − β − 1)² − 4β, y = s/(s_med/√μ_β): the relative
    derivative is y·w′/w = 2y²(y² − β − 1)/q − 2, and Δy/y ≤ Δs_i/s_i +
    Δs_med/s_med (the median is 1-Lipschitz).  q → 0 at the bulk edge: a
    weight just above it is genuinely ill-determined.  0 for a dropped mode."""
    N, d = max(m, n), min(m, n)
    beta = d / N
    s1 = sh[:, :1]
    med = np.median(sh, axis=-1, keepdims=True)
    unit = med / math.sqrt(_mp_median(beta))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        y = sh / np.where(unit > 0, unit, 1.0)
        q = (y * y - beta - 1.0) ** 2 - 4.0 * beta
        ky = np.abs(2.0 * y * y * (y * y - beta - 1.0) / q - 2.0)
        gs, gm = s1 / sh, s1 / med
        rel = gs * np.maximum(1.0, gs) + gm * np.maximum(1.0, gm)
        kappa = np.where((unit > 0) & (y > 1.0 + math.sqrt(beta)) & (q > 0), ky * rel, 0.0)
    return np.where(np.isfinite(kappa), kappa, 1e300)


def _certify_polar(X, factor, V, s, weights=None, *, k=FREIVALDS_K, seed=FREIVALDS_SEED,
                   weight_condition=None, s_host=None):
    """Freivalds certificate of one polar factorisation with eigen-witness (V, s).

    X̂ = X V diag(w) Vᴴ is the data the factor describes (X itself when every
    weight is one and the witness spans the row space); the checks are
    s ≥ −τ, VᴴV = I and X̂(V r) = Û(V(s ∘ r)) on k Gaussian probes.

    For non-NumPy device / Array-API tensors, all matrix-probe products run on
    X's device and only O(k) scalar column norms move to the host.
    """
    if _xp(X) is not None:
        return _certify_polar_device(
            X, factor, V, s_host if s_host is not None else s,
            weights=weights, weight_condition=weight_condition, k=k, seed=seed, slack=1.0,
        )
    X, factor, V, s = (np.asarray(_host(a)) for a in (X, factor, V, s))
    if weights is not None:
        w = np.asarray(_host(weights), dtype=np.float64)
        if not (np.all(w == 1.0) and V.shape[1] == min(X.shape)):
            wx = w.astype(X.real.dtype)
            VH, aX, aV, aw = V.conj().T, np.abs(X), np.abs(V), np.abs(wx)
            aVH = aV.T
            m, n, r = X.shape[0], V.shape[0], V.shape[1]
            s_eff = np.abs(np.asarray(s).real.astype(float))
            w_bnd = aw.astype(np.float64)
            if weight_condition is not None:
                wc = np.asarray(weight_condition, dtype=np.float64)
                s_eff = s_eff * (1.0 + wc)
                w_bnd = w_bnd * (1.0 + wc)
            return _witness_checks(lambda y: X @ (V @ (wx[:, None] * (VH @ y))) if y.ndim == 2 else X @ (V @ (wx * (VH @ y))),
                                   lambda ay: aX @ (aV @ (aw[:, None] * (aVH @ ay))) if ay.ndim == 2 else aX @ (aV @ (aw * (aVH @ ay))),
                                   m, m + 2 * n + r, factor, V, s, unit_roundoff(X, factor, V),
                                   k=k, seed=seed, slack=1.0, s_bound=s_eff, w_factor=wx, w_bound=w_bnd)
    return freivalds(X, factor, V, s, k=k, seed=seed)


def _polar_args(denoise, solver, rank, power_iterations, rtol):
    if isinstance(denoise, np.bool_):
        denoise = bool(denoise)
    if denoise is False:
        est = "none"
    elif isinstance(denoise, str) and denoise in _DENOISE:
        est = denoise
    else:
        hint = " (the 5.x spelling denoise=True is 'gavish_donoho')" if denoise is True else ""
        raise InvalidArgument(f"denoise must be one of {(False,) + _DENOISE}, got {denoise!r}{hint}")
    if not isinstance(solver, str) or solver not in _SOLVERS:
        raise InvalidArgument(f"solver must be one of {_SOLVERS}, got {solver!r}")
    alg = _CELLS[est][0] if solver == "auto" else solver
    if alg not in _CELLS[est]:
        raise InvalidArgument(f"solver={solver!r} does not apply to denoise={denoise!r}; "
                              f"admissible: {_CELLS[est]}")
    if rank is not None:
        if not _is_int(rank) or rank < 1:
            raise InvalidArgument(f"rank must be an integer >= 1 or None, got {rank!r}")
        if alg != "randomized":
            raise InvalidArgument("rank applies to solver='randomized' only")
    if not _is_int(power_iterations) or power_iterations < 0:
        raise InvalidArgument(f"power_iterations must be an integer >= 0, got {power_iterations!r}")
    if power_iterations != 1 and alg != "randomized":
        raise InvalidArgument("power_iterations applies to solver='randomized' only")
    if rtol is not None:
        if not _is_real_scalar(rtol) or not (0.0 <= float(rtol) < np.inf):
            raise InvalidArgument(f"rtol must be a finite float >= 0 or None, got {rtol!r}")
        if est not in ("none", "gavish_donoho"):
            raise InvalidArgument("rtol applies to denoise in {False, 'gavish_donoho'} only")
    return est, alg


def _orthonormal_columns(Y, eps, Q0=None):
    """Orthonormal basis of span(Y) (extending the orthonormal columns Q0) by
    column-wise two-pass Gram–Schmidt; a column whose remainder is at most 64·ε
    of its norm is dependent and dropped."""
    mod = _ns(Y)
    Q = Y[:, :0] if Q0 is None else Q0
    for j in range(Y.shape[1]):
        y = Y[:, j]
        r, _ = cgs2(Q, y)
        nr, ny = float(mod.linalg.norm(r)), float(mod.linalg.norm(y))
        if not (nr > 64.0 * eps * ny and nr > 0.0):
            continue
        Q = _cat1([Q, (r / nr)[:, None]])
    return Q


def _noise_from_sketch(sig, fro2, m, n):
    """Noise level and spike count from the leading singular values of a sketch and
    the Frobenius energy of the whole matrix: the bulk energy
    ‖X‖_F² − Σ_{i<k} s_i² is σ²(m − k)(n − k), the edge σ(√m + √n), and k
    the count above it (fixed point, a few passes)."""
    k = 0
    sigma = 0.0
    for _ in range(16):
        k = min(k, len(sig), min(m, n) - 1)
        rest = max(fro2 - float(np.sum(sig[:k] ** 2)), 0.0)
        sigma = math.sqrt(rest / max((m - k) * (n - k), 1))
        k_new = int(np.sum(sig > sigma * (math.sqrt(m) + math.sqrt(n))))
        if k_new == k:
            break
        k = k_new
    return sigma, k


def _sketch(X, ell, q, seed, eps, Om=None):
    """Randomized range finder with q power iterations (CGS2 re-orthonormalised):
    returns (Q, Ub, sig, Vh) with Q Qᴴ X = Q Ub diag(sig) Vh."""
    mod = _ns(X)
    m, n = X.shape
    if Om is None:
        rng = np.random.default_rng(seed)
        Om = rng.standard_normal((n, ell))
        if _iscomplex(X):
            Om = Om + 1j * rng.standard_normal((n, ell))
        Om = _astype(_put(Om, X), _dtype_of(X), copy=False) if _xp(X) is not None else Om.astype(X.dtype)
    Q = _orthonormal_columns(X @ Om, eps)
    for _ in range(int(q)):
        Z = _orthonormal_columns(_mH(X) @ Q, eps)
        Q = _orthonormal_columns(X @ Z, eps)
    Ub, sig, Vh = mod.linalg.svd(_mH(Q) @ X, full_matrices=False)
    return Q, Ub, sig, Vh


def _polar_randomized(Xb, rank, q, eps):
    """Randomized OptShrink polar of each batch member (per-slice effective rank, padded cleanly)."""
    B, m, n = Xb.shape
    d = min(m, n)
    mod = _ns(Xb)
    rdt = _real_dt(Xb)
    dt = _dtype_of(Xb)
    is_cplx = _iscomplex(Xb)
    fro2 = [float(_host64(mod.sum(mod.abs(Xb[b, ...]) ** 2))) for b in range(B)]
    ell0 = min(d, rank + 10) if rank is not None else min(d, 32)
    om_cache = {}

    def _get_om(ell_cur):
        om = om_cache.get(ell_cur)
        if om is None:
            rng = np.random.default_rng(FREIVALDS_SEED)
            om_h = rng.standard_normal((n, ell_cur))
            if is_cplx:
                om_h = om_h + 1j * rng.standard_normal((n, ell_cur))
            om = _astype(_put(om_h, Xb), dt, copy=False) if _xp(Xb) is not None else om_h.astype(Xb.dtype)
            om_cache[ell_cur] = om
        return om

    sk = []
    noise = []
    r_slices = []
    for b in range(B):
        ell_b = ell0
        while True:
            sk_b = _sketch(Xb[b, ...], ell_b, q, FREIVALDS_SEED, eps, Om=_get_om(ell_b))
            ns_b = _noise_from_sketch(_host64(sk_b[2]), fro2[b], m, n)
            if rank is not None:
                r_b = min(d, rank)
                break
            avail_b = int(sk_b[2].shape[0])
            if ell_b >= d or (ns_b[1] + 5 <= avail_b) or (avail_b < ell_b):
                r_b = min(d, ns_b[1] + 5, max(avail_b, 1)) if avail_b > 0 else 0
                break
            ell_b = min(d, 2 * ell_b)
        sk.append(sk_b)
        noise.append(ns_b)
        r_slices.append(r_b)
    r = min(d, rank) if rank is not None else max(r_slices, default=0)
    out = []
    for b, (Q, Ub, sig, Vh) in enumerate(sk):
        sigma, _ = noise[b]
        rb = min(r_slices[b], int(sig.shape[0]))
        sh = _host64(sig)[:rb]
        if sigma > 0 and rb > 0:
            wb = shrink_weights(sh, (m, n), method="gavish_donoho", noise_sigma=sigma)
        elif rb > 0:
            wb = (sh > 32.0 * eps * sh[0]).astype(float)
        else:
            wb = np.zeros(0, dtype=float)
        U_sl = Q @ Ub[:, :rb]
        sig_sl = sig[:rb]
        Vh_sl = Vh[:rb, ...]
        if rb < r:
            pad_k = r - rb
            z_u = _put(np.zeros((m, pad_k)), Xb)
            U_sl = _cat1([U_sl, _astype(z_u, dt, copy=False)])
            z_s = _astype(_put(np.zeros(pad_k, dtype=rdt), sig), rdt, copy=False)
            sig_sl = (mod.concatenate if _xp(sig) is None else getattr(mod, "cat", None) or mod.concat)([sig_sl, z_s], 0)
            wb = np.concatenate([wb, np.zeros(pad_k, dtype=float)])
            V_cur = _mH(Vh_sl)
            rng_pad = np.random.default_rng(FREIVALDS_SEED + 10007)
            while V_cur.shape[1] < r:
                need = r - V_cur.shape[1]
                yr = rng_pad.standard_normal((n, need))
                if is_cplx:
                    yr = yr + 1j * rng_pad.standard_normal((n, need))
                y_dev = _astype(_put(yr, Xb), dt, copy=False) if _xp(Xb) is not None else yr.astype(Xb.dtype)
                V_cur = _orthonormal_columns(y_dev, eps, Q0=V_cur)
            Vh_sl = _mH(V_cur[:, :r])
        out.append((U_sl, sig_sl, Vh_sl, wb, Q @ (_mH(Q) @ Xb[b, ...])))
    return out


def _polar_polynomial(Xb, eps):
    """Bulk-filtered polar of each batch member: the Gram eigendecomposition gives
    the witness and the Marchenko–Pastur edge; the factor is the limit of the
    Newton–Schulz polynomial iteration Z ← (3Z − Z ZᴴZ)/2 on the filtered matrix
    (an odd polynomial: dropped modes stay exactly zero)."""
    B, m, n = Xb.shape
    d, D = min(m, n), max(m, n)
    mod = _ns(Xb)
    out = []
    for b in range(B):
        X = Xb[b, ...]
        rdt = _real_dt(X)
        G = _mH(X) @ X if m >= n else X @ _mH(X)
        lam, W = mod.linalg.eigh(G)
        lam, W = _rev(lam, 0), _rev(W, 1)                       # descending
        sh = np.sqrt(np.maximum(_host64(lam), 0.0))
        fit = _mp_fit(sh ** 2 / D, d, D, 64.0 * eps)
        keep = (sh ** 2 / D > fit.edge) if fit.sigma2 > 0.0 else (sh > 32.0 * eps * sh[0])
        r = int(keep.sum())
        if m >= n:
            V = W
        else:                                                   # wide: V = Xᴴ U diag(1/s), completed
            Vr = _mH(X) @ W[:, :r]
            if r:
                Vr = _orth_correct((Vr * _put((1.0 / sh[:r]).astype(rdt), Vr))[None])[0]
            V = _orthonormal_columns(_mH(X) @ W[:, r:], eps, Q0=Vr)
            rng = np.random.default_rng(FREIVALDS_SEED)
            while V.shape[1] < d:
                y = _put(rng.standard_normal((n, d - V.shape[1])).astype(rdt), X)
                V = _orthonormal_columns(y, eps, Q0=V)
        Vr = V[:, :r]
        if r:
            Z = ((X @ Vr) * _put((1.0 / sh[:r]).astype(rdt), Vr)) @ _mH(Vr)
            for _ in range(8):
                Zn = 1.5 * Z - 0.5 * (Z @ (_mH(Z) @ Z))
                delta = float(_host64(mod.max(mod.abs(Zn - Z))))
                Z = Zn
                if not delta > 16.0 * eps:
                    break
        else:
            Z = X * 0
        out.append((_put(sh.astype(rdt), X), _mH(V), keep.astype(np.float64), X, Z))
    return out


def _materialized(a):
    """Resolve torch's lazy conjugate bit; identity for every other array."""
    if hasattr(a, "resolve_conj") and a.is_conj():
        return a.resolve_conj()
    return a


def _finite_tensor(x) -> bool:
    """Array-API-strict, PyTorch, CuPy, and NumPy safe finiteness check (real & complex)."""
    if _xp(x) is None:
        return bool(np.all(np.isfinite(x)))
    mod = _ns(x)
    if _iscomplex(x):
        return bool(mod.all(mod.isfinite(mod.real(x)))) and bool(mod.all(mod.isfinite(mod.imag(x))))
    return bool(mod.all(mod.isfinite(x)))


def polar(X, *, denoise=False, solver="auto", rank=None, power_iterations=1, rtol=None) -> PolarResult:
    """Polar factor of X (..., m, n) with optional singular-value shrinkage.

    polar(X, *, denoise=False, solver='auto', rank=None, power_iterations=1, rtol=None) -> PolarResult

    ``denoise`` is the shrinkage law, ``solver`` the algorithm; the admissible
    pairs are::

        denoise          solver ('auto' picks the first)
        False            'svd'           exact factor U Vᴴ (rank cut at rtol·s_max)
        'gavish_donoho'  'svd'           w_i = η(y_i)/y_i, noise from the bulk median
        'optshrink'      'svd'           OptShrink weights from the empirical D-transform
                         'randomized'    sketch of width rank (None: MP spike count + 5),
                                         ``power_iterations`` CGS2 power steps; noise
                                         from the Frobenius energy of the residual bulk,
                                         weights from the Marchenko–Pastur D-transform
        'bulk_filter'    'polynomial'    w_i = 1 above the MP bulk edge, else 0; the
                                         factor is a Newton–Schulz polynomial limit

    ``rtol`` (relative singular-value cut, default max(m, n)·ε) applies to
    denoise ∈ {False, 'gavish_donoho'}; ``rank`` and ``power_iterations`` to
    'randomized'.  A parameter passed outside its scope raises
    ``InvalidArgument``.

    Returns a ``PolarResult``: ``factor`` Û = U diag(w) Vᴴ (‖Û‖₂ ≤ 1),
    ``P`` = V diag(s) Vᴴ ⪰ 0, the eigen-witness ``V`` (..., n, r) and ``s``
    (..., r) — s_i the singular value of a retained mode, 0 for a dropped one;
    r = min(m, n), or the sketch rank for 'randomized' — ``weights`` w,
    ``rank`` #{w ≠ 0}, ``retained_energy`` Σw² = ‖Û‖_F², ``spectral_scale``
    √min(m, n) (a shape constant for renormalisation) and a Freivalds
    ``certificate`` with k = 30 Gaussian probes per batch member: s ≥ −τ,
    VᴴV = I and X̂(V r) = Û(V(s ∘ r)) with X̂ = X V diag(w) Vᴴ (the sketch
    Q Qᴴ X for 'randomized').  A batch is accepted iff every member is; the
    ratios are the worst over the batch.

    With denoise ∈ {False, 'gavish_donoho'} the factor is the exact 5.x kernel
    (Gram eigendecomposition when κ ≤ ε^{-1/4}, compact SVD otherwise) and the
    witness a compact SVD.  Device arrays (torch, CuPy, Array API) stay on their
    device for the factor, the witness, and the O(k) Freivalds probe matmuls
    (only k scalar norms move to the host).
    """
    est, alg = _polar_args(denoise, solver, rank, power_iterations, rtol)
    X = _as_matrix_stack(X, "polar")
    shape = tuple(X.shape)
    m, n = shape[-2], shape[-1]
    d = min(m, n)
    bshape = shape[:-2]
    Bn = int(np.prod(bshape, dtype=np.int64))
    rdt = _real_dt(X)
    eps = float(np.finfo(rdt).eps)
    rtol_eff = float(max(m, n) * eps) if rtol is None else float(rtol)
    Xb = _reshape(X, (Bn, m, n))
    mod = _ns(X)
    stack0 = lambda xs: mod.stack(xs, 0)

    lo_s, hi_s = (1e-12, 1e12) if rdt == np.float32 else (1e-100, 1e100)
    e_lim = 126 if rdt == np.float32 else 1022
    # Pre-scale slices whose max-abs sits outside [lo_s, hi_s] by an exact power of 2
    # so SVD / Gram / MP bulk energy never underflows or overflows (zero allocation on host).
    if _xp(Xb) is None and Xb.size > 0:
        is_c_xb = np.iscomplexobj(Xb)
        amax_list = []
        need_scale = False
        for b in range(Bn):
            sl_r = Xb[b].real
            mr = max(abs(float(sl_r.min())), abs(float(sl_r.max())))
            if is_c_xb:
                sl_i = Xb[b].imag
                mi = max(abs(float(sl_i.min())), abs(float(sl_i.max())))
                a_b = math.hypot(mr, mi)
            else:
                a_b = mr
            amax_list.append(a_b)
            if a_b > 0.0 and (a_b < lo_s or a_b > hi_s):
                need_scale = True
        amax_h = np.asarray(amax_list, dtype=np.float64) if need_scale else None
    else:
        flat_a = _reshape(mod.abs(Xb), (Bn, m * n))
        amax_h = _host64(
            flat_a.amax(-1)
            if (hasattr(flat_a, "amax") and hasattr(Xb, "clone"))
            else mod.max(flat_a, axis=-1)
        )
        need_scale = bool(np.any((amax_h > 0.0) & ((amax_h < lo_s) | (amax_h > hi_s))))
    if need_scale:
        sc_h = np.array([
            math.ldexp(1.0, max(-e_lim, min(e_lim, math.frexp(float(a))[1])))
            if (a > 0.0 and (a < lo_s or a > hi_s)) else 1.0
            for a in amax_h
        ], dtype=np.float64)
        inv_sc_h = np.array([1.0 / s_v for s_v in sc_h], dtype=np.float64)
        sc_dev = _put(sc_h.astype(rdt), Xb)
        inv_sc_dev = _put(inv_sc_h.astype(rdt), Xb)
        Xb_w = Xb * _reshape(_astype(inv_sc_dev, _dtype_of(Xb), copy=False), (Bn, 1, 1))
    else:
        sc_h = None
        sc_dev = None
        Xb_w = Xb

    if alg == "svd":
        U_, sig, Vh = _svd(Xb_w)
        sh = _host64(sig)
        if est == "none":
            keep = (sh > rtol_eff * sh[:, :1]) & (sh > 0)
            W = keep.astype(np.float64)
        elif est == "gavish_donoho":
            W = _gd_weights(sh, max(m, n), d, rtol_eff).astype(rdt).astype(np.float64)
        else:                                                   # optshrink
            W = np.stack([shrink_weights(sh[b], (m, n), method="optshrink") for b in range(Bn)])
        if est in ("none", "gavish_donoho"):
            X_in = _reshape(Xb_w, shape) if need_scale else X
            factor = _reshape(_polar_v5(X_in, denoise=(est == "gavish_donoho"), rtol=rtol_eff), (Bn, m, n))
        else:
            wd = _astype(_put(W.astype(rdt), sig), _dtype_of(U_), copy=False)
            factor = (U_ * _reshape(wd, (Bn, 1, wd.shape[-1]))) @ Vh
        bases = [Xb_w[b, ...] for b in range(Bn)]
    elif alg == "randomized":
        parts = _polar_randomized(Xb_w, rank, power_iterations, eps)
        U_, sig, Vh = stack0([p[0] for p in parts]), stack0([p[1] for p in parts]), stack0([p[2] for p in parts])
        W = np.stack([p[3] for p in parts]).astype(np.float64)
        wd = _astype(_put(W.astype(rdt), sig), _dtype_of(U_), copy=False)
        factor = (U_ * _reshape(wd, (Bn, 1, wd.shape[-1]))) @ Vh
        bases = [p[4] for p in parts]
    else:                                                       # polynomial
        parts = _polar_polynomial(Xb_w, eps)
        sig, Vh = stack0([p[0] for p in parts]), stack0([p[1] for p in parts])
        W = np.stack([p[2] for p in parts])
        factor = stack0([p[4] for p in parts])
        bases = [Xb_w[b, ...] for b in range(Bn)]

    sh_w = _host64(sig)
    V = _mH(Vh)
    keepmask = W > 0
    s_w_host = np.where(keepmask, sh_w, 0.0)
    s_w = _put(s_w_host.astype(rdt), sig)
    sd_w = _astype(s_w, _dtype_of(V), copy=False)
    P_scaled = (V * _reshape(sd_w, (Bn, 1, sd_w.shape[-1]))) @ _mH(V)
    if need_scale:
        with np.errstate(over="ignore", invalid="ignore"):
            sh_unscaled = sh_w * sc_h[:, None]
            s_host = np.where(keepmask, sh_unscaled, 0.0)
            s = _put(s_host.astype(rdt), sig)
            P = P_scaled * _reshape(_astype(sc_dev, _dtype_of(P_scaled), copy=False), (Bn, 1, 1))
    else:
        s_host = s_w_host
        s = s_w
        P = P_scaled
    kappa = _gd_weight_condition(sh_w, m, n) if est == "gavish_donoho" else None
    certificate = _merge_certificates([_certify_polar(bases[b], factor[b, ...], V[b, ...], s_w[b, ...], W[b],
                                                      weight_condition=None if kappa is None else kappa[b],
                                                      s_host=s_w_host[b])
                                       for b in range(Bn)])
    rk = keepmask.sum(axis=1)
    energy = (W ** 2).sum(axis=1)
    r = V.shape[-1]
    weights = _put(W.astype(rdt), sig)
    # torch keeps conj() lazy (a conjugate bit on a view); hand back materialized tensors so that
    # .numpy() / DLPack export of the result fields works
    factor, P, V, s, weights = (_materialized(a) for a in (factor, P, V, s, weights))
    f_ok = _finite_tensor(factor)
    p_ok = _finite_tensor(P)
    v_ok = _finite_tensor(V)
    s_ok = _finite_tensor(s)
    w_ok = _finite_tensor(weights)
    if not (f_ok and p_ok and v_ok and s_ok and w_ok):
        ratios_fc = dict(certificate.ratios)
        if not s_ok:
            ratios_fc["psd"] = math.inf
        if not v_ok:
            ratios_fc["orthogonality"] = math.inf
        if not (f_ok and p_ok and s_ok and w_ok):
            ratios_fc["identity"] = math.inf
        certificate = FreivaldsCertificate(
            accept=False,
            ratios=ratios_fc,
            k=certificate.k,
            seed=certificate.seed,
            scope=certificate.scope,
        )
    if bshape:
        return PolarResult(factor=_reshape(factor, shape), P=_reshape(P, bshape + (n, n)),
                           V=_reshape(V, bshape + (n, r)), s=_reshape(s, bshape + (r,)),
                           weights=_reshape(weights, bshape + (r,)), rank=rk.reshape(bshape),
                           retained_energy=energy.reshape(bshape), spectral_scale=float(math.sqrt(d)),
                           certificate=certificate)
    return PolarResult(factor=factor[0, ...], P=P[0, ...], V=V[0, ...], s=s[0, ...], weights=weights[0, ...],
                       rank=int(rk[0]), retained_energy=float(energy[0]), spectral_scale=float(math.sqrt(d)),
                       certificate=certificate)


# ───────────────────────────────────────────────────────────────── joint_diag
def _shiryaev_roberts(r, A=1000.0, rho=0.1, floor=0.0):
    """Shiryaev–Roberts change detector on a positive residual series r_t: the
    log-contraction rate x_t = ln(r_{t+1}/r_t) is N(μ₀, σ₀²) on the head and
    N(ρμ₀, σ₀²) after a stall; alarm at R_t ≥ A (mean run length to a false
    alarm ≥ A).  An alarm at a residual ≤ floor is discarded (converged, not
    stalled).  Returns the alarm index or None."""
    r = np.maximum(np.asarray(r, dtype=np.float64), 1e-300)
    if len(r) < 6:
        return None
    x = np.clip(np.diff(np.log(r)), -50.0, 50.0)
    h = int(max(3, min(10, len(r) // 5)))
    head = x[:h]
    mu0 = float(np.median(head))
    sig = max(float(np.median(np.abs(head - mu0))) * 1.4826, 0.1 * abs(mu0), 0.05)
    if mu0 >= -1e-3:
        return h if r[h] > floor else None
    mu1 = rho * mu0
    R = 0.0
    for t in range(h, len(x)):
        ll = ((x[t] - mu0) ** 2 - (x[t] - mu1) ** 2) / (2.0 * sig ** 2)
        R = (1.0 + R) * math.exp(min(ll, 700.0))
        if R >= A:
            return None if r[t + 1] <= floor else t + 1
    return None


def _hermitian_parts(ops, unitary):
    """The Hermitian components the joint-diagonality criterion sees (host):
    (A + Aᵀ)/2 (real), or (A + Aᴴ)/2 and (A − Aᴴ)/(2i) (unitary)."""
    A = np.asarray(_host(_float_dtype(_stack_ops(ops))))
    if unitary:
        A = A.astype(np.complex64 if A.real.dtype == np.float32 else np.complex128)
        AH = np.conj(np.swapaxes(A, -1, -2))
        return np.concatenate([(A + AH) * 0.5, (A - AH) * (-0.5j)], 0)
    return (A + np.swapaxes(A, -1, -2)) * 0.5


def _certify_joint_diag(H, U, d, off_claimed, tol, *, k=FREIVALDS_K, seed=FREIVALDS_SEED):
    """Certificate of an approximate joint diagonaliser (host arrays).

    orthogonality  Uᴴ(U r) = r (Freivalds with the rounding bound)
    stationarity   S r = 0, S = Σ_m [D_m, M_m], M_m = Uᴴ H_m U, D_m = diag(d_m):
                   the first-order (Jacobi) condition of the criterion — a plane
                   rotation by θ changes it by −θ·S_pq + O(θ²); tolerance
                   max(100·tol, 64·n·ε)·‖r‖·scale²·#H
    residual       Hutchinson estimate of Σ_m ‖M_m − D_m‖_F² below the band
                   off_F²·(1 + 6√(2/k)) + rounding: a claimed residual that is too
                   small, or a wrong diagonal, is rejected
    Optimality beyond first order is not certified."""
    H, U, d = (np.asarray(_host(a)) for a in (H, U, d))
    Mn, n, _ = H.shape
    rng = np.random.default_rng(seed)
    aU = np.abs(U)
    UH = U.conj().T
    raw_scale = max(float(np.max(np.abs(d))) if d.size else 0.0, float(np.max(np.abs(H))) if H.size else 0.0)
    if raw_scale > 0.0 and (raw_scale < 1e-100 or raw_scale > 1e100):
        sc2 = math.ldexp(1.0, max(-1022, min(1022, math.frexp(raw_scale)[1])))
        H = H / sc2
        d = d / sc2
        off_claimed = float(off_claimed) / sc2
        scale = raw_scale / sc2
    else:
        scale = max(raw_scale, 1e-300)
    eps = float(np.finfo(np.result_type(U.real.dtype, np.float32)).eps)
    u = unit_roundoff(U)
    orth = freivalds_identity(lambda r: UH @ (U @ r), lambda r: r, n, inner=n,
                              lhs_bound=lambda ar: aU.T @ (aU @ ar), rhs_bound=lambda ar: ar,
                              k=k, rng=rng, u=u)
    stat_tol = max(100.0 * float(tol), 64.0 * n * eps)
    stat, est = 0.0, []
    for _ in range(int(k)):
        r = rng.standard_normal(n)
        Sr = np.zeros(n, dtype=np.result_type(U.dtype, H.dtype))
        e2 = 0.0
        Ur = U @ r
        for mm in range(Mn):
            Mr = UH @ (H[mm] @ Ur)
            Mdr = UH @ (H[mm] @ (U @ (d[mm] * r)))
            Sr += d[mm] * Mr - Mdr
            e2 += float(np.sum(np.abs(Mr - d[mm] * r) ** 2))
        stat = max(stat, float(np.linalg.norm(Sr)) / scale / scale / (stat_tol * float(np.linalg.norm(r)) * Mn))
        est.append(e2)
    mean = float(np.mean(est))
    hi = off_claimed ** 2 * (1.0 + 6.0 * math.sqrt(2.0 / k)) + (4.0 * (n + 2) * u * scale) ** 2 * n * Mn
    ratios = {"orthogonality": orth, "stationarity": stat, "residual": mean / max(hi, 1e-300)}
    return FreivaldsCertificate(accept=all(v <= 1.0 for v in ratios.values()), ratios=ratios,
                                k=int(k), seed=int(seed),
                                scope="joint_diagonalization_orthogonality_and_stationarity")


def _require_entries(x, name):
    """OperatorAccessError for callables / matrix-free operators where the verb needs entries."""
    items = x if isinstance(x, (list, tuple)) else (x,)
    for a in items:
        if callable(a) or (hasattr(a, "matvec") and not hasattr(a, "__array__")):
            raise OperatorAccessError(f"{name} needs explicit matrices (entries), not a callable or "
                                      "matrix-free operator")


def joint_diag(ops, *, unitary=False, tol=1e-9, max_iter=100):
    """Approximate joint diagonaliser of a stack of Hermitian (or, ``unitary=True``,
    normal) operators by Jacobi sweeps.

    joint_diag(ops, *, unitary=False, tol=1e-9, max_iter=100) -> JointDiagResult

    ``tol`` is the absolute rotation sine at which a sweep counts as converged,
    ``max_iter`` the sweep budget.  The result unpacks as ``(basis, diagonals)``
    and carries

    ``off_F``        √Σ_m ‖Uᴴ H_m U − diag‖_F², the off-diagonal residual of the
                     Hermitian parts H_m the criterion sees (for ``unitary=True``
                     it equals the residual of the operators themselves)
    ``converged``    the sweeps stopped on ``tol`` or on criterion stagnation
                     (False when the budget ran out while still rotating)
    ``stalled``      Shiryaev–Roberts alarm on the per-sweep rotation sines: the
                     contraction rate collapsed (a non-commuting stack) —
                     a diagnostic, not an error
    ``certificate``  orthogonality + first-order stationarity S = Σ_m [D_m, M_m]
                     + Hutchinson residual band, k = 30 Gaussian probes

    Non-convergence is reported in these fields, never raised or warned.
    A batch of stacks (..., K, n, n) is diagonalised stack by stack: the basis is
    (..., n, n), the diagonals (..., K, n), off_F / converged / stalled are arrays
    of the batch shape and the certificate accepts iff every stack is accepted.
    A callable or matrix-free operator (or a list holding one) raises
    ``OperatorAccessError``: the sweeps need the entries.
    """
    _require_entries(ops, "joint_diag")
    shape = tuple(getattr(ops, "shape", ()))
    if len(shape) > 3:                       # batched stacks (..., K, n, n): one run per stack
        return _joint_diag_batched(ops, shape, unitary, tol, max_iter)
    # Pre-scale extreme-magnitude operator stacks (outside [1e-100, 1e100]) by an exact power of 2
    # so Jacobi sweeps and off_F never underflow/overflow; leave normal-scale stacks untouched.
    s_max = 0.0
    try:
        items_check = ops if isinstance(ops, (list, tuple)) else (ops,)
        for item in items_check:
            arr_h = np.asarray(_host(item))
            if arr_h.size and np.issubdtype(arr_h.dtype, np.number) and np.all(np.isfinite(arr_h)):
                s_max = max(s_max, float(np.max(np.abs(arr_h))))
    except Exception:
        s_max = 0.0
    need_jd_scale = s_max > 0.0 and (s_max < 1e-100 or s_max > 1e100)
    if need_jd_scale:
        jd_scale = math.ldexp(1.0, max(-1022, min(1022, math.frexp(s_max)[1])))
        ops_work = [M / jd_scale for M in ops] if isinstance(ops, (list, tuple)) else (ops / jd_scale)
    else:
        jd_scale = 1.0
        ops_work = ops
    trace = {}
    U, D_work = _joint_diag_run(ops_work, unitary, tol, max_iter, trace=trace)
    D = D_work * jd_scale if need_jd_scale else D_work
    Hh = _hermitian_parts(ops_work, unitary)
    Dh, Uh = np.asarray(_host(D_work)), np.asarray(_host(U))
    d = np.concatenate([Dh.real, Dh.imag], 0) if unitary else Dh.real
    M = Uh.conj().T[None] @ Hh @ Uh[None]
    idx = np.arange(M.shape[-1])
    M[:, idx, idx] -= d
    off_F_work = float(np.sqrt(np.sum(np.abs(M) ** 2)))
    off_F = off_F_work * jd_scale if need_jd_scale else off_F_work
    stop = trace.get("stop", "max_iter")
    converged = stop in ("tol", "stagnation", "trivial")
    alarm = _shiryaev_roberts(trace.get("moved", []), floor=float(tol))
    stalled = bool(alarm is not None and stop != "tol")
    cert = _certify_joint_diag(Hh, Uh, d, off_F_work, tol)
    return JointDiagResult(U, D, off_F=off_F, converged=bool(converged), stalled=stalled, certificate=cert)


def _joint_diag_batched(ops, shape, unitary, tol, max_iter):
    """Batched joint_diag: basis (..., n, n), diagonals (..., K, n), per-stack off_F / converged /
    stalled arrays (batch shape) and one certificate (accept iff every stack is accepted)."""
    batch = shape[:-3]
    flat = ops.reshape((-1,) + shape[-3:])
    res = [joint_diag(flat[i], unitary=unitary, tol=tol, max_iter=max_iter) for i in range(flat.shape[0])]
    mod = _ns(flat)
    U = mod.stack([r.basis for r in res]).reshape(batch + tuple(res[0].basis.shape))
    D = mod.stack([r.diagonals for r in res]).reshape(batch + tuple(res[0].diagonals.shape))
    off = np.array([r.off_F for r in res]).reshape(batch)
    conv = np.array([r.converged for r in res], dtype=bool).reshape(batch)
    stl = np.array([r.stalled for r in res], dtype=bool).reshape(batch)
    cert = _merge_certificates([r.certificate for r in res])
    return JointDiagResult(U, D, off_F=off, converged=conv, stalled=stl, certificate=cert)


# ───────────────────────────────────────────────────────────────── dilation
class _Dilation:
    """The Hermitian dilation [[0, X], [Xᴴ, 0]] of an operator object X (m, n),
    applied matrix-free through ``X.matvec`` and ``X.rmatvec``."""

    def __init__(self, X):
        self._X = X
        m, n = (int(t) for t in X.shape)
        self._m, self._n = m, n
        self.shape = (m + n, m + n)
        self.dtype = np.dtype(getattr(X, "dtype", np.float64))

    def matvec(self, v):
        v = np.asarray(v)
        m = self._m
        top = np.asarray(self._X.matvec(v[m:])).reshape(-1)
        bot = np.asarray(self._X.rmatvec(v[:m])).reshape(-1)
        return np.concatenate([top, bot])

    rmatvec = matvec

    def __matmul__(self, v):
        if np.ndim(v) == 2:
            return np.stack([self.matvec(v[:, j]) for j in range(np.shape(v)[1])], 1)
        return self.matvec(v)


def hermitian_dilation(X):
    """The Hermitian dilation [[0, X], [Xᴴ, 0]] of X, whose spectrum is ±σ(X)
    (plus |m − n| zeros), in the unit of X.

    hermitian_dilation(X)

    ``X``: a dense array (..., m, n) of any namespace → the dense
    (..., m + n, m + n) Hermitian matrix in the same namespace (a scipy sparse
    matrix is densified); an operator object with ``shape``, ``matvec`` and
    ``rmatvec`` (e.g. a scipy LinearOperator) → a matrix-free operator object
    (``shape``, ``matvec``, ``@``) that ``probe`` accepts.  A bare callable has
    no adjoint and raises ``OperatorAccessError``.
    """
    if hasattr(X, "toarray"):                                  # scipy sparse
        X = X.toarray()
    elif hasattr(X, "shape") and hasattr(X, "matvec") and _xp(X) is None and not isinstance(X, np.ndarray):
        if not hasattr(X, "rmatvec"):
            raise OperatorAccessError("hermitian_dilation needs rmatvec (Xᴴ·y) for an operator object")
        if len(X.shape) != 2:
            raise ShapeError(f"hermitian_dilation needs a 2-D operator, got shape {tuple(X.shape)}")
        return _Dilation(X)
    X = _as_matrix_stack(X, "hermitian_dilation")
    mod = _ns(X)
    m, n = X.shape[-2], X.shape[-1]
    lead = tuple(X.shape[:-2])
    if _xp(X) is None:
        Z = np.zeros(lead + (m + n, m + n), dtype=X.dtype)
    else:
        Z = _xp(X)._make(mod.zeros, lead + (m + n, m + n), dtype=X.dtype, like=X)
    Z[..., :m, m:] = X
    Z[..., m:, :m] = _mH(X)
    return Z


# ───────────────────────────────────────────────────────────────── procrustes
def _fro(x, mod):
    return mod.sqrt(mod.sum(mod.sum(mod.abs(x) ** 2, -1), -1))


def _max_abs_mat(x, mod):
    flat = _reshape(mod.abs(x), tuple(x.shape[:-2]) + (x.shape[-2] * x.shape[-1],))
    return flat.amax(-1) if (hasattr(flat, "amax") and hasattr(x, "clone")) else mod.max(flat, axis=-1)


def _safe_fro(x, mod):
    sx = _max_abs_mat(x, mod)
    sxh = _host64(sx)
    lo_f, hi_f = (1e-12, 1e12) if _real_dt(x) == np.float32 else (1e-100, 1e100)
    if np.all((lo_f <= sxh) & (sxh <= hi_f)):
        return _fro(x, mod)
    sx_safe = mod.where(sx > 0, sx, mod.ones_like(sx))
    return sx * _fro(x / sx_safe[..., None, None], mod)


def procrustes(A, B, *, scaling=False):
    """Orthogonal Procrustes problem: R = argmin ‖A R − B‖_F over orthogonal
    (unitary for complex data) R.

    procrustes(A, B, *, scaling=False) -> ProcrustesResult(rotation, scale, residual)

    ``A``, ``B``: (..., m, n) of equal shape.  R = U Vᴴ from the SVD
    AᴴB = U Σ Vᴴ (an orthogonal completion on a rank-deficient AᴴB).
    ``scaling=True`` also fits the isotropic scale c = tr Σ / ‖A‖_F²
    (similarity Procrustes, B ≈ c·A R), and ``residual`` reports
    ‖c·(A R) − B‖_F for the actually returned ``(rotation, scale)``.

    Equivariance law: when AᴴB has full rank (rank(AᴴB) = n), the unique
    orthogonal/unitary minimizer satisfies R(A Q, B) = Qᴴ R(A, B) and
    R(A, B Q) = R(A, B) Q for orthogonal/unitary Q, with R(αA, βB) = R(A, B)
    for α, β > 0.  When rank(AᴴB) < n (rank-deficient AᴴB), the *set* of
    orthogonal/unitary minimizers S(A, B) = argmin_{R ∈ U(n)} ‖A R − B‖_F
    satisfies S(A Q, B) = Qᴴ S(A, B) and S(A, B Q) = S(A, B) Q and the optimal
    residual ‖A R − B‖_F is invariant, whereas a single deterministic selector
    cannot satisfy R(A Q, B) = Qᴴ R(A, B) when A Q = A with Q ≠ I.
    """
    A = _as_matrix_stack(A, "procrustes")
    B = _as_matrix_stack(B, "procrustes")
    if tuple(A.shape) != tuple(B.shape):
        raise ShapeError(f"procrustes needs A and B of equal shape, got {tuple(A.shape)} and {tuple(B.shape)}")
    if not isinstance(scaling, (bool, np.bool_)):
        raise InvalidArgument(f"scaling must be True or False, got {scaling!r}")
    scaling = bool(scaling)
    mod = _ns(A)
    rdt_p = np.float32 if (_real_dt(A) == np.float32 or _real_dt(B) == np.float32) else np.float64
    if _iscomplex(A) or _iscomplex(B):
        cdt_p = np.complex64 if rdt_p == np.float32 else np.complex128
        A = _astype(A, cdt_p, copy=False)
        B = _astype(B, cdt_p, copy=False)
    lo_p, hi_p = (1e-12, 1e12) if rdt_p == np.float32 else (1e-50, 1e50)
    sa = _max_abs_mat(A, mod)
    sb = _max_abs_mat(B, mod)
    sah, sbh = _host64(sa), _host64(sb)
    if np.all((lo_p <= sah) & (sah <= hi_p) & (lo_p <= sbh) & (sbh <= hi_p)):
        U, sig, Vh = _svd(_mH(A) @ B)
        R = U @ Vh
        if scaling:
            nA = _fro(A, mod) ** 2
            c = mod.sum(sig, -1) / mod.where(nA > 0, nA, mod.ones_like(nA))
        else:
            c = mod.ones_like(sig[..., 0])
        c_mat = _astype(c[..., None, None], _dtype_of(A), copy=False)
        resid = _fro(c_mat * (A @ R) - B, mod)
    else:
        e_lim = 126 if rdt_p == np.float32 else 1022
        bshape = sah.shape
        sah_f = sah.reshape(-1)
        sbh_f = sbh.reshape(-1)
        ea_list = [max(-e_lim, min(e_lim, math.frexp(float(v))[1])) if v > 0.0 else 0 for v in sah_f]
        eb_list = [max(-e_lim, min(e_lim, math.frexp(float(v))[1])) if v > 0.0 else 0 for v in sbh_f]
        inv_sca = np.array([math.ldexp(1.0, -e) for e in ea_list], dtype=rdt_p).reshape(bshape)
        inv_scb = np.array([math.ldexp(1.0, -e) for e in eb_list], dtype=rdt_p).reshape(bshape)
        dt_ab = _dtype_of(A)
        An = A * _astype(_put(inv_sca, A)[..., None, None], dt_ab, copy=False)
        Bn = B * _astype(_put(inv_scb, B)[..., None, None], dt_ab, copy=False)
        U, sig_n, Vh = _svd(_mH(An) @ Bn)
        R = U @ Vh
        if scaling:
            nAn2 = mod.sum(mod.sum(mod.abs(An) ** 2, -1), -1)
            c_n = mod.sum(sig_n, -1) / mod.where(nAn2 > 0, nAn2, mod.ones_like(nAn2))
            # Exact power-of-2 ratio 2**(e_b - e_a) split into two balanced normal powers of 2
            f1_h = np.array([
                math.ldexp(1.0, (eb - ea) // 2) if (va > 0.0 and vb > 0.0) else 0.0
                for ea, eb, va, vb in zip(ea_list, eb_list, sah_f, sbh_f)
            ], dtype=rdt_p).reshape(bshape)
            f2_h = np.array([
                math.ldexp(1.0, (eb - ea) - ((eb - ea) // 2)) if (va > 0.0 and vb > 0.0) else 0.0
                for ea, eb, va, vb in zip(ea_list, eb_list, sah_f, sbh_f)
            ], dtype=rdt_p).reshape(bshape)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                c = (c_n * _put(f1_h, c_n)) * _put(f2_h, c_n)
        else:
            c = mod.ones_like(sig_n[..., 0])
        # Compute residual from the ACTUALLY RETURNED scale `c` and rotation `R`:
        # c * (A @ R) - B == (c * 2**e_a) * (An @ R) - (2**e_b) * Bn
        ch_f = _host64(c).reshape(-1)
        w1_list, w2_list, sc_e_list, nonfin_mask, nonfin_vals = [], [], [], [], []
        for ch_i, ea, eb, va, vb in zip(ch_f, ea_list, eb_list, sah_f, sbh_f):
            if not math.isfinite(float(ch_i)):
                w1_list.append(0.0)
                w2_list.append(0.0)
                sc_e_list.append(1.0)
                nonfin_mask.append(True)
                nonfin_vals.append(math.nan if math.isnan(float(ch_i)) else math.inf)
                continue
            nonfin_mask.append(False)
            nonfin_vals.append(0.0)
            has_t1 = (ch_i != 0.0) and (va > 0.0)
            has_t2 = vb > 0.0
            if not has_t1 and not has_t2:
                w1_list.append(0.0)
                w2_list.append(0.0)
                sc_e_list.append(1.0)
                continue
            mc, ec = math.frexp(float(ch_i)) if has_t1 else (0.0, 0)
            e1 = ec + ea
            e2 = eb
            e_top = max(
                ([e1] if has_t1 else []) + ([e2] if has_t2 else [])
            )
            e_ref = max(-e_lim, min(e_lim, e_top))
            def _sld(m_v, e_v):
                try:
                    return math.ldexp(m_v, e_v)
                except OverflowError:
                    return math.copysign(math.inf, m_v)

            w1_list.append(_sld(mc, e1 - e_ref) if (has_t1 and (e1 - e_ref) >= -1075) else 0.0)
            w2_list.append(_sld(1.0, e2 - e_ref) if (has_t2 and (e2 - e_ref) >= -1075) else 0.0)
            sc_e_list.append(math.ldexp(1.0, e_ref))
        w1_dev = _astype(_put(np.array(w1_list, dtype=rdt_p).reshape(bshape), A)[..., None, None], dt_ab, copy=False)
        w2_dev = _astype(_put(np.array(w2_list, dtype=rdt_p).reshape(bshape), B)[..., None, None], dt_ab, copy=False)
        sc_e_dev = _put(np.array(sc_e_list, dtype=rdt_p).reshape(bshape), sig_n)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            resid = sc_e_dev * _fro(w1_dev * (An @ R) - w2_dev * Bn, mod)
        if any(nonfin_mask):
            nf_m = _put(np.array(nonfin_mask, dtype=bool).reshape(bshape), resid)
            nf_v = _put(np.array(nonfin_vals, dtype=rdt_p).reshape(bshape), resid)
            resid = mod.where(nf_m, nf_v, resid)
    if A.ndim == 2:
        return ProcrustesResult(rotation=R, scale=float(_host(c)), residual=float(_host(resid)))
    return ProcrustesResult(rotation=R, scale=c, residual=resid)


# ───────────────────────────────────────────────────────────────── subspaces
def _range_basis(A, rank, rtol, name):
    """Left singular vectors of A and the mask of those spanning its column space:
    the leading ``rank``, or s > rtol·s_max (rtol=None → max(m, n)·ε)."""
    U, sig, _ = _svd(A)
    sh = _host64(sig)
    m, n = A.shape[-2], A.shape[-1]
    if rank is not None:
        if not _is_int(rank) or rank < 1:
            raise InvalidArgument(f"rank must be an integer >= 1 or None, got {rank!r}")
        if rank > min(m, n):
            raise InvalidArgument(f"{name}: rank={rank} exceeds min(m, n) = {min(m, n)}")
        keep = np.zeros(sh.shape, bool)
        keep[..., :rank] = True
        return U, keep
    if rtol is not None and not (_is_real_scalar(rtol) and 0.0 <= float(rtol) < np.inf):
        raise InvalidArgument(f"rtol must be a finite float >= 0 or None, got {rtol!r}")
    tol = max(m, n) * float(np.finfo(_real_dt(A)).eps) if rtol is None else float(rtol)
    return U, (sh > tol * sh[..., :1]) & (sh > 0)


def subspace_angles(A, B, *, rtol=None):
    """Principal angles (radians, descending) between the column spans of A and B.

    subspace_angles(A, B, *, rtol=None) -> ndarray (min(rank A, rank B),)

    A (m, p), B (m, q).  The spans are read from compact SVDs (directions with
    s ≤ rtol·s_max are dropped; rtol=None → max(m, n)·ε).  Angles below π/4 come
    from the sines of (I − Q_A Q_Aᴴ) Q_B, the others from the cosines of
    Q_Aᴴ Q_B (Björck–Golub), so small angles are accurate to rounding.
    Invariant under a common unitary map of both spans and under invertible
    column mixing of A or B; symmetric in (A, B).
    """
    A = _as_matrix_stack(A, "subspace_angles")
    B = _as_matrix_stack(B, "subspace_angles")
    namespace(A, B)
    if A.ndim != 2 or B.ndim != 2:
        raise ShapeError("subspace_angles needs 2-D A and B")
    if A.shape[0] != B.shape[0]:
        raise ShapeError(f"subspace_angles needs one ambient dimension, got {A.shape[0]} and {B.shape[0]}")
    xa = _xp(A)
    UA, kA = _range_basis(A, None, rtol, "subspace_angles")
    UB, kB = _range_basis(B, None, rtol, "subspace_angles")
    if xa is not None:
        QA = UA[:, np.flatnonzero(kA).tolist()]
        QB = UB[:, np.flatnonzero(kB).tolist()]
        if QA.shape[1] < QB.shape[1]:
            QA, QB = QB, QA
        q = int(QB.shape[1])
        if q == 0:
            return _put(np.zeros(0, dtype=_real_dt(A)), A)
        C = _mH(QA) @ QB
        # C is tiny (p x q on device); compute cosines on device and residual QB - QA @ C on device
        mod = _ns(A)
        cos = np.clip(np.asarray(xa.host(mod.linalg.svd(C, full_matrices=False)[1])), 0.0, 1.0)
        rem = QB - QA @ C
        sin = np.clip(np.asarray(xa.host(mod.linalg.svd(rem, full_matrices=False)[1])), 0.0, 1.0)
        sin = np.sort(np.r_[sin, np.zeros(max(0, q - sin.size))][:q])
        ang = np.where(cos ** 2 >= 0.5, np.arcsin(sin), np.arccos(cos))
        return _put(np.sort(ang)[::-1].astype(_real_dt(A), copy=True), A)
    QA, QB = UA[:, kA], UB[:, kB]
    if QA.shape[1] < QB.shape[1]:
        QA, QB = QB, QA
    q = QB.shape[1]
    if q == 0:
        return np.zeros(0)
    C = QA.conj().T @ QB
    cos = np.clip(np.linalg.svd(C, compute_uv=False), 0.0, 1.0)          # descending
    sin = np.clip(np.linalg.svd(QB - QA @ C, compute_uv=False), 0.0, 1.0)
    sin = np.sort(np.r_[sin, np.zeros(max(0, q - sin.size))][:q])        # ascending
    ang = np.where(cos ** 2 >= 0.5, np.arcsin(sin), np.arccos(cos))
    return np.sort(ang)[::-1].copy()


def orthogonal_projector(A, *, rank=None, rtol=None):
    """Orthogonal projector onto the column span of A.

    orthogonal_projector(A, *, rank=None, rtol=None) -> (..., m, m)

    ``rank`` (signal rank) keeps the leading singular directions; otherwise the
    directions with s > rtol·s_max are kept (rtol=None → max(m, n)·ε).
    Batched over leading axes, in A's namespace.  P = Pᴴ = P², tr P = rank.
    """
    A = _as_matrix_stack(A, "orthogonal_projector")
    if rank is not None and rtol is not None:
        raise InvalidArgument("pass either rank or rtol, not both")
    U, keep = _range_basis(A, rank, rtol, "orthogonal_projector")
    kd = _astype(_put(keep.astype(_real_dt(A)), U), _dtype_of(U), copy=False)
    return (U * kd[..., None, :]) @ _mH(U)


def streaming_svd(stream, rank, *, oversample=10):
    """Truncated SVD of a matrix X (m, N) seen as a stream of column blocks.

    streaming_svd(stream, rank, *, oversample=10) -> StreamingSVDResult

    ``stream``: an iterable of (m,) columns or (m, b) blocks (or one 2-D
    array); ``rank``: the signal rank returned.  Incremental (Brand) update:
    each block C is split by two-pass Gram–Schmidt into L = UᴴC and its
    remainder Q K; the core [[diag(s), L], [0, K]] is re-diagonalised and
    truncated to rank + oversample.  Memory O(m·(rank + oversample)).  Exact
    when rank X ≤ rank + oversample; ``truncation_error_bound`` (the sum of
    the norms of every discarded component plus the final tail) is a rigorous
    bound on ‖X − U Uᴴ X‖_F by the triangle inequality.
    """
    if not _is_int(rank) or rank < 1:
        raise InvalidArgument(f"rank must be an integer >= 1, got {rank!r}")
    if not _is_int(oversample) or oversample < 0:
        raise InvalidArgument(f"oversample must be an integer >= 0, got {oversample!r}")
    if callable(stream) and not hasattr(stream, "shape"):
        raise OperatorAccessError("streaming_svd needs an iterable of blocks, not a callable")
    ell = rank + oversample
    max_chunk = max(2 * ell, 64)
    ref_dev = None
    if hasattr(stream, "shape"):
        if len(stream.shape) != 2:
            raise ShapeError("streaming_svd needs a 2-D array or an iterable of blocks")
        ref_dev = stream if _xp(stream) is not None else None
        n_cols = int(stream.shape[1])
        if n_cols == 0:
            raise ShapeError("streaming_svd needs at least one non-empty block")
        mat = stream
        raw_stream = (mat[:, j:j + max_chunk] for j in range(0, n_cols, max_chunk))
    else:
        raw_stream = stream

    def _chunked_blocks(it):
        for raw in it:
            nonlocal ref_dev
            if ref_dev is None and _xp(raw) is not None:
                ref_dev = raw
            if hasattr(raw, "shape") and len(raw.shape) == 2 and int(raw.shape[1]) > max_chunk:
                nc = int(raw.shape[1])
                for j in range(0, nc, max_chunk):
                    yield raw[:, j:j + max_chunk]
            else:
                yield raw

    U = None
    s = np.zeros(0)
    seen, bound, m = 0, 0.0, None
    max_seen_cols = 0
    for blk in _chunked_blocks(raw_stream):
        C = np.asarray(_host(blk))
        if C.ndim == 1:
            C = C[:, None]
        if C.ndim != 2:
            raise ShapeError(f"streaming_svd blocks must be (m,) or (m, b), got shape {C.shape}")
        if C.dtype == object or not np.issubdtype(C.dtype, np.number):
            raise UnsupportedType(f"streaming_svd needs numeric blocks, got dtype {C.dtype}")
        if not np.all(np.isfinite(C)):
            raise NonFiniteInput("streaming_svd: a block contains non-finite entries")
        if m is None:
            if C.shape[0] == 0:
                raise ShapeError("streaming_svd blocks must have at least one row")
            m = C.shape[0]
            U = np.zeros((m, 0), dtype=np.result_type(C.dtype, np.float64))
        elif C.shape[0] != m:
            raise ShapeError(f"streaming_svd blocks must all have {m} rows, got {C.shape[0]}")
        if C.shape[1] == 0:
            continue
        max_seen_cols = max(max_seen_cols, int(C.shape[1]))
        dt = np.result_type(C.dtype, U.dtype, np.float64)
        U, C = U.astype(dt, copy=False), C.astype(dt, copy=False)
        seen += C.shape[1]
        Rm, L = cgs2(U, C)
        Qr, K = np.linalg.qr(Rm)
        p = U.shape[1]
        core = np.zeros((p + Qr.shape[1], p + C.shape[1]), dtype=dt)
        core[:p, :p] = np.diag(s)
        core[:p, p:] = L
        core[p:, p:] = K
        cmax = float(np.max(np.abs(core))) if core.size else 0.0
        if cmax > 0.0 and (cmax < 1e-100 or cmax > 1e100):
            e_c = max(-1022, min(1022, math.frexp(cmax)[1]))
            csc = math.ldexp(1.0, e_c)
            inv_csc = math.ldexp(1.0, -e_c)
            Uc, sc_n, _ = np.linalg.svd(core * inv_csc, full_matrices=False)
            sc = sc_n * csc
        else:
            Uc, sc, _ = np.linalg.svd(core, full_matrices=False)
        keep = min(ell, len(sc), m)
        disc = sc[keep:]
        if disc.size:
            dmax = float(np.max(np.abs(disc)))
            if dmax > 0.0:
                bound += float(np.sqrt(np.sum(disc ** 2))) if (1e-100 <= dmax <= 1e100) else (
                    dmax * float(np.sqrt(np.sum((disc / dmax) ** 2)))
                )
        U = np.concatenate([U, Qr], 1) @ Uc[:, :keep]
        s = sc[:keep]
        if U.shape[1] > 1:                       # rounding drift of long streams: re-orthonormalise
            Qf, Rf = np.linalg.qr(U)
            sgn = np.sign(np.real(np.diag(Rf)))
            sgn[sgn == 0] = 1.0
            U = Qf * sgn
    if m is None or seen == 0:
        raise ShapeError("streaming_svd needs at least one non-empty block")
    r = min(rank, len(s))
    rem = s[r:]
    if rem.size:
        rmax = float(np.max(np.abs(rem)))
        tail = 0.0 if rmax == 0.0 else (
            float(np.sqrt(np.sum(rem ** 2))) if (1e-100 <= rmax <= 1e100)
            else rmax * float(np.sqrt(np.sum((rem / rmax) ** 2)))
        )
    else:
        tail = 0.0
    basis_out = U[:, :r].copy()
    sv_out = s[:r].copy()
    if ref_dev is not None:
        basis_out = _put(basis_out, ref_dev)
        sv_out = _put(sv_out, ref_dev)
    res = StreamingSVDResult(basis=basis_out, singular_values=sv_out, n_samples=int(seen),
                             truncation_error_bound=float(bound + tail))
    object.__setattr__(res, "_max_chunk_cols", max_seen_cols)
    return res
