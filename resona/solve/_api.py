"""Public 6.0 entry points of the solve subsystem that are new in 6.0."""
from __future__ import annotations

from .._core.errors import InvalidArgument
from ._records import RavineResult, RootsResult

_EPS = 2.220446049250313e-16

__all__ = ["polynomial_roots_exact", "nonsmooth_ravine", "spectral_complexity", "rayleigh_polish"]


def polynomial_roots_exact(coeffs, target_digits=15, cluster_tol="auto") -> RootsResult:
    """Certified roots of a polynomial with exact (integer / rational) coefficients.

    polynomial_roots_exact(coeffs, target_digits=15, cluster_tol='auto') -> RootsResult

    ``coeffs``: highest-first coefficients, taken at their exact value (ints,
    ``fractions.Fraction``, floats at their binary value, complex numbers as
    Gaussian rationals).  Arbitrary-size integer arithmetic from the first
    step: Yun square-free factorisation (exact multiplicities), Sturm
    isolation of the real roots, Krawczyk interval certification with a
    centred Taylor enclosure of q'; non-real roots by exact
    Gerschgorin–Weierstrass discs (mpmath supplies the approximations).

    The cluster order q is read from the float64 roots without a tuning
    parameter (``cluster_tol='auto'``: Mirkin additive clustering with
    threshold 0 on overlapping a-posteriori inclusion discs, the largest
    cluster checked by Pellet's test); a float ``cluster_tol`` uses the
    absolute-distance rule instead.  The working precision is
    ``dps = q·target_digits + 15`` decimal digits: every certified interval
    has relative width ≤ 10^-dps.

    Returns ``RootsResult``: ``roots`` the distinct roots (float64 if all
    real, else complex128; real ascending, then complex by real and imaginary
    part), ``multiplicity`` (exact), ``isolating_intervals`` (``(lo, hi)``
    floats rounded outward for a real root, ``(centre, radius)`` for a
    non-real one, each holding exactly one root), ``q``, ``dps``,
    ``cluster_tol`` (the threshold used: for 'auto' the largest distance
    merged into the largest cluster) and ``engine``.
    ``RootsResult.certifies(claimed, multiplicity)`` checks claimed roots.

    Errors: DomainError (zero or constant polynomial), NonFiniteInput,
    UnsupportedType (non-numeric coefficient), InvalidArgument
    (target_digits, cluster_tol), PrecisionLoss (non-real roots without
    mpmath, or a certificate that cannot be closed).
    Laws: roots(p(x/α)) = α·roots(p);  roots(p(x − c)) = roots(p) + c.
    """
    import math

    import numpy as np

    from .._core.errors import DomainError, ResonaError, ShapeError
    from ._exact_roots import certify_polynomial
    from ._solve_v5 import _exact_coeff, _p_strip, _verify_yun_factors, _yun_square_free

    if isinstance(target_digits, bool) or not isinstance(target_digits, (int, np.integer)) or target_digits < 1:
        raise InvalidArgument(f"polynomial_roots_exact: target_digits must be an int >= 1, got {target_digits!r}")
    if not (isinstance(cluster_tol, str) and cluster_tol == "auto"):
        if isinstance(cluster_tol, str) or isinstance(cluster_tol, bool) or not isinstance(
                cluster_tol, (int, float, np.floating, np.integer)) or not (
                math.isfinite(cluster_tol) and cluster_tol > 0):
            raise InvalidArgument(f"polynomial_roots_exact: cluster_tol must be 'auto' or a float > 0, "
                                  f"got {cluster_tol!r}")
    arr = np.asarray(coeffs, dtype=object) if not isinstance(coeffs, np.ndarray) else coeffs
    if arr.ndim != 1:
        raise ShapeError(f"polynomial_roots_exact needs a 1-D coefficient sequence, got shape {arr.shape}")
    try:
        exact = _p_strip([_exact_coeff(c) for c in list(coeffs)])
    except ResonaError as exc:
        raise type(exc)(str(exc).replace("catastrophe_solve", "polynomial_roots_exact")) from None
    if len(exact) < 2:
        raise DomainError("polynomial_roots_exact needs a polynomial of degree >= 1"
                          + (" (got the zero polynomial)" if not exact else ""))
    factors = _yun_square_free(exact)
    _verify_yun_factors(exact, factors)
    res = certify_polynomial(exact, factors, int(target_digits), cluster_tol)

    from fractions import Fraction as _Fr
    from ._records import _ExactComplex, _complex_accept_radius_f64, _isqrt_ceil_frac

    def _safe_float(x):
        try:
            return float(x)
        except OverflowError:
            return -math.inf if x < 0 else math.inf

    def f_down(x):
        v = _safe_float(x)
        if not math.isfinite(v):
            return v
        return float(np.nextafter(v, -np.inf)) if _Fr(v) > x else v

    def f_up(x):
        v = _safe_float(x)
        if not math.isfinite(v):
            return v
        return float(np.nextafter(v, np.inf)) if _Fr(v) < x else v

    f64_separable = True
    reals, cplx = [], []
    for kind, val, m, iv in res["roots"]:
        if kind == "real":
            ex_val = _Fr(val)
            ex_iv = (_Fr(iv[0]), _Fr(iv[1]))
            fv = _safe_float(ex_val)
            flo, fhi = f_down(ex_iv[0]), f_up(ex_iv[1])
            if not (math.isfinite(fv) and math.isfinite(flo) and math.isfinite(fhi)):
                f64_separable = False
            reals.append((ex_val, fv, m, (flo, fhi), ex_iv, ex_iv))
        else:
            c, r2n = iv
            ex_c = (_Fr(c[0]), _Fr(c[1]))
            ex_r2n = _Fr(r2n)
            ex_root = _ExactComplex(ex_c[0], ex_c[1])
            ex_rad_up = _isqrt_ceil_frac(ex_r2n)
            fx, fy = _safe_float(ex_c[0]), _safe_float(ex_c[1])
            cen = complex(fx, fy)
            if not (math.isfinite(fx) and math.isfinite(fy)):
                f64_separable = False
                rad = math.inf
            else:
                off2 = (_Fr(fx) - ex_c[0]) ** 2 + (_Fr(fy) - ex_c[1]) ** 2
                rad = f_up(_isqrt_ceil_frac(off2) + ex_rad_up)
                if not math.isfinite(rad):
                    f64_separable = False
            cplx.append((ex_root, cen, m, (cen, rad), (ex_c, ex_r2n), (ex_root, ex_rad_up)))
    # Sort strictly by exact rational coordinates, never by rounded float64
    reals.sort(key=lambda t: t[0])
    cplx.sort(key=lambda t: (t[0].real, t[0].imag))

    real_pads = []
    if f64_separable:
        for t in reals:
            lo_pad_f = float(np.nextafter(t[3][0], -np.inf))
            hi_pad_f = float(np.nextafter(t[3][1], np.inf))
            if not (math.isfinite(lo_pad_f) and math.isfinite(hi_pad_f)):
                f64_separable = False
                break
            real_pads.append((_Fr(lo_pad_f), _Fr(hi_pad_f)))
    if f64_separable:
        for i in range(len(reals) - 1):
            # Even with 1-ULP certification margin, adjacent float64 intervals must not overlap
            if real_pads[i][1] >= real_pads[i + 1][0] or reals[i][1] >= reals[i + 1][1]:
                f64_separable = False
                break
    if f64_separable and cplx:
        c_accept = []
        for t in cplx:
            cen, rad = t[3]
            r_acc = _complex_accept_radius_f64(cen, rad)
            if not math.isfinite(r_acc):
                f64_separable = False
                break
            c_accept.append((_Fr(cen.real), _Fr(cen.imag), _Fr(r_acc), cen))
        if f64_separable:
            # Pairwise disjointness among complex acceptance discs using the EXACT same radius as certifies()
            for i in range(len(c_accept)):
                cix, ciy, Ri, ceni = c_accept[i]
                for j in range(i + 1, len(c_accept)):
                    cjx, cjy, Rj, cenj = c_accept[j]
                    if ceni == cenj or (cix - cjx) ** 2 + (ciy - cjy) ** 2 <= (Ri + Rj) ** 2:
                        f64_separable = False
                        break
                if not f64_separable:
                    break
                # Strictly non-real complex acceptance discs must not touch the real axis
                if ciy * ciy <= Ri * Ri:
                    f64_separable = False
                    break
                # Also disjoint from every padded real acceptance segment [lo_pad, hi_pad] x {0}
                for lo_j, hi_j in real_pads:
                    dx = (lo_j - cix) if cix < lo_j else ((cix - hi_j) if cix > hi_j else _Fr(0))
                    if dx * dx + ciy * ciy <= Ri * Ri:
                        f64_separable = False
                        break
                if not f64_separable:
                    break

    allr = reals + cplx
    if not f64_separable:
        roots = np.array([t[0] for t in allr], dtype=object)
        iso_ivs = [t[5] for t in allr]
    else:
        if cplx:
            roots = np.array([complex(t[1]) for t in allr], dtype=complex)
        else:
            roots = np.array([t[1] for t in allr], dtype=float)
        iso_ivs = [t[3] for t in allr]
    engine = ("bigint-yun+sturm+krawczyk" + ("+weierstrass-discs" if cplx else "")
              + f" (largest Sturm coefficient {res['sturm_bits']} bits)")
    out_res = RootsResult(roots=roots, q=int(res["q"]), dps=int(res["dps"]), cluster_tol=float(res["threshold"]),
                          multiplicity=np.array([t[2] for t in allr], dtype=int),
                          isolating_intervals=tuple(tuple(iv) for iv in iso_ivs), engine=engine)
    object.__setattr__(out_res, "_exact_intervals", tuple(t[4] for t in allr))
    object.__setattr__(out_res, "_exact_roots", tuple(t[0] for t in allr))
    object.__setattr__(out_res, "_float64_separable", bool(f64_separable))
    return out_res


_GOLDEN = 0.6180339887498949


def nonsmooth_ravine(func, x0, *, memory_rank=32, alpha=2.0, step_rule="ralgb5", stagnation_tol=1e-10,
                     max_iter=1500, max_calls=None, verify_quasidiff=False, kink_tol=1e-10) -> RavineResult:
    """Minimise a nonsmooth function along ravines (space-dilation r-algorithm, limited memory).

    nonsmooth_ravine(func, x0, *, memory_rank=32, alpha=2.0, step_rule='ralgb5',
                     stagnation_tol=1e-10, max_iter=1500, max_calls=None,
                     verify_quasidiff=False, kink_tol=1e-10) -> RavineResult

    ``func(x)`` returns ``(f, g)`` with g any subgradient, or
    ``(f, g_lower, g_upper)`` whose columns span the quasidifferential
    ∂̲f(x) and ∂̄f(x) as convex hulls (the subgradient used is the sum of the
    first columns).  A function object with a method
    ``quasidiff(x, kink_tol) -> (c_lower, G_lower, c_upper, G_upper)``
    supplies the zonotopes c + G[−1, 1]^p of an exact DC structure.

    The metric is Shor's space dilation with coefficient ``alpha > 1`` kept in
    ``memory_rank`` orthonormal columns (two-pass Gram–Schmidt, symmetric
    gauge, exact (p+1)×(p+1) SVD update): memory O(memory_rank·d).
    ``step_rule='ralgb5'`` is the adaptive step along the direction (several
    oracle calls per iteration); ``'cos'`` adapts the step from the cosine of
    consecutive transformed subgradients (one call per iteration).  With
    ``'ralgb5'`` a stall (Shiryaev–Roberts alarm on the best values, or the
    stagnation test) triggers one automatic restart of the step control
    with ``'cos'`` from the best point, keeping the learned metric.

    Stops: 'zero_subgradient' (the transformed subgradient vanished),
    'ftol' (the step fell below the resolution of x), 'stagnation' (over a
    window of max(20, 2·memory_rank) iterations the best value decreased by
    no more than ``stagnation_tol·gap``; 0 disables it), where the gap is
    f_best − f_lower when the oracle advertises a lower bound as an attribute
    ``func.lower_bound``, and otherwise |f_best| plus the window's own
    progress floored at stagnation_tol·|f(x0)|, so the test is relative to the
    value reached and also stops a run whose progress per window fell below
    stagnation_tol²·|f(x0)|),
    'max_iter' (r-algorithm iterations) or 'max_calls' (oracle calls).
    ``converged`` is True only for 'zero_subgradient' (at the best point
    seen) / 'ftol' not refuted by the quasidifferential check; stagnation and the Shiryaev–Roberts flag
    ``stalled`` are diagnostics and never mark convergence.

    ``verify_quasidiff=True`` tests the Demyanov–Rubinov condition
    −∂̄f ⊆ ∂̲f at the result: certified with a DC structure (zonotopes,
    active kinks |lᵢᵀx − bᵢ| ≤ ``kink_tol``-relative, chosen by the object)
    or a triple oracle; with a pair oracle only refuted (``cert_level =
    'refute_only'``) by one-sided difference quotients.  A refuted point
    (e.g. a Clarke saddle, where 0 is a Clarke subgradient) is left once
    along the witness direction and the minimisation continues.
    ``quasidiff`` = {refuted, witness, cert_level, rate}.

    Errors: InvalidArgument (parameters), UnsupportedType (complex or device
    x0), ShapeError, NonFiniteInput.
    Laws: x*(f(· − c), x0 + c) = x*(f, x0) + c;  x*(f(Qᵀ·), Qx0) = Q x*(f, x0).
    """
    import math

    import numpy as np

    from ._quasidiff import dr_inclusion, refute_by_quotients_ladder
    from ._ravine import _Budget, _call, _safe_norm, check_inputs, run_ravine

    x0, memory_rank, alpha, stagnation_tol, max_iter, max_calls, kink_tol = check_inputs(
        func, x0, memory_rank, alpha, step_rule, stagnation_tol, max_iter, max_calls, kink_tol)
    if verify_quasidiff not in (False, True):
        raise InvalidArgument(f"nonsmooth_ravine: verify_quasidiff must be a bool, got {verify_quasidiff!r}")
    d = x0.shape[0]
    budget = _Budget(max_iter, max_calls)
    kw = dict(memory_rank=memory_rank, alpha=alpha, step_rule=step_rule, stagnation_tol=stagnation_tol,
              max_iter=max_iter, max_calls=max_calls, budget=budget)
    run = run_ravine(func, x0, **kw)
    stalled = run["stalled"]
    qd = None

    def check(x):
        """Quasidifferential check at x (oracle calls counted)."""
        if not budget.calls_left():
            return dict(refuted=False, witness=None, cert_level="refute_only", rate=0.0)
        f, g, extra = _call(func, x, d)
        budget.calls += 1
        dc = getattr(func, "quasidiff", None)
        if callable(dc):
            cl, Gl, cu, Gu = dc(x, kink_tol)
            lower = ("zono", np.asarray(cl, float).reshape(d), np.asarray(Gl, float).reshape(d, -1))
            upper = ("zono", np.asarray(cu, float).reshape(d), np.asarray(Gu, float).reshape(d, -1))
            res = dr_inclusion(lower, upper)
            level = "dc" if res["complete"] else "refute_only"
            return dict(refuted=not res["stationary"], witness=res["witness"], cert_level=level, rate=res["rate"])
        if extra is not None:
            res = dr_inclusion(("hull", extra[0]), ("hull", extra[1]))
            return dict(refuted=not res["stationary"], witness=res["witness"], cert_level="quasidiff_oracle",
                        rate=res["rate"])
        t = math.sqrt(_EPS) * max(_safe_norm(x), run["h_scale"])

        def fun(y):
            if not budget.calls_left():
                return None
            budget.calls += 1
            return _call(func, y, d)[0]
        res = refute_by_quotients_ladder(fun, x, f, g, t, kink_tol)
        return dict(refuted=res["refuted"], witness=res["witness"], cert_level="refute_only", rate=res["rate"],
                    _step=res["step"])

    if verify_quasidiff:
        qd = check(run["x_best"])
        for _esc in range(4):
            if not (qd["refuted"] and budget.iters_left() and budget.calls_left()):
                break
            # Leave the false stationary point along the strict descent witness (backtracking +
            # forward doubling search comparing f(x + t*w) < f(x) directly) and continue minimising.
            x = run["x_best"]
            f_prev, x_prev = run["f_best"], x
            w = qd["witness"]
            t0 = qd.pop("_step", None) or math.sqrt(_EPS) * max(_safe_norm(x), run["h_scale"])
            t = t0
            x_esc, f_esc = x, math.inf
            decreased = False
            for _ in range(64):
                if not budget.calls_left():
                    break
                x_try = x + t * w
                f1 = _call(func, x_try, d)[0]
                budget.calls += 1
                if f1 < f_esc:
                    x_esc, f_esc = x_try, f1
                if f1 < f_prev:
                    decreased = True
                    break
                if t < 1e-300 * max(_safe_norm(x), 1e-300):
                    break
                t *= 2.0 ** -16
            if not decreased and budget.calls_left():
                tu = t0 * 16.0
                t_cap = 1e6 * max(_safe_norm(x), run["h_scale"], 1.0)
                for _ in range(32):
                    if not budget.calls_left() or tu > t_cap:
                        break
                    x_try = x + tu * w
                    fu = _call(func, x_try, d)[0]
                    budget.calls += 1
                    if fu < f_esc:
                        x_esc, f_esc = x_try, fu
                    if fu < f_prev:
                        t = tu
                        decreased = True
                        break
                    tu *= 16.0
            ft = f_esc if decreased else None
            for _ in range(200):
                if not budget.calls_left():
                    break
                x_try = x + 2.0 * t * w
                f2 = _call(func, x_try, d)[0]
                budget.calls += 1
                if ft is not None and not f2 < ft:
                    break
                if ft is None and not f2 < f_prev:
                    break
                t, ft = 2.0 * t, f2
                if f2 < f_esc:
                    x_esc, f_esc = x_try, f2
            if budget.iters_left() and budget.calls_left():
                # First step shorter than the escape and not a dyadic fraction of it, so the
                # r-algorithm cannot step straight back onto the refuted point.
                x_start = x_esc if f_esc < f_prev else (x + t * w)
                run = run_ravine(func, x_start, h0=t * _GOLDEN, **kw)
                stalled = stalled or run["stalled"]
                if f_esc < run["f_best"]:
                    run["x_best"], run["f_best"] = x_esc, f_esc
                if f_prev < run["f_best"]:
                    run["x_best"], run["f_best"] = x_prev, f_prev
                if budget.calls_left():
                    qd = check(run["x_best"])
                else:
                    run["stop_reason"] = "max_calls"
                    qd = dict(refuted=False, witness=None, cert_level="refute_only", rate=0.0)
                    break
                if not (run["f_best"] < f_prev):
                    break
            else:
                if f_esc < run["f_best"]:
                    run["x_best"], run["f_best"] = x_esc, f_esc
                run["stop_reason"] = "max_calls" if not budget.calls_left() else "max_iter"
                break
    if qd is not None:
        qd.pop("_step", None)
    reason = run["stop_reason"]
    converged = (reason in ("zero_subgradient", "ftol") and run.get("zero_at_best", True)
                 and not (qd is not None and qd["refuted"]))
    return RavineResult(x=run["x_best"], f=float(run["f_best"]), iterations=budget.iters, calls=budget.calls,
                        stop_reason=reason, converged=bool(converged), stalled=bool(stalled), quasidiff=qd,
                        memory_floats=int(run["metric"].memory_floats))


def spectral_complexity(spectrum, *, eps=1e-8, rtol=None):
    """Cost of a spectral read: how many Krylov steps resolve an operator with this spectrum.

    spectral_complexity(spectrum, *, eps=1e-8, rtol=None) -> dict

    ``spectrum``: a 1-D array of real eigenvalues, or an object with
    ``nodes`` and ``weights`` (a quadrature spectrum; weights are taken as
    multiplicities up to a common factor).  Returns a dict

        n                 number of eigenvalues (sum of weights for a measure)
        effective_rank    (Σ|λ|)² / Σλ²  ∈ [1, n]   (participation number)
        distinct_levels   eigenvalues distinct to ``rtol`` (default n·eps₆₄)
                          relative to max|λ|: Krylov terminates within that many steps
        condition         max|λ| / min|λ|  (inf with a zero eigenvalue)
        definite          all eigenvalues of one sign
        krylov_steps      steps to reduce the residual by ``eps``: the conjugate-
                          gradient A-norm bound 2((√κ−1)/(√κ+1))^k ≤ eps (requiring
                          k ≥ 2 whenever the exact 1-step Kantorovich Euclidean
                          residual (κ−1)/(2√κ) > eps) when definite, the MINRES
                          bound 2((κ−1)/(κ+1))^⌊k/2⌋ ≤ eps when indefinite,
                          capped by ``distinct_levels``

    Scale invariant (λ → cλ leaves every entry unchanged).
    Errors: ShapeError (empty / not 1-D), DomainError (non-positive total weight),
    NonFiniteInput, UnsupportedType (complex eigenvalues),
    InvalidArgument (eps ∉ (0, 1), rtol < 0).
    """
    import math

    import numpy as np

    from .._core.errors import DomainError, NonFiniteInput, ShapeError, UnsupportedType

    known_n = None
    if hasattr(spectrum, "nodes") and hasattr(spectrum, "weights"):
        lam = np.asarray(spectrum.nodes)
        w = np.asarray(spectrum.weights, dtype=float)
        known_n = getattr(spectrum, "N", None)
        if known_n is None:
            known_n = getattr(spectrum, "n", None)
    else:
        lam = np.asarray(spectrum)
        w = None
    if np.iscomplexobj(lam):
        raise UnsupportedType("spectral_complexity needs real eigenvalues")
    if lam.dtype.kind not in "biuf":
        raise UnsupportedType(f"spectral_complexity: eigenvalues of dtype {lam.dtype}")
    lam = lam.astype(float)
    if lam.ndim != 1 or lam.size == 0:
        raise ShapeError(f"spectral_complexity needs a non-empty 1-D spectrum, got shape {lam.shape}")
    w_was_none = w is None
    if w_was_none:
        w = np.ones_like(lam)
    elif w.shape != lam.shape:
        raise ShapeError("spectral_complexity: weights and nodes differ in shape")
    if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(w))):
        raise NonFiniteInput("spectral_complexity: non-finite eigenvalue or weight")
    if np.any(w < 0.0):
        raise DomainError("spectral_complexity: weights must be non-negative")
    if isinstance(eps, (bool, np.bool_)) or not (isinstance(eps, (int, float, np.floating, np.integer)) and 0 < eps < 1):
        raise InvalidArgument(f"spectral_complexity: eps must lie in (0, 1), got {eps!r}")
    keep = w > 0.0
    lam, w = lam[keep], w[keep]
    if w.size == 0:
        raise DomainError("spectral_complexity: spectrum has zero total weight")
    w_max = float(np.max(w))
    w_scaled = w / w_max
    wn = w_scaled / float(np.sum(w_scaled))
    if known_n is not None:
        n = int(known_n)
    elif w_was_none:
        n = int(lam.size)
    else:
        n_eff = float(1.0 / float(np.min(wn)))
        n = int(round(n_eff)) if np.allclose(wn, wn[0]) else n_eff
    if rtol is None:
        rtol = max(int(known_n) if known_n is not None else lam.size, 1) * _EPS
    if not rtol >= 0:
        raise InvalidArgument(f"spectral_complexity: rtol must be >= 0, got {rtol!r}")
    a = np.abs(lam)
    amax = float(a.max())
    if amax > 0.0:
        a_u = a / amax
        m1 = float(wn @ a_u)
        m2 = float(wn @ (a_u * a_u))
        eff_raw = float(n) * (m1 * m1 / m2) if m2 > 0.0 else 0.0
        eff = float(min(max(eff_raw, 1.0), float(n))) if known_n is not None else eff_raw
    else:
        eff = 0.0
    srt = np.sort(lam)
    distinct = 1 + int(np.sum(np.diff(srt) > rtol * amax)) if amax > 0.0 else 1
    if known_n is not None:
        distinct = min(distinct, int(known_n))
    amin = float(a.min())
    cond = (amax / amin) if amin > 0.0 else math.inf
    definite = bool(np.all(lam > 0.0) or np.all(lam < 0.0))
    if amax == 0.0:
        steps = 0
    elif not math.isfinite(cond):
        steps = distinct
    else:
        if definite:
            sk = math.sqrt(cond)
            rate = (sk - 1.0) / (sk + 1.0)
            per = 1
        else:
            sk = 1.0
            rate = (cond - 1.0) / (cond + 1.0)
            per = 2
        if rate <= 0.0:
            k = per
        elif rate < 1.0:
            k = per * math.ceil(math.log(eps / 2.0) / math.log(rate))
            if definite and k <= 1 and (cond - 1.0) / (2.0 * sk) > eps:
                k = 2
        else:
            k = distinct
        steps = int(min(max(k, 1), distinct))
    return dict(n=n, effective_rank=eff, distinct_levels=distinct, condition=cond, definite=definite,
                krylov_steps=steps)


_ITERS_WARNED = []


def rayleigh_polish(A, sigma, *, N=None, max_iter=6, tol=0.0, v0=None, seed=0, symmetric=True, **legacy):
    """Refine an eigenvalue estimate σ to a nearby true eigenvalue (Rayleigh-quotient iteration).

    rayleigh_polish(A, sigma, *, max_iter=6, tol=0.0, ...) -> RayleighResult

    ``A``: a dense matrix, a scipy sparse matrix, an object with ``matvec``
    (and ``rmatvec``) and ``shape``, or a callable matvec with ``N``.
    ``max_iter`` caps the shifted solves; ``tol`` stops early once the
    Rayleigh quotient changes by at most ``tol·max(1, |λ|)``; ``v0`` /
    ``seed`` the start vector; ``symmetric=False`` for a general operator
    (two-sided quotient when the adjoint is available).

    Returns a ``RayleighResult``: a float (the eigenvalue) carrying
    ``iterations`` (shifted solves spent), ``residual`` = ‖Av − λv‖/s with
    unit v and s the largest ‖Aw‖ seen over the iterates (a scale-free
    residual), ``converged`` = residual ≤ max(tol, 256·eps) and
    ``stop_reason`` 'converged' | 'budget'.
    The 5.2.1 spelling ``iters=`` is accepted for ``max_iter``.
    Errors: InvalidArgument, ShapeError (not square / batched), DomainError
    (declared symmetric but not), OperatorAccessError (callable without N),
    UnsupportedType (device arrays).
    Laws: λ(A + cI, σ + c) = λ + c;  λ(αA, ασ) = αλ;  λ(−A, −σ) = −λ;  λ(QAQᵀ, σ) = λ.
    """
    import numpy as np

    from .._core._backend import _xp
    from .._core.errors import ShapeError, UnsupportedType
    from ._records import RayleighResult
    from ._solve_v5 import _rayleigh_run
    if legacy:
        if set(legacy) != {"iters"}:
            raise TypeError(f"rayleigh_polish() got unexpected keyword arguments {sorted(legacy)}")
        if not _ITERS_WARNED:
            import warnings
            _ITERS_WARNED.append(True)
            warnings.warn("rayleigh_polish(iters=...) is deprecated since resona 6.0.0; use max_iter=",
                          DeprecationWarning, stacklevel=2)
        max_iter = legacy["iters"]
    if _xp(A) is not None:
        raise UnsupportedType("rayleigh_polish works on host operators; pass a numpy array or a matvec")
    if (hasattr(A, "matvec") and hasattr(A, "shape")) or hasattr(A, "tocsr"):
        M = A
        if len(M.shape) != 2 or M.shape[0] != M.shape[1]:
            raise ShapeError(f"rayleigh_polish needs a square operator, got shape {M.shape}")
        N = int(M.shape[0])
        fwd = M.matvec if hasattr(M, "matvec") else (lambda x, M=M: M @ x)
        adj = getattr(M, "rmatvec", None)
        if adj is None and hasattr(M, "tocsr"):
            MH = M.conj().T.tocsr()
            adj = lambda x, MH=MH: MH @ x    # noqa: E731

        def A(x, fwd=fwd):                    # noqa: E306
            return np.asarray(fwd(x)).reshape(-1)
        if adj is not None:
            A.rmatvec = lambda x, adj=adj: np.asarray(adj(x)).reshape(-1)
    elif not callable(A):
        arr = np.asarray(A)
        if arr.ndim != 2:
            raise ShapeError(f"rayleigh_polish needs one square matrix (no batch axes), got shape {arr.shape}")
    lam, info = _rayleigh_run(A, sigma, N, max_iter, v0, seed, tol, symmetric, stacklevel=3, scale_free=True)
    scale = info["scale"]
    resid = info["residual"] / scale if scale > 0 else (0.0 if info["residual"] == 0 else float("inf"))
    converged = bool(resid <= max(float(tol), 256 * _EPS))
    return RayleighResult(lam, iterations=int(info["solves"]), converged=converged,
                          stop_reason="converged" if converged else "budget", residual=float(resid))
