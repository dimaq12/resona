"""Limited-memory space-dilation r-algorithm for nonsmooth ravines.

Shor's r-algorithm in root form:

    g~ = Bᵀg,   x⁺ = x − h·B g~/‖g~‖,
    ξ = Bᵀ(g⁺ − g)/‖·‖,   B⁺ = B·R_β(ξ),   R_β(ξ) = I + (β − 1)ξξᵀ,   β = 1/α.

The trajectory depends on B only through H = BBᵀ, so B may be replaced by any
B·V with V orthogonal.  The metric below keeps the symmetric representative

    B = I + Q(Σ − I)Qᵀ,   QᵀQ = I_p,   Σ = diag(s₁ ≤ … ≤ s_p) ⊂ (0, 1],

in ambient coordinates.  Each dilation is applied exactly through a
(p+1)×(p+1) SVD whose right factor is dropped (it only rotates the gauge).
When p + 1 exceeds the memory rank m, the singular value closest to 1 (the
flattest direction) is released.  New directions are orthogonalised by
two-pass Gram–Schmidt: a single pass loses orthogonality when ξ lies almost
in span(Q), and the metric then drifts away from the dense algorithm.
Singular values are stored as roots s, not s², so contractions down to
1e-300 keep a full mantissa.  Memory is two d×(m+1) buffers: O(m·d).
"""
from __future__ import annotations

import math

import numpy as np

from .._core._cgs2 import cgs2
from .._core.errors import InvalidArgument, NonFiniteInput, ShapeError, UnsupportedType

__all__ = ["SpectralAmbientMetric", "run_ravine", "shiryaev_roberts_alarm"]

_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).tiny)


def _safe_norm(v) -> float:
    n = float(np.linalg.norm(v))
    if 1e-140 < n < 1e140:
        return n
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return 0.0
    m = float(np.max(np.abs(v)))
    if m == 0.0 or not math.isfinite(m):
        return m
    return m * float(np.linalg.norm(v / m))


class SpectralAmbientMetric:
    """Polar-gauge limited-memory metric B = I + Q(diag(s) − I)Qᵀ (O(m·d) floats)."""

    def __init__(self, d, m, alpha=2.0, rho_tol=1e-14, reorth_every=50):
        self.d, self.m = int(d), int(m)
        self.beta = 1.0 / float(alpha)
        self.rho_tol = rho_tol
        self.reorth_every = reorth_every
        self._bufs = [np.zeros((self.d, self.m + 1)), np.zeros((self.d, self.m + 1))]
        self._cur = 0
        self.p = 0
        self.s = np.zeros(0)
        self.n_updates = 0
        self.n_truncations = 0
        self.max_trunc_defect = 0.0

    @property
    def Q(self):
        return self._bufs[self._cur][:, : self.p]

    def Bv(self, v):
        if self.p == 0:
            return np.array(v, dtype=float, copy=True)
        Q = self.Q
        return v + Q @ ((self.s - 1.0) * (Q.T @ v))

    BT = Bv      # symmetric representative of the gauge class

    def update(self, xi):
        p = self.p
        buf = self._bufs[self._cur]
        nxi = _safe_norm(xi)
        r, c = cgs2(buf[:, :p], xi)
        rho = _safe_norm(r)
        if rho > self.rho_tol * max(1.0, nxi) and p < self.m + 1:
            buf[:, p] = r / rho
            u = np.append(c, rho)
            dext = np.append(self.s, 1.0)
            pe = p + 1
        else:
            u = np.asarray(c, dtype=float)
            dext = self.s.copy()
            pe = p
        nu = _safe_norm(u)
        if pe == 0 or nu == 0.0:
            self.n_updates += 1
            return
        u = u / nu
        # exact restriction of B·R_β(ξ) to span(Q_ext): diag(s, 1)(I + (β − 1)uuᵀ)
        M = dext[:, None] * (np.eye(pe) + (self.beta - 1.0) * np.outer(u, u))
        U, sv, _ = np.linalg.svd(M)            # right factor dropped: BBᵀ is gauge invariant
        order = np.argsort(sv, kind="stable")
        U, sv = U[:, order], sv[order]
        keep = min(pe, self.m)
        if keep < pe:
            self.max_trunc_defect = max(self.max_trunc_defect, float(np.max(np.abs(1.0 - sv[keep:]))))
            self.n_truncations += 1
        other = self._bufs[1 - self._cur]
        np.matmul(buf[:, :pe], U[:, :keep], out=other[:, :keep])
        self._cur = 1 - self._cur
        self.p = keep
        self.s = np.minimum(sv[:keep], 1.0)
        self.n_updates += 1
        if self.reorth_every and self.n_updates % self.reorth_every == 0 and self.p > 0:
            Q = self._bufs[self._cur][:, : self.p]
            Qn, R = np.linalg.qr(Q)
            sg = np.sign(np.diag(R))
            sg[sg == 0] = 1.0
            Q[:, :] = Qn * sg

    def ortho_defect(self):
        Q = self.Q
        return float(np.max(np.abs(Q.T @ Q - np.eye(self.p)))) if self.p else 0.0

    def H(self):
        """Dense H = BBᵀ (diagnostics on small d only)."""
        Bm = np.eye(self.d) + self.Q @ ((self.s - 1.0)[:, None] * self.Q.T)
        return Bm @ Bm

    @property
    def memory_floats(self):
        return 2 * self.d * (self.m + 1) + self.m


# ------------------------------------------------------------------ Shiryaev–Roberts stall diagnostic
def shiryaev_roberts_alarm(F, A=1000.0, rho=0.1, floor=1e-12):
    """Stall alarm on a non-increasing best-value series F_0 ≥ F_1 ≥ … (block samples).

    The residual series is read retroactively against the current best,
    r_s = F_s − F_t + τ (τ at the rounding level of F), so that a geometric
    approach to the minimum keeps contracting while a plateau turns into a
    run of zero log-increments.  On x_s = ln(r_{s+1}/r_s) the statistic
    R_s = (1 + R_{s−1})·f₁(x_s)/f₀(x_s) compares the rate calibrated on the
    head, f₀ = N(μ₀, σ²), with a rate collapsed to ρ·μ₀; R_s ≥ A raises the
    alarm (mean run length to a false alarm ≥ A under f₀).  An alarm with
    |F_t| ≤ floor·|F_0| is discarded: that is the rounding floor of a zero
    minimum, i.e. convergence.  Returns True when the alarm stands.
    """
    F = np.asarray(F, dtype=float)
    n = len(F)
    if n < 6:
        return False
    Ft = F[-1]
    if abs(Ft) <= floor * abs(F[0]):
        return False
    fscale = max(abs(F[0]), abs(Ft))
    tau = (4.0 * _EPS * fscale + 1e-300) if fscale > 1e-250 else max(4.0 * _EPS * fscale, _TINY * _EPS)
    r = np.maximum(F - Ft, 0.0) + tau
    x = np.clip(np.diff(np.log(r)), -50.0, 50.0)
    h = int(max(3, min(10, n // 5)))
    head = x[:h]
    mu0 = float(np.median(head))
    sig = max(float(np.median(np.abs(head - mu0))) * 1.4826, 0.1 * abs(mu0), 0.05)
    if mu0 >= -1e-3:
        return True
    mu1 = rho * mu0
    R = 0.0
    for t in range(h, len(x)):
        ll = ((x[t] - mu0) ** 2 - (x[t] - mu1) ** 2) / (2.0 * sig * sig)
        R = (1.0 + R) * math.exp(min(ll, 700.0))
        if R >= A:
            return True
    return False


# ------------------------------------------------------------------ oracle handling
def _call(func, x, d):
    """Evaluate the oracle: (f, g) or (f, g_lower, g_upper).  Returns (f, g, extra)."""
    out = func(x)
    if not isinstance(out, tuple) or len(out) not in (2, 3):
        raise ShapeError("nonsmooth_ravine: func(x) must return (f, g) or (f, g_lower, g_upper)")
    f = out[0]
    if np.iscomplexobj(f):
        raise UnsupportedType("nonsmooth_ravine: func returned a complex value")
    f = float(f)
    if len(out) == 2:
        g = np.asarray(out[1])
        extra = None
    else:
        gl, gu = np.asarray(out[1]), np.asarray(out[2])
        gl = gl.reshape(d, -1) if gl.size else gl
        gu = gu.reshape(d, -1) if gu.size else np.zeros((d, 0))
        if gl.ndim != 2 or gl.shape[0] != d or gl.shape[1] < 1:
            raise ShapeError("nonsmooth_ravine: g_lower must be (d,) or (d, k) with k >= 1")
        if gu.ndim != 2 or gu.shape[0] != d:
            raise ShapeError("nonsmooth_ravine: g_upper must be (d,) or (d, k)")
        g = gl[:, 0] + (gu[:, 0] if gu.shape[1] else 0.0)
        extra = (gl, gu)
    if np.iscomplexobj(g):
        raise UnsupportedType("nonsmooth_ravine: func returned a complex subgradient")
    g = np.asarray(g, dtype=float).reshape(-1)
    if g.shape != (d,):
        raise ShapeError(f"nonsmooth_ravine: subgradient has shape {g.shape}, expected ({d},)")
    return f, g, extra


class _Budget:
    def __init__(self, max_iter, max_calls):
        self.max_iter, self.max_calls = max_iter, max_calls
        self.iters = 0
        self.calls = 0

    def calls_left(self):
        return self.max_calls is None or self.calls < self.max_calls

    def iters_left(self):
        return self.iters < self.max_iter


def _initial_step(f0, g0, x0):
    """Scale-covariant first step (units of x): |f₀|/‖g₀‖, else ‖x₀‖, else 1."""
    ng = _safe_norm(g0)
    if f0 != 0.0 and ng > 0.0:
        with np.errstate(over="ignore", under="ignore"):
            ratio = abs(f0) / ng
        if math.isfinite(ratio) and ratio > 0.0:
            return ratio
    nx = _safe_norm(x0)
    return nx if nx > 0.0 else 1.0


def _stagnated(f_start, f_now, f_lower, tol, f0=None):
    """No decrease of f_best by more than tol·gap over the window.

    The gap is f_best − f_lower when a lower bound is known; otherwise it is
    estimated by |f_best| plus the window's own progress, so the test is
    relative to the value reached and still fires (Δ = 0) when f_best = 0.
    Without a lower bound the estimate is floored at tol·|f(x0)| (``f0``): a
    run whose window progress fell below tol²·|f(x0)| has stalled at the
    resolution the tolerance asks for, measured from the start."""
    delta = f_start - f_now
    if f_lower is not None:
        gap = abs(f_now - f_lower)
    else:
        gap = abs(f_now) + delta
        if f0 is not None:
            gap = max(gap, tol * abs(f0))
    return delta <= tol * max(gap, _TINY)


def _phase(func, d, x, f, g, h, metric, rule, budget, state, stag_tol, window, block, allow_restart):
    """One r-algorithm run with a fixed step rule.  Returns (x, f, g, h, reason) where reason is
    'zero_subgradient' | 'ftol' | 'stagnation' | 'max_iter' | 'max_calls' | 'restart'."""
    q1, q2, nh, max_ls = 1.0, 1.1, 3, 500
    q_up, q_down, cos_hi = 1.2, 0.5, 0.1
    gt = metric.BT(g)
    ngt = _safe_norm(gt)
    if ngt == 0.0:
        return x, f, g, h, "zero_subgradient"
    dx = (metric.Bv(gt) / ngt) if (1e-140 < ngt < 1e140) else metric.Bv(gt / ngt)
    hist = [state["f_best"]]           # f_best per iteration (stagnation window)
    blocks = [state["f_best"]]         # f_best per `block` oracle calls (SR series)
    next_block = budget.calls + block

    def record(fx, xx):
        if fx < state["f_best"]:
            state["f_best"], state["x_best"] = fx, xx.copy()

    while True:
        if not budget.iters_left():
            return x, f, g, h, "max_iter"
        if not budget.calls_left():
            return x, f, g, h, "max_calls"
        if rule == "ralgb5":
            ls = 0
            while True:
                x = x - h * dx
                f1, g1, _ = _call(func, x, d)
                budget.calls += 1
                ls += 1
                if not math.isfinite(f1):
                    raise NonFiniteInput("nonsmooth_ravine: func returned a non-finite value")
                record(f1, x)
                dir_dot = float(g1 @ dx)
                if dir_dot == 0.0 or not math.isfinite(dir_dot):
                    ng1 = _safe_norm(g1)
                    dir_dot = float((g1 / ng1) @ dx) if ng1 > 0.0 else 0.0
                if dir_dot <= 0.0 or not budget.calls_left() or ls >= max_ls:
                    break
            if ls == 1:
                h *= q1
            elif ls > nh:
                h *= q2
            gt1 = metric.BT(g1)
        else:
            x = x - h * dx
            f1, g1, _ = _call(func, x, d)
            budget.calls += 1
            if not math.isfinite(f1):
                raise NonFiniteInput("nonsmooth_ravine: func returned a non-finite value")
            record(f1, x)
            gt1 = metric.BT(g1)
            ngt1_c = _safe_norm(gt1)
            if 1e-140 < ngt < 1e140 and 1e-140 < ngt1_c < 1e140:
                cs = float(gt1 @ gt) / max(ngt1_c * ngt, 1e-300)
            else:
                cs = float((gt1 / ngt1_c) @ (gt / ngt)) if (ngt1_c > 0.0 and ngt > 0.0) else 0.0
            if cs > cos_hi:
                h *= q_up
            elif cs <= 0.0:
                h *= q_down
        budget.iters += 1
        step = h * _safe_norm(dx)
        rvec = gt1 - gt                          # Bᵀ(g⁺ − g) in the current metric
        nr = _safe_norm(rvec)
        if nr > 0.0:
            metric.update(rvec / nr)
        f, g = f1, g1
        gt = metric.BT(g)
        ngt = _safe_norm(gt)
        if ngt == 0.0:
            # a zero subgradient at a point worse than the best one seen is a Clarke point of a
            # nonconvex f (a saddle or a maximum), not the answer
            state["zero_at_best"] = not (f > state["f_best"])
            return x, f, g, h, "zero_subgradient"
        dx = (metric.Bv(gt) / ngt) if (1e-140 < ngt < 1e140) else metric.Bv(gt / ngt)
        # step collapsed below the resolution of x: a fixed point to working precision
        if step <= _EPS * max(_safe_norm(x), 1e-300):
            return x, f, g, h, "ftol"
        hist.append(state["f_best"])
        while budget.calls >= next_block:
            blocks.append(state["f_best"])
            next_block += block
            if not state["stalled_now"] and shiryaev_roberts_alarm(blocks):
                state["stalled"] = True
                state["stalled_now"] = True
                if allow_restart:
                    return x, f, g, h, "restart"
        if stag_tol > 0.0 and len(hist) > window and _stagnated(hist[-1 - window], hist[-1],
                                                                state["f_lower"], stag_tol, state["f0"]):
            return x, f, g, h, ("restart" if allow_restart else "stagnation")


def lower_bound_of(func):
    """A known lower bound f_lower ≤ inf f advertised by the oracle (attribute ``lower_bound``)."""
    lb = getattr(func, "lower_bound", None)
    if lb is None:
        return None
    try:
        lb = float(lb)
    except (TypeError, ValueError):
        raise InvalidArgument(f"nonsmooth_ravine: func.lower_bound must be a real number, got {lb!r}")
    if not math.isfinite(lb):
        raise InvalidArgument("nonsmooth_ravine: func.lower_bound must be finite")
    return lb


def run_ravine(func, x0, *, memory_rank, alpha, step_rule, stagnation_tol, max_iter, max_calls,
               budget=None, h0=None):
    """Driver: the chosen rule, then (for 'ralgb5') one automatic restart with 'cos' on a stall.

    Returns a dict with x_best, f_best, stop_reason, stalled, budget, h_scale, last_g, metric.
    """
    x = np.array(x0, dtype=float, copy=True)
    d = x.shape[0]
    budget = budget or _Budget(max_iter, max_calls)
    metric = SpectralAmbientMetric(d, memory_rank, alpha)
    if not budget.calls_left():
        return dict(x_best=x, f_best=math.inf, stop_reason="max_calls", stalled=False,
                    zero_at_best=False, budget=budget, h_scale=h0 or 1.0, metric=metric, rule=step_rule)
    with np.errstate(over="ignore", under="ignore"):
        f, g, _ = _call(func, x, d)
        budget.calls += 1
        if not math.isfinite(f) or not np.all(np.isfinite(g)):
            raise NonFiniteInput("nonsmooth_ravine: func(x0) is not finite")
        if h0 is None:
            h0 = _initial_step(f, g, x)
        state = dict(f0=f, f_best=f, x_best=x.copy(), stalled=False, stalled_now=False,
                     f_lower=lower_bound_of(func))
        window = max(20, 2 * int(memory_rank))
        block = 25
        rule = step_rule
        restart_left = step_rule == "ralgb5"
        h = h0
        while True:
            x, f, g, h, reason = _phase(func, d, x, f, g, h, metric, rule, budget, state, stagnation_tol,
                                        window, block, restart_left)
            if reason != "restart":
                break
            if not budget.calls_left():
                reason = "max_calls"
                break
            if not budget.iters_left():
                reason = "max_iter"
                break
            # one automatic restart of the step control: 'cos' rule from the best point so far.
            # The learned metric and the current step are kept (a fresh metric would have to
            # relearn the ravine and, measured on exact-penalty ravines, never does in budget).
            restart_left = False
            rule = "cos"
            state["stalled_now"] = False
            x = state["x_best"].copy()
            f, g, _ = _call(func, x, d)
            budget.calls += 1
    return dict(x_best=state["x_best"], f_best=state["f_best"], stop_reason=reason, stalled=state["stalled"],
                zero_at_best=state.get("zero_at_best", True),
                budget=budget, h_scale=h0, metric=metric, rule=rule)


def check_inputs(func, x0, memory_rank, alpha, step_rule, stagnation_tol, max_iter, max_calls, kink_tol):
    from .._core._backend import _xp
    if not callable(func):
        raise InvalidArgument("nonsmooth_ravine: func must be callable x -> (f, g)")
    if _xp(x0) is not None:
        raise UnsupportedType("nonsmooth_ravine works on host (numpy) arrays; pass x0 as a numpy array")
    x = np.asarray(x0)
    if np.iscomplexobj(x):
        raise UnsupportedType("nonsmooth_ravine minimises a real function of a real vector; complex x0")
    if x.dtype.kind not in "biuf":
        raise UnsupportedType(f"nonsmooth_ravine: x0 of dtype {x.dtype} is not real numeric")
    if x.ndim != 1 or x.shape[0] < 1:
        raise ShapeError(f"nonsmooth_ravine needs x0 of shape (d,), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise NonFiniteInput("nonsmooth_ravine: x0 has non-finite entries")

    def _int(v, lo, name):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < lo:
            raise InvalidArgument(f"nonsmooth_ravine: {name} must be an int >= {lo}, got {v!r}")
        return int(v)
    memory_rank = _int(memory_rank, 1, "memory_rank")
    max_iter = _int(max_iter, 0, "max_iter")
    if max_calls is not None:
        max_calls = _int(max_calls, 1, "max_calls")
    if not (isinstance(alpha, (int, float, np.floating, np.integer)) and math.isfinite(alpha) and alpha > 1):
        raise InvalidArgument(f"nonsmooth_ravine: alpha must be a finite float > 1, got {alpha!r}")
    if step_rule not in ("ralgb5", "cos"):
        raise InvalidArgument(f"nonsmooth_ravine: step_rule must be 'ralgb5' or 'cos', got {step_rule!r}")
    for name, v in (("stagnation_tol", stagnation_tol), ("kink_tol", kink_tol)):
        if not (isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(v) and v >= 0):
            raise InvalidArgument(f"nonsmooth_ravine: {name} must be a finite float >= 0, got {v!r}")
    return x.astype(float), memory_rank, float(alpha), float(stagnation_tol), max_iter, max_calls, float(kink_tol)
