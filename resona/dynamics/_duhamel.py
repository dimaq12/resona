"""Exact reverse-mode gradient of an n-step composition (discrete Duhamel formula).

For u_{k+1} = Φ(u_k, dt, θ) and L(θ) = Re⟨c, u_n⟩ the discrete Duhamel identity

    Z^n − Y^n = Σ_{k=0}^{n−1} Z^{n−1−k} (Z − Y) Y^k

differentiated at Z → Y gives d(Y^n) = Σ_k Y^{n−1−k} dY Y^k, i.e. the backward
sweep

    w_n = c,   (w_k, g_k) = vjp(u_k, dt, θ, w_{k+1}),   dL/dθ = Σ_k g_k,

which is the exact gradient of the n-step map (no time-discretisation error of
its own).  ``memory='checkpoint'`` keeps every s-th state (s = ⌈√n⌉) and replays
each segment during the sweep; the replay must reproduce the stored states bit
for bit, so the gradient is bitwise the one of ``memory='full'``.
"""
from __future__ import annotations

import inspect
import math

import numpy as np

from .._core._backend import _host, _norm, _put, _rvdot, _xp
from .._core._richardson import expansion_orders, observed_orders, orders_consistent, richardson_tableau
from .._core.errors import DemandViolated, InvalidArgument, NonFiniteInput, ShapeError
from ._records import DuhamelCertificate, DuhamelGradResult

__all__ = ["duhamel_grad"]

_DIR_TOL = 1e-6          # directional-check acceptance
_FD_MARGIN = 3.0         # a discrepancy within this multiple of the difference's own error passes
_EPS = float(np.finfo(float).eps)


class _Store:
    """Counts the state vectors held at once."""

    def __init__(self):
        self.live = 0
        self.peak = 0

    def add(self, k=1):
        self.live += k
        self.peak = max(self.peak, self.live)

    def drop(self, k=1):
        self.live -= k


def _same_bits(a, b) -> bool:
    if a is b:
        return True
    A, B = np.asarray(_host(a)), np.asarray(_host(b))
    return A.shape == B.shape and A.dtype == B.dtype and bool(np.array_equal(A, B))


def _accumulate(g, gk):
    return gk if g is None else g + gk


_RIC_W_CACHE: dict = {}


def _richardson_weights(exp_orders, levels: int) -> tuple:
    key = (tuple(exp_orders), int(levels))
    w = _RIC_W_CACHE.get(key)
    if w is None:
        eye_m = np.eye(levels + 2)
        w = tuple(float(richardson_tableau(eye_m[j], exp_orders)[levels][-1])
                  for j in range(levels + 2))
        _RIC_W_CACHE[key] = w
    return w


def _copy_state(u):
    if isinstance(u, np.ndarray):
        return u.copy()
    if hasattr(u, "clone"):
        return u.clone()
    if hasattr(u, "copy"):
        return u.copy()
    xp = _xp(u)
    if xp is not None:
        return xp.mod.asarray(u, copy=True)
    return np.array(u, copy=True)


def _state_finite(u) -> bool:
    if isinstance(u, np.ndarray):
        return bool(np.isfinite(u).all())
    xp = _xp(u)
    if xp is None:
        return bool(np.isfinite(np.asarray(u)).all())
    mod = xp.mod
    if xp.iscomplex(u):
        return bool(mod.all(mod.isfinite(mod.real(u)))) and bool(mod.all(mod.isfinite(mod.imag(u))))
    return bool(mod.all(mod.isfinite(u)))


def _safe_ldexp(m: float, e: int) -> float:
    try:
        return math.ldexp(m, e)
    except OverflowError:
        return math.copysign(math.inf, m)


def _safe_scaled_norm(arr_h: np.ndarray) -> tuple[float, int]:
    """Return (norm_scaled, exp2) with ||arr_h||_2 == norm_scaled * 2**exp2, overflow/underflow-safe."""
    if arr_h.size == 0:
        return 0.0, 0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        nrm_fast = float(np.linalg.norm(arr_h))
    if 1e-140 < nrm_fast < 1e140:
        return nrm_fast, 0
    if not np.isfinite(arr_h).all():
        return math.nan, 0
    if np.iscomplexobj(arr_h):
        max_g = max(float(np.max(np.abs(arr_h.real))), float(np.max(np.abs(arr_h.imag))))
    else:
        max_g = float(np.max(np.abs(arr_h)))
    if max_g == 0.0:
        return 0.0, 0
    _, exp = math.frexp(max_g)
    e_shift = max(-1022, min(1022, int(exp)))
    inv_scale = math.ldexp(1.0, -e_shift)
    if np.iscomplexobj(arr_h):
        sr = arr_h.real.astype(np.float64, copy=False) * inv_scale
        si = arr_h.imag.astype(np.float64, copy=False) * inv_scale
        nrm_s = float(np.sqrt(np.sum(sr * sr + si * si)))
    else:
        sr = arr_h.astype(np.float64, copy=False) * inv_scale
        nrm_s = float(np.sqrt(np.sum(sr * sr)))
    return nrm_s, e_shift


def _sweep(step, vjp, u0, cot, n, theta, t, memory, check_traj=False):
    """Gradient of Re⟨cot, u_n⟩ for the n-step map; returns (g, u_n, peak, replay_ok, traj_ok)."""
    dt = t / n
    g = None
    if memory == "full":
        us = [None] * (n + 1)
        us[0] = _copy_state(u0)
        for k in range(n):
            us[k + 1] = step(_copy_state(us[k]), dt, theta)
        u_cur = _copy_state(us[n])
        traj_ok = _state_finite(u_cur) if check_traj else True
        w = _copy_state(cot)
        for k in range(n - 1, -1, -1):
            w, gk = vjp(us[k], dt, theta, w)
            g = _accumulate(g, gk)
        return g, u_cur, n + 1, None, traj_ok
    st = _Store()
    s = max(1, int(math.ceil(math.sqrt(n))))
    cps = {0: _copy_state(u0)}
    st.add()
    u = _copy_state(u0)
    for k in range(n):
        u = step(u, dt, theta)
        if (k + 1) % s == 0 and k + 1 < n:
            cps[k + 1] = _copy_state(u)
            st.add()
    u_n = _copy_state(u)
    traj_ok = _state_finite(u_n) if check_traj else True
    st.add()
    w = _copy_state(cot)
    starts = sorted(cps)
    for j in range(len(starts) - 1, -1, -1):
        a = starts[j]
        b = starts[j + 1] if j + 1 < len(starts) else n
        seg = [cps[a]]
        for _ in range(a, b):
            seg.append(step(_copy_state(seg[-1]), dt, theta))
            st.add()
        if check_traj and traj_ok and not _state_finite(seg[-1]):
            traj_ok = False
        if not _same_bits(seg[-1], cps.get(b, u_n)):
            raise DemandViolated("duhamel_grad: checkpoint replay differs from the forward run; "
                                 "memory='checkpoint' needs a deterministic step")
        for k in range(b - 1, a - 1, -1):
            w, gk = vjp(seg[k - a], dt, theta, w)
            g = _accumulate(g, gk)
        st.drop(len(seg) - 1)
    return g, u_n, st.peak, True, traj_ok


def _loss(step, u0, cot, n, theta, t, check_traj=False):
    u = _copy_state(u0)
    dt = t / n
    for _ in range(n):
        u = step(u, dt, theta)
    if check_traj and not _state_finite(u):
        return math.nan
    return _rvdot(cot, u)


def _bind_ok(f, k) -> bool:
    try:
        inspect.signature(f).bind(*range(k))
    except TypeError:
        return False
    except ValueError:
        return True
    return True


def duhamel_grad(step, vjp_step, u0, cotangent, t, n_steps, *, theta, richardson_levels=0, nominal_order=1,
                 memory="full", certify=False) -> DuhamelGradResult:
    """Gradient dL/dθ of L(θ) = Re⟨cotangent, u_n(θ)⟩ for u_{k+1} = step(u_k, t/n, θ).

    duhamel_grad(step, vjp_step, u0, cotangent, t, n_steps, *, theta,
                 richardson_levels=0, nominal_order=1, memory='full',
                 certify=False) -> DuhamelGradResult

    ``step(u, dt, theta)`` is one deterministic step; ``vjp_step(u, dt, theta,
    w)`` returns (J_uᴴ w, Re J_θᴴ w), its vector-Jacobian products at (u, θ).
    ``u0`` and ``cotangent`` are 1-D states, ``theta`` a 1-D parameter vector
    (numpy or device tensors the callables understand).

    With ``richardson_levels = 0`` the result is the exact gradient of the
    n-step map (one forward and one backward sweep).  With m ≥ 1 levels the
    gradients at n, 2n, …, 2^{m+1} n steps are Richardson-extrapolated over
    the error powers p, p+1, …, p+m−1 of the step (p = ``nominal_order``) to
    the continuous-time gradient; ``certificate.converged`` tells whether the
    observed order of the gradients is within 0.5 of p.

    ``memory='full'`` stores all n+1 states; ``'checkpoint'`` stores every
    ⌈√n⌉-th state and replays segments (at most 2⌈√n⌉+1 vectors at once, one
    extra forward pass), with a bitwise-identical gradient.

    ``certify=True`` compares Re⟨g, r⟩ with the central difference FD of L
    along one random unit direction r (complex when θ is complex; four extra
    forward passes, at steps h and 2h): ``certificate.dir_check`` =
    |Re⟨g, r⟩ − FD| / max(|FD|, ‖g‖, 3·err/1e-6) and ``certificate.accept`` =
    dir_check ≤ 1e-6, where err = |FD(h) − FD(2h)|/3 + eps·Σ|L|/h is the
    error of the difference itself.  The err term only matters near a
    stationary point (g ≈ 0, FD at its truncation level), where it keeps an
    exact gradient from being rejected.  It catches a wrong vjp_step.

    A complex ``theta`` is a point of R^{2p}: ``vjp_step`` then returns the
    complex J_θᴴ w and the gradient satisfies dL = Re⟨grad, dθ⟩.

    Errors: InvalidArgument (n_steps < 1, t ≤ 0, richardson_levels < 0,
    nominal_order < 1, unknown memory, non-callable or wrong-arity callables),
    ShapeError (u0, cotangent not 1-D of equal length, theta more than 1-D),
    NonFiniteInput (inputs, or a non-finite gradient), DemandViolated (a
    checkpoint replay differs: the step is not deterministic).
    Laws: the gradient is linear in the cotangent; for a linear step
    u0 ↦ c·u0 scales the gradient by c; richardson_levels=0 gives the exact
    gradient of the n-step map.
    """
    if not callable(step) or not callable(vjp_step):
        raise InvalidArgument("duhamel_grad: step and vjp_step must be callables")
    if not _bind_ok(step, 3):
        raise InvalidArgument("duhamel_grad: step must accept (u, dt, theta)")
    if not _bind_ok(vjp_step, 4):
        raise InvalidArgument("duhamel_grad: vjp_step must accept (u, dt, theta, w)")
    if memory not in ("full", "checkpoint"):
        raise InvalidArgument(f"duhamel_grad: memory must be 'full' or 'checkpoint', got {memory!r}")
    if not isinstance(certify, (bool, np.bool_)):
        raise InvalidArgument(f"duhamel_grad: certify must be a bool, got {certify!r}")
    certify = bool(certify)
    for name, v, lo in (("n_steps", n_steps, 1), ("richardson_levels", richardson_levels, 0),
                        ("nominal_order", nominal_order, 1)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < lo:
            raise InvalidArgument(f"duhamel_grad: {name} must be an int >= {lo}, got {v!r}")
    n, levels, p = int(n_steps), int(richardson_levels), int(nominal_order)
    try:
        t = float(t)
    except (TypeError, ValueError):
        raise InvalidArgument(f"duhamel_grad: t must be a real number, got {t!r}")
    if not (math.isfinite(t) and t > 0):
        raise InvalidArgument(f"duhamel_grad: t must be > 0, got {t!r}")
    if np.ndim(u0) != 1 or np.ndim(cotangent) != 1 or np.shape(u0) != np.shape(cotangent):
        raise ShapeError(f"duhamel_grad: u0 and cotangent must be 1-D of one length, got "
                         f"{tuple(np.shape(u0))} and {tuple(np.shape(cotangent))}")
    if np.ndim(theta) > 1:
        raise ShapeError(f"duhamel_grad: theta must be a 1-D parameter vector, got shape {tuple(np.shape(theta))}")
    for name, v in (("u0", u0), ("cotangent", cotangent), ("theta", theta)):
        if not np.all(np.isfinite(np.asarray(_host(v)))):
            raise NonFiniteInput(f"duhamel_grad: {name} has non-finite entries")

    g, u_n, peak, replay_ok, traj_ok = _sweep(step, vjp_step, u0, cotangent, n, theta, t, memory, check_traj=certify)
    if not np.all(np.isfinite(np.asarray(_host(g)))):
        raise NonFiniteInput("duhamel_grad: the backward sweep produced a non-finite gradient")
    loss0 = _rvdot(cotangent, u_n)
    orders, defects, converged = (), (), None
    grad = g
    vals = [g]
    losses = [loss0]
    exp_orders = ()
    if levels >= 1:
        for j in range(1, levels + 2):
            gj, u_nj, pj, _, tj_ok = _sweep(step, vjp_step, u0, cotangent, n * 2 ** j, theta, t, memory,
                                            check_traj=certify)
            if not np.all(np.isfinite(np.asarray(_host(gj)))):
                raise NonFiniteInput("duhamel_grad: the backward sweep produced a non-finite gradient")
            traj_ok = traj_ok and tj_ok
            peak = max(peak, pj)
            vals.append(gj)
            losses.append(_rvdot(cotangent, u_nj))
        hv = [np.asarray(_host(v)) for v in vals]
        obs = observed_orders(hv)
        orders = tuple(obs)
        defects = tuple(
            _safe_ldexp(*_safe_scaled_norm(hv[i] - hv[i + 1])) for i in range(len(hv) - 1)
        )
        converged = orders_consistent(obs, p, atol=0.5)
        exp_orders = expansion_orders(p, levels)
        T = richardson_tableau(vals, exp_orders)
        grad = T[levels][-1]
    dir_check = accept = None
    if certify:
        th = np.asarray(_host(theta))
        if th.size == 0:
            ok0 = (
                traj_ok
                and all(math.isfinite(float(lv)) for lv in losses)
                and bool(np.all(np.isfinite(np.asarray(_host(grad)))))
            )
            dir_check = 0.0 if ok0 else math.inf
            accept = bool(ok0)
        else:
            rng = np.random.default_rng(20261206)
            if np.iscomplexobj(th):                   # θ ∈ C^p is R^{2p}: a complex direction
                r = rng.standard_normal(th.shape) + 1j * rng.standard_normal(th.shape)
            else:
                th = th.astype(float)
                r = rng.standard_normal(th.shape)
            rn_s, rn_e = _safe_scaled_norm(r)
            if not (math.isfinite(rn_s) and rn_s > 0.0):
                dir_check = math.inf
                accept = False
            else:
                if -500 <= rn_e <= 500:
                    r = r / float(np.linalg.norm(r))
                else:
                    r = (r * math.ldexp(1.0, -rn_e)) / rn_s
                thn_s, thn_e = _safe_scaled_norm(th)
                if not math.isfinite(thn_s):
                    h = math.nan
                    h1 = math.nan
                elif -500 <= thn_e <= 500:
                    th_scale = max(1.0, float(np.linalg.norm(th)))
                    h = 1e-5 * th_scale
                    h1 = 1e-8 * th_scale
                else:
                    th_gt1 = thn_e > 0 and (thn_e > 2 or math.ldexp(thn_s, thn_e) > 1.0)
                    h = math.ldexp(1e-5 * thn_s, thn_e) if th_gt1 else 1e-5
                    h1 = math.ldexp(1e-8 * thn_s, thn_e) if th_gt1 else 1e-8

                def _fd_on_grid(n_grid):
                    if not (math.isfinite(h) and h > 0.0):
                        return math.nan, math.nan, 0
                    th_p, th_m = th + h * r, th - h * r
                    th_p2, th_m2 = th + 2.0 * h * r, th - 2.0 * h * r
                    if not (np.all(np.isfinite(th_p)) and np.all(np.isfinite(th_m))
                            and np.all(np.isfinite(th_p2)) and np.all(np.isfinite(th_m2))):
                        return math.nan, math.nan, 0
                    lp = float(_loss(step, u0, cotangent, n_grid, _put(th_p, theta), t, check_traj=True))
                    lm = float(_loss(step, u0, cotangent, n_grid, _put(th_m, theta), t, check_traj=True))
                    lp2 = float(_loss(step, u0, cotangent, n_grid, _put(th_p2, theta), t, check_traj=True))
                    lm2 = float(_loss(step, u0, cotangent, n_grid, _put(th_m2, theta), t, check_traj=True))
                    if not (math.isfinite(lp) and math.isfinite(lm) and math.isfinite(lp2) and math.isfinite(lm2)):
                        return math.nan, math.nan, 0
                    max_l = max(abs(lp), abs(lm), abs(lp2), abs(lm2))
                    if max_l == 0.0:
                        return 0.0, 0.0, 0
                    e_l = max(-1022, min(1022, math.frexp(max_l)[1]))
                    inv_l = math.ldexp(1.0, -e_l)
                    e_h = max(-1022, min(1022, math.frexp(h)[1]))
                    h_m = math.ldexp(h, -e_h)
                    lps, lms, lp2s, lm2s = lp * inv_l, lm * inv_l, lp2 * inv_l, lm2 * inv_l
                    fd_s = (lps - lms) / (2.0 * h_m)
                    fd2_s = (lp2s - lm2s) / (4.0 * h_m)
                    # Central difference's own truncation + rounding error in scaled coordinates
                    err_s = abs(fd_s - fd2_s) / 3.0 + _EPS * (abs(lps) + abs(lms) + abs(lp2s) + abs(lm2s)) / h_m
                    return fd_s, err_s, e_l - e_h

                def _dir_ratio(g_vec, fd_s, err_s, e_fd):
                    if not (math.isfinite(fd_s) and math.isfinite(err_s)):
                        return math.inf
                    gh_v = np.asarray(_host(g_vec))
                    gnorm_s, e_g = _safe_scaled_norm(gh_v)
                    if not math.isfinite(gnorm_s):
                        return math.inf
                    if gnorm_s == 0.0:
                        vjp_s = 0.0
                    elif e_g == 0:
                        vjp_s = float(np.real(np.vdot(np.ravel(gh_v), np.ravel(r))))
                        if not math.isfinite(vjp_s):
                            return math.inf
                    else:
                        gh_s = gh_v * math.ldexp(1.0, -e_g)
                        vjp_s = float(np.real(np.vdot(np.ravel(gh_s), np.ravel(r))))
                        if not math.isfinite(vjp_s):
                            return math.inf
                    floor_s = _FD_MARGIN * err_s / _DIR_TOL
                    if not math.isfinite(floor_s):
                        return math.inf
                    exps = []
                    for val_s, exp_s in ((vjp_s, e_g), (gnorm_s, e_g), (fd_s, e_fd), (floor_s, e_fd)):
                        if val_s != 0.0:
                            exps.append(exp_s + math.frexp(val_s)[1])
                    if not exps:
                        return 0.0
                    e_top = max(exps)

                    def _at_top(val_s, exp_s):
                        if val_s == 0.0:
                            return 0.0
                        sh = exp_s - e_top
                        return 0.0 if sh < -1075 else math.ldexp(val_s, sh)

                    vjp_t = _at_top(vjp_s, e_g)
                    gnorm_t = _at_top(gnorm_s, e_g)
                    fd_t = _at_top(fd_s, e_fd)
                    floor_t = _at_top(floor_s, e_fd)
                    den = max(abs(fd_t), abs(vjp_t), gnorm_t, floor_t)
                    if not (math.isfinite(den) and den > 0.0):
                        return math.inf
                    ratio = abs(vjp_t - fd_t) / den
                    return ratio if math.isfinite(ratio) else math.inf

                def _combine_scaled(c_weights, terms):
                    if any(not (math.isfinite(fs) and math.isfinite(es)) for fs, es, _ in terms):
                        return math.nan, math.nan, 0
                    nz_e = [ef + math.frexp(max(abs(fs), abs(es)))[1] for fs, es, ef in terms if (fs != 0.0 or es != 0.0)]
                    if not nz_e:
                        return 0.0, 0.0, 0
                    e_ref = max(nz_e)
                    fd_acc = 0.0
                    err_acc = 0.0
                    for cw, (fs, es, ef) in zip(c_weights, terms):
                        sh = ef - e_ref
                        if sh >= -1075:
                            fd_acc += cw * math.ldexp(fs, sh)
                            err_acc += abs(cw) * math.ldexp(es, sh)
                    return fd_acc, err_acc, e_ref

                if levels == 0:
                    fd_s, err_s, e_fd = _fd_on_grid(n)
                    dir_check = _dir_ratio(grad, fd_s, err_s, e_fd)
                    accept = bool(math.isfinite(dir_check) and dir_check <= _DIR_TOL)
                else:
                    c_weights = _richardson_weights(exp_orders, levels)
                    fd0_s, err0_s, e_fd0 = _fd_on_grid(n)
                    dc0 = _dir_ratio(vals[0], fd0_s, err0_s, e_fd0)
                    # Fast 1-pass screen on finer grids j >= 1 reusing L_j(theta) already computed by _sweep;
                    # preserves exact 4-point central-difference dc0 and falls back to 4-point FD if any grid >= 0.25 * _DIR_TOL
                    th_p1 = th + h1 * r if (math.isfinite(h1) and h1 > 0.0) else np.full_like(th, np.nan)
                    screen_ok = bool(math.isfinite(dc0) and dc0 <= _DIR_TOL and np.all(np.isfinite(th_p1))
                                     and all(math.isfinite(float(lv)) for lv in losses))
                    if screen_ok:
                        th_p1_dev = _put(th_p1, theta)
                        e_h1 = max(-1022, min(1022, math.frexp(h1)[1]))
                        h1_m = math.ldexp(h1, -e_h1)
                        fd1_terms = [(fd0_s, 0.0, e_fd0)]
                        for j in range(1, levels + 2):
                            lp1_j = float(_loss(step, u0, cotangent, n * 2 ** j, th_p1_dev, t, check_traj=True))
                            l0_j = float(losses[j])
                            if not (math.isfinite(lp1_j) and math.isfinite(l0_j)):
                                fd1_terms.append((math.nan, math.nan, 0))
                            else:
                                ml1 = max(abs(lp1_j), abs(l0_j))
                                if ml1 == 0.0:
                                    fd1_terms.append((0.0, 0.0, 0))
                                else:
                                    el1 = max(-1022, min(1022, math.frexp(ml1)[1]))
                                    inv_l1 = math.ldexp(1.0, -el1)
                                    fd1_terms.append(((lp1_j * inv_l1 - l0_j * inv_l1) / h1_m, 0.0, el1 - e_h1))
                        fd1_ext_s, _, e_fd1_ext = _combine_scaled(c_weights, fd1_terms)
                        dc1_list = (
                            [_dir_ratio(grad, fd1_ext_s, 0.0, e_fd1_ext)]
                            + [_dir_ratio(vals[j], fd1_terms[j][0], 0.0, fd1_terms[j][2]) for j in range(1, levels + 2)]
                        )
                        dc1_fine = max(dc1_list) if all(math.isfinite(x) for x in dc1_list) else math.inf
                    else:
                        dc1_fine = math.inf
                    if math.isfinite(dc0) and dc0 <= _DIR_TOL and math.isfinite(dc1_fine) and dc1_fine <= 0.25 * _DIR_TOL:
                        dir_check = dc0
                        accept = True
                    else:
                        fds_errs = [(fd0_s, err0_s, e_fd0)] + [_fd_on_grid(n * 2 ** j) for j in range(1, levels + 2)]
                        fd_ext_s, err_ext_s, e_fd_ext = _combine_scaled(c_weights, fds_errs)
                        dc_list = (
                            [_dir_ratio(grad, fd_ext_s, err_ext_s, e_fd_ext)]
                            + [_dir_ratio(vals[j], fds_errs[j][0], fds_errs[j][1], fds_errs[j][2])
                               for j in range(1, levels + 2)]
                        )
                        dc_ext = max(dc_list) if all(math.isfinite(x) for x in dc_list) else math.inf
                        if not (math.isfinite(dc0) and math.isfinite(dc_ext)):
                            dir_check = math.inf
                            accept = False
                        else:
                            dir_check = max(dc0, dc_ext) if dc_ext > _DIR_TOL else dc0
                            accept = bool(dc0 <= _DIR_TOL and dc_ext <= _DIR_TOL)
        # Strict fail-closed enforcement across trajectory, gradient, loss, and directional check
        cert_ok = (
            traj_ok
            and all(math.isfinite(float(lv)) for lv in losses)
            and bool(np.all(np.isfinite(np.asarray(_host(grad)))))
            and all(bool(np.all(np.isfinite(np.asarray(_host(vj))))) for vj in vals)
            and dir_check is not None
            and math.isfinite(dir_check)
            and dir_check <= _DIR_TOL
            and bool(accept)
        )
        if not cert_ok:
            if dir_check is None or not math.isfinite(dir_check) or dir_check <= _DIR_TOL:
                dir_check = math.inf if (dir_check is None or not math.isfinite(dir_check)) else dir_check
            accept = False
        else:
            accept = True
    cert = DuhamelCertificate(peak_vectors=int(peak), replay_ok=replay_ok, orders_observed=orders,
                              defects=defects, converged=converged, dir_check=dir_check, accept=accept)
    return DuhamelGradResult(grad=grad, u_final=u_n, loss=loss0, n_steps=n, memory=memory,
                             certificate=cert)
