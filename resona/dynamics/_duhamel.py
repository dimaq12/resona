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

from .._core._backend import _host, _norm, _put, _rvdot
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


def _sweep(step, vjp, u0, cot, n, theta, t, memory):
    """Gradient of Re⟨cot, u_n⟩ for the n-step map; returns (g, u_n, peak, replay_ok)."""
    dt = t / n
    st = _Store()
    g = None
    if memory == "full":
        us = [u0]
        st.add()
        for _ in range(n):
            us.append(step(us[-1], dt, theta))
            st.add()
        w = cot
        for k in range(n - 1, -1, -1):
            w, gk = vjp(us[k], dt, theta, w)
            g = _accumulate(g, gk)
        return g, us[-1], st.peak, None
    s = max(1, int(math.ceil(math.sqrt(n))))
    cps = {0: u0}
    st.add()
    u = u0
    for k in range(n):
        u = step(u, dt, theta)
        if (k + 1) % s == 0 and k + 1 < n:
            cps[k + 1] = u
            st.add()
    u_n = u
    st.add()
    w = cot
    starts = sorted(cps)
    for j in range(len(starts) - 1, -1, -1):
        a = starts[j]
        b = starts[j + 1] if j + 1 < len(starts) else n
        seg = [cps[a]]
        for _ in range(a, b):
            seg.append(step(seg[-1], dt, theta))
            st.add()
        if not _same_bits(seg[-1], cps.get(b, u_n)):
            raise DemandViolated("duhamel_grad: checkpoint replay differs from the forward run; "
                                 "memory='checkpoint' needs a deterministic step")
        for k in range(b - 1, a - 1, -1):
            w, gk = vjp(seg[k - a], dt, theta, w)
            g = _accumulate(g, gk)
        st.drop(len(seg) - 1)
    return g, u_n, st.peak, True


def _loss(step, u0, cot, n, theta, t):
    u = u0
    for _ in range(n):
        u = step(u, t / n, theta)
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
    if certify not in (True, False):
        raise InvalidArgument(f"duhamel_grad: certify must be a bool, got {certify!r}")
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

    g, u_n, peak, replay_ok = _sweep(step, vjp_step, u0, cotangent, n, theta, t, memory)
    if not np.all(np.isfinite(np.asarray(_host(g)))):
        raise NonFiniteInput("duhamel_grad: the backward sweep produced a non-finite gradient")
    dir_check = accept = None
    if certify:
        th = np.asarray(_host(theta))
        rng = np.random.default_rng(20261206)
        if np.iscomplexobj(th):                       # θ ∈ C^p is R^{2p}: a complex direction
            r = rng.standard_normal(th.shape) + 1j * rng.standard_normal(th.shape)
        else:
            th = th.astype(float)
            r = rng.standard_normal(th.shape)
        r /= max(float(np.linalg.norm(r)), 1e-300)
        h = 1e-5 * max(1.0, float(np.linalg.norm(th)))

        def loss_at(s):
            return _loss(step, u0, cotangent, n, _put(th + s * r, theta), t)
        lp, lm, lp2, lm2 = loss_at(h), loss_at(-h), loss_at(2 * h), loss_at(-2 * h)
        fd = (lp - lm) / (2 * h)
        fd2 = (lp2 - lm2) / (4 * h)
        # the central difference's own error: truncation ≈ |fd − fd2|/3 (h² term), rounding
        # ≈ eps·|L|/h; a discrepancy within 3 times that cannot be resolved by the check
        fd_err = abs(fd - fd2) / 3.0 + _EPS * (abs(lp) + abs(lm) + abs(lp2) + abs(lm2)) / h
        gh = np.asarray(_host(g))
        gr = float(np.real(np.vdot(np.ravel(gh), np.ravel(r))))          # Re⟨g, r⟩
        dir_check = abs(gr - fd) / max(abs(fd), float(np.linalg.norm(gh)), _FD_MARGIN * fd_err / _DIR_TOL,
                                       1e-300)
        accept = bool(dir_check <= _DIR_TOL)
    orders, defects, converged = (), (), None
    grad = g
    if levels >= 1:
        vals = [g]
        for j in range(1, levels + 2):
            gj, _, pj, _ = _sweep(step, vjp_step, u0, cotangent, n * 2 ** j, theta, t, memory)
            peak = max(peak, pj)
            vals.append(gj)
        hv = [np.asarray(_host(v)) for v in vals]
        obs = observed_orders(hv)
        orders = tuple(obs)
        defects = tuple(float(np.linalg.norm(hv[i] - hv[i + 1])) for i in range(len(hv) - 1))
        converged = orders_consistent(obs, p, atol=0.5)
        T = richardson_tableau(vals, expansion_orders(p, levels))
        grad = T[levels][-1]
    cert = DuhamelCertificate(peak_vectors=int(peak), replay_ok=replay_ok, orders_observed=orders,
                              defects=defects, converged=converged, dir_check=dir_check, accept=accept)
    return DuhamelGradResult(grad=grad, u_final=u_n, loss=_rvdot(cotangent, u_n), n_steps=n, memory=memory,
                             certificate=cert)
