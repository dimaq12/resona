"""Demyanov–Rubinov quasidifferential stationarity test.

A quasidifferentiable f has directional derivatives

    f'(x; d) = max_{v ∈ ∂̲f(x)} ⟨v, d⟩ + min_{w ∈ ∂̄f(x)} ⟨w, d⟩,

and x is inf-stationary iff −∂̄f(x) ⊆ ∂̲f(x).  This is strictly stronger than
0 ∈ ∂_Clarke f(x): at the saddle of |x₁| − |x₂| the Clarke subdifferential
contains 0 while the inclusion fails, and the vertex u* of −∂̄f farthest from
∂̲f gives the steepest-descent direction d* = (u* − v*)/‖u* − v*‖ with rate
f'(x; d*) = −dist(u*, ∂̲f).

Both sets are polytopes here: zonotopes c + G[−1, 1]^p (the exact DC class
½xᵀHx + cᵀx + Σ aᵢ|lᵢᵀx − bᵢ|) or convex hulls of given columns (a triple
oracle).  Distances are computed by Wolfe's minimum-norm-point algorithm,
which needs only a linear minimisation oracle over the polytope and is exact
after finitely many steps.  The inclusion is checked on the vertices of
−∂̄f (2^q for a zonotope with q active concave kinks).

Without a quasidifferential (a plain (f, g) oracle) only a refutation is
possible: one-sided difference quotients along the negative subgradient and
along random directions; a quotient below zero beyond rounding refutes
stationarity and supplies a descent direction.
"""
from __future__ import annotations

import itertools

import math

import numpy as np

__all__ = ["min_norm_point", "dr_inclusion", "refute_by_quotients"]

_EPS = float(np.finfo(float).eps)
_MAX_ENUM = 12            # vertex enumeration up to 2^12; beyond that a seeded sample


def _safe_norm(v) -> float:
    with np.errstate(over="ignore", under="ignore"):
        n = float(np.linalg.norm(v))
    if 1e-140 < n < 1e140:
        return n
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return 0.0
    m = float(np.max(np.abs(v)))
    if m == 0.0 or not math.isfinite(m):
        return m
    _, e = math.frexp(m)
    sh = max(-1022, min(1022, e))
    return math.ldexp(float(np.linalg.norm(v * math.ldexp(1.0, -sh))), sh)


def min_norm_point(lmo, p0, max_iter=500, rtol=1e-13):
    """Wolfe's minimum-norm point of a polytope given by its linear minimisation oracle.

    ``lmo(x)`` returns a vertex minimising ⟨x, ·⟩; ``p0`` is any vertex.
    Returns the point of minimum Euclidean norm (to ``rtol`` relative to the
    norm of the iterate, using un-squared column-scaled QR/least-squares so
    anisotropic vertex scales never swamp smaller orthogonal coordinates).
    """
    S = [np.asarray(p0, dtype=float)]
    lam = np.array([1.0])
    x = S[0].copy()
    max_vnorm = _safe_norm(S[0])
    for _ in range(max_iter):
        q = np.asarray(lmo(x), dtype=float)
        max_vnorm = max(max_vnorm, _safe_norm(q))
        nx = _safe_norm(x)
        # Duality gap ⟨x, x − q⟩ ≥ 0 without squaring ‖x‖ or swamping by max ‖S_i‖²
        gap = float(x @ (x - q))
        if gap <= rtol * max(nx * nx, nx * _safe_norm(x - q)) + (_EPS * max_vnorm) ** 2:
            break
        if any(np.array_equal(q, s) for s in S):
            break
        S.append(q)
        lam = np.append(lam, 0.0)
        for _minor in range(len(S) + 5):
            P = np.stack(S)                                   # k × d
            k = P.shape[0]
            if k == 1:
                lam = np.array([1.0])
                x = P[0].copy()
                break
            norms = np.array([_safe_norm(P[i]) for i in range(k)])
            idx_ref = int(np.argmin(norms))
            p_ref = P[idx_ref]
            other_idx = [i for i in range(k) if i != idx_ref]
            D = (P[other_idx] - p_ref).T                      # d × (k − 1)
            col_scales = np.array([_safe_norm(D[:, j]) for j in range(k - 1)])
            nz = col_scales > 0.0
            beta = np.zeros(k - 1)
            if np.any(nz):
                Dn = D[:, nz] / col_scales[nz]
                gamma = np.linalg.lstsq(Dn, -p_ref, rcond=None)[0]
                beta[nz] = gamma / col_scales[nz]
            alpha = np.empty(k)
            for pos, orig_i in enumerate(other_idx):
                alpha[orig_i] = beta[pos]
            alpha[idx_ref] = 1.0 - float(np.sum(beta))
            if np.all(alpha > 1e-14):
                lam = alpha
                if np.any(nz):
                    # Exact affine projection of p_ref onto span(D)^⊥ via 2-pass CGS
                    # avoids catastrophic cancellation in alpha @ P under huge scale anisotropy
                    Q_L, _ = np.linalg.qr(D[:, nz] / col_scales[nz], mode="reduced")
                    x_orth = p_ref - Q_L @ (Q_L.T @ p_ref)
                    x_orth = x_orth - Q_L @ (Q_L.T @ x_orth)
                    x = x_orth
                else:
                    x = p_ref.copy()
                break
            mask = alpha <= 1e-14
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = np.where(mask, lam / (lam - alpha), np.inf)
            theta = float(np.min(ratios[mask])) if np.any(mask) else 1.0
            theta = min(max(theta, 0.0), 1.0)
            lam = theta * alpha + (1.0 - theta) * lam
            lam[lam < 1e-14] = 0.0
            keep = lam > 0.0
            if not np.any(keep):
                keep[np.argmax(alpha)] = True
                lam = keep.astype(float)
            S = [s for s, kp in zip(S, keep) if kp]
            lam = lam[keep] / lam[keep].sum()
            x = lam @ np.stack(S)
    return x


def _zono_lmo(c, G):
    def lmo(x):
        s = np.where(G.T @ x > 0.0, -1.0, 1.0)
        return c + G @ s
    return lmo


def _hull_lmo(P):
    def lmo(x):
        return P[:, int(np.argmin(P.T @ x))]
    return lmo


def _dist(u, lower):
    """dist(u, lower) and the nearest point of ``lower``."""
    kind = lower[0]
    if kind == "zono":
        _, c, G = lower
        if G.shape[1] == 0:
            return _safe_norm(u - c), c
        z = min_norm_point(_zono_lmo(c - u, G), c - u + G @ np.ones(G.shape[1]))
    else:
        _, P = lower
        Pu = P - u[:, None]
        # Start from the minimum-norm column of Pu to avoid large initial scale bias
        i0 = min(range(Pu.shape[1]), key=lambda j: _safe_norm(Pu[:, j]))
        z = min_norm_point(_hull_lmo(Pu), Pu[:, i0])
    return _safe_norm(z), u + z


def _vertices(upper, rng):
    """Vertices of −upper (all of them, or a seeded sample past 2^12) and whether the list is complete."""
    if upper[0] == "zono":
        _, c, G = upper
        q = G.shape[1]
        if q == 0:
            return [-c], True
        if q <= _MAX_ENUM:
            return [-(c + G @ np.asarray(s)) for s in itertools.product((-1.0, 1.0), repeat=q)], True
        signs = rng.choice((-1.0, 1.0), size=(1 << _MAX_ENUM, q))
        return [-(c + G @ s) for s in signs], False
    _, P = upper
    if P.shape[1] == 0:
        return [np.zeros(P.shape[0])], True
    return [-P[:, j] for j in range(P.shape[1])], True


def _scale(*sets):
    s = 0.0
    for st in sets:
        if st[0] == "zono":
            _, c, G = st
            s = max(s, float(np.linalg.norm(c)), float(np.linalg.norm(G, axis=0).max(initial=0.0)))
        else:
            s = max(s, float(np.linalg.norm(st[1], axis=0).max(initial=0.0)))
    return s


def _qd_directional_deriv(lower, upper, d):
    """Exact quasidifferential directional derivative max_{v in lower}<v, d> + min_{w in upper}<w, d>."""
    if lower[0] == "zono":
        _, cl, Gl = lower
        sup_l = float(cl @ d) + (float(np.sum(np.abs(Gl.T @ d))) if Gl.shape[1] else 0.0)
    else:
        Pl = lower[1]
        sup_l = float(np.max(Pl.T @ d)) if Pl.shape[1] else 0.0
    if upper[0] == "zono":
        _, cu, Gu = upper
        inf_u = float(cu @ d) - (float(np.sum(np.abs(Gu.T @ d))) if Gu.shape[1] else 0.0)
    else:
        Pu = upper[1]
        inf_u = float(np.min(Pu.T @ d)) if Pu.shape[1] else 0.0
    return sup_l + inf_u


def _qd_dir_scale(lower, upper, d) -> float:
    """Directional numerical cancellation scale max(max_{v in lower}|v·d|, max_{w in upper}|w·d|)."""
    if lower[0] == "zono":
        _, cl, Gl = lower
        sl = abs(float(cl @ d)) + (float(np.sum(np.abs(Gl.T @ d))) if Gl.shape[1] else 0.0)
    else:
        Pl = lower[1]
        sl = float(np.max(np.abs(Pl.T @ d))) if Pl.shape[1] else 0.0
    if upper[0] == "zono":
        _, cu, Gu = upper
        su = abs(float(cu @ d)) + (float(np.sum(np.abs(Gu.T @ d))) if Gu.shape[1] else 0.0)
    else:
        Pu = upper[1]
        su = float(np.max(np.abs(Pu.T @ d))) if Pu.shape[1] else 0.0
    return max(sl, su)


def _max_abs_set(st) -> float:
    if st[0] == "zono":
        _, c, G = st
        mc = float(np.max(np.abs(c))) if c.size else 0.0
        mg = float(np.max(np.abs(G))) if G.size else 0.0
        return max(mc, mg)
    P = st[1]
    return float(np.max(np.abs(P))) if P.size else 0.0


def _scale_set(st, factor: float):
    if st[0] == "zono":
        _, c, G = st
        return ("zono", c * factor, G * factor)
    return ("hull", st[1] * factor)


def dr_inclusion(lower, upper, rtol=1e-9, seed=0):
    """Exact test −∂̄f ⊆ ∂̲f.  ``lower`` / ``upper``: ('zono', c, G) or ('hull', P).

    Returns dict(stationary, rate, witness, complete): ``rate`` = f'(x; d*) ≤ 0,
    ``witness`` the steepest-descent direction d* (None when stationary),
    ``complete`` False when the vertices of −∂̄f were sampled (then only a
    refutation is conclusive).
    """
    max_abs = max(_max_abs_set(lower), _max_abs_set(upper))
    if not math.isfinite(max_abs):
        return dict(stationary=False, rate=float("nan"), witness=None, complete=False)
    if max_abs == 0.0:
        return dict(stationary=True, rate=0.0, witness=None, complete=True)
    _, exp_max = math.frexp(max_abs)
    sh = max(-1022, min(1022, exp_max))
    inv_scale = math.ldexp(1.0, -sh)
    lower = _scale_set(lower, inv_scale)
    upper = _scale_set(upper, inv_scale)

    rng = np.random.default_rng(seed)
    verts, complete = _vertices(upper, rng)
    cand_dirs = []
    worst_dist = 0.0
    for u in verts:
        dist, v = _dist(u, lower)
        if dist > worst_dist:
            worst_dist = dist
        diff = u - v
        nd = _safe_norm(diff)
        if nd > 0.0:
            w_dir = diff / nd
            cand_dirs.append((w_dir, dist))
            cand_dirs.append((-w_dir, None))
        nu = _safe_norm(u)
        if nu > 0.0:
            u_dir = u / nu
            cand_dirs.append((u_dir, None))
            cand_dirs.append((-u_dir, None))
    # Also evaluate upper generator / SVD directions and coordinate axes (when small d)
    if upper[0] == "zono":
        _, cu, Gu = upper
        M_up = np.column_stack([cu[:, None], Gu]) if Gu.shape[1] else cu[:, None]
    else:
        M_up = upper[1]
    dim = M_up.shape[0]
    if M_up.size > 0:
        for j in range(min(M_up.shape[1], 32)):
            nj = _safe_norm(M_up[:, j])
            if nj > 0.0:
                dj = M_up[:, j] / nj
                cand_dirs.append((dj, None))
                cand_dirs.append((-dj, None))
    if dim <= 32:
        eye = np.eye(dim)
        for i in range(dim):
            cand_dirs.append((eye[i], None))
            cand_dirs.append((-eye[i], None))

    best_rate = 0.0
    best_witness = None
    for d, v_dist in cand_dirs:
        dqd = _qd_directional_deriv(lower, upper, d)
        dscale = _qd_dir_scale(lower, upper, d)
        if dqd < -rtol * dscale:
            eff_rate = (
                float(min(dqd, -v_dist))
                if (v_dist is not None and abs(dqd + v_dist) <= 1e-7 * max(v_dist, 1.0))
                else float(dqd)
            )
            if best_witness is None or eff_rate < best_rate:
                best_rate = eff_rate
                best_witness = d

    stationary = best_witness is None
    if stationary:
        rate = 0.0
    else:
        try:
            rate = math.ldexp(float(best_rate), sh)
        except OverflowError:
            rate = -math.inf if best_rate < 0 else math.inf
    return dict(stationary=bool(stationary), rate=rate, witness=best_witness, complete=complete)


def refute_by_quotients_ladder(fun, x, f0, g, t, kink_tol, n_dirs=32, seed=0, ratio=2.0 ** -16, rungs=64):
    """Scale-free Dini refutation: the quotient test at steps t, t·ratio, t·ratio², …

    A step longer than the distance to the next kink can hide a descent
    direction (the probe lands beyond the kink); the ladder walks the step down
    while some probe still rises above its rounding noise and stops at the first
    refutation, when every probe is flat (a smooth stationary point read below
    its curvature) or after ``rungs`` rungs.  Later rungs reuse −g/‖g‖ and four
    random pairs.  Returns the dict of ``refute_by_quotients`` plus ``step``."""
    total = 0
    tj = float(t)
    for j in range(int(rungs)):
        res = refute_by_quotients(fun, x, f0, g, tj, kink_tol, n_dirs=n_dirs if j == 0 else 4, seed=seed + j)
        total += res["n_probes"]
        res["n_probes"], res["step"] = total, tj
        if res["refuted"] or not res.get("rising", False) or res.get("exhausted", False):
            return res
        tj *= ratio
        if tj <= 0.0 or not math.isfinite(tj) or tj < 1e-300 * max(_safe_norm(x), 1e-300):
            return res
    return res


def refute_by_quotients(fun, x, f0, g, t, kink_tol, n_dirs=32, seed=0):
    """Dini refutation from a pair oracle: (f(x + t d) − f(x))/t on −g/‖g‖ and ±n_dirs random units.

    A drop larger than kink_tol·‖g‖·t plus the rounding of f refutes
    stationarity.  Returns dict(refuted, rate, witness, n_probes).
    """
    d = x.shape[0]
    rng = np.random.default_rng(seed)
    dirs = []
    ng = _safe_norm(g)
    if ng > 0.0:
        dirs.append(-g / ng)
    for _ in range(n_dirs):
        v = rng.standard_normal(d)
        v /= np.linalg.norm(v)
        dirs += [v, -v]
    best, wit, n, rising, exhausted = 0.0, None, 0, False, False
    for v in dirs:
        f1 = fun(x + t * v)
        n += 1
        if f1 is None:
            exhausted = True
            break
        drop = f1 - f0
        noise = 8.0 * _EPS * max(abs(f0), abs(f1)) + kink_tol * ng * t
        if drop < -noise and drop / t < best:
            best, wit = drop / t, v
        rising = rising or drop > noise
    return dict(refuted=wit is not None, rate=best, witness=wit, n_probes=n, rising=rising, exhausted=exhausted)
