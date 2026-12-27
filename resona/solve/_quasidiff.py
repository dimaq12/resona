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


def min_norm_point(lmo, p0, max_iter=500, rtol=1e-13):
    """Wolfe's minimum-norm point of a polytope given by its linear minimisation oracle.

    ``lmo(x)`` returns a vertex minimising ⟨x, ·⟩; ``p0`` is any vertex.
    Returns the point of minimum Euclidean norm (to ``rtol`` relative to the
    largest vertex norm seen).
    """
    S = [np.asarray(p0, dtype=float)]
    lam = np.array([1.0])
    x = S[0].copy()
    scale = float(S[0] @ S[0])
    for _ in range(max_iter):
        q = np.asarray(lmo(x), dtype=float)
        scale = max(scale, float(q @ q))
        if float(x @ x) - float(x @ q) <= rtol * max(scale, 1e-300):
            break
        if any(np.array_equal(q, s) for s in S):
            break
        S.append(q)
        lam = np.append(lam, 0.0)
        for _minor in range(len(S) + 5):
            P = np.stack(S)                                   # k × d
            k = P.shape[0]
            Gm = P @ P.T
            K = np.zeros((k + 1, k + 1))
            K[:k, :k] = Gm
            K[:k, k] = 1.0
            K[k, :k] = 1.0
            rhs = np.zeros(k + 1)
            rhs[k] = 1.0
            alpha = np.linalg.lstsq(K, rhs, rcond=None)[0][:k]
            if np.all(alpha > 1e-14):
                lam = alpha
                x = alpha @ P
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
            return float(np.linalg.norm(u - c)), c
        z = min_norm_point(_zono_lmo(c - u, G), c - u + G @ np.ones(G.shape[1]))
    else:
        _, P = lower
        Pu = P - u[:, None]
        z = min_norm_point(_hull_lmo(Pu), Pu[:, 0])
    return float(np.linalg.norm(z)), u + z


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


def dr_inclusion(lower, upper, rtol=1e-9, seed=0):
    """Exact test −∂̄f ⊆ ∂̲f.  ``lower`` / ``upper``: ('zono', c, G) or ('hull', P).

    Returns dict(stationary, rate, witness, complete): ``rate`` = f'(x; d*) ≤ 0,
    ``witness`` the steepest-descent direction d* (None when stationary),
    ``complete`` False when the vertices of −∂̄f were sampled (then only a
    refutation is conclusive).
    """
    rng = np.random.default_rng(seed)
    verts, complete = _vertices(upper, rng)
    worst, best = 0.0, None
    for u in verts:
        dist, v = _dist(u, lower)
        if dist > worst:
            worst, best = dist, (u, v)
    tol = rtol * max(_scale(lower, upper), 1e-300)
    stationary = worst <= tol
    witness = None
    rate = -worst
    if not stationary:
        u, v = best
        diff = u - v
        nd = float(np.linalg.norm(diff))
        witness = diff / nd
        dqd = _qd_directional_deriv(lower, upper, witness)
        dqd_neg = _qd_directional_deriv(lower, upper, -witness)
        if dqd_neg < dqd:
            witness = -witness
            dqd = dqd_neg
        rate = float(min(dqd, -worst)) if abs(dqd + worst) <= 1e-7 * max(worst, 1.0) else float(dqd)
    return dict(stationary=bool(stationary), rate=rate, witness=witness, complete=complete)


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
        if tj <= 0.0 or not math.isfinite(tj) or tj < 1e-300 * max(float(np.linalg.norm(x)), 1e-300):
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
    ng = float(np.linalg.norm(g))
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
