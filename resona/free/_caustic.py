"""Exact gap-closing (caustic) time of the free heat flow μ_t = μ ⊞ semicircle(t).

On a gap (λ_r, λ_{r+1}) of an atomic measure μ = Σ w_i δ_{λ_i}, the function
Φ(u) = Σ w_i/(u − λ_i)² is strictly convex with Φ → +∞ at both ends.  The
characteristic map x_t(u) = u + t·G_μ(u) first loses monotonicity at the
minimiser u* of Φ, the unique root of ψ(u) = Σ w_i/(u − λ_i)³ in the gap
(ψ' = −3 Σ w_i/(u − λ_i)⁴ < 0), and the gap closes at t = 1/Φ(u*) (Biane).
The caustic time is the earliest closure over all genuine gaps.

Numerics.  The unknown is the offset s = u − λ_r from the left atom of the gap,
so it carries full float precision even when the gap is many orders of
magnitude below |λ_r|; the distances u − λ_i = (λ_r − λ_i) + s are built from
error-free differences.  s* is found by Newton's method on ψ, safeguarded by
the sign bracket (bisection whenever a step leaves it), vectorised over gaps;
the bracket is the open gap itself, with no endpoint offset, so atoms closer
than any fixed tolerance are handled.  Because Φ'(u*) = 0, an error δ in u*
enters Φ only as ½Φ''δ² (relative 3(δ/d)², d the distance to the nearer atom).
Φ(u*) is then evaluated in double-double arithmetic (Dekker products, exact
summation) and the total mass W is summed exactly, so t_c = W/Φ_raw(u*) is
rounded once: within one ulp of the exact caustic time of the measure as given
(weights normalised to unit mass).
"""
from __future__ import annotations

import math

import numpy as np

from .._core._backend import is_numpy
from .._core.errors import BackendMismatch, InvalidArgument, NonFiniteInput, ShapeError

__all__ = ["caustic_nodes_weights", "genuine_gaps", "caustic_time_exact"]

_SPLIT = 134217729.0          # 2**27 + 1 (Dekker split constant)
_CHUNK = 1 << 21              # gaps × atoms evaluated per vectorised block


def caustic_nodes_weights(spectrum):
    """Host float64 (nodes, weights) of a spectrum-like object (``Spectrum``,
    probed spectrum or ``(nodes, weights)``), validated."""
    if hasattr(spectrum, "nodes"):
        nodes, weights = spectrum.nodes, spectrum.weights
    else:
        try:
            nodes, weights = spectrum
        except (TypeError, ValueError):
            raise InvalidArgument("spectrum must be a Spectrum or a (nodes, weights) pair") from None
    for a in (nodes, weights):
        if not isinstance(a, (list, tuple, float, int)) and not is_numpy(a):
            raise BackendMismatch("caustic_time runs on host data; move device tensors to numpy first")
    lam = np.asarray(nodes, dtype=float)
    w = np.asarray(weights, dtype=float)
    if lam.ndim > 1 or w.ndim > 1:
        raise ShapeError(f"caustic_time reads one measure: nodes and weights must be 1-D, got shapes "
                         f"{lam.shape} and {w.shape} (loop over a batch of measures)")
    lam, w = lam.ravel(), w.ravel()
    if lam.shape != w.shape:
        raise ShapeError(f"nodes and weights differ in length: {lam.size} vs {w.size}")
    if not (np.isfinite(lam).all() and np.isfinite(w).all()):
        raise NonFiniteInput("caustic_time: nodes and weights must be finite")
    if (w < 0).any():
        raise InvalidArgument("caustic_time: weights must be non-negative")
    if lam.size and not w.sum() > 0:
        raise InvalidArgument("caustic_time: weights must have positive total mass")
    return lam, w


def genuine_gaps(spectrum, lam, w):
    """Merged atoms (λ, w) sorted ascending and the indices r of the genuine
    gaps (λ_r, λ_{r+1}).

    Atoms that coincide to 1e-12 of the largest |λ| are merged (an SLQ spectrum
    repeats an eigenvalue per probe).  For an explicit measure every gap between
    distinct atoms is genuine.  For a probed spectrum whose probes do not all
    return the same node set, the Gauss nodes of a continuous band are spaced
    O(1/k): a gap counts only if it is wider than 3× the median per-probe node
    spacing and every probe sees it."""
    o = np.argsort(lam, kind="stable")
    lam, w = lam[o], w[o]
    keep = w > 0
    lam, w = lam[keep], w[keep]
    if lam.size == 0:
        return lam, w, np.zeros(0, int)
    tol = 1e-12 * (float(np.abs(lam).max()) or 1.0)
    grp = np.concatenate([[0], np.cumsum(np.diff(lam) > tol)])
    if grp[-1] + 1 < lam.size:
        cnt = np.bincount(grp)
        lam = np.bincount(grp, weights=lam) / cnt
        w = np.bincount(grp, weights=w)
    if lam.size < 2:
        return lam, w, np.zeros(0, int)
    cand = np.nonzero(np.diff(lam) > 0)[0]
    sizes = getattr(spectrum, "probe_sizes", None)
    if sizes:
        nodes = np.asarray(spectrum.nodes, float)
        off = np.concatenate([[0], np.cumsum(sizes)])
        per = [np.unique(nodes[off[i]:off[i + 1]]) for i in range(len(sizes)) if sizes[i] > 0]
        scale = float(np.abs(nodes).max()) or 1.0
        atomic = all(q.size == per[0].size and np.allclose(q, per[0], rtol=0, atol=1e-8 * scale)
                     for q in per)
        if not atomic:
            diffs = [np.diff(q) for q in per if q.size > 1]
            med = float(np.median(np.concatenate(diffs))) if diffs else 0.0

            def genuine(a, b):
                if b - a <= 3.0 * med:
                    return False
                for q in per:
                    lo = q[q <= a + tol]
                    hi = q[q >= b - tol]
                    if lo.size and hi.size and (hi.min() - lo.max()) > 2.0 * (b - a):
                        return False
                return True
            cand = np.array([r for r in cand if genuine(lam[r], lam[r + 1])], int)
    return lam, w, cand


# ----------------------------------------------------------------------------- double-double helpers
def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _split(a):
    c = _SPLIT * a
    hi = c - (c - a)
    return hi, a - hi


def _two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _exact_sum_dd(values):
    """(hi, lo) with hi + lo the exact sum of ``values`` to ~2⁻¹⁰⁶ relative."""
    vals = [float(v) for v in values]
    hi = math.fsum(vals)
    lo = math.fsum(vals + [-hi])
    return hi, lo


def _dd_div(ah, al, bh, bl):
    """(ah + al)/(bh + bl) rounded to float64."""
    q1 = ah / bh
    m, me = _two_prod(q1, bh)
    r = (((ah - m) - me) + al) - q1 * bl
    return float(q1 + r / bh)


# ----------------------------------------------------------------------------- root search
def _offsets(lam, anchor):
    """a − λ_i as an exact double-double (ch, cl), shape (len(anchor), len(lam))."""
    return _two_sum(anchor[:, None], -lam[None, :])


def _roots(lam, w, idx):
    """Offsets s* = u* − λ_r in every gap (λ_r, λ_{r+1}), r ∈ idx.

    The unknown is the offset from the left atom, so its relative precision is
    that of a float even when the gap is many orders below |λ_r|; distances
    u − λ_i = (λ_r − λ_i) + s are formed from the exact offsets.  Safeguarded
    Newton on ψ (bisection whenever a step leaves the sign bracket)."""
    a = lam[idx]
    ch, cl = _offsets(lam, a)
    g = -(ch[np.arange(idx.size), idx + 1] + cl[np.arange(idx.size), idx + 1])   # λ_{r+1} − λ_r
    lo = np.zeros(idx.size)
    hi = g.copy()
    s = 0.5 * g
    active = np.ones(idx.size, bool)
    eps = np.finfo(float).eps
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(200):
            k = np.nonzero(active)[0]
            if k.size == 0:
                break
            d = (ch[k] + s[k, None]) + cl[k]
            inv = 1.0 / d
            inv2 = inv * inv
            psi = (w * inv2 * inv).sum(axis=1)
            dpsi = -3.0 * (w * inv2 * inv2).sum(axis=1)
            zero = psi == 0
            pos = psi > 0
            lo[k[pos]] = s[k[pos]]
            hi[k[~pos & ~zero]] = s[k[~pos & ~zero]]
            sn = s[k] - psi / dpsi
            out = ~((sn > lo[k]) & (sn < hi[k]))
            sn[out] = lo[k][out] + 0.5 * (hi[k][out] - lo[k][out])
            sn[zero] = s[k][zero]
            done = zero | (sn == s[k]) | (hi[k] - lo[k] <= 4.0 * eps * hi[k])
            s[k] = sn
            active[k[done]] = False
    return s


def _roots_chunked(lam, w, idx):
    if idx.size == 0:
        return np.zeros(0)
    step = max(1, _CHUNK // max(lam.size, 1))
    return np.concatenate([_roots(lam, w, idx[i:i + step]) for i in range(0, idx.size, step)])


def _phi_dd(a, s, lam, w):
    """Φ_raw(λ_r + s) = Σ w_i/((λ_r − λ_i) + s)² as a double-double (all terms positive)."""
    ch, cl = _two_sum(a, -lam)                       # λ_r − λ_i exactly
    x, xe = _two_sum(ch, s)
    dh, dl = _two_sum(x, xe + cl)                    # distance u − λ_i to ~2⁻¹⁰⁴
    p, e = _two_prod(dh, dh)
    e = e + 2.0 * dh * dl                            # (u − λ)² ≈ p + e
    sh, sl = _two_sum(p, e)
    q1 = w / sh
    m, me = _two_prod(q1, sh)
    r = ((w - m) - me) - q1 * sl
    q2 = r / sh
    return _exact_sum_dd(np.concatenate([q1, q2]))


def caustic_time_exact(lam, w, cand):
    """min over the gaps ``cand`` of W/Φ_raw(u*), rounded once; ``inf`` if no gap."""
    if cand.size == 0:
        return math.inf
    s = _roots_chunked(lam, w, cand)
    W = float(w.sum())
    phi = np.empty(cand.size)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for i in range(0, cand.size, 256):
            j = slice(i, i + 256)
            d = (lam[cand[j], None] - lam[None, :]) + s[j, None]
            phi[j] = (w / (d * d)).sum(axis=1)
        t_float = W / phi
    best = float(np.min(t_float))
    # extended-precision evaluation on every gap whose float read is within 1e-9 of the minimum
    near = np.nonzero(t_float <= best * (1.0 + 1e-9))[0]
    Wh, Wl = _exact_sum_dd(w)
    out = math.inf
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for j in near:
            ph, pl = _phi_dd(float(lam[cand[j]]), float(s[j]), lam, w)
            if not math.isfinite(ph):
                return 0.0
            out = min(out, _dd_div(Wh, Wl, ph, pl))
    return out
