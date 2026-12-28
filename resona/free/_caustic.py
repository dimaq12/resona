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
        if np.iscomplexobj(a):
            raise InvalidArgument("caustic_time: nodes and weights must be real")
    lam = np.asarray(nodes, dtype=float)
    w = np.asarray(weights, dtype=float)
    if lam.ndim > 1 or w.ndim > 1:
        raise ShapeError(f"caustic_time reads one measure: nodes and weights must be 1-D, got shapes "
                         f"{lam.shape} and {w.shape} (loop over a batch of measures)")
    lam, w = lam.ravel(), w.ravel()
    if lam.shape != w.shape:
        raise ShapeError(f"nodes and weights differ in length: {lam.size} vs {w.size}")
    if lam.size == 0:
        raise InvalidArgument("caustic_time: measure must have at least one atom")
    if not (np.isfinite(lam).all() and np.isfinite(w).all()):
        raise NonFiniteInput("caustic_time: nodes and weights must be finite")
    if (w < 0).any():
        raise InvalidArgument("caustic_time: weights must be non-negative")
    w_max = float(np.max(w))
    if not (w_max > 0.0):
        raise InvalidArgument("caustic_time: weights must have positive total mass")
    if w_max > 1e150 or w_max < 1e-150:
        w = np.ldexp(w, -min(max(math.frexp(w_max)[1], -1022), 1023))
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
    sizes = getattr(spectrum, "probe_sizes", None)
    tol = (1e-12 * (float(np.abs(lam).max()) or 1.0)) if sizes else 0.0
    grp = np.concatenate([[0], np.cumsum(np.diff(lam) > tol)])
    if grp[-1] + 1 < lam.size:
        if sizes:
            cnt = np.bincount(grp)
            lam = np.bincount(grp, weights=lam) / cnt
        else:
            first = np.r_[0, np.nonzero(np.diff(grp))[0] + 1]
            lam = lam[first]
        w = np.bincount(grp, weights=w)
    if lam.size < 2:
        return lam, w, np.zeros(0, int)
    cand = np.nonzero(np.diff(lam) > 0)[0]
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


def _scaled_gap_offsets(lam, idx):
    """Exact power-of-two gap-normalised offsets (ch_s, cl_s, exp2) for gaps r ∈ idx.

    Each gap width g_r = λ_{r+1} − λ_r is scaled by 2^{-e_r} into [0.5, 1.0),
    which preserves every IEEE-754 mantissa bit while keeping all local gap
    distances O(1) across [1e-308, 1e308]."""
    a = lam[idx]
    b = lam[idx + 1]
    with np.errstate(over="ignore"):
        ch, cl = _offsets(lam, a)
        ar = np.arange(idx.size)
        g_raw = -(ch[ar, idx + 1] + cl[ar, idx + 1])
    exp2 = np.empty(idx.size, dtype=int)
    fin = np.isfinite(g_raw) & (g_raw > 0.0)
    if np.all(fin):
        _, exp2 = np.frexp(g_raw)
        exp2 = np.asarray(exp2, dtype=int)
        with np.errstate(over="ignore", under="ignore"):
            ch_s = np.ldexp(ch, -exp2[:, None])
            cl_s = np.ldexp(cl, -exp2[:, None])
    else:
        _, e_fin = np.frexp(np.where(fin, g_raw, 1.0))
        exp2 = np.where(fin, e_fin, 1023).astype(int)
        with np.errstate(over="ignore", under="ignore"):
            ch_s = np.ldexp(ch, -exp2[:, None])
            cl_s = np.ldexp(cl, -exp2[:, None])
        bad = ~fin
        if np.any(bad):
            a_b = np.ldexp(a[bad], -1023)
            lam_b = np.ldexp(lam, -1023)
            ch_b, cl_b = _offsets(lam_b, a_b)
            ch_s[bad] = ch_b
            cl_s[bad] = cl_b
    far = np.abs(ch_s) > 1e60
    if np.any(far):
        cl_s = np.where(far, 0.0, cl_s)
    return ch_s, cl_s, exp2


def _roots_scaled(lam, w, idx):
    """Scaled offsets ŝ* = (u* − λ_r)·2^{-e_r} ∈ (0, ĝ_r) and exponents e_r for r ∈ idx.

    Scaling each gap by an exact power of two 2^{-e_r} places ĝ_r in [0.5, 1.0),
    preventing 1/d³ and 1/d⁴ overflow/underflow at extreme scales (e.g. d = 1e120
    or d = 1e-140) with zero loss of mantissa precision."""
    ch_s, cl_s, exp2 = _scaled_gap_offsets(lam, idx)
    ar = np.arange(idx.size)
    g = -(ch_s[ar, idx + 1] + cl_s[ar, idx + 1])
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
            d = (ch_s[k] + s[k, None]) + cl_s[k]
            inv = 1.0 / d
            inv2 = inv * inv
            psi = (w * inv2 * inv).sum(axis=1)
            dpsi = -3.0 * (w * inv2 * inv2).sum(axis=1)
            zero = psi == 0.0
            pos = psi > 0.0
            neg = psi < 0.0
            lo[k[pos]] = s[k[pos]]
            hi[k[neg]] = s[k[neg]]
            sn = s[k] - psi / dpsi
            out = ~((sn > lo[k]) & (sn < hi[k]))
            sn[out] = lo[k][out] + 0.5 * (hi[k][out] - lo[k][out])
            sn[zero] = s[k][zero]
            done = zero | (sn == s[k]) | (hi[k] - lo[k] <= 4.0 * eps * hi[k])
            s[k] = sn
            active[k[done]] = False
    return s, exp2


def _roots(lam, w, idx):
    """Offsets s* = u* − λ_r in every gap (λ_r, λ_{r+1}), r ∈ idx."""
    s_hat, exp2 = _roots_scaled(lam, w, idx)
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(s_hat, exp2)


def _roots_scaled_chunked(lam, w, idx):
    if idx.size == 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    step = max(1, _CHUNK // max(lam.size, 1))
    parts = [_roots_scaled(lam, w, idx[i:i + step]) for i in range(0, idx.size, step)]
    return (np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]))


def _roots_chunked(lam, w, idx):
    """Unscaled offsets s* = u* − λ_r for r ∈ idx (also used by resona.free._block)."""
    if idx.size == 0:
        return np.zeros(0)
    s_hat, exp2 = _roots_scaled_chunked(lam, w, idx)
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(s_hat, exp2)


def _phi_dd_scaled(ch_row, cl_row, s_hat, w):
    """Φ̂_raw = Σ w_i / (ĉ_i + ŝ)² in double-double arithmetic on O(1)-scaled gap."""
    keep = np.abs(ch_row) <= 1e60
    ch_k, cl_k, w_k = ch_row[keep], cl_row[keep], w[keep]
    x, xe = _two_sum(ch_k, s_hat)
    dh, dl = _two_sum(x, xe + cl_k)                  # scaled distance to ~2⁻¹⁰⁴
    p, e = _two_prod(dh, dh)
    e = e + 2.0 * dh * dl                            # d̂² ≈ p + e
    sh, sl = _two_sum(p, e)
    q1 = w_k / sh
    m, me = _two_prod(q1, sh)
    r = ((w_k - m) - me) - q1 * sl
    q2 = r / sh
    return _exact_sum_dd(np.concatenate([q1, q2]))


def caustic_time_exact(lam, w, cand):
    """min over the gaps ``cand`` of W/Φ_raw(u*), rounded once; ``inf`` if no gap."""
    if cand.size == 0:
        return math.inf
    s_hat, exp2 = _roots_scaled_chunked(lam, w, cand)
    W = float(w.sum())
    phi_hat = np.empty(cand.size)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for i in range(0, cand.size, 256):
            j = slice(i, i + 256)
            ch_s, cl_s, _ = _scaled_gap_offsets(lam, cand[j])
            d_hat = (ch_s + s_hat[j, None]) + cl_s
            phi_hat[j] = (w / (d_hat * d_hat)).sum(axis=1)
        log2_t = 2.0 * exp2 + np.log2(W / phi_hat)
    best_log2 = float(np.min(log2_t))
    # extended-precision evaluation on every gap whose float read is within ~1e-8 of the minimum
    near = np.nonzero(log2_t <= best_log2 + 1e-7)[0]
    Wh, Wl = _exact_sum_dd(w)
    out = math.inf
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for j in near:
            ch_j, cl_j, e_j = _scaled_gap_offsets(lam, cand[j:j + 1])
            ph, pl = _phi_dd_scaled(ch_j[0], cl_j[0], float(s_hat[j]), w)
            if not math.isfinite(ph) or ph <= 0.0:
                return 0.0
            t_scaled = _dd_div(Wh, Wl, ph, pl)
            try:
                t_val = math.ldexp(t_scaled, int(2 * e_j[0]))
            except OverflowError:
                t_val = math.inf
            out = min(out, t_val)
    return out
