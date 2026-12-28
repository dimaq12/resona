"""Public 6.0 entry points of the defect subsystem."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .._core._backend import _host
from .._core.errors import DomainError, InvalidArgument, NonFiniteInput, ShapeError, UnsupportedType
from ._defect import generator_read as _generator_read, generator_read_converged as _generator_read_converged

__all__ = ["generator_symbol", "spectral_mismatch"]


def generator_symbol(P_n, P_2n, t, n, *, converged=False, P_4n=None, solver="be"):
    """The generator observable A²e^{−tA}u₀ read off the discretisation defect.

    ``converged=False``: the first-order read (4n/t²)(P_n − P_2n) for the
    one-step ``solver`` ('be' backward Euler, …).  ``converged=True``: the
    Richardson-converged read from three resolutions (needs ``P_4n``); returns
    (value, estimated convergence order)."""
    if isinstance(converged, (bool, np.bool_)):
        converged = bool(converged)
    if converged is False:
        return _generator_read(P_n, P_2n, t, n, solver=solver)
    if converged is True:
        if P_4n is None:
            raise InvalidArgument("generator_symbol(converged=True) needs P_4n")
        return _generator_read_converged(P_n, P_2n, P_4n, t, n, solver=solver)
    raise InvalidArgument(f"converged must be True or False, got {converged!r}")


_NORMS = ("max", "l1", "l2")


def _has_lossy_exact_nodes(x) -> bool:
    """True if x is a raw Python sequence (or (nodes, weights) pair) containing
    exact int or Fraction nodes that cannot round-trip through float64 losslessly."""
    if isinstance(x, np.ndarray):
        return False
    if hasattr(x, "nodes") and hasattr(x, "weights"):
        raw = x.nodes
    elif isinstance(x, tuple) and len(x) == 2 and not isinstance(x[0], (int, float, Fraction, complex, np.number)):
        raw = x[0]
    elif isinstance(x, (list, tuple)):
        raw = x
    else:
        return False
    if isinstance(raw, np.ndarray) and raw.dtype != object:
        return False
    try:
        for v in raw:
            if isinstance(v, bool):
                continue
            if isinstance(v, int):
                if abs(v) > 9007199254740992:
                    return True
            elif isinstance(v, Fraction):
                fv = float(v)
                if not math.isfinite(fv) or Fraction(fv) != v:
                    return True
    except TypeError:
        return False
    return False


def _to_exact_rational(v, name: str, kind: str) -> Fraction:
    if isinstance(v, (bool, np.bool_)) or v is None:
        raise UnsupportedType(f"{name}: numeric {kind} needed, got {type(v).__name__}")
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, Fraction):
        return v
    if isinstance(v, np.integer):
        return Fraction(int(v))
    if isinstance(v, (complex, np.complexfloating)):
        if not (math.isfinite(v.real) and math.isfinite(v.imag)):
            raise NonFiniteInput(f"{name} contains non-finite {kind}")
        if v.imag != 0.0:
            if kind == "weights":
                raise InvalidArgument(f"{name}: weights must be real and non-negative")
            raise DomainError(f"{name}: spectral_mismatch compares real spectra (the nodes are complex)")
        return Fraction(float(v.real))
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if not math.isfinite(fv):
            raise NonFiniteInput(f"{name} contains non-finite {kind}")
        return Fraction(fv)
    raise UnsupportedType(f"{name}: numeric {kind} needed, got {type(v).__name__}")


def _as_exact_measure(x, name: str):
    if hasattr(x, "nodes") and hasattr(x, "weights"):
        raw_n, raw_w = list(_host(x.nodes)), list(_host(x.weights))
    elif isinstance(x, tuple) and len(x) == 2 and not isinstance(x[0], (int, float, Fraction, complex, np.number)):
        n_arr = _host(x[0])
        w_arr = _host(x[1])
        if np.ndim(n_arr) != 1 or np.ndim(w_arr) != 1:
            raise ShapeError(f"{name}: nodes and weights must be 1-D of equal length")
        raw_n, raw_w = list(n_arr), list(w_arr)
    else:
        if callable(x) and not hasattr(x, "shape"):
            raise UnsupportedType(f"{name}: a spectrum is an array of eigenvalues or a measure, not a callable")
        h = _host(x)
        if isinstance(h, np.ndarray) and h.ndim != 1:
            raise ShapeError(f"{name} must be 1-D eigenvalues or a measure, got shape {h.shape}")
        if isinstance(h, (list, tuple)) and len(h) > 0 and isinstance(h[0], (list, tuple, np.ndarray)):
            raise ShapeError(f"{name} must be 1-D eigenvalues or a measure")
        raw_n = list(h)
        raw_w = [1] * len(raw_n)
    if len(raw_n) != len(raw_w):
        raise ShapeError(f"{name}: nodes and weights must be 1-D of equal length")
    if len(raw_n) == 0:
        raise ShapeError(f"{name} is empty")
    nq = [_to_exact_rational(v, name, "nodes") for v in raw_n]
    wq = [_to_exact_rational(v, name, "weights") for v in raw_w]
    if any(w < 0 for w in wq):
        raise InvalidArgument(f"{name}: weights must be non-negative")
    pairs = [(n_i, w_i) for n_i, w_i in zip(nq, wq) if w_i > 0]
    if not pairs:
        raise InvalidArgument(f"{name}: total weight must be positive")
    pairs.sort(key=lambda t: t[0])
    merged_n = [pairs[0][0]]
    merged_w = [pairs[0][1]]
    for n_i, w_i in pairs[1:]:
        if n_i == merged_n[-1]:
            merged_w[-1] += w_i
        else:
            merged_n.append(n_i)
            merged_w.append(w_i)
    tot = sum(merged_w)
    return merged_n, [w_i / tot for w_i in merged_w]


def _exact_rational_mismatch(spectrum, reference_spectrum, norm: str) -> float:
    xa, pa = _as_exact_measure(spectrum, "spectrum")
    xb, pb = _as_exact_measure(reference_spectrum, "reference_spectrum")
    i = j = 0
    na, nb = len(pa), len(pb)
    rem_a, rem_b = pa[0], pb[0]
    max_gap = Fraction(0)
    takes_gaps = [] if norm != "max" else None
    while i < na and j < nb:
        take = rem_a if rem_a <= rem_b else rem_b
        gap_q = abs(xa[i] - xb[j])
        if gap_q > max_gap:
            max_gap = gap_q
        if takes_gaps is not None:
            takes_gaps.append((take, gap_q))
        rem_a -= take
        rem_b -= take
        if rem_a == 0:
            i += 1
            if i < na:
                rem_a = pa[i]
        if rem_b == 0:
            j += 1
            if j < nb:
                rem_b = pb[j]
    if max_gap == 0:
        return 0.0
    try:
        gmax_f = float(max_gap)
    except OverflowError:
        return math.inf
    if norm == "max" or not math.isfinite(gmax_f):
        return gmax_f
    if norm == "l1":
        acc = sum(float(tk) * float(gp / max_gap) for tk, gp in takes_gaps)
        return gmax_f * acc
    acc2 = sum(float(tk) * (float(gp / max_gap) ** 2) for tk, gp in takes_gaps)
    return gmax_f * math.sqrt(acc2)


def _as_measure(x, name):
    """(nodes, unit-mass weights) of a spectrum given as a 1-D array of
    eigenvalues, a (nodes, weights) pair or an object with ``nodes`` and
    ``weights`` (``Spectrum``, ``HermitianSpectrum``)."""
    if hasattr(x, "nodes") and hasattr(x, "weights"):
        nodes, w = np.asarray(_host(x.nodes)), np.asarray(_host(x.weights))
    elif isinstance(x, tuple) and len(x) == 2 and np.ndim(x[0]) == 1 and np.ndim(x[1]) == 1:
        nodes, w = np.asarray(_host(x[0])), np.asarray(_host(x[1]))
    else:
        if callable(x) and not hasattr(x, "shape"):
            raise UnsupportedType(f"{name}: a spectrum is an array of eigenvalues or a measure, not a callable")
        nodes = np.asarray(_host(x))
        if nodes.ndim != 1:
            raise ShapeError(f"{name} must be 1-D eigenvalues or a measure, got shape {nodes.shape}")
        w = np.ones(nodes.shape[0])
    if nodes.dtype == object or not np.issubdtype(nodes.dtype, np.number):
        raise UnsupportedType(f"{name}: numeric nodes needed, got dtype {nodes.dtype}")
    if nodes.ndim != 1 or w.shape != nodes.shape:
        raise ShapeError(f"{name}: nodes and weights must be 1-D of equal length")
    if nodes.size == 0:
        raise ShapeError(f"{name} is empty")
    if not (np.all(np.isfinite(nodes)) and np.all(np.isfinite(w))):
        raise NonFiniteInput(f"{name} contains non-finite nodes or weights")
    if np.iscomplexobj(nodes):
        if np.any(nodes.imag != 0):
            raise DomainError(f"{name}: spectral_mismatch compares real spectra (the nodes are complex)")
        nodes = nodes.real
    if np.iscomplexobj(w):
        if np.any(w.imag != 0):
            raise InvalidArgument(f"{name}: weights must be real and non-negative")
        w = w.real
    w = np.asarray(w, dtype=np.float64)
    if np.any(w < 0):
        raise InvalidArgument(f"{name}: weights must be non-negative")
    w_max = float(np.max(w))
    if not w_max > 0.0:
        raise InvalidArgument(f"{name}: total weight must be positive")
    if not np.all(w > 0):
        pos = w > 0
        nodes = nodes[pos]
        w = w[pos]
    nodes = np.asarray(nodes, dtype=np.float64)
    if nodes.size > 1 and not np.all(nodes[1:] > nodes[:-1]):
        order = np.argsort(nodes, kind="stable")
        nodes, w = nodes[order], w[order]
        uniq = np.concatenate([[True], nodes[1:] != nodes[:-1]])
        if not np.all(uniq):
            starts = np.flatnonzero(uniq)
            nodes = nodes[starts]
            if w_max > 1e290 and float(np.min(w)) > 1e-140:
                w = np.ldexp(np.add.reduceat(np.ldexp(w, -512), starts), 512)
            else:
                w = np.add.reduceat(w, starts)
    return nodes, w


def _exact_fraction_coupling(xa, wa_raw, xb, wb_raw):
    """Exact two-pointer Monge–Kantorovich 1-D coupling over Q (triggered only
    when a tiny positive weight underflows in float64 cumulative summation)."""
    fa = [Fraction(float(v)) for v in wa_raw]
    fb = [Fraction(float(v)) for v in wb_raw]
    sa, sb = sum(fa), sum(fb)
    pa = [v / sa for v in fa]
    pb = [v / sb for v in fb]
    lengths = []
    gaps = []
    i = j = 0
    na, nb = len(pa), len(pb)
    rem_a, rem_b = pa[0], pb[0]
    while i < na and j < nb:
        take = rem_a if rem_a <= rem_b else rem_b
        lengths.append(float(take))
        gaps.append(abs(float(xa[i]) - float(xb[j])))
        rem_a -= take
        rem_b -= take
        if rem_a == 0:
            i += 1
            if i < na:
                rem_a = pa[i]
        if rem_b == 0:
            j += 1
            if j < nb:
                rem_b = pb[j]
    return np.asarray(lengths, dtype=np.float64), np.asarray(gaps, dtype=np.float64)


def spectral_mismatch(spectrum, reference_spectrum, *, norm="max"):
    """Exact-penalty mismatch between a spectrum and a reference spectrum.

    spectral_mismatch(spectrum, reference_spectrum, *, norm='max') -> float

    Both spectra are read as unit-mass measures on the real line (a 1-D array
    of eigenvalues carries equal weights) and compared through their quantile
    functions Q, Q_ref:

    ``'max'``  sup_t |Q(t) − Q_ref(t)| — the ∞-Wasserstein distance; for two
               lists of n eigenvalues it is max_i |λ_(i) − μ_(i)| over the sorted
               (Lidskii-optimal) matching.  This is Eremin's exact penalty: a
               non-smooth max-type penalty whose finite multiplier recovers the
               constrained optimum, unlike a squared penalty.
    ``'l1'``   ∫|Q − Q_ref| dt, the 1-Wasserstein distance (the mean sorted gap
               for two equal-length lists), the summed exact penalty
    ``'l2'``   (∫|Q − Q_ref|² dt)^½, the 2-Wasserstein distance (smooth, not exact)

    Unit of the eigenvalues.  Symmetric, zero iff the measures coincide,
    translation and scale covariant: mismatch(aλ + b, aμ + b) = |a|·mismatch(λ, μ).
    """
    if not isinstance(norm, str) or norm not in _NORMS:
        raise InvalidArgument(f"norm must be one of {_NORMS}, got {norm!r}")
    if _has_lossy_exact_nodes(spectrum) or _has_lossy_exact_nodes(reference_spectrum):
        return _exact_rational_mismatch(spectrum, reference_spectrum, norm)
    xa, wa_raw = _as_measure(spectrum, "spectrum")
    xb, wb_raw = _as_measure(reference_spectrum, "reference_spectrum")
    if xa.size == xb.size and np.all(wa_raw == wa_raw[0]) and np.all(wb_raw == wb_raw[0]):
        gap = np.abs(xa - xb)
        g_max = float(np.max(gap)) if gap.size else 0.0
        if norm == "max" or g_max == 0.0 or not math.isfinite(g_max):
            return g_max
        if norm == "l1":
            if 1e-100 <= g_max <= 1e100:
                return float(np.mean(gap))
            return g_max * float(np.mean(gap / g_max))
        return g_max * math.sqrt(float(np.mean((gap / g_max) ** 2)))
    wa_scaled = wa_raw / float(np.max(wa_raw))
    wb_scaled = wb_raw / float(np.max(wb_raw))
    if xa.shape == xb.shape and np.array_equal(xa, xb) and np.array_equal(wa_scaled, wb_scaled):
        return 0.0

    int_ok = (
        float(np.max(wa_raw)) <= 1e9
        and float(np.max(wb_raw)) <= 1e9
        and np.all(wa_raw == np.floor(wa_raw))
        and np.all(wb_raw == np.floor(wb_raw))
        and float(wa_raw.sum()) <= 1e9
        and float(wb_raw.sum()) <= 1e9
    )
    if int_ok:
        ca = wa_raw.astype(np.int64)
        cb = wb_raw.astype(np.int64)
        sa_i, sb_i = int(ca.sum()), int(cb.sum())
        g = math.gcd(sa_i, sb_i)
        ma, mb = sb_i // g, sa_i // g
        tot_i = sa_i * ma
        ta_i = np.cumsum(ca * ma)
        tb_i = np.cumsum(cb * mb)
        t_i = np.unique(np.concatenate([np.array([0], dtype=np.int64), ta_i, tb_i]))
        length = np.diff(t_i).astype(np.float64) / float(tot_i)
        qa = xa[np.minimum(np.searchsorted(ta_i, t_i[1:], side="left"), xa.size - 1)]
        qb = xb[np.minimum(np.searchsorted(tb_i, t_i[1:], side="left"), xb.size - 1)]
        gap = np.abs(qa - qb)
        if norm == "max":
            return float(np.max(gap)) if gap.size else 0.0
    else:
        wa = wa_scaled / float(wa_scaled.sum())
        wb = wb_scaled / float(wb_scaled.sum())
        ta, tb = np.cumsum(wa), np.cumsum(wb)
        ta[-1] = tb[-1] = 1.0
        eps_cdf = 8.0 * float(np.finfo(np.float64).eps)
        cross_close = False
        if ta.size > 1 and tb.size > 1:
            ia = ta[:-1]
            ib = tb[:-1]
            idx = np.searchsorted(ib, ia, side="left")
            idx_hi = np.minimum(idx, ib.size - 1)
            idx_lo = np.maximum(idx - 1, 0)
            cross_close = bool(
                np.any(np.abs(ia - ib[idx_hi]) <= eps_cdf)
                or np.any(np.abs(ia - ib[idx_lo]) <= eps_cdf)
            )
        collapsed = (
            cross_close
            or ta[0] <= eps_cdf or tb[0] <= eps_cdf
            or (ta.size > 1 and bool(np.any(np.diff(ta) <= eps_cdf)))
            or (tb.size > 1 and bool(np.any(np.diff(tb) <= eps_cdf)))
        )
        if collapsed:
            length, gap = _exact_fraction_coupling(xa, wa_raw, xb, wb_raw)
            if norm == "max":
                return float(np.max(gap)) if gap.size else 0.0
        else:
            t0 = np.unique(np.concatenate([[0.0], ta, tb]))
            length = np.diff(t0)
            qa = xa[np.minimum(np.searchsorted(ta, t0[1:], side="left"), xa.size - 1)]
            qb = xb[np.minimum(np.searchsorted(tb, t0[1:], side="left"), xb.size - 1)]
            gap = np.abs(qa - qb)
            if norm == "max":
                live = length > 0
                return float(np.max(gap[live])) if np.any(live) else 0.0

    g_max = float(np.max(gap)) if gap.size else 0.0
    if g_max == 0.0 or not math.isfinite(g_max):
        return g_max
    if norm == "l1":
        if 1e-100 <= g_max <= 1e100:
            return float(np.sum(length * gap))
        return g_max * float(np.sum(length * (gap / g_max)))
    return g_max * math.sqrt(float(np.sum(length * ((gap / g_max) ** 2))))
