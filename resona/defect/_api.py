"""Public 6.0 entry points of the defect subsystem."""
from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np

from .._core._backend import _host, _safe_host_norm, _xp
from .._core.errors import DomainError, InvalidArgument, NonFiniteInput, ShapeError, UnsupportedType
from ._defect import defect as _defect, generator_read as _generator_read, generator_read_converged as _generator_read_converged

__all__ = ["generator_symbol", "spectral_mismatch"]


def generator_symbol(P_n, P_2n, t, n, *, converged=False, P_4n=None, solver="be"):
    """The generator observable A²e^{−tA}u₀ read off the discretisation defect.

    ``converged=False``: the first-order (O(n⁻¹)) read (4n/t²)(P_n − P_2n) for
    the one-step ``solver`` ('be' backward Euler).
    ``converged=True``: the second-order (O(n⁻²)) Richardson-extrapolated read
    2·G_2n − G_n from three resolutions (needs ``P_4n``); returns
    ``(value, p_obs)`` where ``p_obs = log₂(‖P_n − P_2n‖ / ‖P_2n − P_4n‖)`` is
    the observed three-grid defect convergence order (~1 in the asymptotic
    backward-Euler regime, or ``nan`` when a defect vanishes)."""
    if isinstance(converged, (bool, np.bool_)):
        converged = bool(converged)
    if converged is False:
        return _generator_read(P_n, P_2n, t, n, solver=solver)
    if converged is True:
        if P_4n is None:
            raise InvalidArgument("generator_symbol(converged=True) needs P_4n")
        val, _ = _generator_read_converged(P_n, P_2n, P_4n, t, n, solver=solver)
        d1 = _safe_host_norm(_defect(P_n, P_2n))
        d2 = _safe_host_norm(_defect(P_2n, P_4n))
        if d1 > 0.0 and d2 > 0.0 and math.isfinite(d1) and math.isfinite(d2):
            p_obs = math.log2(d1) - math.log2(d2)
        else:
            p_obs = float("nan")
        return val, p_obs
    raise InvalidArgument(f"converged must be True or False, got {converged!r}")


_NORMS = ("max", "l1", "l2")
_EXACT_INT_LIMIT = 1 << 52


def _has_lossy_exact_nodes(x) -> bool:
    """True if x contains exact int, integer ndarray, longdouble, Decimal, or Fraction
    nodes that cannot round-trip through IEEE 754 float64 losslessly."""
    if hasattr(x, "nodes") and hasattr(x, "weights"):
        raw = _host(x.nodes)
    elif isinstance(x, tuple) and len(x) == 2 and not isinstance(x[0], (int, float, Fraction, Decimal, complex, np.number)):
        raw = _host(x[0])
    elif isinstance(x, (np.ndarray, list, tuple)) or _xp(x) is not None:
        raw = _host(x)
    else:
        return False
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.size == 0:
            return False
        if raw.dtype != np.bool_ and np.issubdtype(raw.dtype, np.integer):
            if raw.dtype.itemsize < 8:
                return False
            return int(np.max(raw)) >= _EXACT_INT_LIMIT or int(np.min(raw)) <= -_EXACT_INT_LIMIT
        if raw.dtype == np.longdouble and np.finfo(np.longdouble).nmant > 52:
            if not np.all(np.isfinite(raw)):
                return False
            return bool(np.any(raw != raw.astype(np.float64).astype(np.longdouble)))
        if raw.dtype != object:
            return False
    try:
        for v in raw:
            if isinstance(v, (bool, np.bool_)):
                continue
            if isinstance(v, (int, np.integer)):
                if abs(int(v)) >= _EXACT_INT_LIMIT:
                    return True
            elif isinstance(v, Fraction):
                vf = Fraction(int(v.numerator), int(v.denominator))
                try:
                    fv = float(vf)
                except OverflowError:
                    return True
                if not math.isfinite(fv) or Fraction(fv) != vf:
                    return True
            elif isinstance(v, Decimal):
                if v.is_finite():
                    num, den = v.as_integer_ratio()
                    vf = Fraction(int(num), int(den))
                    try:
                        fv = float(vf)
                    except OverflowError:
                        return True
                    if not math.isfinite(fv) or Fraction(fv) != vf:
                        return True
            elif isinstance(v, np.longdouble) and np.finfo(np.longdouble).nmant > 52:
                if np.isfinite(v) and v != np.longdouble(float(v)):
                    return True
    except TypeError:
        return False
    return False


def _to_exact_rational(v, name: str, kind: str) -> Fraction:
    if isinstance(v, (bool, np.bool_)) or v is None:
        raise UnsupportedType(f"{name}: numeric {kind} needed, got {type(v).__name__}")
    if isinstance(v, Fraction):
        return Fraction(int(v.numerator), int(v.denominator))
    if isinstance(v, (int, np.integer)):
        return Fraction(int(v), 1)
    if isinstance(v, Decimal):
        if not v.is_finite():
            raise NonFiniteInput(f"{name} contains non-finite {kind}")
        num, den = v.as_integer_ratio()
        return Fraction(int(num), int(den))
    if isinstance(v, (complex, np.complexfloating)):
        if not (np.isfinite(v.real) and np.isfinite(v.imag)):
            raise NonFiniteInput(f"{name} contains non-finite {kind}")
        if v.imag != 0:
            if kind == "weights":
                raise InvalidArgument(f"{name}: weights must be real and non-negative")
            raise DomainError(f"{name}: spectral_mismatch compares real spectra (the nodes are complex)")
        return _to_exact_rational(v.real, name, kind)
    if isinstance(v, np.longdouble):
        if not np.isfinite(v):
            raise NonFiniteInput(f"{name} contains non-finite {kind}")
        if v == 0:
            return Fraction(0, 1)
        m, e = np.frexp(v)
        nmant = int(np.finfo(np.longdouble).nmant) + 1
        man_int = int(np.ldexp(m, nmant))
        sh = int(e) - nmant
        return Fraction(man_int << sh, 1) if sh >= 0 else Fraction(man_int, 1 << (-sh))
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if not math.isfinite(fv):
            raise NonFiniteInput(f"{name} contains non-finite {kind}")
        num, den = fv.as_integer_ratio()
        return Fraction(int(num), int(den))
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


def _exact_fraction_sqrt_to_float(q: Fraction) -> float:
    """Overflow/underflow-free conversion of sqrt(q) for non-negative exact Fraction q."""
    if q <= 0:
        return 0.0
    num, den = q.numerator, q.denominator
    k = (num.bit_length() - den.bit_length()) // 2
    sh = 2 * k
    scaled = Fraction(num, den << sh) if sh >= 0 else Fraction(num << (-sh), den)
    val = math.sqrt(float(scaled))
    try:
        return math.ldexp(val, k)
    except OverflowError:
        return math.inf


def _exact_rational_mismatch(spectrum, reference_spectrum, norm: str) -> float:
    xa, pa = _as_exact_measure(spectrum, "spectrum")
    xb, pb = _as_exact_measure(reference_spectrum, "reference_spectrum")
    i = j = 0
    na, nb = len(pa), len(pb)
    rem_a, rem_b = pa[0], pb[0]
    max_gap = Fraction(0, 1)
    l1_acc = Fraction(0, 1)
    l2_sq_acc = Fraction(0, 1)
    while i < na and j < nb:
        take = rem_a if rem_a <= rem_b else rem_b
        gap_q = abs(xa[i] - xb[j])
        if gap_q > max_gap:
            max_gap = gap_q
        if norm == "l1":
            l1_acc += take * gap_q
        elif norm == "l2":
            l2_sq_acc += take * gap_q * gap_q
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
    if norm == "max":
        try:
            return float(max_gap)
        except OverflowError:
            return math.inf
    if norm == "l1":
        try:
            return float(l1_acc)
        except OverflowError:
            return math.inf
    return _exact_fraction_sqrt_to_float(l2_sq_acc)


def _as_measure(x, name):
    """(nodes, scaled weights, needs_exact) of a spectrum given as a 1-D array of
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
    if w.dtype == object or not np.issubdtype(w.dtype, np.number):
        raise UnsupportedType(f"{name}: numeric weights needed, got dtype {w.dtype}")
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
    w_min = float(np.min(w))
    # Extreme weight dynamic range (< 1e-12): float64 mass normalization loses rare atoms (R22)
    if w_min < 1e-12 * w_max:
        return None, None, True
    # Normalize weights by an exact power of 2 BEFORE duplicate-node merging so sum(w) never overflows (R48)
    _, e_wmax = math.frexp(w_max)
    if e_wmax > 500 or e_wmax < -500:
        w = np.ldexp(w, -e_wmax)
    nodes = np.asarray(nodes, dtype=np.float64)
    if nodes.size > 1 and not np.all(nodes[1:] > nodes[:-1]):
        order = np.argsort(nodes, kind="stable")
        nodes, w = nodes[order], w[order]
        uniq = np.concatenate([[True], nodes[1:] != nodes[:-1]])
        if not np.all(uniq):
            starts = np.flatnonzero(uniq)
            nodes = nodes[starts]
            w = np.add.reduceat(w, starts)
    return nodes, w, False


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
    xa, wa_raw, exact_a = _as_measure(spectrum, "spectrum")
    xb, wb_raw, exact_b = _as_measure(reference_spectrum, "reference_spectrum")
    if exact_a or exact_b:
        return _exact_rational_mismatch(spectrum, reference_spectrum, norm)

    # Exact power-of-2 coordinate scaling prevents |xa - xb| overflow at ±1e308 (R47) and underflow at 1e-200
    coord_max = max(float(np.max(np.abs(xa))), float(np.max(np.abs(xb))))
    if coord_max == 0.0:
        return 0.0
    if coord_max > 1e150 or coord_max < 1e-150:
        _, coord_shift = math.frexp(coord_max)
        xa = np.ldexp(xa, -coord_shift)
        xb = np.ldexp(xb, -coord_shift)
    else:
        coord_shift = 0

    def _unscale(val: float) -> float:
        if coord_shift == 0 or val == 0.0 or not math.isfinite(val):
            return val
        try:
            return math.ldexp(val, coord_shift)
        except OverflowError:
            return math.inf

    if xa.size == xb.size and np.all(wa_raw == wa_raw[0]) and np.all(wb_raw == wb_raw[0]):
        gap = np.abs(xa - xb)
        g_max = float(np.max(gap)) if gap.size else 0.0
        if norm == "max" or g_max == 0.0:
            return _unscale(g_max)
        if norm == "l1":
            return _unscale(float(np.mean(gap)))
        return _unscale(math.sqrt(float(np.mean(gap * gap))))

    # Only shortcut to 0.0 when weights are bit-identical up to an exact power of 2 (never float division: R21)
    if xa.shape == xb.shape and np.array_equal(xa, xb):
        _, ea0 = math.frexp(float(wa_raw[0]))
        _, eb0 = math.frexp(float(wb_raw[0]))
        if np.array_equal(np.ldexp(wa_raw, -ea0), np.ldexp(wb_raw, -eb0)):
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
            return _unscale(float(np.max(gap)) if gap.size else 0.0)
    else:
        wa = wa_raw / float(wa_raw.sum())
        wb = wb_raw / float(wb_raw.sum())
        ta, tb = np.cumsum(wa), np.cumsum(wb)
        ta[-1] = tb[-1] = 1.0
        n_max = max(ta.size, tb.size)
        eps_base = float(np.finfo(np.float64).eps)
        eps_cdf = (max(16, 4 * n_max) if norm == "max" else 16) * eps_base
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
            return _exact_rational_mismatch(spectrum, reference_spectrum, norm)
        t0 = np.unique(np.concatenate([[0.0], ta, tb]))
        length = np.diff(t0)
        qa = xa[np.minimum(np.searchsorted(ta, t0[1:], side="left"), xa.size - 1)]
        qb = xb[np.minimum(np.searchsorted(tb, t0[1:], side="left"), xb.size - 1)]
        gap = np.abs(qa - qb)
        if norm == "max":
            live = length > 0
            return _unscale(float(np.max(gap[live])) if np.any(live) else 0.0)

    g_max = float(np.max(gap)) if gap.size else 0.0
    if g_max == 0.0:
        return 0.0
    if norm == "l1":
        return _unscale(float(np.sum(length * gap)))
    return _unscale(math.sqrt(float(np.sum(length * (gap * gap)))))
