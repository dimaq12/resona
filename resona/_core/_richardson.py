"""Richardson extrapolation: the Neville tableau and observed orders of convergence.

A quantity computed with step h (or resolution n = 1/h) has the error expansion

    Q(h) = Q + c_1 h^{p_1} + c_2 h^{p_2} + …,      p_1 < p_2 < …

Sampling it at h, h/r, h/r², … and combining neighbours eliminates one power
per column of the tableau:

    T[0][k] = Q(h / r^k)
    T[j][k] = (r^{p_j} T[j−1][k] − T[j−1][k−1]) / (r^{p_j} − 1)

The top entry T[m][m] is the extrapolated value; the size of the last
correction |T[m][m] − T[m−1][m]| is its a-posteriori error estimate.  The
ratio of successive differences of the raw column gives the observed order
log_r(d_k / d_{k+1}), d_k = ‖Q(h/r^k) − Q(h/r^{k+1})‖, which must match the
assumed p_1 for the extrapolation to be trusted.

NumPy only; values may be scalars or arrays of one shape (real or complex).
Device arrays (torch, CuPy) stay on their device: the tableau is plain
arithmetic and only the norms come back to the host.

    richardson_step(coarse, fine, order, ratio=2)        one elimination step
    richardson_tableau(values, orders, ratio=2)          the full tableau (list of columns)
    richardson_extrapolate(values, orders, ratio=2)      top value and its estimate
    neville_limit(values, ns, p0=1)                      polynomial extrapolation in n^{-p0}
    successive_defects(values)                           d_k = ‖v_k − v_{k+1}‖
    observed_orders(values, ratio=2)                     log_r(d_k / d_{k+1})
    expansion_orders(nominal_order, count, even_base)    the powers p_1 < p_2 < … to eliminate
    orders_consistent(observed, nominal_order, atol)     the observed order agrees with the nominal one
"""
from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np

from ._backend import _host, _norm as _dev_norm, _xp
from .errors import DomainError, InvalidArgument, NonFiniteInput, ShapeError

__all__ = ["richardson_step", "richardson_tableau", "richardson_extrapolate", "RichardsonEstimate",
           "neville_limit", "successive_defects", "observed_orders", "expansion_orders",
           "orders_consistent"]


class RichardsonEstimate(NamedTuple):
    """Top of a Richardson tableau.

    ``value``     the extrapolated quantity T[m][m]
    ``estimate``  ‖T[m][m] − T[m−1][m]‖, the size of the last correction (absolute)
    ``relative``  estimate / ‖value‖ (inf when the value is zero and the estimate is not)
    ``tableau``   the columns T[0], …, T[m] (column j holds entries k = j … len(values) − 1)
    ``orders``    the powers eliminated, one per column after the first
    """
    value: object
    estimate: float
    relative: float
    tableau: list
    orders: tuple


def _norm(x) -> float:
    if _xp(x) is not None:                 # device array: reduced on its device
        return _dev_norm(x.reshape(-1))
    return float(np.linalg.norm(np.ravel(np.asarray(x))))


def _check_ratio(ratio) -> float:
    r = float(ratio)
    if not (math.isfinite(r) and r > 1.0):
        raise InvalidArgument(f"richardson: ratio must be a finite number > 1, got {ratio!r}")
    return r


def _check_values(values, least=1) -> list:
    v = [x if _xp(x) is not None else np.asarray(x) for x in values]
    if len(v) < least:
        raise InvalidArgument(f"richardson: need at least {least} values, got {len(v)}")
    shp = tuple(np.shape(v[0]))
    if any(tuple(np.shape(x)) != shp for x in v):
        raise ShapeError("richardson: all values must have the same shape")
    return v


def _elim_step(coarse, fine, f: float):
    """Constant-preserving overflow-safe evaluation of (f * fine - coarse) / (f - 1)."""
    if _xp(fine) is not None or _xp(coarse) is not None:
        return (f * fine - coarse) / (f - 1.0)
    a = np.asarray(coarse)
    b = np.asarray(fine)
    if a.dtype.kind in "biu":
        a = a.astype(np.float64)
    if b.dtype.kind in "biu":
        b = b.astype(np.float64)
    denom = f - 1.0
    if np.array_equal(a, b):
        return b.copy() if b.ndim > 0 else b[()]
    with np.errstate(over="ignore", invalid="ignore"):
        out = (f * b - a) / denom
    if not np.all(np.isfinite(out)):
        fin_in = np.isfinite(a) & np.isfinite(b)
        if np.any(fin_in & ~np.isfinite(out)):
            with np.errstate(over="ignore", invalid="ignore"):
                ha = 0.5 * a
                hb = 0.5 * b
                safe = 2.0 * (hb + (hb - ha) / denom)
            if out.ndim == 0:
                out = safe
            else:
                out = np.where(fin_in & ~np.isfinite(out), safe, out)
    if np.ndim(coarse) == 0 and np.ndim(fine) == 0 and isinstance(out, np.ndarray) and out.ndim == 0:
        return out[()]
    return out


def richardson_step(coarse, fine, order: float, ratio: float = 2.0):
    """One elimination of the h^order term: (r^p·fine − coarse) / (r^p − 1)."""
    if isinstance(order, (bool, np.bool_)) or not (math.isfinite(float(order)) and float(order) > 0.0):
        raise InvalidArgument("richardson needs p>0")
    f = _check_ratio(ratio) ** float(order)
    if not math.isfinite(f) or f <= 1.0:
        raise InvalidArgument(f"richardson: degenerate elimination factor r^p = {f!r}")
    return _elim_step(coarse, fine, f)


def richardson_tableau(values: Sequence, orders: Sequence, ratio: float = 2.0) -> list:
    """The Neville tableau of ``values`` (step h/ratio^k) eliminating ``orders`` in turn.

    Returns the list of columns; column j is a list of length len(values) whose
    first j entries are None.  Uses min(len(orders), len(values) − 1) columns
    beyond the raw one."""
    v = _check_values(values)
    r = _check_ratio(ratio)
    ps = [float(p) for p in orders]
    if any(not (math.isfinite(p) and p > 0) for p in ps):
        raise InvalidArgument(f"richardson: orders must be positive, got {tuple(orders)!r}")
    m = min(len(ps), len(v) - 1)
    T = [list(v)]
    for j in range(1, m + 1):
        f = r ** ps[j - 1]
        prev = T[-1]
        col = [None] * len(v)
        for k in range(j, len(v)):
            col[k] = _elim_step(prev[k - 1], prev[k], f)
        T.append(col)
    return T


def richardson_extrapolate(values: Sequence, orders: Sequence, ratio: float = 2.0) -> RichardsonEstimate:
    """Extrapolate ``values`` (step h/ratio^k, k = 0 … m) to h → 0.

    ``orders`` are the powers p_1 < p_2 < … of the error expansion; m =
    min(len(orders), len(values) − 1) of them are eliminated.  The estimate is
    the norm of the last correction (the raw difference of the two finest
    values when nothing is eliminated)."""
    v = _check_values(values, least=2)
    if not all(np.all(np.isfinite(np.asarray(_host(x)))) for x in v):
        raise NonFiniteInput("richardson: values must be finite")
    T = richardson_tableau(v, orders, ratio)
    m = len(T) - 1
    top = T[m][-1]
    below = T[m - 1][-1] if m >= 1 else v[-2]
    est = _norm(np.asarray(top) - np.asarray(below))
    if not math.isfinite(est):
        raise NonFiniteInput("richardson: the tableau produced non-finite values")
    nv = _norm(top)
    rel = est / nv if nv > 0 else (0.0 if est == 0 else math.inf)
    return RichardsonEstimate(value=top, estimate=est, relative=rel, tableau=T,
                              orders=tuple(float(p) for p in list(orders)[:m]))


def neville_limit(values: Sequence, ns: Sequence, p0: float = 1.0):
    """Polynomial extrapolation in x = n^{-p0} to n → ∞ (Neville–Aitken recurrence).

    ``values[k]`` is the quantity at resolution ``ns[k]``.  Column ``col`` uses
    the ratio (ns[k] / ns[k − col])^p0, so on a geometric doubling it removes
    n^{-p0}, n^{-2 p0}, … in turn.  Returns the top of the tableau."""
    if isinstance(p0, (bool, np.bool_)):
        raise InvalidArgument(f"richardson_limit: p0 must be a positive finite number, got {p0!r}")
    try:
        p0_f = float(p0)
    except (TypeError, ValueError):
        raise InvalidArgument(f"richardson_limit: p0 must be a positive finite number, got {p0!r}") from None
    if not (math.isfinite(p0_f) and p0_f > 0.0):
        raise InvalidArgument(f"richardson_limit: p0 must be finite and > 0, got {p0!r}")
    v = _check_values(values, least=1)
    if isinstance(ns, np.ndarray) and ns.ndim != 1:
        raise ShapeError(f"richardson_limit: ns must be a 1-D sequence, got shape {ns.shape}")
    try:
        ns_raw = list(ns)
    except TypeError:
        raise InvalidArgument(f"richardson_limit: ns must be a sequence of resolutions, got {ns!r}") from None
    L = len(v)
    if len(ns_raw) != L:
        raise ShapeError(f"richardson_limit: len(values)={L} does not match len(ns)={len(ns_raw)}")
    ns_f = []
    for item in ns_raw:
        if isinstance(item, (bool, np.bool_)) or np.iscomplexobj(item):
            raise InvalidArgument(f"richardson_limit: resolutions ns must be real positive numbers, got {item!r}")
        try:
            nf = float(item)
        except (TypeError, ValueError):
            raise InvalidArgument(f"richardson_limit: resolutions ns must be real positive numbers, got {item!r}") from None
        if not math.isfinite(nf):
            raise InvalidArgument(f"richardson_limit: resolutions ns must be finite, got {item!r}")
        if not nf > 0.0:
            raise DomainError(f"richardson_limit: resolutions ns must be strictly positive, got {item!r}")
        ns_f.append(nf)
    if len(set(ns_f)) != L:
        raise InvalidArgument("richardson_limit: resolutions ns must be pairwise distinct")
    T = [v[:]]                                              # T[0] = raw column
    for col in range(1, L):
        prev = T[col - 1]; newcol = [None] * L
        for k in range(col, L):
            r = (ns_f[k] / ns_f[k - col]) ** p0_f           # Neville ratio (resolutions^p)
            if not math.isfinite(r) or r == 1.0:
                raise DomainError("richardson_limit: degenerate or overflowing resolution ratio")
            newcol[k] = _elim_step(prev[k - 1], prev[k], r)
        T.append(newcol)
    return T[L - 1][L - 1]


def successive_defects(values: Sequence) -> list:
    """d_k = ‖v_k − v_{k+1}‖ for consecutive values (floats)."""
    v = _check_values(values)
    return [_norm(v[k] - v[k + 1]) for k in range(len(v) - 1)]


def observed_orders(values: Sequence, ratio: float = 2.0) -> list:
    """Observed orders log_r(d_k / d_{k+1}) from the successive defects.

    A zero or non-finite defect gives nan (the order is not observable there:
    exact agreement or a breakdown)."""
    r = _check_ratio(ratio)
    d = successive_defects(values)
    out = []
    for a, b in zip(d[:-1], d[1:]):
        if a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b):
            out.append(math.log(a / b) / math.log(r))
        else:
            out.append(float("nan"))
    return out


def expansion_orders(nominal_order=None, count: int = 3, even_base: bool = False) -> tuple:
    """The first ``count`` powers of an error expansion.

    nominal_order None        → (2, 4, 6, …): an exact (symmetric) scheme whose
                                only error is an even quadrature expansion
    nominal_order p, even_base False → (p, p+1, p+2, …): a p-th order step
    nominal_order p, even_base True  → sorted union of {2, 4, …} and {p, p+1, …}:
                                a p-th order step inside an even-order quadrature
    """
    n = int(count)
    if n < 0:
        raise InvalidArgument(f"expansion_orders: count must be >= 0, got {count!r}")
    if nominal_order is None:
        return tuple(2 * (k + 1) for k in range(n))
    p = int(nominal_order)
    if p != nominal_order or p < 1:
        raise InvalidArgument(f"expansion_orders: nominal_order must be an int >= 1, got {nominal_order!r}")
    if not even_base:
        return tuple(p + k for k in range(n))
    out, k = set(), 0
    while len(out) < n:
        out.update({2 * (k + 1), p + k})
        k += 1
    return tuple(sorted(out)[:n])


def orders_consistent(observed: Sequence, nominal_order: float, atol: float = 0.5) -> bool:
    """True iff the first observed order is finite and within ``atol`` of the nominal order."""
    obs = list(observed)
    if not obs:
        return False
    o = obs[0]
    return bool(o == o and math.isfinite(o) and abs(o - float(nominal_order)) <= atol)
