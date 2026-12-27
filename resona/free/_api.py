"""Public verbs of the free subsystem that dispatch on a tag."""
from __future__ import annotations

import math

import numpy as np

from .._core._lanczos import _gauss_from_moments
from .._core.errors import InvalidArgument
from .._core.records import Spectrum
from . import _caustic, _flow
from ._cumulants import free_cumulants
from ._records import CausticResult
from ._transforms import (cauchy as _cauchy, free_convolution as _free_convolution,
                          r_transform as _r_transform, s_transform as _s_transform)

__all__ = ["cauchy", "r_transform", "s_transform", "cumulants", "boxplus", "shock_time", "caustic_time"]

_ON = ("measure", "probe")


def _check_on(on, allowed=_ON):
    if on not in allowed:
        raise InvalidArgument(f"on must be one of {allowed}, got {on!r}")


def _read(spectrum, x, fn, on, with_err):
    _check_on(on)
    if with_err:
        if on != "probe":
            raise InvalidArgument("with_err=True needs on='probe' (a probed spectrum with per-probe blocks)")
        return spectrum._with_err(lambda t, y: fn(t, y), x)
    return fn(spectrum, x)


def cauchy(spectrum, z, *, on="measure", with_err=False):
    """Cauchy (Stieltjes) transform G(z) = Σ w_i/(z − λ_i) of a spectral measure.

    ``spectrum``: a probed spectrum, a ``Spectrum`` or a ``(nodes, weights)``
    pair.  ``on='probe'`` reads a probed spectrum and allows ``with_err=True``
    (value, standard error from the per-probe scatter); ``on='measure'`` reads
    the measure as given."""
    return _read(spectrum, z, _cauchy, on, with_err)


def r_transform(spectrum, w, tol=1e-7, *, on="measure", with_err=False):
    """R-transform R(w) = G⁻¹(w) − 1/w (additive under ⊞).  See ``cauchy`` for ``on``."""
    return _read(spectrum, w, lambda s, x: _r_transform(s, x, tol=tol), on, with_err)


def s_transform(spectrum, w, tol=1e-7, *, on="measure", with_err=False):
    """S-transform (multiplicative under ⊠, positive spectrum).  See ``cauchy`` for ``on``."""
    return _read(spectrum, w, lambda s, x: _s_transform(s, x, tol=tol), on, with_err)


class _IterableSpectrum(Spectrum):
    """Spectrum subclass supporting ``nodes, weights = boxplus(..., level='spectrum')``."""

    def __iter__(self):
        yield self.nodes
        yield self.weights


def cumulants(x, order=6, *, on="moments", with_err=False):
    """Free cumulants κ_1..κ_order.

    ``on='moments'``: ``x`` is the raw moment sequence m_1, m_2, … (all of it
    is converted; ``order`` is ignored).  ``on='probe'``: ``x`` is a probed
    spectrum; moments are read from it and ``with_err=True`` adds the
    per-cumulant standard error from the independent-probe scatter."""
    _check_on(on, ("moments", "probe"))
    if on == "moments":
        if with_err:
            raise InvalidArgument("with_err=True needs on='probe'")
        return free_cumulants(x)
    m = [x.moment(p) / x.N for p in range(1, order + 1)]
    kappa = free_cumulants(m)
    if not with_err:
        return kappa
    sizes, _ = x._probe_blocks()
    sizes = np.asarray(sizes, int); p = len(sizes); S = int(sizes.sum())
    if S == 0:
        return kappa, np.zeros(len(kappa), dtype=float)
    V = x.weights[:, None] * x.nodes[:, None] ** np.arange(1, order + 1)
    if np.all(sizes > 0):
        blk = np.add.reduceat(V[:S], np.concatenate([[0], np.cumsum(sizes)[:-1]]), axis=0) * p
    else:
        blk = np.zeros((p, order), dtype=V.dtype)
        pos = 0
        for idx_p, sz in enumerate(sizes):
            if sz > 0:
                blk[idx_p] = V[pos:pos + sz].sum(axis=0) * p
                pos += sz
    per_probe = [free_cumulants(list(row)) for row in blk + V[S:].sum(axis=0)]
    return kappa, np.std(np.stack(per_probe), axis=0, ddof=1) / np.sqrt(p)


def boxplus(a, b, order=6, *, level="moments"):
    """Free additive convolution A ⊞ B from the two spectra alone (no joint matvec).

    ``level='moments'`` returns the moments m_1..m_order of the sum (free
    cumulants add); ``level='spectrum'`` returns the ⌊order/2⌋-point Gauss
    quadrature ``Spectrum`` those moments determine (Golub–Welsch).  Exact when
    A and B are free; with noisy SLQ moments keep order ≲ 4."""
    if level not in ("moments", "spectrum"):
        raise InvalidArgument(f"level must be 'moments' or 'spectrum', got {level!r}")
    m = _free_convolution(a, b, order=order)
    if level == "moments":
        return m
    nodes, weights = _gauss_from_moments(m)
    n = getattr(a, "N", None) or getattr(b, "N", None)
    return _IterableSpectrum(nodes, weights, n)


def shock_time(spectral, *, t_max=4.0, eta=2e-3):
    """Grid read of the band-merger time of the free heat flow: the smallest t at
    which the centre density reaches 2% of the peak (``None`` if not before
    ``t_max``).  A different quantity from the exact ``caustic_time``."""
    return _flow.shock_time(spectral, t_max, eta, caustic=False)


def caustic_time(spectrum, *, t_max=None) -> CausticResult:
    """Exact gap-closing time of μ ⊞ semicircle(t) (Biane).

    caustic_time(spectrum, *, t_max=None) -> CausticResult

    ``spectrum``: a ``Spectrum``, a probed spectrum or a ``(nodes, weights)``
    pair; weights are normalised to unit mass.  t_c = min over genuine gaps of
    1 / Σ w_i/(u* − λ_i)², u* the root of Σ w_i/(u − λ_i)³ in the gap (unit
    Op², a semicircle variance).  The root is found by safeguarded Newton inside
    the open gap and the final value is evaluated in extended precision, so t_c
    is within one ulp of the exact value; close atoms (gaps of 1e-8 relative
    and below) are handled.  Atoms within 1e-12 of the largest |λ| count as
    one (rounding duplicates, e.g. a degenerate eigenvalue repeated per probe).

    ``t_max`` is the search horizon (None: unbounded).  No genuine gap (a
    single atom, or a probed continuous band) → ``t_c = inf``,
    ``gapless=True``.  A gap closing after ``t_max`` → ``t_c = inf``,
    ``gapless=False``.

    Scale laws: t_c(αμ) = α² t_c(μ) (α ≠ 0), t_c(μ + c) = t_c(μ).
    Errors: negative weights or zero mass → InvalidArgument; non-finite
    input → NonFiniteInput; device tensors → BackendMismatch."""
    if t_max is not None:
        t_max = float(t_max)
        if not t_max > 0:
            raise InvalidArgument(f"t_max must be > 0 or None, got {t_max}")
    lam, w = _caustic.caustic_nodes_weights(spectrum)
    lam, w, cand = _caustic.genuine_gaps(spectrum, lam, w)
    if cand.size == 0:
        return CausticResult(math.inf, True)
    tc = _caustic.caustic_time_exact(lam, w, cand)
    if t_max is not None and tc > t_max:
        return CausticResult(math.inf, False)
    return CausticResult(float(tc), False)
