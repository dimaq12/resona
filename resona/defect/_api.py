"""Public 6.0 entry points of the defect subsystem."""
from __future__ import annotations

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
    if converged is False:
        return _generator_read(P_n, P_2n, t, n, solver=solver)
    if converged is True:
        if P_4n is None:
            raise InvalidArgument("generator_symbol(converged=True) needs P_4n")
        return _generator_read_converged(P_n, P_2n, P_4n, t, n, solver=solver)
    raise InvalidArgument(f"converged must be True or False, got {converged!r}")


_NORMS = ("max", "l1", "l2")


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
    w = np.asarray(w, dtype=np.float64)
    if np.any(w < 0):
        raise InvalidArgument(f"{name}: weights must be non-negative")
    total = float(w.sum())
    if not total > 0:
        raise InvalidArgument(f"{name}: total weight must be positive")
    order = np.argsort(nodes, kind="stable")
    return nodes[order].astype(np.float64), w[order] / total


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
    xa, wa = _as_measure(spectrum, "spectrum")
    xb, wb = _as_measure(reference_spectrum, "reference_spectrum")
    ta, tb = np.cumsum(wa), np.cumsum(wb)
    ta[-1] = tb[-1] = 1.0
    t = np.unique(np.concatenate([ta, tb]))
    t0 = np.concatenate([[0.0], t])
    length = np.diff(t0)
    mid = 0.5 * (t0[:-1] + t0[1:])
    qa = xa[np.minimum(np.searchsorted(ta, mid, side="left"), xa.size - 1)]
    qb = xb[np.minimum(np.searchsorted(tb, mid, side="left"), xb.size - 1)]
    gap = np.abs(qa - qb)
    live = length > 0
    if norm == "max":
        return float(np.max(gap[live])) if np.any(live) else 0.0
    if norm == "l1":
        return float(np.sum(length * gap))
    return float(np.sqrt(np.sum(length * gap ** 2)))
