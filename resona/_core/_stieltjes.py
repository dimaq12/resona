"""Stieltjes (Cauchy) transform of a discrete measure — the resolvent sum.

Sign convention z − x: G(z) = Σ_i w_i / (z − λ_i).  Shared by the free
subsystem (Cauchy transform, subordination) and rmt (rotation-invariant
covariance cleaning).
"""
from __future__ import annotations

import numpy as np


def _stieltjes_at(eigs, points, eta):
    """G_E(x − iη) of the empirical measure, vectorized over all query points."""
    eigs = np.asarray(eigs, float)
    z = np.asarray(points, float) - 1j * eta
    return (1.0 / (z[:, None] - eigs[None, :])).mean(axis=1)



def stieltjes(nodes, weights, z, *, normalize: bool = True):
    """G(z) = Σ_i w_i / (z − λ_i) for a scalar or an array of query points z.

    ``weights`` are normalised to unit mass when ``normalize`` (the Cauchy
    transform of a probability measure).  Scale covariance:
    G_{αμ}(αz) = G_μ(z)/α.  The sum is formed in one vectorised pass,
    O(len(nodes)·len(z)).
    """
    lam = np.asarray(nodes, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    if lam.shape != w.shape:
        from .errors import ShapeError
        raise ShapeError(f"nodes and weights differ in length: {lam.size} vs {w.size}")
    if normalize:
        tot = float(w.sum())
        if not tot > 0:
            from .errors import InvalidArgument
            raise InvalidArgument("weights must have positive total mass")
        w = w / tot
    zz = np.asarray(z, dtype=complex)
    g = (w[None, :] / (zz.reshape(-1)[:, None] - lam[None, :])).sum(axis=1)
    return complex(g[0]) if zz.ndim == 0 else g.reshape(zz.shape)
