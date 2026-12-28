"""Stieltjes (Cauchy) transform of a discrete measure — the resolvent sum.

Sign convention z − x: G(z) = Σ_i w_i / (z − λ_i).  Shared by the free
subsystem (Cauchy transform, subordination) and rmt (rotation-invariant
covariance cleaning).
"""
from __future__ import annotations

import math
import numpy as np


def _stieltjes_at(eigs, points, eta):
    """G_E(x − iη) of the empirical measure, vectorized over all query points."""
    eigs = np.asarray(eigs, float)
    pts = np.asarray(points, float)
    eta_f = float(eta)
    sc = max(
        float(np.max(np.abs(eigs))) if eigs.size else 0.0,
        float(np.max(np.abs(pts))) if pts.size else 0.0,
        abs(eta_f),
    )
    if sc > 0.0 and math.isfinite(sc) and (sc > 1e150 or sc < 1e-150):
        _, e2 = math.frexp(sc)
        eigs_s = np.ldexp(eigs, -e2)
        z_s = np.ldexp(pts, -e2) - 1j * math.ldexp(eta_f, -e2)
        g_s = (1.0 / (z_s[:, None] - eigs_s[None, :])).mean(axis=1)
        return np.ldexp(g_s.real, -e2) + 1j * np.ldexp(g_s.imag, -e2)
    z = pts - 1j * eta_f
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
        if w.size == 0:
            from .errors import InvalidArgument
            raise InvalidArgument("weights must have positive total mass")
        w_max = float(np.max(w))
        if not (math.isfinite(w_max) and np.all(np.isfinite(w))):
            from .errors import NonFiniteInput
            raise NonFiniteInput("weights must be finite")
        if not w_max > 0.0:
            from .errors import InvalidArgument
            raise InvalidArgument("weights must have positive total mass")
        if not (1e-140 < w_max < 1e140):
            w_s = w / w_max
            tot_s = float(w_s.sum())
            if not tot_s > 0.0:
                from .errors import InvalidArgument
                raise InvalidArgument("weights must have positive total mass")
            w = w_s / tot_s
        else:
            tot = float(w.sum())
            if not tot > 0.0:
                from .errors import InvalidArgument
                raise InvalidArgument("weights must have positive total mass")
            w = w / tot
    zz = np.asarray(z, dtype=complex)
    z_flat = zz.reshape(-1)
    lam_max = float(np.max(np.abs(lam))) if lam.size else 0.0
    z_max = (max(float(np.max(np.abs(z_flat.real))), float(np.max(np.abs(z_flat.imag))))
             if z_flat.size else 0.0)
    sc_max = max(lam_max, z_max)
    if z_flat.size and lam.size and math.isfinite(sc_max) and (sc_max > 1e150 or (0.0 < sc_max < 1e-150)):
        g = np.empty(z_flat.size, dtype=complex)
        for idx, zk in enumerate(z_flat):
            mk = max(lam_max, abs(zk.real), abs(zk.imag))
            if math.isfinite(mk) and (mk > 1e150 or (0.0 < mk < 1e-150)):
                _, e2 = math.frexp(mk)
                zk_s = complex(math.ldexp(zk.real, -e2), math.ldexp(zk.imag, -e2))
                lam_s = np.ldexp(lam, -e2)
                gk_s = complex(np.sum(w / (zk_s - lam_s)))
                with np.errstate(over="ignore", under="ignore"):
                    g[idx] = complex(math.ldexp(gk_s.real, -e2), math.ldexp(gk_s.imag, -e2))
            else:
                g[idx] = complex(np.sum(w / (zk - lam)))
    else:
        g = (w[None, :] / (z_flat[:, None] - lam[None, :])).sum(axis=1)
    return complex(g[0]) if zz.ndim == 0 else g.reshape(zz.shape)
