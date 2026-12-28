"""
resona.solve — the Extraction Law: how hard is the answer to extract?

The answer pre-exists in the resolvent field G(z)=(z−A)⁻¹; a solver only EXTRACTS
from it.  The cost of extracting to accuracy ε near a query z follows

        Cost(ε, z)  ~  ε^{-a} · dist(z, Σ*)^{-b},

where Σ* is the NON-removable singular set (edges / branch points / shocks /
continua — NOT isolated poles, which deflate away).  Φ₁ = Tr(A)²/Tr(A²) is the
GLOBAL summary (low ⇒ structured/cheap, high ⇒ genuine frontier).

The operational test — REMOVABLE vs GENUINE — is lift-rank SATURATION: lift a
signal to its trajectory (Hankel) operator at growing window k.  If the effective
rank SATURATES, the singularity is removable → a finite chart linearizes it →
EXTRACTABLE.  If the rank keeps GROWING with k, there is no finite chart →
a genuine wall (structureless, e.g. aˣ mod N).  This is the dial that says
dequantizable-vs-quantum, easy-vs-hard, from the signal itself.
"""
from __future__ import annotations

import functools
import math
from typing import NamedTuple, Sequence

import numpy as np

from .._core.errors import ShapeError

__all__ = ["lift_rank", "is_extractable", "extraction_cost", "fit_law"]
_OLD_ALL = ["lift_rank", "is_extractable", "level_spacing_ratio", "rmt_class", "weyl_exponent",
           "mp_rank", "mp_spikes", "MPSpikes", "mp_shrink", "extraction_cost", "fit_law"]


def lift_rank(signal: Sequence, k: int = 60) -> float:
    """Effective rank of the trajectory (Hankel) operator of a signal at window k.
    = (Σσ²)²/Σσ⁴ of the Hankel singular values — the size of the linearizing chart.

    Needs at least ``2*k - 1`` samples to fill the (k × k) Hankel window; a
    shorter signal builds a degenerate/empty operator and is rejected.  A
    constant or all-zero signal has no trajectory structure → NaN."""
    x = np.asarray(signal, float)
    if len(x) < 2 * k - 1:
        raise ShapeError(f"lift_rank needs len(signal) >= 2*k-1 = {2 * k - 1} "
                         f"for window k={k}, got {len(x)}")
    w = x[:2 * k - 1]
    if not np.all(np.isfinite(w)):
        return float("nan")
    w_max = float(np.max(np.abs(w)))
    if w_max == 0.0:
        return float("nan")
    _, e_w = math.frexp(w_max)
    ws = np.ldexp(w, -e_w)
    if float(np.max(ws)) == float(np.min(ws)):
        return float("nan")
    u = ws - ws[0]
    x_c = u - u.mean()
    scale = float(np.max(np.abs(x_c)))
    if not (scale > 0.0 and math.isfinite(scale)):
        return float("nan")
    x_c = x_c / scale
    H = np.lib.stride_tricks.sliding_window_view(x_c, k)   # Hankel view, no copy
    sv = np.linalg.svd(H, compute_uv=False)
    if sv.size == 0 or not (sv[0] > 0.0 and math.isfinite(sv[0])):
        return float("nan")
    sv = sv / sv[0]
    s2 = sv * sv
    return float((s2.sum() ** 2) / (s2 * s2).sum())


def is_extractable(signal: Sequence, windows: Sequence[int] = (20, 40, 80, 120),
                   grow: float = 0.25) -> tuple[bool, list]:
    """The REMOVABLE-vs-GENUINE dichotomy, read by lift-rank saturation.

    REMOVABLE singularity (shock, exceptional point, pole): a FINITE lift
    linearizes it — the trajectory rank SATURATES with the window; the
    apparent wall is a coordinate artifact and the answer extracts through
    it.  GENUINE wall (structureless, e.g. aˣ mod N): rank GROWS ~ window —
    no finite chart exists, extraction stays extensive.

    Returns (extractable: bool, ranks: list).  The binary cutoff (`grow`)
    was calibrated on sharp walls; for borderline dynamics (e.g. Lorenz at
    coarse sampling) read the RANK CURVE itself — see
    examples/science/koopman_dynamics.py, where the curve is unambiguous
    while the binary is lenient.
    """
    n = len(np.asarray(signal))
    # a window k needs 2*k-1 samples (see lift_rank) — drop windows the signal
    # cannot fill rather than building a degenerate Hankel.
    usable = [k for k in windows if n >= 2 * k - 1]
    if len(usable) < 2:
        raise ShapeError(f"is_extractable needs >=2 windows the signal can fill "
                         f"(each needs 2*k-1 samples); signal length {n} fills "
                         f"only {usable} of windows {tuple(windows)}")
    ranks = [lift_rank(signal, k) for k in usable]
    # genuine if the rank is still climbing with the window (chart never closes)
    growth = (ranks[-1] - ranks[-2]) / (usable[-1] - usable[-2])
    extractable = growth < grow and ranks[-1] < 0.4 * usable[-1]
    return bool(extractable), ranks


def extraction_cost(eps, dist, a: float = 1.0, b: float = 1.0,
                    c: float = 1.0) -> np.ndarray:
    """The law value  Cost = c · ε^{-a} · dist^{-b}."""
    return c * np.asarray(eps, float) ** (-a) * np.asarray(dist, float) ** (-b)


def fit_law(costs, eps, dist) -> tuple[float, float, float]:
    """Fit (a, b, c) of Cost ~ c·ε^{-a}·dist^{-b} by log-log least squares."""
    L = np.log(np.asarray(costs, float))
    A = np.column_stack([-np.log(eps), -np.log(dist), np.ones_like(L)])
    a, b, logc = np.linalg.lstsq(A, L, rcond=None)[0]
    return float(a), float(b), float(np.exp(logc))
