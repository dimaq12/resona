"""Result records of the free subsystem."""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["CausticResult"]


@dataclass(frozen=True)
class CausticResult:
    """Exact gap-closing time of the free heat flow μ ⊞ semicircle(t).

    ``t_c``      earliest closing time over all genuine gaps (unit Op², a variance);
                 ``inf`` for a gapless measure or beyond the horizon ``t_max``
    ``gapless``  True iff the measure has no genuine spectral gap
    """

    t_c: float
    gapless: bool
