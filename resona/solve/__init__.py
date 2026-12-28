"""resona.solve — solvers: Krylov linear and eigen solvers, exact polynomial roots, nonsmooth minimisation.

    minres, gmres, block_cg, eigsh, shift_invert_eigs       matrix-free Krylov solvers
    rayleigh_polish                                         precision on a single eigenvalue
    polynomial_roots_exact, exact_polynomial                certified algebraic roots
    nonsmooth_ravine                                        limited-memory r-algorithm
    lift_rank, is_extractable, extraction_cost, fit_cost_law, spectral_complexity
"""
from __future__ import annotations

from .._core._krylov import block_cg, eigs_shift_invert as shift_invert_eigs, eigsh, gmres, minres
from ._api import polynomial_roots_exact, nonsmooth_ravine, spectral_complexity, rayleigh_polish
from ._cost import extraction_cost, fit_law as fit_cost_law, is_extractable, lift_rank
from ._records import RavineResult, RootsResult, RayleighResult
from ._solve_v5 import exact_poly as exact_polynomial

__all__ = ["minres", "gmres", "block_cg", "eigsh", "shift_invert_eigs", "rayleigh_polish", "RayleighResult",
           "polynomial_roots_exact", "RootsResult", "exact_polynomial", "nonsmooth_ravine", "RavineResult",
           "lift_rank", "is_extractable", "extraction_cost", "fit_cost_law", "spectral_complexity"]

import sys as _sys


def __getattr__(name):
    return _sys.modules["resona"]._resolve_subpkg_legacy("solve", name)
