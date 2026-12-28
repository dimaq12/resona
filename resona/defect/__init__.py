"""resona.defect — error as information: discretisation defects, pseudospectra, normality.

    discretization_defect, richardson_extrapolate, richardson_limit, convergence_order_jumps
    generator_symbol(converged=...), dispersion_phase, band_barycentres
    smallest_singular_value, normality_defect, pseudospectrum, pseudospectral_radius
    hard_points, spectral_mismatch
    semigroup_certificate(step, u0, t, n_steps, ...) → SemigroupCertificate
"""
from __future__ import annotations

from ._api import generator_symbol, spectral_mismatch
from ._records import SemigroupCertificate
from ._semigroup import semigroup_certificate
from ._defect import (defect as discretization_defect, defect_barycentres as band_barycentres,
                      defect_jump as convergence_order_jumps, defect_phase as dispersion_phase,
                      hard_points, normality as normality_defect, pseudospectrum,
                      pseudospectrum_radius as pseudospectral_radius, richardson as richardson_extrapolate,
                      richardson_limit, sigma_min as smallest_singular_value)

__all__ = ["discretization_defect", "richardson_extrapolate", "richardson_limit", "convergence_order_jumps",
           "generator_symbol", "dispersion_phase", "band_barycentres", "smallest_singular_value",
           "normality_defect", "pseudospectrum", "pseudospectral_radius", "hard_points", "spectral_mismatch",
           "semigroup_certificate", "SemigroupCertificate"]

import sys as _sys


def __getattr__(name):
    return _sys.modules["resona"]._resolve_subpkg_legacy("defect", name)
