"""resona.rmt — random-matrix theory: noise bulks, spikes, shrinkage, covariance cleaning, ensembles.

    marchenko_pastur(X) → MPDecomposition      spikes(X) → SpikeModel     mp_rank (matrix-free)
    shrink_singular(X, method=...)             clean_covariance(C, aspect_ratio, mode=...)
    level_spacing_ratio, classify_ensemble, weyl_exponent
    beta_levels, fit_beta_levels, levels       dyson_ensemble, conditional_covariance_spikes
"""
from __future__ import annotations

from .._core.records import MPDecomposition
from ._api import (shrink_singular, spikes, marchenko_pastur, clean_covariance, levels,
                   dyson_ensemble, conditional_covariance_spikes)
from ._beta import beta_spectrum as beta_levels, beta_from as fit_beta_levels
from ._cost import level_spacing_ratio, mp_rank, rmt_class as classify_ensemble, weyl_exponent
from ._records import SpikeModel, CleanCovarianceResult, ConditionalSpikes

__all__ = ["marchenko_pastur", "MPDecomposition", "spikes", "SpikeModel", "mp_rank", "shrink_singular",
           "clean_covariance", "CleanCovarianceResult", "level_spacing_ratio", "classify_ensemble",
           "weyl_exponent", "beta_levels", "fit_beta_levels", "levels", "dyson_ensemble",
           "conditional_covariance_spikes", "ConditionalSpikes"]
