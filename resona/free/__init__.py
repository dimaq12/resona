"""resona.free — free probability: transforms, convolutions, subordination, heat flow.

    cauchy / r_transform / s_transform (+ r_inverse, s_inverse)   lifted coordinates
    cumulants, moments_from_cumulants, cross_moment, freeness_defect
    boxplus                                                        A ⊞ B from the spectra
    pastur_subordination(_grid), averaged_density, subordination_contraction
    burgers_flow, shock_time, caustic_time                         free heat flow
    brown_measure, brown_boxplus, log_potential                    non-normal operators
    block_subordination, block_caustic                             block variance profiles
"""
from __future__ import annotations

from ._api import cauchy, r_transform, s_transform, cumulants, boxplus, shock_time, caustic_time
from ._block import block_caustic, block_subordination
from ._brown import brown_boxplus, brown_measure, log_potential
from ._cumulants import cross_moment, freeness_defect, moments_from_cumulants
from ._flow import burgers_density as burgers_flow
from ._records import BlockCausticResult, BlockSubordinationResult, CausticResult
from ._subordination import (pastur as pastur_subordination, pastur_grid as pastur_subordination_grid,
                             averaged_dos as averaged_density, contraction as subordination_contraction)
from ._transforms import r_inverse, s_inverse

__all__ = ["cauchy", "r_transform", "s_transform", "r_inverse", "s_inverse", "cumulants",
           "moments_from_cumulants", "cross_moment", "freeness_defect", "boxplus",
           "pastur_subordination", "pastur_subordination_grid", "averaged_density",
           "subordination_contraction", "burgers_flow", "shock_time", "caustic_time",
           "brown_measure", "brown_boxplus", "log_potential", "block_subordination", "block_caustic",
           "CausticResult", "BlockSubordinationResult", "BlockCausticResult"]

import sys as _sys


def __getattr__(name):
    return _sys.modules["resona"]._resolve_subpkg_legacy("free", name)
