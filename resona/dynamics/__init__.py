"""resona.dynamics — linearising dynamics: Koopman/DMD, Carleman, perturbation response.

    koopman(snapshots, dt=..., affine=...) → KoopmanResult
    carleman, carleman_generating_function, conserved_quantities, reduced_order_model
    response_kernel(_from_eigenbasis), spectral_hessian, design_perturbation, kernel_condition
    track_branches(hermitian=...), biorthogonal_eigs, phase_rigidity, exceptional_point
    thermal_correlator
"""
from __future__ import annotations

from ._api import koopman, track_branches
from ._cloud_flow import biorthogonal_eigs, cloud_wkernel as response_kernel, exceptional_point, phase_rigidity
from ._lift import (carleman_gf as carleman_generating_function, carleman_scalar as carleman,
                    conserved_charge as conserved_quantities, shadow_rom as reduced_order_model)
from ._records import KoopmanResult
from ._thermal import correlator as thermal_correlator
from ._wkernel import (design as design_perturbation, hessian as spectral_hessian, kappa_w as kernel_condition,
                       wkernel as response_kernel_from_eigenbasis)

__all__ = ["koopman", "KoopmanResult", "carleman", "carleman_generating_function", "conserved_quantities",
           "reduced_order_model", "response_kernel", "response_kernel_from_eigenbasis", "spectral_hessian",
           "design_perturbation", "kernel_condition", "track_branches", "biorthogonal_eigs",
           "phase_rigidity", "exceptional_point", "thermal_correlator"]
