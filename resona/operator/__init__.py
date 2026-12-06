"""resona.operator — probing an operator: spectral measures, matrix functions, quadratic forms.

    probe(A, n, hermitian=True)   → HermitianSpectrum (stochastic Lanczos quadrature)
    probe(A, n, hermitian=False)  → NonHermitianSpectrum (pooled, certifiable Ritz values)
    apply(matvec, f, v)           → f(A)·v (engine='chebyshev': e^{sA}·v and its certificate)
    fractional_power(A, β, v)     → A^β·v with a two-rule certificate
    z_resolvent(step, z, rhs, dt) → (z − L)⁻¹·rhs from a stepper of e^{dt·L}
    quadform(matvec, f, v)        → vᴴ f(A) v
    local_spectrum / local_density, from_measure / from_eigenbasis, grad_trace,
    thermal_state / thermal_expectation (typicality)
"""
from __future__ import annotations

from .._core._lanczos import apply
from ._cloud import NonHermitianSpectrum
from ._fractional import fractional_power, z_resolvent
from ._probe import probe
from ._records import FractionalPowerResult, ZResolventResult
from ._spectrum import (HermitianSpectrum, quadform, grad_trace, local_spectrum, local_density,
                        from_measure, from_eigenbasis)
from ._thermal import state as thermal_state, expect as thermal_expectation

__all__ = ["probe", "apply", "quadform", "HermitianSpectrum", "NonHermitianSpectrum",
           "from_eigenbasis", "from_measure", "grad_trace", "local_density", "local_spectrum",
           "thermal_expectation", "thermal_state", "fractional_power", "z_resolvent",
           "FractionalPowerResult", "ZResolventResult"]
