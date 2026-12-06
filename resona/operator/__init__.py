"""resona.operator — probing an operator: spectral measures, matrix functions, quadratic forms.

    probe(A, n, hermitian=True)   → HermitianSpectrum (stochastic Lanczos quadrature)
    probe(A, n, hermitian=False)  → NonHermitianSpectrum (pooled, certifiable Ritz values)
    apply(matvec, f, v)           → f(A)·v
    quadform(matvec, f, v)        → vᴴ f(A) v
    local_spectrum / local_density, from_measure / from_eigenbasis, grad_trace,
    thermal_state / thermal_expectation (typicality)
"""
from __future__ import annotations

from .._core._lanczos import apply
from ._cloud import Cloud as NonHermitianSpectrum
from ._probe import probe
from ._spectrum import (HermitianSpectrum, quadform, grad_trace, local_spectrum, local_density,
                        from_measure, from_eigenbasis)
from ._thermal import state as thermal_state, expect as thermal_expectation

__all__ = ["probe", "apply", "quadform", "HermitianSpectrum", "NonHermitianSpectrum",
           "from_eigenbasis", "from_measure", "grad_trace", "local_density", "local_spectrum",
           "thermal_expectation", "thermal_state"]
