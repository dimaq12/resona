"""Public 6.0 entry points of the defect subsystem."""
from __future__ import annotations

from .._core.errors import InvalidArgument
from ._defect import generator_read as _generator_read, generator_read_converged as _generator_read_converged

__all__ = ["generator_symbol", "spectral_mismatch"]


def generator_symbol(P_n, P_2n, t, n, *, converged=False, P_4n=None, solver="be"):
    """The generator observable A²e^{−tA}u₀ read off the discretisation defect.

    ``converged=False``: the first-order read (4n/t²)(P_n − P_2n) for the
    one-step ``solver`` ('be' backward Euler, …).  ``converged=True``: the
    Richardson-converged read from three resolutions (needs ``P_4n``); returns
    (value, estimated convergence order)."""
    if converged is False:
        return _generator_read(P_n, P_2n, t, n, solver=solver)
    if converged is True:
        if P_4n is None:
            raise InvalidArgument("generator_symbol(converged=True) needs P_4n")
        return _generator_read_converged(P_n, P_2n, P_4n, t, n, solver=solver)
    raise InvalidArgument(f"converged must be True or False, got {converged!r}")


def spectral_mismatch(spectrum, reference_spectrum, *, norm="max"):
    """Exact-penalty mismatch between a spectrum and a reference spectrum.

    spectral_mismatch(spectrum, reference_spectrum, *, norm='max')
    """
    raise NotImplementedError("defect.spectral_mismatch is not implemented yet")
