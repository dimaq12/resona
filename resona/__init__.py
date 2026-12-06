"""
resona — spectral algebra of operators and data, matrix-free.

Seven subsystems around one shared kernel (``resona._core``); no subsystem
imports another:

    operator   probe an operator: spectral measures, f(A)·v, quadratic forms
    free       free probability: Cauchy / R / S transforms, ⊞, subordination, heat flow
    rmt        random matrices: Marchenko–Pastur, spikes, shrinkage, covariance cleaning
    algebra    certified factorisations: polar, joint diagonalisation, subspaces
    dynamics   Koopman / Carleman linearisation, perturbation response, branch tracking
    defect     error as information: discretisation defects, pseudospectra
    solve      Krylov solvers, certified polynomial roots, nonsmooth minimisation

    import resona
    s = resona.probe(A)                 # HermitianSpectrum (stochastic Lanczos quadrature)
    s.trace(np.log) ; s.density(xs) ; s.extreme()
    resona.apply(A, np.exp, v)          # f(A)·v
    resona.free.boxplus(s, t)           # A ⊞ B from the two spectra

Every deliberate failure raises ``resona.ResonaError`` (a ``ValueError``) with one
of eleven codes.  The 5.2.1 names keep working and emit a ``DeprecationWarning``
naming their 6.0 replacement.
"""
from ._core.errors import ResonaError
from . import _core, operator, free, rmt, algebra, dynamics, defect, solve
from .operator import probe, apply, quadform
from . import _legacy

_legacy.install()

__version__ = "6.0.0"
__all__ = ["probe", "apply", "quadform", "ResonaError", "operator", "free", "rmt", "algebra",
           "dynamics", "defect", "solve"]


def __getattr__(name):
    return _legacy.resolve_top_level(name)
