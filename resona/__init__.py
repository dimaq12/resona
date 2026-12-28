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
import importlib as _importlib

from ._core.errors import ResonaError
from . import _core

__version__ = "6.0.5"
__all__ = ["probe", "apply", "quadform", "ResonaError", "operator", "free", "rmt", "algebra",
           "dynamics", "defect", "solve"]

_SUBSYSTEMS = frozenset({"operator", "free", "rmt", "algebra", "dynamics", "defect", "solve"})
_OPERATOR_VERBS = frozenset({"probe", "apply", "quadform"})


def _resolve_subpkg_legacy(pkg: str, name: str):
    leg = globals().get("_legacy")
    if leg is None:
        leg = _importlib.import_module("._legacy", __name__)
        globals()["_legacy"] = leg
    return leg.resolve_subpackage(pkg, name)


def __getattr__(name):
    if name in _SUBSYSTEMS:
        mod = _importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _OPERATOR_VERBS:
        op = globals().get("operator")
        if op is None:
            op = _importlib.import_module(".operator", __name__)
            globals()["operator"] = op
        val = getattr(op, name)
        globals()[name] = val
        return val
    if name == "_legacy":
        leg = _importlib.import_module("._legacy", __name__)
        globals()["_legacy"] = leg
        return leg
    leg = globals().get("_legacy")
    if leg is None:
        leg = _importlib.import_module("._legacy", __name__)
        globals()["_legacy"] = leg
    return leg.resolve_top_level(name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
