"""Public 6.0 entry points of the solve subsystem that are new in 6.0."""
from __future__ import annotations

from ._records import RavineResult, RootsResult

__all__ = ["polynomial_roots_exact", "nonsmooth_ravine", "spectral_complexity", "rayleigh_polish"]


def polynomial_roots_exact(coeffs, target_digits=15, cluster_tol="auto") -> RootsResult:
    """Certified roots of a polynomial with exact (integer / rational) coefficients.

    polynomial_roots_exact(coeffs, target_digits=15, cluster_tol='auto') -> RootsResult

    Big-integer arithmetic from the first step: Yun square-free reduction,
    Sturm isolation, Krawczyk interval certification; ``cluster_tol='auto'``
    splits clusters without a tuning parameter (Pellet certificate).
    """
    raise NotImplementedError("solve.polynomial_roots_exact is not implemented yet")


def nonsmooth_ravine(func, x0, *, memory_rank=32, alpha=2.0, step_rule="ralgb5", stagnation_tol=1e-10,
                     max_iter=1500, max_calls=None, verify_quasidiff=False, kink_tol=1e-10) -> RavineResult:
    """Minimise a nonsmooth function along ravines (space-dilation r-algorithm, limited memory).

    nonsmooth_ravine(func, x0, *, memory_rank=32, alpha=2.0, step_rule='ralgb5',
                     stagnation_tol=1e-10, max_iter=1500, max_calls=None,
                     verify_quasidiff=False, kink_tol=1e-10) -> RavineResult

    ``func(x) -> (f, g)`` or ``(f, g_lower, g_upper)``; ``memory_rank`` columns
    of metric memory (two-pass Gram–Schmidt); ``alpha > 1`` the space dilation;
    ``step_rule`` ∈ {'ralgb5', 'cos'} with one automatic restart on 'cos' after a
    stagnation alarm; ``stagnation_tol`` relative to max(|f(x0)|, |f_best|);
    ``verify_quasidiff`` certifies with a DC / triple oracle, refutes only with a
    pair oracle (``kink_tol``).
    """
    raise NotImplementedError("solve.nonsmooth_ravine is not implemented yet")


def spectral_complexity(*args, **kwargs):
    """Spectral complexity of an operator (cost of a spectral read)."""
    raise NotImplementedError("solve.spectral_complexity is not implemented yet")


_ITERS_WARNED = []


def rayleigh_polish(A, sigma, *, N=None, max_iter=6, tol=0.0, v0=None, seed=0, symmetric=True, **legacy):
    """Refine an eigenvalue estimate σ to a nearby true eigenvalue (Rayleigh-quotient iteration).

    rayleigh_polish(A, sigma, *, max_iter=6, tol=0.0, ...) -> RayleighResult

    ``A``: dense / sparse / LinearOperator, or a callable matvec with ``N``.
    ``max_iter`` caps the shifted solves, ``tol`` the residual at which to stop,
    ``v0`` / ``seed`` the start vector, ``symmetric=False`` for a general
    operator.  Returns a ``RayleighResult`` — a float (the eigenvalue) carrying
    ``iterations``, ``converged``, ``stop_reason`` and ``residual``.
    The 5.2.1 spelling ``iters=`` is accepted for ``max_iter``.
    """
    from ._records import RayleighResult
    from ._solve_v5 import rayleigh_polish as _polish
    if legacy:
        if set(legacy) != {"iters"}:
            raise TypeError(f"rayleigh_polish() got unexpected keyword arguments {sorted(legacy)}")
        if not _ITERS_WARNED:
            import warnings
            _ITERS_WARNED.append(True)
            warnings.warn("rayleigh_polish(iters=...) is deprecated since resona 6.0.0; use max_iter=",
                          DeprecationWarning, stacklevel=2)
        max_iter = legacy["iters"]
    lam = _polish(A, sigma, N=N, iters=max_iter, v0=v0, seed=seed, tol=tol, symmetric=symmetric)
    return RayleighResult(lam)
