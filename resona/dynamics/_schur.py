"""Exact Schur stability of a floating-point matrix (Schur–Cohn over the rationals).

A float64 matrix is a matrix of dyadic rationals.  Scaling it by a power of
two makes it an integer matrix A = 2^e·M; its characteristic polynomial is
computed exactly with integer Faddeev–LeVerrier (the division by k is exact),
and the Schur–Cohn reflection recursion then decides, without rounding,
whether every eigenvalue of M lies strictly inside the unit circle.

The verdict is a statement about the matrix as stored: it involves no
eigenvalue computation and no tolerance.  A complex matrix is decided through
its real form [[Re, −Im], [Im, Re]], whose spectrum is λ(M) ∪ conj λ(M) and so
has the same spectral radius.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .._core.errors import PrecisionLoss

__all__ = ["schur_cohn", "schur_stable_exact", "charpoly_exact", "SCHUR_EXACT_MAX_DIM"]

#: largest real dimension decided exactly (≈ 1 s at 24); the big-integer work grows like n⁵
SCHUR_EXACT_MAX_DIM = 24


def _trim(c):
    c = list(c)
    while c and c[-1] == 0:
        c.pop()
    return c


def schur_cohn(coeffs) -> bool:
    """All roots of the real polynomial Σ coeffs[k]·zᵏ strictly inside |z| < 1?

    ``coeffs`` ascending, exact (int / Fraction).  Reflection recursion
    p ↦ (lead(p)·p − p(0)·p*)/z: the roots are inside the unit circle iff
    every step has |p(0)| < |lead(p)|.  The recursion runs on integer
    coefficients with the content divided out after every step.  A constant
    nonzero polynomial has no roots and passes; the zero polynomial does not.
    """
    c = [Fraction(x) for x in _trim(coeffs)]
    if not c:
        return False
    den = 1
    for x in c:
        den = den * x.denominator // math.gcd(den, x.denominator)
    a = [int(x * den) for x in c]
    while len(a) > 1:
        a0, an = a[0], a[-1]
        if abs(a0) >= abs(an):
            return False
        j = len(a) - 1
        a = [an * a[i + 1] - a0 * a[j - i - 1] for i in range(j)]
        g = 0
        for x in a:
            g = math.gcd(g, x)
        if g > 1:
            a = [x // g for x in a]
        a = _trim(a)
        if not a:
            return False
    return True


def _integer_matrix(M):
    """(A, e) with A = 2^e·M an exact integer matrix (object dtype)."""
    M = np.asarray(M, dtype=np.float64)
    n = M.shape[0]
    ratios = [float(x).as_integer_ratio() for x in M.ravel()]
    e = max((q.bit_length() - 1 for _, q in ratios), default=0)
    A = np.empty((n, n), dtype=object)
    flat = A.reshape(-1)
    for i, (p, q) in enumerate(ratios):
        flat[i] = p << (e - (q.bit_length() - 1))
    return A, e


def charpoly_exact(M):
    """Exact characteristic polynomial det(zI − M) of a real float matrix.

    Returns ascending Fraction coefficients (monic: the last one is 1).
    """
    M = np.asarray(M, dtype=np.float64)
    n = M.shape[0]
    if n == 0:
        return [Fraction(1)]
    A, e = _integer_matrix(M)
    c = [0] * (n + 1)
    c[n] = 1
    Mk = np.zeros((n, n), dtype=object)
    Mk[:] = 0
    idx = np.arange(n)
    for k in range(1, n + 1):
        AM = A.dot(Mk)
        AM[idx, idx] += c[n - k + 1]
        Mk = AM
        tr = sum(A[i].dot(Mk[:, i]) for i in range(n))
        q, rem = divmod(-tr, k)
        if rem:                                  # cannot happen for an integer matrix
            raise PrecisionLoss("Faddeev–LeVerrier division was not exact")
        c[n - k] = q
    # det(zI − A) = Σ c_k z^k with A = 2^e M  ⇒  det(zI − M) = Σ c_k 2^{−e(n−k)} z^k
    return [Fraction(int(c[k]), 1 << (e * (n - k))) for k in range(n + 1)]


def _real_form(M):
    M = np.asarray(M)
    if not np.iscomplexobj(M):
        return np.asarray(M, dtype=np.float64)
    R, I = M.real.astype(np.float64), M.imag.astype(np.float64)
    if not np.any(I):
        return R
    return np.block([[R, -I], [I, R]])


def schur_stable_exact(M, *, max_dim: int = SCHUR_EXACT_MAX_DIM):
    """Exact verdict ρ(M) < 1 for a square float (or complex) matrix, or None.

    None is returned when the real form is larger than ``max_dim`` (the exact
    computation is skipped) or the matrix is not finite.
    """
    R = _real_form(M)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        from .._core.errors import ShapeError
        raise ShapeError("schur_stable_exact needs a square matrix")
    if R.shape[0] > int(max_dim) or not np.all(np.isfinite(R)):
        return None
    return schur_cohn(charpoly_exact(R))
