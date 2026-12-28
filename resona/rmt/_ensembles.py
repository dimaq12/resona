"""Dyson β-ensembles and sliced conditional-covariance spikes."""
from __future__ import annotations

import math
import numbers

import numpy as np

from .._core.errors import DomainError, InvalidArgument, NonFiniteInput, ShapeError

__all__ = ["dyson_eigenvalues", "save_spikes"]


def _eigvalsh_tridiag(d, e):
    try:
        from scipy.linalg import eigvalsh_tridiagonal
    except ImportError:                                   # pragma: no cover - scipy is optional
        T = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        return np.linalg.eigvalsh(T)
    return eigvalsh_tridiagonal(d, e)


def dyson_eigenvalues(beta, n, seed=0):
    """Sorted eigenvalues of the Hermite β-ensemble, scaled so that the limiting
    density is the semicircle on [−2, 2] (joint law ∝ |Δ(λ)|^β e^{−βnλ²/4})."""
    if isinstance(beta, bool) or not isinstance(beta, numbers.Real):
        raise InvalidArgument(f"beta must be a real number, got {beta!r}")
    beta = float(beta)
    if not math.isfinite(beta):
        raise InvalidArgument(f"beta must be finite, got {beta}")
    if beta <= 0:
        raise DomainError(f"beta must be > 0, got {beta}")
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1:
        raise InvalidArgument(f"n must be an integer >= 1, got {n!r}")
    n = int(n)
    rng = np.random.default_rng(seed)
    if beta == 1.0:
        G = rng.standard_normal((n, n))
        H = (G + G.T) / math.sqrt(2.0)                    # off-diagonal variance 1
        lam = np.linalg.eigvalsh(H)
    elif beta == 2.0:
        G = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / math.sqrt(2.0)
        H = (G + G.conj().T) / math.sqrt(2.0)             # E|h_ij|² = 1
        lam = np.linalg.eigvalsh(H)
    elif beta == 4.0:
        def ginibre():
            return (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / math.sqrt(2.0)
        A, B = ginibre(), ginibre()
        X = np.block([[A, B], [-B.conj(), A.conj()]])     # quaternion-real
        H = (X + X.conj().T) / 2.0                        # Kramers doublets, E|q_ij|² = 1
        lam = np.linalg.eigvalsh(H)[::2]                  # one level per doublet
    else:
        # Dumitriu–Edelman: H = tridiag(N(0, 2), χ_{β(n−1)}, …, χ_β) / √2
        d = rng.standard_normal(n) * math.sqrt(2.0)
        df = beta * np.arange(n - 1, 0, -1, dtype=float)
        e = np.sqrt(rng.chisquare(df)) if n > 1 else np.zeros(0)
        lam = _eigvalsh_tridiag(d / math.sqrt(2.0), e / math.sqrt(2.0))
        return np.sort(lam / math.sqrt(beta * n / 2.0))
    return np.sort(lam / math.sqrt(n))


def _slices(y, n_slices):
    y = np.asarray(y)
    vals, inv = np.unique(y, return_inverse=True)
    if vals.size <= n_slices:
        return [np.nonzero(inv == k)[0] for k in range(vals.size)]
    order = np.argsort(y, kind="stable")
    return [s for s in np.array_split(order, n_slices) if s.size]


def _save_matrix(Z, slices):
    n, d = Z.shape
    M = np.zeros((d, d))
    I = np.eye(d)
    for s in slices:
        if s.size == 0:
            continue
        if s.size == 1:
            M += (1.0 / n) * I
            continue
        Zs = Z[s]
        mu = Zs.mean(axis=0)
        C = (Zs - mu).T @ (Zs - mu) / s.size
        R = I - C
        M += (s.size / n) * (R @ R)
    return 0.5 * (M + M.T)


def save_spikes(X, y, n_slices=10, n_permutations=20, seed=0):
    """SAVE matrix M = Σ_h p_h (I − Cov(z | slice h))² of whitened predictors z,
    its spectrum, and the eigenvalues above a permutation null."""
    X = np.asarray(X, float)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ShapeError(f"X must be a 2-D array (samples, features), got shape {X.shape}")
    n, d = X.shape
    if y.ndim != 1 or y.shape[0] != n:
        raise ShapeError(f"y must be a 1-D array of length {n}, got shape {y.shape}")
    if not np.isfinite(X).all() or (y.dtype.kind in "fc" and not np.isfinite(y).all()):
        raise NonFiniteInput("X and y must be finite")
    if isinstance(n_slices, bool) or not isinstance(n_slices, numbers.Integral) or n_slices < 2:
        raise InvalidArgument(f"n_slices must be an integer >= 2, got {n_slices!r}")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, numbers.Integral) \
            or n_permutations < 0:
        raise InvalidArgument(f"n_permutations must be an integer >= 0, got {n_permutations!r}")
    if n <= d + 1:
        raise DomainError(f"SAVE needs more samples than features (n = {n}, d = {d})")
    mu = X.mean(axis=0)
    S = (X - mu).T @ (X - mu) / n
    ev, V = np.linalg.eigh(S)
    if not ev[0] > 1e-12 * max(ev[-1], 0.0):
        raise DomainError("the predictor covariance is singular; drop collinear columns first")
    W = (V / np.sqrt(ev)) @ V.T                           # Σ^{-1/2}
    Z = (X - mu) @ W
    slices = _slices(y, int(n_slices))
    if len(slices) < 2:
        raise DomainError("y takes a single value: no slices to compare")
    lam, U = np.linalg.eigh(_save_matrix(Z, slices))
    lam, U = lam[::-1], U[:, ::-1]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(int(n_permutations)):
        perm = rng.permutation(n)
        sl = [perm[s] for s in slices]
        null.append(float(np.linalg.eigvalsh(_save_matrix(Z, sl))[-1]))
    threshold = float(max(null)) if null else math.nan
    spikes = int(np.sum(lam > threshold)) if null else 0
    directions = W @ U                                    # back to the coordinates of X
    directions = directions / np.linalg.norm(directions, axis=0, keepdims=True)
    return lam, directions, spikes, threshold, len(slices)
