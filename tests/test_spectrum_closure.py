"""Spectrum closures: Beta residual transfer (sibling and cross-size), truncated-measure completion.
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


def _tb2d(Lx):
    r = np.random.default_rng(Lx); n = Lx * Lx; H = np.zeros((n, n))
    ix = lambda i, j: (i % Lx) * Lx + (j % Lx)
    for i in range(Lx):
        for j in range(Lx):
            for di, dj, t in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 0.3), (1, -1, 0.3)):
                H[ix(i, j), ix(i + di, j + dj)] = H[ix(i + di, j + dj), ix(i, j)] = -t
    return np.linalg.eigvalsh(H + np.diag(r.uniform(-0.5, 0.5, n)))


def test_beta_residual_transfer_on_family():
    from resona.beta import beta_spectrum
    L = 16
    T = 2 * np.eye(L) - np.eye(L, k=1) - np.eye(L, k=-1)
    lap = np.kron(T, np.eye(L)) + np.kron(np.eye(L), T)
    V = np.diag(np.random.default_rng(3).uniform(0, 1, L * L))
    ref = np.linalg.eigvalsh(lap + 1.0 * V)
    ev = np.linalg.eigvalsh(lap + 1.5 * V)
    args = (ev[0], ev[-1], ev.mean(), (ev ** 2).mean(), len(ev))
    e0 = np.mean(np.abs(beta_spectrum(*args) - ev))
    e1 = np.mean(np.abs(beta_spectrum(*args, ref=ref) - ev))
    assert e1 < 0.2 * e0
    assert np.array_equal(beta_spectrum(*args), beta_spectrum(*args, ref=None))


def test_beta_size_pair_extrapolation():
    from resona.beta import beta_spectrum
    l1, l2, lt = _tb2d(8), _tb2d(12), _tb2d(24)
    span = lt[-1] - lt[0]
    ext = beta_spectrum(lt[0], lt[-1], None, None, len(lt), ref=(l1, l2))
    one = beta_spectrum(lt[0], lt[-1], lt.mean(), (lt ** 2).mean(), len(lt))
    pair = beta_spectrum(lt[0], lt[-1], lt.mean(), (lt ** 2).mean(), len(lt), ref=(l1, l2))
    assert len(ext) == len(lt) and np.all(np.diff(ext) >= 0) and np.all(np.diff(pair) >= 0)
    assert np.abs(ext - lt).mean() < 0.5 * np.abs(one - lt).mean()
    assert np.abs(pair - lt).mean() < 0.5 * np.abs(one - lt).mean()
    assert np.abs(pair - lt).mean() / span < 0.015
    with pytest.raises(ValueError):
        beta_spectrum(lt[0], lt[-1], lt.mean(), None, len(lt), ref=(l1, l2))
    with pytest.raises(ValueError):
        beta_spectrum(lt[0], lt[-1], None, None, len(lt))


def test_beta_size_pair_lets_discretization_residual_decay():
    from resona.beta import beta_spectrum
    from scipy.linalg import eigh_tridiagonal
    def ho(D, beta=1e4):
        dx = 1.0 / (D + 1); x = np.arange(1, D + 1) * dx - 0.5
        return eigh_tridiagonal(2 / dx ** 2 + beta * x ** 2, -np.ones(D - 1) / dx ** 2,
                                eigvals_only=True)
    l1, l2, lt = ho(128), ho(256), ho(1024)
    m = (lt[0], lt[-1], lt.mean(), (lt ** 2).mean(), len(lt))
    one = np.abs(beta_spectrum(*m) - lt).mean()
    single = np.abs(beta_spectrum(*m, ref=l2) - lt).mean()
    pair = np.abs(beta_spectrum(*m, ref=(l1, l2)) - lt).mean()
    assert single > 5 * one            # undamped transfer carries the grid artifact
    assert pair < 0.5 * one            # γ lets it decay: better than plain Beta


def test_from_measure_ref_completion():
    from resona.spectral import from_measure
    N = 40
    h = np.pi / (N + 1); xs = np.arange(1, N + 1) * h
    H0 = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h ** 2
    q = 2.5 + np.cos(2 * xs)
    l0, U0 = np.linalg.eigh(H0); w0 = U0[0] ** 2
    l, U = np.linalg.eigh(H0 + np.diag(q)); w = U[0] ** 2
    a0, _ = from_measure(l0, w0)
    err = lambda a: np.linalg.norm((a - a0) - q) / np.linalg.norm(q)
    M = 12
    naive, _ = from_measure(np.r_[l[:M], l0[M:]], np.r_[w[:M], w0[M:]])
    omega, _ = from_measure(l[:M], w[:M], ref_measure=(l0, w0))
    assert len(omega) == N
    assert err(omega) < 0.2 * err(naive)
