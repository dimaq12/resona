"""The Arnoldi residual certificate of the Ritz cloud.
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


def test_cloud_residuals_exact_and_certify():
    n = 200
    G = (np.diag(-np.ones(n - 1), -1) + np.eye(n) + np.diag(np.ones(n - 1), 1)
         + np.diag(np.ones(n - 2), 2) + np.diag(np.ones(n - 3), 3))
    planted = np.array([6.0, 7.0, -4.0, 8.0, -5.0])
    A = np.zeros((n + 5, n + 5)); A[:n, :n] = G; A[n:, n:] = np.diag(planted)
    v0 = np.random.default_rng(0).standard_normal(n + 5)
    k = 40
    th, res = _arnoldi_ritz(lambda x: A @ x, v0, k)
    # explicit residuals from an independent Arnoldi
    N = n + 5
    Q = np.zeros((N, k + 1), complex); H = np.zeros((k + 1, k), complex)
    Q[:, 0] = v0 / np.linalg.norm(v0)
    for j in range(k):
        w = A @ Q[:, j]
        for _ in range(2):
            c = Q[:, :j + 1].conj().T @ w; H[:j + 1, j] += c; w -= Q[:, :j + 1] @ c
        H[j + 1, j] = np.linalg.norm(w); Q[:, j + 1] = w / H[j + 1, j]
    vals, Y = np.linalg.eig(H[:k, :k])
    Uv = Q[:, :k] @ Y; Uv /= np.linalg.norm(Uv, axis=0)
    explicit = np.linalg.norm(A @ Uv - Uv * vals, axis=0) / np.linalg.norm(H[:k, :k])
    assert np.allclose(np.sort(res), np.sort(explicit), atol=1e-12)
    c = resona.cloud(A, k=48, probes=2)
    cc = c.certify(0.02)
    assert len(cc.nodes) < len(c.nodes)
    for lam in planted:
        assert np.min(np.abs(cc.nodes - lam)) < 1e-8
    with pytest.raises(ValueError):
        resona.Cloud(np.array([1.0])).certify()

