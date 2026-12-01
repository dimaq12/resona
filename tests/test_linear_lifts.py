"""Linearizing lifts: Koopman (complex, affine) and the modulus–phase shadow ROM.
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


def test_koopman_complex_snapshots_keep_phase():
    t = np.arange(200) * 0.1
    Z = np.vstack([np.exp(1.3j * t), 0.5 * np.exp(1.3j * t + 0.3j)])
    mv, _, r = lift.koopman(Z)
    ev = np.linalg.eigvals(np.column_stack([mv(e) for e in np.eye(r)]))
    assert r == 1 and abs(np.angle(ev[0]) / 0.1 - 1.3) < 1e-10


def test_koopman_affine_fixed_point():
    rng = np.random.default_rng(2)
    d = 20
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    H = Q @ np.diag(np.linspace(0.1, 1, d)) @ Q.T
    ws = rng.standard_normal(d) * 3
    w = np.zeros(d); traj = [w]
    for _ in range(60):
        w = w - 0.5 * H @ (w - ws); traj.append(w)
    X = np.array(traj).T
    mv, rmv, r, predict = lift.koopman(X, affine=True)
    true = X[:, -1].copy()
    for _ in range(500):
        true = true - 0.5 * H @ (true - ws)
    assert np.linalg.norm(predict(500) - true) / np.linalg.norm(true) < 1e-5
    assert np.linalg.norm(predict(np.inf) - ws) / np.linalg.norm(ws) < 1e-5
    assert len(lift.koopman(X)) == 3                  # default signature unchanged


def test_shadow_rom_translation_exact_where_pod_fails():
    nx, nt = 256, 120
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    f = lambda t: 1 / np.cosh(np.angle(np.exp(1j * (x - 0.04 * t - 1))) / 0.2) ** 2
    U = np.array([f(t) for t in range(nt)]).T
    rec, predict_at = lift.shadow_rom(U, rank=2)
    a, s, b = np.linalg.svd(U, full_matrices=False)
    pod = (a[:, :2] * s[:2]) @ b[:2]
    assert np.linalg.norm(rec - U) / np.linalg.norm(U) < 1e-6
    assert np.linalg.norm(pod - U) / np.linalg.norm(U) > 0.5
    assert np.linalg.norm(predict_at(nt + 30) - f(nt + 30)) / np.linalg.norm(f(nt + 30)) < 1e-6
