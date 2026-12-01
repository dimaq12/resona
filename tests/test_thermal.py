"""Thermal reads: the one-basis real-time correlator.
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


def test_correlator_one_basis_matches_stepping_and_falls_back():
    from resona import thermal
    L = 6; D = 2 ** L; st = np.arange(D); z = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
    H = np.diag(-(z * np.roll(z, -1, 1)).sum(1).astype(float))
    for i in range(L):
        H[st, st ^ (1 << i)] -= 0.9
    sz = np.diag(z[:, 0].astype(float))
    mv, O = (lambda v: H @ v), (lambda v: sz @ v)
    ts = np.linspace(0, 3, 13)
    fast = thermal.correlator(mv, O, 0.5, ts, D, probes=2, k=40)
    assert thermal._correlator_one_basis(mv, O, 0.5, ts, D, 2, 40, 0) is not None
    # dense truth for the same typicality states
    lam, U = np.linalg.eigh(H)
    ref = np.zeros(len(ts), complex); wsum = 0.0
    for p in range(2):
        psi, w = thermal.state(mv, 0.5, D, seed=p, k=40)
        Et = lambda t, v: U @ (np.exp(-1j * lam * t) * (U.T @ v))
        ref += w * np.array([np.vdot(Et(t, psi), sz @ Et(t, sz @ psi)) for t in ts]); wsum += w
    assert np.abs(fast - ref / wsum).max() < 1e-10
    long_ts = np.linspace(0, 60, 7)                      # t·‖H‖ ≫ k: basis refuses
    assert thermal._correlator_one_basis(mv, O, 0.5, long_ts, D, 1, 12, 0) is None
