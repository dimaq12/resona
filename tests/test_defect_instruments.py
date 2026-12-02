"""Defect instruments: dense pseudospectrum, hard_points (resolvent, blind Ω₂, auto energy), defect_phase.
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


def test_pseudospectrum_dense_batched_matches_sigma_min():
    rng = np.random.default_rng(1)
    A = np.triu(rng.standard_normal((30, 30)))
    zs = (np.linspace(-2, 2, 7)[None, :] + 1j * np.linspace(-2, 2, 5)[:, None])
    mask = defect.pseudospectrum(A, zs, 0.3)
    ref = np.array([defect.sigma_min(A, z) < 0.3 for z in zs.ravel()]).reshape(zs.shape)
    assert mask.shape == zs.shape and np.array_equal(mask, ref)


def test_hard_points_finds_avoided_crossing():
    n = 60
    d = np.linspace(-1, 1, n)
    e = np.zeros(n); e[30] = 1.0
    c = np.zeros((n, n)); c[30, 31] = c[31, 30] = 0.01
    fam = lambda k: np.diag(d + k * e) + c
    ks = np.linspace(-0.2, 0.2, 41)
    # the COUPLED (avoided) crossing is level 30 meeting level 31 at
    # k = d31 − d30; level 30 meets 29 too, but uncoupled (a true crossing)
    k_true = d[31] - d[30]
    gap = lambda k: np.diff(np.linalg.eigvalsh(fam(k))[30:32])[0]
    assert gap(k_true) < 0.03 and gap(k_true) > 0.019     # ≈ 2c: avoided
    kstar, prof = defect.hard_points(fam, ks, np.diag(e), E=d[31], eta=0.02, probes=8)
    assert abs(kstar - k_true) <= 0.01 + 1e-12
    assert np.all(np.isfinite(prof))


def test_hard_points_blind_omega2():
    import _ref as sp
    def parts(L, hz=0.0):
        D = 2 ** L; st = np.arange(D); z = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
        dg = -(z[:, :-1] * z[:, 1:]).sum(1).astype(float) - hz * z.sum(1)
        rows = np.concatenate([st] * L); cols = np.concatenate([st ^ (1 << i) for i in range(L)])
        return sp.diags(dg).tocsr(), sp.csr_matrix((-np.ones(D * L), (rows, cols)), shape=(D, D))
    gs = np.round(np.arange(0.10, 3.0001, 0.04), 4)
    H0, X = parts(8)
    g, prof = defect.hard_points(lambda g: H0 + g * X, gs, None, E=None, probes=20, seed=1)
    assert 0.6 <= g <= 0.95                                # finite-size drift below g_c = 1
    H0c, Xc = parts(8, hz=1.5)
    _, pc = defect.hard_points(lambda g: H0c + g * Xc, gs, None, E=None, probes=20, seed=1)
    assert prof.max() > 3.0 * pc.max()                     # transition vs smooth crossover
    Hs = H0 + 3.7 * sp.eye(2 ** 8)
    g2, prof2 = defect.hard_points(lambda g: Hs + g * X, gs, None, E=None, probes=20, seed=1)
    assert g2 == g and np.allclose(prof2, prof, atol=1e-5)  # shift-invariant
    with pytest.raises(ValueError):
        defect.hard_points(lambda g: H0 + g * X, gs[:8], None, E=None)


def test_hard_points_auto_energy_and_log_scan():
    import warnings
    N = 80
    for mu in (3.7, -1.3):
        def ssh(k, mu=mu):
            t = np.where(np.arange(N - 1) % 2 == 0, 1 + k, 1 - k)
            return np.diag(t, 1) + np.diag(t, -1) + mu * np.eye(N)
        B = np.diag(np.where(np.arange(N - 1) % 2 == 0, 1.0, -1.0), 1); B = B + B.T
        ks = np.round(np.linspace(-0.6, 0.6, 31), 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k_auto, _ = defect.hard_points(ssh, ks, B, E="auto", probes=4, eta=0.05)
            k_zero, _ = defect.hard_points(ssh, ks, B, E=0.0, probes=4, eta=0.05)
        assert k_auto == 0.0 and abs(k_zero) > 0.3
    with pytest.raises(ValueError):
        defect.hard_points(ssh, ks, B, E="centre")
    import _ref as sp
    L = 8; D = 2 ** L; st = np.arange(D); z = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
    H0 = sp.diags(-(z * np.roll(z, -1, 1)).sum(1).astype(float)).tocsr()       # periodic ring
    X = sp.csr_matrix((-np.ones(D * L), (np.concatenate([st] * L),
                       np.concatenate([st ^ (1 << i) for i in range(L)]))), shape=(D, D))
    gs = np.round(np.arange(0.10, 3.0001, 0.02), 4)
    s_star, _ = defect.hard_points(lambda s: H0 + np.exp(s) * X, np.log(gs), None,
                                   E=None, probes=20, seed=1)
    assert abs(np.exp(s_star) - 1.0) < 0.03                 # log-scan: g* at g_c


def test_defect_phase_orders():
    k = np.arange(1, 9)
    lam = 0.05 * k ** 2 + 1j * 0.8 * k * np.sign(np.cos(k))
    u0 = np.exp(1j * np.random.default_rng(0).uniform(0, 2 * np.pi, len(k)))
    BE = lambda n: (1 + lam / n) ** (-n) * u0
    e = lambda n: np.max(np.abs(defect.defect_phase(BE(n), BE(2 * n), 1.0, n) - lam) / np.abs(lam))
    e4 = lambda n: np.max(np.abs(defect.defect_phase(BE(n), BE(2 * n), 1.0, n, P_4n=BE(4 * n))
                                 - lam) / np.abs(lam))
    assert 3.0 < e(256) / e(1024) < 5.0            # O(1/n)
    assert 12.0 < e4(256) / e4(1024) < 20.0        # O(1/n²) with Richardson
    lamd = 1j * np.array([0.8, -1.6, 2.4])
    BEd = lambda n: (1 + lamd / n) ** (-n) * u0[:3]
    est = defect.defect_phase(BEd(512), BEd(1024), 1.0, 512, P_0=u0[:3])
    assert np.all(np.sign(est.imag) == np.sign(lamd.imag))


def test_sigma_min_matrix_free_complex_operator_matches_dense():
    """A genuinely complex operator given as callables: the realified (A−z)^*(A−z)
    must keep the imaginary part (4.0.1 returned 0.0 here)."""
    import numpy as np
    from resona import defect
    rng = np.random.default_rng(0); N = 30
    M = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    for z in (0.3 + 0.2j, 0.0, 1.1):
        dense = defect.sigma_min(M, z)
        mf = defect.sigma_min(lambda x: M @ x, z, N=N, rmatvec=lambda x: M.conj().T @ x, k=60)
        assert abs(mf - dense) < 1e-8 * max(1.0, dense)


def test_pseudospectrum_matches_per_point_svd_decision():
    """The dense pseudospectrum mask must equal the per-point decision σ_min(A − z) < ε
    (a Schur + inverse-iteration fast path was measured and rejected in 4.1)."""
    import numpy as np
    from resona import defect
    N = 120
    G = np.eye(N) - np.diag(np.ones(N - 1), -1)
    for j in range(1, 4):
        G += np.diag(np.ones(N - j), j)                     # Grcar: strongly non-normal
    xs = np.linspace(-3.0, 3.0, 25); Z = xs[None, :] + 1j * xs[:, None]
    for eps in (1e-1, 1e-3):
        mask = defect.pseudospectrum(G, Z, eps)
        ref = np.array([np.linalg.svd(G - z * np.eye(N), compute_uv=False)[-1] < eps for z in Z.ravel()]).reshape(Z.shape)
        assert np.array_equal(mask, ref)


def test_pseudospectrum_no_false_negative_on_hidden_small_singular_mode():
    """σ_min = 0.9ε hidden behind σ_2 = 1.6ε: any iterative shortcut that stops early
    on the dominant mode would wrongly report 'outside'."""
    import numpy as np
    from resona import defect
    rng = np.random.default_rng(3); N = 60; eps = 1e-3; z0 = 0.2 + 0.1j
    s = np.r_[0.9 * eps, 1.6 * eps, np.linspace(0.05, 2.0, N - 2)]
    U, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    W, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    A = U @ np.diag(s) @ W.conj().T + z0 * np.eye(N)
    assert defect.pseudospectrum(A, np.array([z0]), eps)[0]
    assert not defect.pseudospectrum(A, np.array([z0]), 0.8 * eps)[0]


def test_sigma_min_matvec_converges_at_default_k():
    """Ginibre N = 240, z inside the unit disc: σ_min is small and clustered — a single
    96-step Lanczos read 0.0185 against the exact 0.00282; the restarted solver matches SVD."""
    rng = np.random.default_rng(1)
    N = 240
    rng.standard_normal((N, N))                       # same draw order as the GPU cases
    G = rng.standard_normal((N, N)) / np.sqrt(N)
    z = 0.3 + 0.1j
    exact = np.linalg.svd(G - z * np.eye(N), compute_uv=False)[-1]
    got = defect.sigma_min(lambda x: G @ x, z, N, rmatvec=lambda x: G.T @ x)
    assert abs(got - exact) < 1e-9 * exact


def test_band_solver_flags_a_singular_last_pivot():
    import _ref
    from resona.cloud_flow import _band_solver
    with pytest.raises(np.linalg.LinAlgError):
        _band_solver(_ref.diags([1.0, 1.0, 0.0]), 0.0, 3)
