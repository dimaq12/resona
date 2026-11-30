"""resona 4.0 upgrades (specs/SPEC_01..07) — each claim checked against dense /
analytic ground truth, never against "looks reasonable"."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


def _spd(N, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N))
    return A @ A.T / N + np.eye(N)


# ── SPEC 01: block apply / batched Gauss rules / block grad_trace ────────────
def test_apply_block_matches_columns():
    A = _spd(300)
    V = np.random.default_rng(1).standard_normal((300, 16))
    f = lambda x: 1 / x
    Y = resona.apply(A, f, V, k=64)
    Yc = np.column_stack([resona.apply(A, f, V[:, j], k=64) for j in range(16)])
    assert Y.shape == (300, 16)
    assert np.abs(Y - Yc).max() / np.abs(Yc).max() < 1e-12
    assert np.abs(Y - np.linalg.solve(A, V)).max() < 1e-10


def test_apply_block_callable_without_block_support():
    A = _spd(120)
    mv = lambda v: A @ v if v.ndim == 1 else (_ for _ in ()).throw(ValueError())
    V = np.random.default_rng(2).standard_normal((120, 3))
    Y = resona.apply(mv, np.exp, V, k=48)
    Yc = np.column_stack([resona.apply(A, np.exp, V[:, j], k=48) for j in range(3)])
    assert np.allclose(Y, Yc, rtol=1e-12, atol=1e-12)


def test_grad_trace_block_equals_loop_and_truth():
    A = _spd(400, seed=3)
    rng = np.random.default_rng(4)
    Bs = [np.diag(rng.standard_normal(400)) for _ in range(2)]
    g = grad_trace(A, Bs, lambda x: 1 / x, k=48, probes=16, seed=0)
    # legacy per-probe loop, same draws
    r = np.random.default_rng(0)
    Z = r.standard_normal((16, 400)).T
    ests = np.array([[resona.apply(A, lambda x: 1 / x, Z[:, p], k=48) @ (B @ Z[:, p])
                      for B in Bs] for p in range(16)])
    assert np.allclose(g, ests.mean(0), rtol=1e-10)
    Ainv = np.linalg.inv(A)
    exact = np.array([np.trace(Ainv @ B) for B in Bs])
    se = ests.std(0, ddof=1) / 4
    assert np.all(np.abs(g - exact) < 5 * se)


def test_of_batched_gauss_rules_unchanged():
    A = _spd(1200, seed=5)
    s = resona.of(A, k=40, probes=8)
    lam = np.linalg.eigvalsh(A)
    assert abs(s.trace(np.log) - np.sum(np.log(lam))) / np.sum(np.log(lam)) < 2e-2


# ── SPEC 02: batched dense SVD paths + warm-start hard_points ────────────────
def test_brown_exact_batched_matches_loop():
    rng = np.random.default_rng(0)
    A = (rng.standard_normal((40, 40)) + 1j * rng.standard_normal((40, 40))) / np.sqrt(80)
    zs = np.array([0.1 + 0.2j, -0.7, 1.4j, 0.3 - 0.9j])
    S = brown.log_potential(A, zs, exact=True, eta=0.05)
    ref = [np.mean(0.5 * np.log(np.linalg.svd(A - z * np.eye(40), compute_uv=False) ** 2
                                + 0.0025)) for z in zs]
    assert np.allclose(S, ref, rtol=1e-13, atol=1e-14)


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


# ── SPEC 03: flow / free / wkernel / lift fixes ──────────────────────────────
def test_shock_time_caustic_exact():
    for lam, w in (([-0.5, 0.5], [0.5, 0.5]), ([-1.0, 1.0], [0.2, 0.8])):
        s = resona.Spectral(np.array(lam), np.array(w))
        exact = (lam[1] - lam[0]) ** 2 / (w[0] ** (1 / 3) + w[1] ** (1 / 3)) ** 3
        assert flow.shock_time(s, caustic=True) == pytest.approx(exact, rel=1e-13)
    assert flow.shock_time(resona.Spectral(np.array([-3.0, 3.0]), np.array([0.5, 0.5])),
                           caustic=True) is None         # t_c = 9 > t_max = 4


def test_shock_time_not_grid_quantized():
    s = resona.Spectral(np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    tc = flow.shock_time(s)
    assert tc is not None and 0.7 < tc < 1.1
    step = (4.0 - 1e-3) / 159
    assert abs((tc - 1e-3) / step - round((tc - 1e-3) / step)) > 1e-6   # off the old grid


def test_free_cumulants_roundtrip_and_semicircle():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(3000) ** 2
    mom = [float(np.mean(x ** p)) for p in range(1, 13)]
    k = free.free_cumulants(mom)
    assert np.allclose(free.moments_from_cumulants(k), mom, rtol=1e-12)
    catalan = [0, 1, 0, 2, 0, 5, 0, 14, 0, 42]
    assert np.allclose(free.free_cumulants(catalan), [0, 1] + [0] * 8, atol=1e-12)
    assert free.free_cumulants([]) == [] and free.moments_from_cumulants([]) == []


def test_rie_clean_loo_keeps_spikes_and_is_scale_covariant():
    rng = np.random.default_rng(0)
    N, T = 400, 800
    d = np.ones(N); d[:3] = [60, 25, 10]
    X = rng.standard_normal((T, N)) * np.sqrt(d)
    lam, U = np.linalg.eigh(X.T @ X / T)
    oracle = np.einsum("ni,n,ni->i", U, d, U)
    xi0 = free.rie_clean(lam, N / T, loo=False)        # the 3.x estimator
    xi = free.rie_clean(lam, N / T)                     # 4.0 default (loo)
    assert np.array_equal(xi, free.rie_clean(lam, N / T, loo=True))
    assert np.linalg.norm(xi - oracle) < 0.2 * np.linalg.norm(xi0 - oracle)
    assert abs(xi[-1] - oracle[-1]) / oracle[-1] < 0.1
    assert np.allclose(free.rie_clean(7 * lam, N / T), 7 * xi, rtol=1e-12)
    bulk = slice(0, N - 3)                              # density-weighted self-term:
    assert (np.linalg.norm(xi[bulk] - oracle[bulk])     # the bulk is not worse than 3.x
            <= np.linalg.norm(xi0[bulk] - oracle[bulk]))


def test_rie_clean_github_issue_2():
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        xi = free.rie_clean([83.6, 257.6, 55675.3], q=3 / 36)
    assert any("N = 3 < 30" in str(x.message) for x in w)
    assert xi[2] > 0.99 * 55675.3 and np.all(xi > 50)              # the spike survives
    X = np.random.default_rng(2).standard_normal((62, 60))
    lam = np.linalg.eigvalsh(X.T @ X / 62)                         # q ≈ 0.97: MP hard edge
    for loo in (True, False):
        xi = free.rie_clean(lam, 60 / 62, loo=loo)
        assert xi.min() >= 0.0 and xi.max() <= lam.max()


def test_wkernel_vectorized_matches_callable_and_complex():
    rng = np.random.default_rng(0)
    N = 50
    A = rng.standard_normal((N, N)); A = A + A.T
    _, V = np.linalg.eigh(A)
    Bs = [np.diag(rng.standard_normal(N)), rng.standard_normal((N, N))]
    W = wkernel.wkernel(V[:, :7], Bs)
    Wc = wkernel.wkernel(V[:, :7], [lambda v, B=B: B @ v for B in Bs])
    assert np.allclose(W, Wc, atol=1e-13)
    H = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)); H = H + H.conj().T
    _, Vh = np.linalg.eigh(H)
    B = np.diag(rng.standard_normal(N))
    ref = np.real(np.einsum("ni,n,ni->i", Vh.conj(), np.diag(B), Vh))
    assert np.allclose(wkernel.wkernel(Vh, [B])[:, 0], ref, atol=1e-13)


def test_track_crossing_bijective():
    A0 = np.diag([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    B = np.diag([1.0, -1.0, 0, 0, 0, 0])
    # start off the k=−1 degeneracy (levels 1,2 coincide there: any basis of
    # that pair is legitimate, so no tracker can know the labels); the 0↔1
    # crossing at k=0.5 is inside the path
    path = np.linspace(-0.8, 1.0, 19)[:, None]
    exact = np.array([np.diag(A0) + k * np.diag(B) for k in path[:, 0]])
    lams, _ = wkernel.track(A0, [B], path)
    assert np.abs(lams - exact).max() < 1e-12
    lams3, _ = wkernel.track(A0, [B], path, modes=3)
    assert np.abs(lams3 - exact[:, :3]).max() < 1e-10


def test_koopman_complex_snapshots_keep_phase():
    t = np.arange(200) * 0.1
    Z = np.vstack([np.exp(1.3j * t), 0.5 * np.exp(1.3j * t + 0.3j)])
    mv, _, r = lift.koopman(Z)
    ev = np.linalg.eigvals(np.column_stack([mv(e) for e in np.eye(r)]))
    assert r == 1 and abs(np.angle(ev[0]) / 0.1 - 1.3) < 1e-10


# ── SPEC 04: Arnoldi residual certificate ────────────────────────────────────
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


# ── SPEC 05: projective Weyl exponent ────────────────────────────────────────
def test_weyl_exponent_mobius_invariant():
    n = np.arange(1, 4097.0)
    for alpha in (1.5, 2.0):
        lam = n ** alpha
        a, cr = cost.weyl_exponent(lam)
        assert abs(a - alpha) < 1e-6
        assert abs(cost.weyl_exponent(lam - 37.2)[0] - a) < 1e-9
        assert abs(cost.weyl_exponent(3.0 * lam)[0] - a) < 1e-9
        assert abs(cost.weyl_exponent(1.0 / (-5.0 - lam))[0] - a) < 1e-9
    assert abs(cost.weyl_exponent(n ** 2, projective=False)[0] - 2.0) < 1e-9
    with pytest.raises(ValueError):
        cost.weyl_exponent(np.arange(5.0))


# ── SPEC 06: mp_rank, order_matrix ───────────────────────────────────────────
def test_mp_rank_sketch_and_unbiased_effective_rank():
    rng = np.random.default_rng(1)
    N, r = 1000, 60
    U, _ = np.linalg.qr(rng.standard_normal((N, r)))
    V, _ = np.linalg.qr(rng.standard_normal((N, r)))
    s = 1 + 0.5 * np.cos(2 * np.pi * np.arange(r) / r)
    A = (U * s) @ V.T
    pr = (s ** 2).sum() ** 2 / (s ** 4).sum()
    sk, eff = cost.mp_rank(A, probes=128)
    assert sk == r
    assert abs(eff - pr) / pr < 0.05
    sk32, _ = cost.mp_rank(A, probes=32)
    assert sk32 == 32


def test_order_matrix_bruteforce_null_and_thue_morse():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    Kb = np.zeros((3, 3))
    for t2 in range(300):
        for t1 in range(t2):
            Kb[y[t2], y[t1]] += 1; Kb[y[t1], y[t2]] -= 1
    K, counts = free.order_matrix(y, whiten=False)
    assert np.array_equal(K, Kb) and counts.sum() == 300
    tm = np.array([bin(i).count("1") % 2 for i in range(1024)])
    assert np.all(free.order_matrix(tm, whiten=False)[0] == 0)
    base = np.repeat(np.arange(3), [50, 80, 120])
    Zs = np.array([free.order_matrix(rng.permutation(base))[0][0, 2] for _ in range(3000)])
    assert abs(Zs.var() - 1.0) < 0.1


# ── SPEC 07: defect_phase, affine koopman, shadow_rom ────────────────────────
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


# ── SPEC 08: corrections ─────────────────────────────────────────────────────
def test_brown_realified_one_call_each_and_exact():
    rng = np.random.default_rng(7)
    N = 25
    A = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    calls = [0]
    def mv(x):
        calls[0] += 1; return A @ x
    def rmv(x):
        calls[0] += 1; return A.conj().T @ x
    m, r, n = brown._coerce(mv, N, rmv)
    op = brown._realified_AHA(m, r, n, 0.3 - 0.2j)
    M = np.column_stack([op(e) for e in np.eye(2 * N)])
    assert calls[0] == 2 * 2 * N                     # one matvec + one rmatvec each
    sv = np.linalg.svd(A - (0.3 - 0.2j) * np.eye(N), compute_uv=False)
    assert np.allclose(np.sort(np.linalg.eigvalsh(M)), np.sort(np.repeat(sv ** 2, 2)), atol=1e-12)
    X = rng.standard_normal((2 * N, 3))
    assert np.allclose(op(X), M @ X, atol=1e-12)     # block input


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


# ── SPEC 10: converged subordination, block/typical LDOS, spectral Hessian ───
def test_free_add_dos_converges_without_warnings():
    import warnings
    rng = np.random.default_rng(0)
    N = 120
    A = np.diag(rng.standard_normal(N)) + np.diag(np.ones(N - 1), 1)
    A2 = np.diag(rng.standard_normal(N)) + np.diag(np.ones(N - 1), 1)
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = brown.brown_boxplus(A, Q @ A2 @ Q.conj().T,
                                grid=(-3.5, 3.5, -3.5, 3.5, 11), exact=True, nbins=60)
    assert np.isfinite(r["S"]).all()


def test_local_density_block_mean_and_typical():
    import scipy.sparse as sp
    L = 8
    T = sp.diags([1.0, 1.0], [-1, 1], shape=(L, L)).tolil(); T[0, L - 1] = T[L - 1, 0] = 1
    T = T.tocsr(); I = sp.eye(L)
    lap = -(sp.kron(sp.kron(T, I), I) + sp.kron(sp.kron(I, T), I) + sp.kron(sp.kron(I, I), T))
    N = L ** 3
    V = np.eye(N)[:, np.random.default_rng(1).choice(N, 32, replace=False)]
    xs = np.linspace(-1, 1, 21)
    ratio = []
    for W in (0.5, 30.0):
        H = (lap + sp.diags(W * np.random.default_rng(0).uniform(-0.5, 0.5, N))).tocsr()
        mean = resona.local_density(H, V, xs, k=150, eta=0.01)
        typ = resona.local_density(H, V, xs, k=150, eta=0.01, typical=True)
        ratio.append(typ.sum() / mean.sum())
        if W == 0.5:
            loop = np.mean([resona.local_density(H, V[:, s], xs, k=150, eta=0.01)
                            for s in range(32)], axis=0)
            assert np.allclose(mean, loop, rtol=1e-10, atol=1e-12)
    assert ratio[0] > 0.85 and ratio[1] < 0.1             # extended vs localized
    with pytest.raises(ValueError):
        resona.local_density(lap, V[:, 0], xs, typical=True)


def test_wkernel_hessian_vs_finite_differences():
    rng = np.random.default_rng(0)
    N = 30
    A0 = rng.standard_normal((N, N)); A0 = A0 + A0.T
    B1 = rng.standard_normal((N, N)); B1 = B1 + B1.T
    B2 = np.diag(rng.standard_normal(N))
    lam, V = np.linalg.eigh(A0)
    H = wkernel.hessian(lam, V, [B1, B2])
    ev = lambda k: np.linalg.eigvalsh(A0 + k[0] * B1 + k[1] * B2)
    h = 1e-4
    e1, e2 = np.array([h, 0.0]), np.array([0.0, h])
    mix = (ev(e1 + e2) - ev(e1 - e2) - ev(-e1 + e2) + ev(-e1 - e2)) / (4 * h * h)
    assert np.abs(H[:, 0, 1] - mix).max() < 1e-4 * np.abs(H).max()
    assert np.allclose(H, H.transpose(0, 2, 1))
    # avoided-crossing vertex: W = 0, curvature ±1/Δ exactly
    A = np.array([[0.0, 0.05], [0.05, 0.0]]); B = np.diag([1.0, -1.0])
    l2, V2 = np.linalg.eigh(A)
    assert np.allclose(wkernel.wkernel(V2, [B]).ravel(), 0.0, atol=1e-15)
    assert np.allclose(wkernel.hessian(l2, V2, [B]).ravel(), [-20.0, 20.0], rtol=1e-12)
    assert wkernel.hessian(lam, V, [B1], modes=[3, 7]).shape == (2, 1, 1)


# ── SPEC 12: cross-size Beta extrapolation, blind Ω₂ transition detector ─────
def _tb2d(Lx):
    r = np.random.default_rng(Lx); n = Lx * Lx; H = np.zeros((n, n))
    ix = lambda i, j: (i % Lx) * Lx + (j % Lx)
    for i in range(Lx):
        for j in range(Lx):
            for di, dj, t in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 0.3), (1, -1, 0.3)):
                H[ix(i, j), ix(i + di, j + dj)] = H[ix(i + di, j + dj), ix(i, j)] = -t
    return np.linalg.eigvalsh(H + np.diag(r.uniform(-0.5, 0.5, n)))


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


def test_hard_points_blind_omega2():
    import scipy.sparse as sp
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
    import scipy.sparse as sp
    L = 8; D = 2 ** L; st = np.arange(D); z = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
    H0 = sp.diags(-(z * np.roll(z, -1, 1)).sum(1).astype(float)).tocsr()       # periodic ring
    X = sp.csr_matrix((-np.ones(D * L), (np.concatenate([st] * L),
                       np.concatenate([st ^ (1 << i) for i in range(L)]))), shape=(D, D))
    gs = np.round(np.arange(0.10, 3.0001, 0.02), 4)
    s_star, _ = defect.hard_points(lambda s: H0 + np.exp(s) * X, np.log(gs), None,
                                   E=None, probes=20, seed=1)
    assert abs(np.exp(s_star) - 1.0) < 0.03                 # log-scan: g* at g_c


# ── SPEC 14: one-basis correlator, vector cauchy, half-grid free sum ─────────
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


def test_cauchy_vector_z():
    s = resona.Spectral(np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    for zs in (np.array([2 + 0.1j, 3j]), np.array([1j, 2j, 3j])):   # len == / != #nodes
        got = s.cauchy(zs)
        assert got.shape == zs.shape
        assert np.allclose(got, [s.cauchy(complex(z)) for z in zs], atol=1e-15)


def test_free_add_dos_even_and_frozen_points():
    rng = np.random.default_rng(3)
    t = np.sort(np.abs(rng.standard_normal(40))); tA = np.r_[t, -t]; wA = np.full(80, 1 / 80)
    u = np.sort(np.abs(rng.standard_normal(40))) * 0.7; tB = np.r_[u, -u]; wB = wA.copy()
    xs = np.linspace(-4, 4, 81)
    full = brown._free_add_dos(tA, wA, tB, wB, xs, 1e-2)
    half = brown._free_add_dos(tA, wA, tB, wB, xs[40:], 1e-2)
    assert np.allclose(full, full[::-1], atol=1e-13)
    assert np.allclose(full[40:], half, atol=1e-13)
