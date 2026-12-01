"""Free probability: cumulants, RIE cleaning, the order matrix, Cauchy transform on arrays, free heat-flow shock time.
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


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


def test_rie_clean_isolated_outlier_preserved():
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


def test_cauchy_vector_z():
    s = resona.Spectral(np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    for zs in (np.array([2 + 0.1j, 3j]), np.array([1j, 2j, 3j])):   # len == / != #nodes
        got = s.cauchy(zs)
        assert got.shape == zs.shape
        assert np.allclose(got, [s.cauchy(complex(z)) for z in zs], atol=1e-15)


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
