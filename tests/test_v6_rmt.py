"""resona 6.0 rmt subsystem: covariance cleaning (direct and precision), MP reads, ensembles, SAVE."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from resona import rmt
from resona._core import errors as E
from resona._core.records import MPDecomposition


def _two_level(N, T, seed):
    rng = np.random.default_rng(seed)
    cv = np.concatenate([np.ones(N // 2), 3.0 * np.ones(N - N // 2)])
    O = np.linalg.qr(rng.standard_normal((N, N)))[0]
    C = O @ np.diag(cv) @ O.T
    X = np.linalg.cholesky(C) @ rng.standard_normal((N, T))
    S = X @ X.T / T
    return C, S


def _oracle_precision(C, S):
    lam, U = np.linalg.eigh(S)
    return lam, U, np.einsum("ij,ij->j", U, np.linalg.solve(C, U))


# ----------------------------------------------------------------------------- precision (inverse=True)
def _mse(a, b):
    return float(np.mean((a - b) ** 2))


@pytest.mark.parametrize("precision", ["reciprocal", "zeta"])
@pytest.mark.parametrize("N, T, min_gain", [(200, 800, 20.0), (200, 400, 40.0), (300, 330, 150.0)])
def test_inverse_beats_naive_inversion(N, T, min_gain, precision):
    """MSE of both precision estimators against the oracle uᵢᵀΣ⁻¹uᵢ is 20–10⁴× below the naive 1/λ."""
    C, S = _two_level(N, T, seed=N + T)
    lam, U, orc = _oracle_precision(C, S)
    z = rmt.clean_covariance(lam, N / T, inverse=True, precision=precision).eigenvalues
    assert _mse(1.0 / lam, orc) / _mse(z, orc) > min_gain


def test_inverse_default_is_the_reciprocal_of_the_cleaned_covariance():
    N, T = 200, 400
    C, S = _two_level(N, T, seed=11)
    lam, U, orc = _oracle_precision(C, S)
    q = N / T
    z = rmt.clean_covariance(lam, q, inverse=True)
    xi = rmt.clean_covariance(lam, q).eigenvalues
    assert z.preserve_trace_applied is True and z.inverse is True
    assert np.allclose(z.eigenvalues, 1.0 / np.maximum(xi, lam.min()), rtol=1e-14)
    zf = rmt.clean_covariance(lam, q, inverse=True, preserve_trace=False)
    xf = rmt.clean_covariance(lam, q, preserve_trace=False).eigenvalues
    assert zf.preserve_trace_applied is False
    assert np.allclose(zf.eigenvalues, 1.0 / np.maximum(xf, lam.min()), rtol=1e-14)
    # the trace-preserving inversion is the default and is allowed explicitly
    zt = rmt.clean_covariance(lam, q, inverse=True, preserve_trace=True).eigenvalues
    assert np.array_equal(zt, z.eigenvalues)


@pytest.mark.parametrize("N, T", [(200, 400), (200, 300), (300, 330)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reciprocal_beats_zeta_at_large_aspect_ratio(N, T, seed):
    """q ≥ 0.5: 1/ξ has the lower MSE against the oracle precision."""
    C, S = _two_level(N, T, seed=seed + 100)
    lam, U, orc = _oracle_precision(C, S)
    q = N / T
    rec = rmt.clean_covariance(lam, q, inverse=True, precision="reciprocal").eigenvalues
    zeta = rmt.clean_covariance(lam, q, inverse=True, precision="zeta").eigenvalues
    assert _mse(rec, orc) < 0.75 * _mse(zeta, orc)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_zeta_beats_reciprocal_at_small_aspect_ratio(seed):
    """q = 0.25: the direct ζ formula has the lower MSE (1/ξ is biased low, Jensen)."""
    N, T = 200, 800
    C, S = _two_level(N, T, seed=seed + 200)
    lam, U, orc = _oracle_precision(C, S)
    rec = rmt.clean_covariance(lam, 0.25, inverse=True, precision="reciprocal").eigenvalues
    zeta = rmt.clean_covariance(lam, 0.25, inverse=True, precision="zeta").eigenvalues
    assert _mse(zeta, orc) < _mse(rec, orc)
    assert not np.allclose(zeta, rec, rtol=1e-3)


@pytest.mark.parametrize("precision", ["reciprocal", "zeta"])
def test_inverse_matrix_estimates_the_precision(precision):
    N, T = 120, 360
    C, S = _two_level(N, T, seed=3)
    P = np.linalg.inv(C)
    r = rmt.clean_covariance(S, N / T, inverse=True, precision=precision)
    assert r.inverse is True and r.preserve_trace_applied is (precision == "reciprocal")
    assert np.linalg.norm(r.matrix - P) < 0.5 * np.linalg.norm(np.linalg.inv(S) - P)
    assert np.allclose(r.matrix, r.matrix.T)
    assert np.linalg.eigvalsh(r.matrix).min() > 0


@pytest.mark.parametrize("precision", ["reciprocal", "zeta"])
def test_inverse_is_nearly_unbiased_for_white_noise(precision):
    N, T = 400, 1600
    X = np.random.default_rng(4).standard_normal((N, T))
    lam = np.linalg.eigvalsh(X @ X.T / T)
    z = rmt.clean_covariance(lam, N / T, inverse=True, precision=precision).eigenvalues
    assert abs(np.mean(z) - 1.0) < 0.05
    assert np.std(z) < 0.2 * np.std(1.0 / lam)


@pytest.mark.parametrize("precision", ["reciprocal", "zeta"])
def test_inverse_dimensional_scale_law_matrix(precision):
    """Ξ_inv(10·C) = Ξ_inv(C)/10 (unit [C]⁻¹)."""
    N, T = 80, 200
    _, S = _two_level(N, T, seed=5)
    a = rmt.clean_covariance(S, N / T, inverse=True, precision=precision).matrix
    b = rmt.clean_covariance(10.0 * S, N / T, inverse=True, precision=precision).matrix
    assert np.allclose(b, a / 10.0, rtol=1e-10, atol=1e-12 * np.abs(a).max())


@pytest.mark.parametrize("precision", ["reciprocal", "zeta"])
@pytest.mark.parametrize("alpha", [1e-6, 0.37, 10.0, 4e5])
def test_inverse_scale_law_eigenvalues(alpha, precision):
    N, T = 60, 150
    _, S = _two_level(N, T, seed=6)
    lam = np.linalg.eigvalsh(S)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = rmt.clean_covariance(lam, N / T, inverse=True, precision=precision).eigenvalues
        za = rmt.clean_covariance(alpha * lam, N / T, inverse=True, precision=precision).eigenvalues
        assert np.allclose(za * alpha, z, rtol=1e-12)
        # explicit eta scales with C
        z1 = rmt.clean_covariance(lam, N / T, inverse=True, eta=0.05, precision=precision).eigenvalues
        z2 = rmt.clean_covariance(alpha * lam, N / T, inverse=True, eta=0.05 * alpha,
                                  precision=precision).eigenvalues
        assert np.allclose(z2 * alpha, z1, rtol=1e-12)


def test_inverse_positive_near_the_hard_edge():
    N, T = 300, 320
    _, S = _two_level(N, T, seed=7)
    lam = np.linalg.eigvalsh(S)
    z = rmt.clean_covariance(lam, N / T, inverse=True, precision="zeta").eigenvalues
    assert (z > 0).all() and z.min() >= 1.0 / lam.max() * (1 - 1e-12)
    r = rmt.clean_covariance(lam, N / T, inverse=True).eigenvalues
    assert (r > 0).all() and r.max() <= 1.0 / lam.min() * (1 + 1e-12)


def test_clean_covariance_guards():
    lam = np.linspace(0.5, 2.0, 40)
    with pytest.raises(E.ModeNotSupported):
        rmt.clean_covariance(lam, mode="additive", inverse=True, noise_sigma=0.1)
    with pytest.raises(E.DomainError):
        rmt.clean_covariance(lam, 1.0, inverse=True)
    with pytest.raises(E.InvalidArgument):
        rmt.clean_covariance(lam, 0.5, inverse=True, preserve_trace=True, precision="zeta")
    with pytest.raises(E.InvalidArgument):
        rmt.clean_covariance(lam, 0.5, inverse=True, precision="cholesky")
    with pytest.raises(E.DomainError):
        rmt.clean_covariance(lam, 1.0, inverse=True, precision="zeta")
    with pytest.raises(E.DomainError):
        rmt.clean_covariance(np.r_[lam, -1.0], 0.5, inverse=True, precision="zeta")
    with pytest.raises(E.InvalidArgument):
        rmt.clean_covariance(lam)
    with pytest.raises(E.InvalidArgument):
        rmt.clean_covariance(lam, -0.5)
    with pytest.raises(E.InvalidArgument):
        rmt.clean_covariance(lam, 0.5, mode="robust")
    with pytest.raises(E.InvalidArgument):
        rmt.clean_covariance(lam, mode="additive")
    with pytest.raises(E.NonFiniteInput):
        rmt.clean_covariance(np.r_[lam, np.nan], 0.5)
    with pytest.raises(E.DomainError):
        rmt.clean_covariance(np.r_[lam, -1.0], 0.5, inverse=True)
    with pytest.raises(E.ShapeError):
        rmt.clean_covariance(np.triu(np.ones((5, 5))), 0.5)


# ----------------------------------------------------------------------------- direct estimate
def test_direct_scale_and_rotation_laws():
    N, T = 60, 150
    C, S = _two_level(N, T, seed=8)
    q = N / T
    a = rmt.clean_covariance(S, q).matrix
    assert np.allclose(rmt.clean_covariance(3.0 * S, q).matrix, 3.0 * a, rtol=1e-10, atol=1e-12)
    Q = np.linalg.qr(np.random.default_rng(9).standard_normal((N, N)))[0]
    b = rmt.clean_covariance(Q @ S @ Q.T, q).matrix
    assert np.allclose(b, Q @ a @ Q.T, atol=1e-9 * np.abs(a).max())


def test_direct_preserve_trace_auto():
    N, T = 80, 160
    _, S = _two_level(N, T, seed=10)
    lam = np.linalg.eigvalsh(S)
    r = rmt.clean_covariance(lam, N / T)
    assert r.preserve_trace_applied is True and r.inverse is False
    assert r.eigenvalues.sum() == pytest.approx(lam.sum(), rel=1e-12)
    r2 = rmt.clean_covariance(lam, N / T, preserve_trace=False)
    assert r2.preserve_trace_applied is False


@pytest.mark.filterwarnings("ignore:.*is deprecated since resona 6.0.0:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:rie_clean. N = .*asymptotic:RuntimeWarning")
def test_lens_law_with_rie_clean():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from resona import free as F
    lam = np.sort(np.random.default_rng(12).chisquare(5, 60) / 5)
    assert np.array_equal(F.rie_clean(lam, 0.4), rmt.clean_covariance(lam, 0.4, preserve_trace=True).eigenvalues)
    assert np.array_equal(F.rie_clean(lam, 0.4, loo=False, preserve_trace=False),
                          rmt.clean_covariance(lam, 0.4, loo=False, preserve_trace=False).eigenvalues)
    assert np.array_equal(F.rie_clean_additive(lam, 0.3),
                          rmt.clean_covariance(lam, mode="additive", noise_sigma=0.3).eigenvalues)


def test_batched_eigenvalues_and_matrices():
    rng = np.random.default_rng(13)
    lam = np.sort(rng.chisquare(4, (3, 50)) / 4, axis=-1)
    r = rmt.clean_covariance(lam, 0.5)
    assert r.eigenvalues.shape == (3, 50) and r.matrix is None
    for i in range(3):
        assert np.allclose(r.eigenvalues[i], rmt.clean_covariance(lam[i], 0.5).eigenvalues, rtol=1e-14, atol=1e-14)
    S = np.stack([_two_level(30, 90, seed=s)[1] for s in range(4)]).reshape(2, 2, 30, 30)
    r = rmt.clean_covariance(S, 1 / 3, inverse=True)
    assert r.matrix.shape == (2, 2, 30, 30) and r.eigenvalues.shape == (2, 2, 30)
    one = rmt.clean_covariance(S[1, 0], 1 / 3, inverse=True)
    assert np.allclose(r.matrix[1, 0], one.matrix, rtol=1e-12, atol=1e-14)


# ----------------------------------------------------------------------------- Marchenko–Pastur
def _spiked(m=300, n=100, seed=14):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((m, n))
    X += 3.0 * np.outer(rng.standard_normal(m), rng.standard_normal(n)) / np.sqrt(n) * np.sqrt(m / 10)
    return X


def test_marchenko_pastur_exposes_both_edges():
    X = _spiked()
    d = rmt.marchenko_pastur(X)
    assert isinstance(d, MPDecomposition)
    m, n = X.shape
    assert d.bulk_edge_singular == pytest.approx(np.sqrt(d.bulk_edge * max(m, n)), rel=1e-14)
    assert int(np.sum(d.singular_values > d.bulk_edge_singular)) == d.spike_count
    assert d.spike_count >= 1 and d.noise_sigma == pytest.approx(1.0, rel=0.1)
    assert d.noise_variance == pytest.approx(d.noise_sigma ** 2, rel=1e-12)


def test_marchenko_pastur_scale_law_and_shape_guard():
    X = _spiked()
    a, b = rmt.marchenko_pastur(X), rmt.marchenko_pastur(5.0 * X)
    assert b.bulk_edge == pytest.approx(25.0 * a.bulk_edge, rel=1e-10)
    assert b.bulk_edge_singular == pytest.approx(5.0 * a.bulk_edge_singular, rel=1e-10)
    with pytest.raises(E.ShapeError):
        rmt.marchenko_pastur(np.ones(5))


def test_spikes_model_agrees_with_marchenko_pastur():
    X = _spiked()
    s, d = rmt.spikes(X), rmt.marchenko_pastur(X)
    assert s.spikes == d.spike_count and s.rank == s.gd_rank and s.backend == "numpy"
    assert s.noise_sigma == pytest.approx(d.noise_sigma)


def test_shrink_singular_denoises_and_keeps_batch_shape():
    rng = np.random.default_rng(15)
    U = np.linalg.qr(rng.standard_normal((80, 3)))[0]
    V = np.linalg.qr(rng.standard_normal((60, 3)))[0]
    S = 20 * U @ np.diag([3.0, 2.0, 1.5]) @ V.T
    X = S + rng.standard_normal((80, 60))
    for method in ("optshrink", "gavish_donoho", "hard", "soft"):
        Y = rmt.shrink_singular(X, method=method)
        assert np.linalg.norm(Y - S) < np.linalg.norm(X - S)
    B = np.stack([X, X + 0.1])
    assert rmt.shrink_singular(B).shape == B.shape
    with pytest.raises(E.InvalidArgument):
        rmt.shrink_singular(X, method="median")


# ----------------------------------------------------------------------------- ensembles
def _mean_r(beta, n=400, reps=6):
    return np.mean([rmt.level_spacing_ratio(rmt.dyson_ensemble(beta, n, seed=s)) for s in range(reps)])


def test_dyson_goe_spacing_ratio():
    assert _mean_r(1) == pytest.approx(0.53, abs=0.015)


@pytest.mark.parametrize("beta, r_ref", [(2, 0.603), (4, 0.676), (1.0001, 0.536), (2.5, 0.62)])
def test_dyson_spacing_ratio_tracks_beta(beta, r_ref):
    assert _mean_r(beta) == pytest.approx(r_ref, abs=0.02)


def test_dyson_tridiagonal_interpolates_poisson_to_goe():
    r_small, r_half = _mean_r(0.05), _mean_r(0.5)
    assert 0.386 - 0.02 < r_small < r_half < 0.53


@pytest.mark.parametrize("beta", [1, 2, 4, 0.7, 3.3])
def test_dyson_semicircle_normalisation(beta):
    lam = rmt.dyson_ensemble(beta, 500, seed=1)
    assert lam.shape == (500,) and np.all(np.diff(lam) >= 0)
    assert np.mean(lam ** 2) == pytest.approx(1.0, abs=0.06)
    assert -2.25 < lam[0] and lam[-1] < 2.25


def test_dyson_seed_and_small_n():
    assert np.array_equal(rmt.dyson_ensemble(2.7, 30, seed=4), rmt.dyson_ensemble(2.7, 30, seed=4))
    assert not np.array_equal(rmt.dyson_ensemble(2.7, 30, seed=4), rmt.dyson_ensemble(2.7, 30, seed=5))
    assert rmt.dyson_ensemble(1, 1).shape == (1,) and rmt.dyson_ensemble(0.3, 1).shape == (1,)


@pytest.mark.parametrize("beta, n, code", [
    (0.0, 10, E.DomainError), (-1.0, 10, E.DomainError), (float("nan"), 10, E.InvalidArgument),
    ("goe", 10, E.InvalidArgument), (1.0, 0, E.InvalidArgument), (1.0, 2.5, E.InvalidArgument)])
def test_dyson_errors(beta, n, code):
    with pytest.raises(code):
        rmt.dyson_ensemble(beta, n)


def test_beta_levels_is_the_moment_closure_not_the_ensemble():
    lv = rmt.beta_levels(-1.0, 1.0, 0.0, 1.0 / 3.0, 200)
    assert lv.shape == (200,) and lv.min() >= -1.0 and lv.max() <= 1.0
    assert np.mean(lv) == pytest.approx(0.0, abs=1e-3)
    with pytest.raises(E.DomainError):
        rmt.beta_levels(-1.0, 1.0, 2.0, 5.0, 50)


def test_classify_ensemble_poisson_vs_goe():
    rng = np.random.default_rng(16)
    poisson = np.cumsum(rng.exponential(size=800))
    goe = rmt.dyson_ensemble(1, 800, seed=2)
    assert rmt.classify_ensemble(poisson)[0] == "Poisson"
    assert rmt.classify_ensemble(goe)[0] in ("GOE", "GUE")
    assert rmt.level_spacing_ratio(poisson) == pytest.approx(0.386, abs=0.03)


def test_level_spacing_ratio_scale_invariance():
    lam = rmt.dyson_ensemble(2, 200, seed=3)
    assert rmt.level_spacing_ratio(1e-13 * lam) == pytest.approx(rmt.level_spacing_ratio(lam), rel=1e-12)


def test_relocated_raise_sites_carry_codes():
    with pytest.raises(E.ShapeError):
        rmt.spikes(np.ones(4))
    with pytest.raises(E.NonFiniteInput):
        rmt.spikes(np.array([[1.0, np.inf], [0.0, 1.0]]))
    with pytest.raises(E.InvalidArgument):
        rmt.weyl_exponent(np.arange(5.0))
    with pytest.raises(E.ShapeError):
        rmt.marchenko_pastur(np.ones((2, 3, 4)))


# ----------------------------------------------------------------------------- SAVE
def test_conditional_covariance_spikes_finds_a_variance_direction():
    """y = x₀² has no first-moment signal; SAVE recovers e₀."""
    rng = np.random.default_rng(17)
    n, d = 2000, 8
    X = rng.standard_normal((n, d))
    y = X[:, 0] ** 2 + 0.1 * rng.standard_normal(n)
    r = rmt.conditional_covariance_spikes(X, y, n_slices=8)
    assert r.spikes >= 1 and r.rank == r.spikes
    assert abs(r.directions[0, 0]) > 0.95
    assert r.eigenvalues[0] > r.threshold
    assert np.all(np.diff(r.eigenvalues) <= 1e-12)


def test_conditional_covariance_spikes_null_and_product():
    rng = np.random.default_rng(18)
    n, d = 1500, 6
    X = rng.standard_normal((n, d))
    null = rmt.conditional_covariance_spikes(X, rng.standard_normal(n), n_slices=6)
    assert null.spikes == 0
    yprod = np.sign(X[:, 1] * X[:, 2])          # categorical, two slices
    r = rmt.conditional_covariance_spikes(X, yprod)
    assert r.n_slices == 2 and r.spikes >= 2
    top = np.abs(r.directions[:, :2])
    assert np.all(top[[1, 2]].sum(axis=0) > 0.9)


def test_conditional_covariance_spikes_errors():
    X = np.random.default_rng(19).standard_normal((50, 4))
    with pytest.raises(E.ShapeError):
        rmt.conditional_covariance_spikes(X, np.ones(49))
    with pytest.raises(E.DomainError):
        rmt.conditional_covariance_spikes(X[:4], np.arange(4.0))
    with pytest.raises(E.DomainError):
        rmt.conditional_covariance_spikes(X, np.ones(50))
    with pytest.raises(E.InvalidArgument):
        rmt.conditional_covariance_spikes(X, np.arange(50.0), n_slices=1)
    with pytest.raises(E.NonFiniteInput):
        rmt.conditional_covariance_spikes(np.r_[X[:-1], [[np.nan] * 4]], np.arange(50.0))
