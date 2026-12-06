"""cost.mp_shrink: singular-value shrinkage of X = S + σZ.

Ground truth: the planted low-rank S (Frobenius error of each mode against raw X
and against the oracle shrinker that knows S), batch = per-matrix loop, dtype
preservation, the known-σ path, centring, and the degenerate inputs."""
import numpy as np
import pytest

from resona import cost


def _planted(m, n, scales, sigma=1.0, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    d, D = min(m, n), max(m, n)
    r = len(scales)
    U = np.linalg.qr(rng.standard_normal((m, r)))[0]
    V = np.linalg.qr(rng.standard_normal((n, r)))[0]
    S = (U * (sigma * np.sqrt(D) * (d / D) ** 0.25 * np.asarray(scales))) @ V.T
    return S.astype(dtype), (S + sigma * rng.standard_normal((m, n))).astype(dtype)


def _err(Y, S):
    return float(np.linalg.norm(Y - S) / np.linalg.norm(S))


def _oracle(X, S):
    """The best estimate Σ w_i u_i v_iᵀ on X's singular vectors: w_i = u_iᵀ S v_i."""
    U, _, Vt = np.linalg.svd(X, full_matrices=False)
    w = np.einsum("mi,mn,in->i", U, S, Vt)
    return (U * w) @ Vt


MODES = ["optshrink", "gavish_donoho", "hard", "soft"]


@pytest.mark.parametrize("m,n", [(400, 200), (200, 400), (300, 300)])
def test_every_mode_beats_raw_and_continuous_modes_reach_oracle(m, n):
    S, X = _planted(m, n, np.linspace(1.5, 5, 10), seed=1)
    raw, orc = _err(X, S), _err(_oracle(X, S), S)
    errs = {mode: _err(cost.mp_shrink(X, mode), S) for mode in MODES}
    print(f"\n  {m}x{n} rank 10: raw {raw:.3f}  oracle {orc:.3f}  "
          + "  ".join(f"{k} {v:.3f}" for k, v in errs.items()))
    assert all(e < 0.5 * raw for e in errs.values())
    assert errs["optshrink"] < 1.03 * orc and errs["gavish_donoho"] < 1.03 * orc
    assert errs["optshrink"] <= errs["hard"] and errs["gavish_donoho"] <= errs["hard"]


def test_hard_mode_is_truncation_at_gd_rank():
    S, X = _planted(400, 150, np.linspace(2, 3, 10), seed=2)
    r = cost.mp_spikes(X).gd_rank
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    np.testing.assert_allclose(cost.mp_shrink(X, "hard"), (U[:, :r] * s[:r]) @ Vt[:r], atol=1e-10)


def test_soft_mode_subtracts_the_mp_edge():
    _, X = _planted(300, 120, np.linspace(2, 4, 6), seed=3)
    sp = cost.mp_spikes(X)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    ref = (U * np.maximum(s - np.sqrt(sp.edge * 300), 0.0)) @ Vt
    np.testing.assert_allclose(cost.mp_shrink(X, "soft"), ref, atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_known_sigma_path(mode):
    S, X = _planted(400, 200, np.linspace(1.5, 5, 10), sigma=0.3, seed=4)
    est, known = cost.mp_shrink(X, mode), cost.mp_shrink(X, mode, sigma=0.3)
    assert _err(known, S) < 0.5 * _err(X, S)
    assert abs(_err(known, S) - _err(est, S)) < 0.03
    assert np.linalg.norm(cost.mp_shrink(X, mode, sigma=1e3)) == 0.0   # all below the edge


@pytest.mark.parametrize("mode", MODES)
def test_batch_equals_per_matrix_loop(mode):
    Xs = np.stack([np.stack([_planted(120, 60, np.linspace(2, 4, 3), seed=10 * i + j)[1]
                             for j in range(2)]) for i in range(3)])         # (3, 2, 120, 60)
    out = cost.mp_shrink(Xs, mode)
    assert out.shape == Xs.shape
    for i in range(3):
        for j in range(2):
            np.testing.assert_allclose(out[i, j], cost.mp_shrink(Xs[i, j], mode), atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_dtype_and_shape_preserved(mode, dtype):
    S, X = _planted(200, 100, np.linspace(2, 4, 5), seed=5, dtype=np.float64)
    if np.issubdtype(dtype, np.complexfloating):
        X = X + 1j * np.random.default_rng(0).standard_normal(X.shape)
        S = S.astype(dtype)
    X = X.astype(dtype)
    out = cost.mp_shrink(X, mode)
    assert out.dtype == X.dtype and out.shape == X.shape
    assert _err(out, S) < 0.5 * _err(X, S)


def test_float32_matches_float64():
    _, X = _planted(200, 100, np.linspace(2, 4, 5), seed=6)
    a, b = cost.mp_shrink(X), cost.mp_shrink(X.astype(np.float32))
    assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-4


def test_center_removes_and_restores_column_means():
    S, X = _planted(400, 150, np.linspace(2, 4, 5), seed=7)
    mu = 3.0 + np.arange(150) / 50.0
    out = cost.mp_shrink(X + mu, center=True)
    np.testing.assert_allclose(out.mean(axis=0), (X + mu).mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(out - (X + mu).mean(axis=0),
                               cost.mp_shrink(X - X.mean(axis=0)), atol=1e-10)
    assert _err(out, S + mu) < _err(cost.mp_shrink(X + mu), S + mu)


def test_transpose_and_scale_equivariant():
    _, X = _planted(300, 140, np.linspace(2, 4, 5), seed=8)
    for mode in MODES:
        Y = cost.mp_shrink(X, mode)
        np.testing.assert_allclose(cost.mp_shrink(X.T, mode), Y.T, atol=1e-9)
        np.testing.assert_allclose(cost.mp_shrink(5.0 * X, mode), 5.0 * Y, atol=1e-8)


@pytest.mark.parametrize("mode", MODES)
def test_noiseless_low_rank_is_returned_exactly(mode):
    rng = np.random.default_rng(9)
    A = rng.standard_normal((80, 3)) @ rng.standard_normal((3, 50))
    np.testing.assert_allclose(cost.mp_shrink(A, mode), A, atol=1e-10)
    np.testing.assert_allclose(cost.mp_shrink(A, mode, sigma=0.0), A, atol=1e-10)
    assert np.all(cost.mp_shrink(np.zeros((20, 10)), mode) == 0.0)


@pytest.mark.parametrize("shape", [(1, 40), (40, 1), (1, 1)])
def test_degenerate_shapes(shape):
    # one singular value carries no bulk: sigma must be given explicitly
    X = np.random.default_rng(10).standard_normal(shape)
    for mode in MODES:
        with pytest.raises(ValueError, match="needs min"):
            cost.mp_shrink(X, mode)
        out = cost.mp_shrink(X, mode, sigma=0.5)
        assert out.shape == shape and np.all(np.isfinite(out))


def test_integer_input_is_promoted():
    X = np.arange(60).reshape(10, 6) % 7
    out = cost.mp_shrink(X)
    assert out.dtype == np.float64 and out.shape == X.shape


@pytest.mark.parametrize("kwargs,X", [
    ({"mode": "median"}, np.ones((5, 4))),
    ({}, np.ones(5)),
    ({}, np.zeros((0, 4))),
    ({}, np.zeros((3, 0, 4))),
    ({"sigma": -1.0}, np.ones((5, 4))),
    ({"sigma": float("nan")}, np.ones((5, 4))),
    ({"sigma": "abc"}, np.ones((5, 4))),
    ({}, np.array([[1.0, np.nan], [0.0, 1.0]])),
])
def test_rejects_invalid_input(kwargs, X):
    with pytest.raises(ValueError):
        cost.mp_shrink(X, **kwargs)


def test_exported():
    assert "mp_shrink" in cost.__all__


@pytest.mark.parametrize("backend", ["cupy", "torch_cuda"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_mp_shrink_on_device_matches_numpy(backend, dtype):
    from test_gpu_dispatch import _backend
    b = _backend(backend, dtype)
    _, X = _planted(300, 150, np.linspace(2, 4, 6), seed=11)
    Xb = np.stack([X, 0.5 * X]).astype(dtype)
    for mode in MODES:
        h = cost.mp_shrink(Xb, mode, center=True)
        d = cost.mp_shrink(b.asarray(Xb), mode, center=True)
        assert isinstance(d, b.array_type) and d.dtype == b.asarray(Xb).dtype
        tol = 1e-4 if dtype == np.float32 else 1e-10
        assert np.linalg.norm(b.host(d) - h) / np.linalg.norm(h) < tol


@pytest.mark.parametrize("mode", MODES)
def test_float32_giant_outlier_keeps_moderate_spikes(mode):
    """float32 with two 1e4×BBP outliers: every moderate spike used to be zeroed
    (error on the moderate part ≈ 1.04 vs 0.60 in float64)."""
    S, X = _planted(200, 150, np.r_[np.full(2, 1e4), np.full(8, 2.5)], seed=0)
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    norm_mod = np.linalg.norm(s[2:10])
    e64 = np.linalg.norm(cost.mp_shrink(X, mode) - S) / norm_mod
    e32 = np.linalg.norm(cost.mp_shrink(X.astype(np.float32), mode) - S) / norm_mod
    print(f"\n  {mode}: moderate-part error float64 {e64:.4f}  float32 {e32:.4f}")
    assert e64 < 0.9 and abs(e32 - e64) < 0.01
