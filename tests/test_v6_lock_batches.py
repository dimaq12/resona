"""Batched (..., m, n) inputs where the locked contract promises them: every batch member equals the
unbatched call, for several leading axes at once."""
from __future__ import annotations

import numpy as np
import pytest

from resona import algebra, rmt

BATCH = (2, 3)


def _members(shape):
    return list(np.ndindex(*shape))


@pytest.mark.parametrize("m, n", [(7, 4), (4, 7), (5, 5)])
@pytest.mark.parametrize("denoise, solver", [(False, "auto"), ("gavish_donoho", "svd"), ("optshrink", "svd"),
                                             ("optshrink", "randomized"), ("bulk_filter", "polynomial")])
@pytest.mark.parametrize("cplx", [False, True])
def test_polar_batch_members_equal_single_calls(m, n, denoise, solver, cplx):
    rng = np.random.default_rng(m * 10 + n)
    X = rng.standard_normal(BATCH + (m, n)) + (1j * rng.standard_normal(BATCH + (m, n)) if cplx else 0)
    kw = dict(denoise=denoise, solver=solver)
    if solver == "randomized":
        kw["rank"] = 3
    r = algebra.polar(X, **kw)
    assert r.factor.shape == BATCH + (m, n) and r.P.shape == BATCH + (n, n)
    assert np.asarray(r.rank).shape == BATCH and np.asarray(r.retained_energy).shape == BATCH
    assert r.certificate.accept
    for idx in _members(BATCH):
        one = algebra.polar(X[idx], **kw)
        assert np.allclose(r.factor[idx], one.factor, rtol=1e-10, atol=1e-12)
        assert np.allclose(r.P[idx], one.P, rtol=1e-10, atol=1e-12)
        assert int(np.asarray(r.rank)[idx]) == int(one.rank)


def test_polar_batch_rejects_one_bad_member_as_a_whole():
    X = np.ones(BATCH + (4, 3))
    X[1, 2, 0, 0] = np.nan
    from resona._core.errors import NonFiniteInput
    with pytest.raises(NonFiniteInput):
        algebra.polar(X)


def test_joint_diag_batch_members_equal_single_calls():
    rng = np.random.default_rng(1)
    stacks = np.empty(BATCH + (3, 5, 5))
    for idx in _members(BATCH):
        Q = np.linalg.qr(rng.standard_normal((5, 5)))[0]
        stacks[idx] = np.stack([(Q * d) @ Q.T for d in rng.standard_normal((3, 5))])
    r = algebra.joint_diag(stacks)
    assert r.basis.shape == BATCH + (5, 5) and r.diagonals.shape == BATCH + (3, 5)
    assert np.asarray(r.off_F).shape == BATCH and np.asarray(r.converged).shape == BATCH
    assert r.certificate.accept and np.all(r.converged)
    for idx in _members(BATCH):
        one = algebra.joint_diag(stacks[idx])
        assert np.allclose(r.basis[idx], one.basis) and np.allclose(r.diagonals[idx], one.diagonals)
        assert float(np.asarray(r.off_F)[idx]) == pytest.approx(one.off_F, abs=1e-12)


@pytest.mark.parametrize("method", ["optshrink", "gavish_donoho", "hard", "soft"])
def test_shrink_singular_batch_members_equal_single_calls(method):
    rng = np.random.default_rng(2)
    S = rng.standard_normal(BATCH + (30, 3)) @ rng.standard_normal(BATCH + (3, 20)) * 2.0
    X = S + 0.3 * rng.standard_normal(BATCH + (30, 20))
    out = rmt.shrink_singular(X, method=method)
    assert out.shape == X.shape
    for idx in _members(BATCH):
        assert np.allclose(out[idx], rmt.shrink_singular(X[idx], method=method), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("inverse, precision", [(False, "reciprocal"), (True, "reciprocal"), (True, "zeta")])
def test_clean_covariance_batch_of_matrices_and_of_spectra(inverse, precision):
    rng = np.random.default_rng(3)
    N, T = 30, 90
    Z = rng.standard_normal(BATCH + (N, T))
    C = Z @ np.swapaxes(Z, -1, -2) / T
    r = rmt.clean_covariance(C, N / T, inverse=inverse, precision=precision)
    assert r.matrix.shape == BATCH + (N, N) and r.eigenvalues.shape == BATCH + (N,)
    lam = np.linalg.eigvalsh(C)
    rl = rmt.clean_covariance(lam, N / T, inverse=inverse, precision=precision)
    assert rl.matrix is None and rl.eigenvalues.shape == BATCH + (N,)
    for idx in _members(BATCH):
        one = rmt.clean_covariance(C[idx], N / T, inverse=inverse, precision=precision)
        assert np.allclose(r.matrix[idx], one.matrix, rtol=1e-12, atol=1e-14)
        assert np.allclose(np.sort(rl.eigenvalues[idx]), np.sort(one.eigenvalues), rtol=1e-12)


def test_polar_torch_batch_stays_on_its_device():
    torch = pytest.importorskip("torch")
    X = torch.randn(2, 3, 6, 4, dtype=torch.float64)
    r = algebra.polar(X)
    assert isinstance(r.factor, torch.Tensor) and r.factor.device == X.device and r.factor.shape == X.shape
    ref = algebra.polar(X.numpy())
    assert np.allclose(r.factor.cpu().numpy(), ref.factor, atol=1e-12)
