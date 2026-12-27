"""resona 6.0 algebra subsystem: polar with eigen-witness certificate, joint_diag
certificate, dilation, Procrustes, subspace geometry, streaming SVD."""
import warnings

import numpy as np
import pytest

import resona
from resona import algebra
from resona._core import errors as E
from resona.algebra._api import _certify_joint_diag, _certify_polar, _hermitian_parts, _shiryaev_roberts
from resona.algebra._solve_v5 import joint_diag as jd_v5, polar as polar_v5


def _orth(n, rng, cplx=False):
    Z = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    Q, _ = np.linalg.qr(Z)
    return Q


def _graded(m, n, kappa, rng, scale=1.0, cplx=False):
    return scale * (_orth(m, rng, cplx)[:, :n] @ np.diag(np.logspace(0, -np.log10(kappa), n))
                    @ _orth(n, rng, cplx).conj().T)


def _spiked(rng, m=300, n=200, sv=(60, 50, 40, 30, 25)):
    U = _orth(m, rng)[:, :len(sv)]
    V = _orth(n, rng)[:, :len(sv)]
    return U @ np.diag(sv) @ V.T + rng.standard_normal((m, n)), U, V


# ───────────────────────────────────────────── polar: lens law (old ≡ new ∘ Δ_F)
@pytest.mark.parametrize("shape", [(40, 30), (30, 40), (25, 25), (3, 20, 12)])
@pytest.mark.parametrize("denoise", [False, True])
def test_polar_lens_law_bit_identical(shape, denoise):
    from resona._legacy._functor import call_translated
    rng = np.random.default_rng(11)
    X = rng.standard_normal(shape)
    new = algebra.polar(X, denoise="gavish_donoho" if denoise else False, rtol=1e-12).factor
    assert np.array_equal(new, polar_v5(X, denoise, 1e-12))
    assert np.array_equal(call_translated("solve.polar", X, denoise).factor, polar_v5(X, denoise))


def test_polar_lens_law_on_rank_deficient_input():
    rng = np.random.default_rng(12)
    X = rng.standard_normal((30, 4)) @ rng.standard_normal((4, 20))
    assert np.array_equal(algebra.polar(X, rtol=1e-12).factor, polar_v5(X, False, 1e-12))
    r = algebra.polar(X)
    assert r.rank == 4 and r.certificate.accept


# ───────────────────────────────────────────── polar: fields and certificate
def test_polar_fields_are_consistent():
    rng = np.random.default_rng(1)
    X = _graded(50, 30, 1e3, rng)
    r = algebra.polar(X)
    assert isinstance(r, algebra.PolarResult)
    assert r.factor.shape == (50, 30) and r.P.shape == (30, 30) and r.V.shape == (30, 30) and r.s.shape == (30,)
    assert np.linalg.norm(r.factor, 2) <= 1 + 1e-12
    assert np.allclose(r.V.T @ r.V, np.eye(30), atol=1e-12)
    assert np.all(r.s >= 0) and np.min(np.linalg.eigvalsh(r.P)) > -1e-12
    assert np.allclose(r.factor @ r.P, X, atol=1e-12)
    assert r.rank == 30 and r.retained_energy == pytest.approx(np.linalg.norm(r.factor) ** 2)
    assert r.spectral_scale == pytest.approx(np.sqrt(30))
    c = r.certificate
    assert c.accept and c.k == 30 and set(c.ratios) == {"psd", "orthogonality", "identity"}


def test_polar_certificate_accepts_correct_outputs_over_conditioning_and_scale():
    rng = np.random.default_rng(2)
    for i in range(16):
        m = int(rng.integers(5, 90))
        n = int(rng.integers(2, m + 1))
        X = _graded(m, n, 10 ** rng.uniform(0, 12), rng, scale=10 ** rng.uniform(-30, 30), cplx=(i % 3 == 0))
        if i % 2:
            X = X.conj().T
        for den in (False, "gavish_donoho"):
            assert algebra.polar(X, denoise=den).certificate.accept, (i, den)


def test_polar_planted_sign_flip_is_rejected():
    rng = np.random.default_rng(3)
    X = _graded(120, 80, 1e6, rng)
    r = algebra.polar(X)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    for j in (0, 40, 79):
        Qf = r.factor - 2.0 * np.outer(U[:, j], Vt[j])          # orthogonal, X = Qf P' with P' indefinite
        assert not _certify_polar(X, Qf, r.V, r.s, r.weights).accept       # the true witness: identity fails
        P = Qf.T @ X
        ev, Vw = np.linalg.eigh(0.5 * (P + P.T))
        honest = _certify_polar(X, Qf, Vw, ev)
        assert not honest.accept and honest.ratios["psd"] > 1.0             # honest witness: s < −τ
        forged = _certify_polar(X, Qf, Vw, np.abs(ev))
        assert not forged.accept and forged.ratios["identity"] > 1.0        # forged |s|: identity fails


def test_polar_planted_rank_one_corruption_is_rejected():
    rng = np.random.default_rng(4)
    X = _graded(90, 60, 1e4, rng)
    r = algebra.polar(X)
    u = rng.standard_normal(90); u /= np.linalg.norm(u)
    v = rng.standard_normal(60); v /= np.linalg.norm(v)
    assert not _certify_polar(X, r.factor + 1e-8 * np.outer(u, v), r.V, r.s, r.weights).accept


@pytest.mark.parametrize("m, n, cplx, seed", [(7, 4, True, 74), (4, 7, False, 47), (5, 5, False, 55)])
def test_polar_truncated_gavish_donoho_certificate_scale(m, n, cplx, seed):
    """A truncated Gavish–Donoho factor comes from the 5.x kernel with its own
    weights; the certificate allows the conditioning of those weights and the
    scale |X| of the data, and nothing more: a few-ulp weight difference (what a
    different BLAS returns) passes with room, a 1e-9 weight error, a rank-one
    1e-8 corruption and a sign flip of the kept mode do not."""
    from resona.algebra._api import _gd_weight_condition
    rng = np.random.default_rng(seed)
    Xs = rng.standard_normal((2, 3, m, n)) + (1j * rng.standard_normal((2, 3, m, n)) if cplx else 0)
    seen = 0
    for idx in np.ndindex(2, 3):
        X = Xs[idx]
        r = algebra.polar(X, denoise="gavish_donoho")
        if int(r.rank) == 0:
            continue
        seen += 1
        assert r.certificate.accept and r.certificate.ratios["identity"] < 0.25
        U, sig, Vh = np.linalg.svd(X, full_matrices=False)
        kappa = _gd_weight_condition(sig[None, :], m, n)[0]
        mode = np.outer(U[:, 0], Vh[0])
        w1 = float(np.asarray(r.weights)[0])

        def cert(F):
            return _certify_polar(X, F, r.V, r.s, r.weights, weight_condition=kappa)
        assert cert(r.factor + 64 * np.finfo(float).eps * w1 * mode).accept
        assert not cert(r.factor + 1e-9 * w1 * mode).accept
        assert not cert(r.factor - 2.0 * w1 * mode).accept
        u = rng.standard_normal(m) + (1j * rng.standard_normal(m) if cplx else 0)
        v = rng.standard_normal(n)
        assert not cert(r.factor + 1e-8 * np.outer(u / np.linalg.norm(u), v / np.linalg.norm(v))).accept
    assert seen >= 2


def test_polar_equivariance_laws():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((20, 12)) + 1j * rng.standard_normal((20, 12))
    U = algebra.polar(X).factor
    W, Vq = _orth(20, rng, True), _orth(12, rng, True)
    assert np.allclose(algebra.polar(3.7 * X).factor, U, atol=1e-12)
    assert np.allclose(algebra.polar(-X).factor, -U, atol=1e-12)
    assert np.allclose(algebra.polar(W @ X @ Vq.conj().T).factor, W @ U @ Vq.conj().T, atol=1e-11)
    assert np.allclose(algebra.polar(X.conj().T).factor, U.conj().T, atol=1e-12)
    assert np.allclose(algebra.polar(X.conj()).factor, U.conj(), atol=1e-12)


def test_polar_batched_equals_per_slice():
    rng = np.random.default_rng(6)
    Xb = rng.standard_normal((2, 3, 15, 9))
    r = algebra.polar(Xb, denoise="optshrink")
    assert r.factor.shape == (2, 3, 15, 9) and r.rank.shape == (2, 3) and r.V.shape == (2, 3, 9, 9)
    for i in range(2):
        for j in range(3):
            one = algebra.polar(Xb[i, j], denoise="optshrink")
            assert np.allclose(r.factor[i, j], one.factor, atol=1e-12) and r.rank[i, j] == one.rank
    # Randomized solver must also keep slice rank/factor independent of a zero neighbour (A01).
    X_rk1 = np.diag([100.0, 1.0, 1.0, 1.0, 1.0])
    one_rand = algebra.polar(X_rk1, denoise="optshrink", solver="randomized", rank=1)
    bat_rand = algebra.polar(np.stack([X_rk1, np.zeros_like(X_rk1)]), denoise="optshrink", solver="randomized", rank=1)
    assert int(bat_rand.rank[0]) == int(one_rand.rank) == 1 and int(bat_rand.rank[1]) == 0
    assert np.allclose(bat_rand.factor[0], one_rand.factor, rtol=1e-6, atol=1e-6)


def test_polar_float32_certificate_uses_the_working_precision():
    rng = np.random.default_rng(7)
    X = _graded(60, 40, 1e3, rng).astype(np.float32)
    r = algebra.polar(X)
    assert r.factor.dtype == np.float32 and r.certificate.accept


def test_polar_shrinkers_on_a_spiked_matrix():
    rng = np.random.default_rng(8)
    X, U, V = _spiked(rng)
    ref = U @ V.T
    out = {}
    for den, solver in [("gavish_donoho", "svd"), ("optshrink", "svd"), ("optshrink", "randomized"),
                        ("bulk_filter", "polynomial")]:
        r = algebra.polar(X, denoise=den, solver=solver)
        w = np.asarray(r.weights)
        assert 5 <= r.rank <= 6 and np.all(w[:4] > 0.3) and w[4] > 0 and r.certificate.accept, (den, solver)
        assert np.all((0 <= w) & (w <= 1)) and r.retained_energy == pytest.approx(np.sum(w ** 2))
        assert np.linalg.norm(r.factor, 2) <= 1 + 1e-10
        out[(den, solver)] = r
    # the subspace is recovered by every shrinker; bulk_filter gives the exact rank-5 partial isometry
    Ub, sb, Vbt = np.linalg.svd(X, full_matrices=False)
    rb = out[("bulk_filter", "polynomial")].rank
    assert np.allclose(out[("bulk_filter", "polynomial")].factor, Ub[:, :rb] @ Vbt[:rb], atol=1e-10)
    for r in out.values():
        cos = np.sum(r.factor * ref) / (np.linalg.norm(r.factor) * np.linalg.norm(ref))
        assert cos > 0.7
    a, b = out[("optshrink", "svd")].factor, out[("optshrink", "randomized")].factor
    assert np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)) > 0.95


def test_polar_randomized_rank_and_power_iterations():
    rng = np.random.default_rng(9)
    X, _, _ = _spiked(rng, m=200, n=150)
    r = algebra.polar(X, denoise="optshrink", solver="randomized", rank=8, power_iterations=2)
    assert r.V.shape == (150, 8) and 5 <= r.rank <= 6 and r.certificate.accept


def test_polar_errors():
    X = np.ones((4, 3))
    with pytest.raises(E.InvalidArgument, match="gavish_donoho"):
        algebra.polar(X, denoise=True)
    with pytest.raises(E.InvalidArgument):
        algebra.polar(X, solver="qr")
    with pytest.raises(E.InvalidArgument):
        algebra.polar(X, denoise="bulk_filter", solver="svd")
    with pytest.raises(E.InvalidArgument):
        algebra.polar(X, rank=2)                                # rank outside 'randomized'
    with pytest.raises(E.InvalidArgument):
        algebra.polar(X, power_iterations=3)
    with pytest.raises(E.InvalidArgument):
        algebra.polar(X, denoise="optshrink", rtol=1e-3)        # rtol outside its scope
    with pytest.raises(E.InvalidArgument):
        algebra.polar(X, rtol=-1.0)
    with pytest.raises(E.ShapeError):
        algebra.polar(np.ones(4))
    with pytest.raises(E.NonFiniteInput):
        algebra.polar(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(E.OperatorAccessError):
        algebra.polar(lambda v: v)


# ───────────────────────────────────────────── joint_diag
def _families(rng, n=40, K=4):
    Q = _orth(n, rng)
    comm = np.stack([Q @ np.diag(rng.uniform(-1, 1, n)) @ Q.T for _ in range(K)])
    nonc = comm + 0.05 * np.stack([(lambda Z: Z + Z.T)(rng.standard_normal((n, n))) / np.sqrt(n)
                                   for _ in range(K)])
    return comm, nonc


def _off(A, U, D):
    H = _hermitian_parts(A, False)
    M = U.T[None] @ H @ U[None]
    i = np.arange(U.shape[0])
    M[:, i, i] -= D
    return float(np.sqrt(np.sum(M ** 2))), H


def test_joint_diag_record_and_certificate_on_commuting_and_noncommuting_stacks():
    comm, nonc = _families(np.random.default_rng(20))
    for A, tiny in ((comm, True), (nonc, False)):
        r = algebra.joint_diag(A)
        U, D = r                                                 # unpacks as (basis, diagonals)
        assert U is r.basis and D is r.diagonals
        off, _ = _off(A, U, D)
        assert r.off_F == pytest.approx(off, rel=1e-10, abs=1e-14)
        assert (r.off_F < 1e-12) if tiny else (r.off_F > 0.1)
        assert r.converged is True and isinstance(r.stalled, bool)
        assert r.certificate.accept and set(r.certificate.ratios) == {"orthogonality", "stationarity", "residual"}


def test_joint_diag_lens_law_and_5x_path():
    from resona._legacy._functor import call_translated
    _, nonc = _families(np.random.default_rng(21))
    U5, D5 = jd_v5(nonc)
    r = algebra.joint_diag(nonc)
    assert np.array_equal(U5, r.basis) and np.array_equal(D5, r.diagonals)
    U6, D6 = call_translated("solve.joint_diag", nonc)
    assert np.array_equal(U6, U5) and np.array_equal(D6, D5)


def test_joint_diag_planted_givens_fault_is_rejected():
    rng = np.random.default_rng(22)
    for A in _families(rng):
        r = algebra.joint_diag(A)
        n = A.shape[1]
        for trial in range(8):
            p, q = rng.choice(n, 2, replace=False)
            G = np.eye(n)
            c, s = np.cos(1e-4), np.sin(1e-4)
            G[p, p] = G[q, q] = c
            G[p, q], G[q, p] = -s, s
            U2 = r.basis @ G                                     # still orthogonal
            D2 = np.stack([np.einsum("ij,ij->j", U2, Ak @ U2) for Ak in A])
            off, H = _off(A, U2, D2)
            cert = _certify_joint_diag(H, U2, D2, off, 1e-9, seed=trial)
            assert not cert.accept and cert.ratios["stationarity"] > 1.0


def test_joint_diag_unconverged_output_is_flagged_and_rejected():
    comm, _ = _families(np.random.default_rng(23))
    r = algebra.joint_diag(comm, max_iter=0)
    assert r.converged is False and not r.certificate.accept
    assert r.certificate.ratios["stationarity"] > 1.0


def test_joint_diag_residual_band_catches_a_wrong_diagonal_and_orthogonality_a_skewed_basis():
    rng = np.random.default_rng(24)
    comm, _ = _families(rng)
    r = algebra.joint_diag(comm)
    H = _hermitian_parts(comm, False)
    D3 = np.array(r.diagonals).copy()
    D3[0, 7] += 1e-6
    assert not _certify_joint_diag(H, r.basis, D3, r.off_F, 1e-9).accept
    U4 = r.basis + 1e-6 * np.outer(rng.standard_normal(40), rng.standard_normal(40)) / 40
    bad = _certify_joint_diag(H, U4, r.diagonals, r.off_F, 1e-9)
    assert not bad.accept and bad.ratios["orthogonality"] > 1.0


def test_joint_diag_unitary_family():
    rng = np.random.default_rng(25)
    Q = _orth(30, rng)
    A = np.stack([Q @ np.diag(rng.uniform(-1, 1, 30) + 1j * rng.uniform(-1, 1, 30)) @ Q.T for _ in range(3)])
    r = algebra.joint_diag(A, unitary=True)
    assert r.off_F < 1e-12 and r.converged and r.certificate.accept


def test_joint_diag_budget_exhaustion_is_a_field_not_a_warning():
    _, nonc = _families(np.random.default_rng(26))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = algebra.joint_diag(nonc, tol=0.0, max_iter=1)
    assert r.converged is False
    with pytest.warns(RuntimeWarning):
        jd_v5(nonc, tol=0.0, max_iter=1)                        # the 5.x path keeps its warning


def test_joint_diag_error_codes():
    with pytest.raises(E.ShapeError):
        algebra.joint_diag([])
    with pytest.raises(E.ShapeError):
        algebra.joint_diag(np.ones((2, 3, 4)))
    with pytest.raises(E.NonFiniteInput):
        algebra.joint_diag(np.full((1, 2, 2), np.nan))
    with pytest.raises(E.DomainError):
        algebra.joint_diag(np.ones((1, 2, 2)) * 1j)
    with pytest.raises(E.InvalidArgument):
        algebra.joint_diag(np.ones((1, 2, 2)), tol=-1.0)


def test_shiryaev_roberts_detects_a_stall_and_ignores_healthy_contraction():
    healthy = 0.5 ** np.arange(30)
    stall = np.r_[0.5 ** np.arange(12), 0.5 ** 11 * (1 + 0.01 * np.arange(1, 19))]
    assert _shiryaev_roberts(healthy) is None
    assert _shiryaev_roberts(stall) is not None
    assert _shiryaev_roberts(stall, floor=1.0) is None           # at the floor: converged, not stalled


# ───────────────────────────────────────────── dilation
def test_hermitian_dilation_dense_spectrum_is_plus_minus_sigma():
    rng = np.random.default_rng(30)
    X = rng.standard_normal((7, 4)) + 1j * rng.standard_normal((7, 4))
    H = algebra.hermitian_dilation(X)
    assert H.shape == (11, 11) and np.allclose(H, H.conj().T)
    s = np.linalg.svd(X, compute_uv=False)
    expect = np.sort(np.r_[s, -s, np.zeros(3)])
    assert np.allclose(np.linalg.eigvalsh(H), expect, atol=1e-12)
    Hb = algebra.hermitian_dilation(np.stack([X, 2 * X]))
    assert Hb.shape == (2, 11, 11) and np.allclose(Hb[1], 2 * H)


def test_hermitian_dilation_operator_object_feeds_probe():
    pytest.importorskip("scipy")
    from scipy.sparse.linalg import aslinearoperator
    rng = np.random.default_rng(31)
    X = rng.standard_normal((60, 40))
    D = algebra.hermitian_dilation(aslinearoperator(X))
    v = rng.standard_normal(100)
    assert np.allclose(D.matvec(v), algebra.hermitian_dilation(X) @ v)
    spec = resona.probe(D, krylov_dim=100, probes=2)
    smax = np.linalg.svd(X, compute_uv=False)[0]
    assert spec.nodes.max() == pytest.approx(smax, rel=1e-8) and spec.nodes.min() == pytest.approx(-smax, rel=1e-8)
    with pytest.raises(E.OperatorAccessError):
        algebra.hermitian_dilation(lambda v: v)


# ───────────────────────────────────────────── procrustes / subspaces / streaming
def test_procrustes_recovers_rotation_scale_and_is_equivariant():
    rng = np.random.default_rng(40)
    A = rng.standard_normal((30, 5))
    R0 = _orth(5, rng)
    r = algebra.procrustes(A, 2.5 * A @ R0, scaling=True)
    assert np.allclose(r.rotation, R0, atol=1e-12) and r.scale == pytest.approx(2.5) and r.residual < 1e-12
    B = rng.standard_normal((30, 5))
    R = algebra.procrustes(A, B).rotation
    Q = _orth(5, rng)
    assert np.allclose(algebra.procrustes(A @ Q, B).rotation, Q.T @ R, atol=1e-12)
    assert np.allclose(algebra.procrustes(A, B @ Q).rotation, R @ Q, atol=1e-12)
    rb = algebra.procrustes(np.stack([A, A]), np.stack([B, B]))
    assert rb.rotation.shape == (2, 5, 5) and np.allclose(rb.rotation[1], R)
    with pytest.raises(E.ShapeError):
        algebra.procrustes(A, B[:, :4])


def test_subspace_angles_match_scipy_and_resolve_tiny_angles():
    pytest.importorskip("scipy")
    from scipy.linalg import subspace_angles as sp_angles
    rng = np.random.default_rng(41)
    A, B = rng.standard_normal((20, 4)), rng.standard_normal((20, 6))
    assert np.allclose(algebra.subspace_angles(A, B), sp_angles(A, B), atol=1e-12)
    assert np.allclose(algebra.subspace_angles(A, B), algebra.subspace_angles(B, A))
    Q = _orth(20, rng)
    th = 1e-10
    Ar = Q[:, :2]
    Br = np.column_stack([Q[:, 0], np.cos(th) * Q[:, 1] + np.sin(th) * Q[:, 2]])
    ang = algebra.subspace_angles(Ar, Br @ np.array([[2.0, 1.0], [0.0, 3.0]]))
    assert ang[0] == pytest.approx(th, rel=1e-5) and ang[1] < 1e-14
    with pytest.raises(E.ShapeError):
        algebra.subspace_angles(A, rng.standard_normal((19, 2)))


def test_orthogonal_projector_properties():
    rng = np.random.default_rng(42)
    A = rng.standard_normal((12, 3)) @ rng.standard_normal((3, 5))   # rank 3
    P = algebra.orthogonal_projector(A)
    assert np.allclose(P @ P, P) and np.allclose(P, P.T) and np.trace(P) == pytest.approx(3)
    assert np.allclose(P @ A, A)
    P1 = algebra.orthogonal_projector(A, rank=1)
    assert np.trace(P1) == pytest.approx(1)
    Pb = algebra.orthogonal_projector(np.stack([A, rng.standard_normal((12, 5))]))
    assert Pb.shape == (2, 12, 12) and np.trace(Pb[1]) == pytest.approx(5)
    with pytest.raises(E.InvalidArgument):
        algebra.orthogonal_projector(A, rank=9)


def test_streaming_svd_exact_on_low_rank_and_bound_valid_when_truncated():
    rng = np.random.default_rng(43)
    X = rng.standard_normal((50, 6)) @ rng.standard_normal((6, 300))
    r = algebra.streaming_svd((X[:, i:i + 17] for i in range(0, 300, 17)), 6, oversample=2)
    s = np.linalg.svd(X, compute_uv=False)
    assert r.n_samples == 300 and np.allclose(r.singular_values, s[:6], rtol=1e-10)
    assert r.truncation_error_bound < 1e-9 * s[0]
    Y = rng.standard_normal((40, 200))
    t = algebra.streaming_svd([Y[:, i] for i in range(200)], 5, oversample=3)
    U = t.basis
    err = np.linalg.norm(Y - U @ (U.T @ Y))
    assert np.allclose(U.T @ U, np.eye(5), atol=1e-12) and err <= t.truncation_error_bound * (1 + 1e-12)
    with pytest.raises(E.ShapeError):
        algebra.streaming_svd([np.ones(3), np.ones(4)], 1)
    with pytest.raises(E.InvalidArgument):
        algebra.streaming_svd([np.ones(3)], 0)


def test_cross_similarity_is_the_order_matrix_with_mece_codes():
    from resona.algebra._order import order_matrix
    assert algebra.cross_similarity is order_matrix
    with pytest.raises(E.DomainError):
        algebra.cross_similarity([0, -1, 2])
