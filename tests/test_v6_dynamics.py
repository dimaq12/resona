"""resona.dynamics (6.0): koopman with shrinkage and certificate, exact Schur–Cohn, the relocated verbs."""
import dataclasses
import inspect
import warnings
from fractions import Fraction

import numpy as np
import pytest

import resona
from resona import dynamics
from resona._core import errors as E
from resona._core import freivalds_identity
from resona.dynamics._koopman import certify_koopman
from resona.dynamics._schur import SCHUR_EXACT_MAX_DIM, charpoly_exact, schur_cohn, schur_stable_exact


def _legacy(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import resona.lift as lift
        return getattr(lift, name)


def _planted(seed, radius=0.97, n=60, T=200, noise=0.0):
    """Real snapshots of a 4-mode linear system: multipliers 0.9e^{±0.3i}, radius·e^{±0.9i}."""
    rng = np.random.default_rng(seed)
    lam = np.r_[0.9 * np.exp(1j * 0.3), radius * np.exp(1j * 0.9)]
    ev = np.r_[lam, lam.conj()]
    B = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
    B = np.c_[B, B.conj()]
    z0 = np.r_[1 + 1j, 0.8 - 0.5j]
    z0 = np.r_[z0, z0.conj()]
    S = np.real(B @ (z0[:, None] * ev[:, None] ** np.arange(T)[None, :]))
    if noise:
        S = S + noise * np.abs(S).mean() * rng.standard_normal(S.shape)
    return S, ev


def _hausdorff(a, b):
    C = np.abs(np.asarray(a)[:, None] - np.asarray(b)[None, :])
    return max(C.min(0).max(), C.min(1).max())


def _sorted(z):
    z = np.asarray(z)
    return z[np.lexsort((np.round(z.imag, 8), np.round(z.real, 8)))]


# ----------------------------------------------------------------------------- koopman: record and signature
def test_koopman_signature_and_record_fields():
    assert str(inspect.signature(dynamics.koopman)).split(" ->")[0] == \
        "(snapshots, *, dt=1.0, affine=True, denoise=False, rank=None, rtol=1e-10)"
    names = {f.name for f in dataclasses.fields(dynamics.KoopmanResult)}
    assert {"multipliers", "rates", "basis", "M", "rank", "r_mp", "schur_stable", "spectral_radius", "dt",
            "certificate"} == names
    assert not any("eigenvalue" in n for n in names)
    S, _ = _planted(0)
    R = dynamics.koopman(S, affine=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        R.rank = 3
    assert R.basis.shape == (60, R.rank) and R.M.shape == (R.rank, R.rank)
    assert R.r_mp is None and R.stability_margin == pytest.approx(1 - R.spectral_radius)


def test_koopman_recovers_a_planted_linear_spectrum():
    S, ev = _planted(1)
    R = dynamics.koopman(S, affine=False)
    assert R.rank == 4
    assert _hausdorff(R.multipliers, ev) < 1e-10
    assert np.all(np.diff(np.abs(R.multipliers)) <= 1e-15)          # decreasing modulus
    assert R.spectral_radius == pytest.approx(0.97, abs=1e-10)
    assert R.certificate.accept


def test_koopman_rates_are_log_multipliers_over_dt():
    S, _ = _planted(2)
    a = dynamics.koopman(S, affine=False, dt=1.0)
    b = dynamics.koopman(S, affine=False, dt=0.1)
    np.testing.assert_array_equal(a.multipliers, b.multipliers)
    np.testing.assert_allclose(b.rates, np.log(b.multipliers) / 0.1)
    np.testing.assert_allclose(b.rates, 10 * a.rates)
    assert b.dt == 0.1


def test_koopman_complex_snapshots_keep_phase():
    t = np.arange(50)
    Z = np.vstack([np.exp(1j * 0.4 * t), 0.5 * np.exp(-1j * 1.1 * t)])
    R = dynamics.koopman(Z, affine=False)
    assert _hausdorff(R.multipliers, [np.exp(0.4j), np.exp(-1.1j)]) < 1e-12
    assert np.iscomplexobj(R.basis) and R.certificate.accept


# ----------------------------------------------------------------------------- koopman: laws
def test_koopman_invariance_laws_orthogonal_scale_and_shift():
    S, _ = _planted(3, n=12, T=80)
    base = _sorted(dynamics.koopman(S, affine=True).multipliers)
    Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((12, 12)))
    np.testing.assert_allclose(_sorted(dynamics.koopman(Q @ S).multipliers), base, atol=1e-9)
    np.testing.assert_allclose(_sorted(dynamics.koopman(7.5 * S).multipliers), base, atol=1e-9)
    c = np.random.default_rng(1).standard_normal((12, 1)) * 3.0
    np.testing.assert_allclose(_sorted(dynamics.koopman(S + c, affine=True).multipliers), base, atol=1e-8)
    # the shift law needs the affine fit: without it the constant adds a unit multiplier
    shifted = dynamics.koopman(S + c, affine=False).multipliers
    assert np.min(np.abs(shifted - 1.0)) < 1e-8


@pytest.mark.parametrize("scale", [1e-30, 1e30])
def test_koopman_extreme_scales(scale):
    S, ev = _planted(4, n=10, T=60)
    R = dynamics.koopman(scale * S, affine=False, denoise="optshrink")
    assert R.rank == 4 and _hausdorff(R.multipliers, ev) < 1e-8 and R.certificate.accept


# ----------------------------------------------------------------------------- koopman: lens law old ≡ new∘Δ_F
@pytest.mark.parametrize("args,kw", [((), {}), ((3,), {}), ((None, 0.9), {}), ((), {"rank": 2}),
                                     ((), {"rtol": 1e-6})])
def test_lift_koopman_equals_translated_new_call(args, kw):
    from resona._legacy._functor import call_translated
    X = np.random.default_rng(2).standard_normal((6, 40))
    mv, rmv, r = _legacy("koopman")(X, *args, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        new = call_translated("lift.koopman", X, *args, **kw)
    assert isinstance(new, dynamics.KoopmanResult)
    old_M = np.column_stack([mv(e) for e in np.eye(r)])
    assert new.rank == r
    np.testing.assert_array_equal(new.M, old_M)                         # bit for bit
    np.testing.assert_array_equal(new.M.conj().T, np.column_stack([rmv(e) for e in np.eye(r)]))


def test_lift_koopman_affine_and_complex_match_the_new_fit_bitwise():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((5, 30)) + 1j * rng.standard_normal((5, 30))
    mv, _, r = _legacy("koopman")(X)
    new = dynamics.koopman(X, affine=False)
    np.testing.assert_array_equal(new.M, np.column_stack([mv(e) for e in np.eye(r)]))
    Y = rng.standard_normal((4, 25)) + 2.0
    mv, _, r, predict = _legacy("koopman")(Y, affine=True)
    new = dynamics.koopman(Y, affine=True)
    np.testing.assert_array_equal(new.M, np.column_stack([mv(e) for e in np.eye(r)]))
    assert callable(predict)


def test_legacy_koopman_too_few_snapshots_is_a_shape_error():
    with pytest.raises(E.ShapeError):
        _legacy("koopman")(np.ones((3, 2)), affine=True)
    with pytest.raises(ValueError):                                     # 5.2.1 contract kept
        _legacy("koopman")(np.ones((3, 2)), affine=True)


# ----------------------------------------------------------------------------- koopman: denoise
def test_koopman_denoise_beats_plain_fit_on_noisy_low_rank_system():
    """Noisy 4-mode system: the plain fit keeps every noise mode (spurious multipliers all over the
    disc); the shrinker keeps the signal modes and recovers the multiplier set."""
    h_plain, h_den = [], []
    for seed in range(10):
        S, ev = _planted(seed, noise=0.2)
        plain = dynamics.koopman(S, affine=False, denoise=False)
        den = dynamics.koopman(S, affine=False, denoise=True)
        assert plain.rank == 60 and 4 <= den.rank == den.r_mp <= 5
        h_plain.append(_hausdorff(plain.multipliers, ev))
        h_den.append(_hausdorff(den.multipliers, ev))
        assert h_den[-1] < h_plain[-1]
        assert den.schur_stable and abs(den.spectral_radius - 0.97) < 2e-3   # no spurious growing mode
        assert den.certificate.accept and np.all(den.certificate.weights <= 1)
    assert np.median(h_den) < 2e-3 < 1.0 < np.min(h_plain)


def test_koopman_shrinkage_corrects_noise_attenuation_beyond_truncation():
    """Same rank, shrunk vs raw singular values: the shrunk fit is closer on average."""
    err_trunc, err_shrink = [], []
    for seed in range(8):
        S, ev = _planted(seed, noise=0.5)
        den = dynamics.koopman(S, affine=False, denoise="optshrink")
        cut = dynamics.koopman(S, affine=False, rank=den.rank)
        err_trunc.append(_hausdorff(cut.multipliers, ev))
        err_shrink.append(_hausdorff(den.multipliers, ev))
    assert np.median(err_shrink) < np.median(err_trunc)


def test_koopman_rank_is_min_of_user_rank_and_shrinker_rank():
    S, _ = _planted(0, noise=0.2)
    gd = dynamics.koopman(S, affine=False, denoise="gavish_donoho")
    assert gd.r_mp == 4 and gd.rank == 4
    capped = dynamics.koopman(S, affine=False, denoise="gavish_donoho", rank=2)
    assert capped.rank == 2 and capped.r_mp == 4
    big = dynamics.koopman(S, affine=False, denoise="optshrink", rank=40)
    assert big.rank == big.r_mp == 4
    assert dynamics.koopman(S, affine=False, rank=3).r_mp is None


# ----------------------------------------------------------------------------- koopman: certificate
def test_koopman_schur_cohn_accepts_097_and_rejects_101():
    stable = dynamics.koopman(_planted(4, radius=0.97, T=80)[0], affine=False, rank=4)
    growing = dynamics.koopman(_planted(4, radius=1.01, T=80)[0], affine=False, rank=4)
    assert stable.certificate.schur_exact and growing.certificate.schur_exact
    assert stable.certificate.schur_cohn is True and stable.schur_stable
    assert growing.certificate.schur_cohn is False and not growing.schur_stable
    assert stable.spectral_radius == pytest.approx(0.97, abs=1e-9)
    assert growing.spectral_radius == pytest.approx(1.01, abs=1e-9)
    assert stable.certificate.accept and growing.certificate.accept    # both fits are correct


def _external_normal_equation_probe(S, M, U, k=30, seed=7):
    """The normal equation (M UᴴX₀ − UᴴX₁) X₀ᴴU = 0 probed from the returned basis alone."""
    X0, X1 = S[:, :-1], S[:, 1:]
    aX0, aX1, aU, aM = np.abs(X0), np.abs(X1), np.abs(U), np.abs(M)
    g = lambda q: X0.conj().T @ (U @ q)
    ag = lambda aq: aX0.T @ (aU @ aq)
    return freivalds_identity(lambda q: M @ (U.conj().T @ (X0 @ g(q))), lambda q: U.conj().T @ (X1 @ g(q)),
                              M.shape[0], inner=sum(S.shape),
                              lhs_bound=lambda aq: aM @ (aU.T @ (aX0 @ ag(aq))),
                              rhs_bound=lambda aq: aU.T @ (aX1 @ ag(aq)), k=k, seed=seed, slack=8.0)


def test_freivalds_probe_on_returned_basis_rejects_planted_fault():
    S, _ = _planted(8, noise=0.05, n=40, T=120)
    R = dynamics.koopman(S, affine=False, rank=6)
    assert _external_normal_equation_probe(S, R.M, R.basis) <= 1.0
    faulty = R.M.copy()
    faulty[1, 2] += 1e-9 * np.abs(R.M).max()                            # one corrupted entry
    assert _external_normal_equation_probe(S, faulty, R.basis) > 1.0
    X0, X1 = S[:, :-1], S[:, 1:]
    assert certify_koopman(X0, X1, faulty, R.basis)["normal_equation"] > 1.0
    U_bad = R.basis.copy()
    U_bad[:, 0] *= 1 + 1e-9                                             # basis no longer orthonormal
    assert certify_koopman(X0, X1, R.M, U_bad)["orthogonality"] > 1.0


def test_denoised_certificate_needs_the_weights():
    S, _ = _planted(9, noise=0.2)
    R = dynamics.koopman(S, affine=False, denoise=True)
    X0, X1 = S[:, :-1], S[:, 1:]
    w = R.certificate.weights
    assert max(certify_koopman(X0, X1, R.M, R.basis, w).values()) <= 1.0
    assert certify_koopman(X0, X1, R.M, R.basis)["normal_equation"] > 1.0   # unweighted claim is false


def test_koopman_certificate_on_hard_inputs():
    rng = np.random.default_rng(10)
    J = 0.9 * np.eye(5) + np.diag(np.ones(4), 1)                       # non-normal Jordan block
    x = [rng.standard_normal(5)]
    for _ in range(39):
        x.append(J @ x[-1])
    cases = [rng.standard_normal((30, 4)) @ rng.standard_normal((4, 50)),   # rank deficient
             rng.standard_normal((8, 60)) + 1j * rng.standard_normal((8, 60)),
             rng.standard_normal((50, 12)),                                  # tall, short record
             rng.standard_normal((20, 5)) @ np.array(x).T]
    for X in cases:
        for den in (False, "optshrink", "gavish_donoho"):
            for aff in (False, True):
                assert dynamics.koopman(X, affine=aff, denoise=den).certificate.accept


def test_large_reduced_operator_falls_back_to_the_float_radius():
    X = np.random.default_rng(11).standard_normal((40, 120))
    R = dynamics.koopman(X, affine=False, rank=SCHUR_EXACT_MAX_DIM + 6)
    assert R.certificate.schur_cohn is None and not R.certificate.schur_exact
    assert R.schur_stable == (R.spectral_radius < 1) and R.certificate.accept


# ----------------------------------------------------------------------------- koopman: errors
def test_koopman_shape_errors():
    with pytest.raises(E.ShapeError):
        dynamics.koopman(np.ones((3, 2)))                                # affine needs >= 3
    assert dynamics.koopman(np.random.default_rng(0).standard_normal((3, 2)), affine=False).rank == 1
    with pytest.raises(E.ShapeError):
        dynamics.koopman(np.ones((1, 1)), affine=False)                 # edge 1×1
    with pytest.raises(E.ShapeError):
        dynamics.koopman(np.ones(10))
    with pytest.raises(E.ShapeError):
        dynamics.koopman(np.ones((2, 3, 10)))                           # batched input is guarded


@pytest.mark.parametrize("kw", [{"dt": 0.0}, {"dt": -1.0}, {"dt": np.inf}, {"rtol": 0.0}, {"rtol": -1e-3},
                                {"rank": 0}, {"rank": 2.5}, {"rank": True}, {"denoise": "hard"},
                                {"denoise": None}, {"affine": "yes"}])
def test_koopman_invalid_arguments(kw):
    with pytest.raises(E.InvalidArgument):
        dynamics.koopman(np.random.default_rng(0).standard_normal((4, 20)), **kw)


def test_koopman_nonfinite_and_unsupported_inputs():
    X = np.random.default_rng(0).standard_normal((4, 20))
    X[1, 3] = np.nan
    with pytest.raises(E.NonFiniteInput):
        dynamics.koopman(X)
    with pytest.raises(E.UnsupportedType):
        dynamics.koopman(np.array([["a", "b", "c"]]))
    R = dynamics.koopman(np.arange(30).reshape(3, 10) % 4, affine=False)   # integer data is promoted
    assert R.certificate.accept


def test_koopman_zero_data_has_empty_operator():
    R = dynamics.koopman(np.zeros((3, 10)), affine=False)
    assert R.rank == 0 and R.multipliers.size == 0 and R.spectral_radius == 0.0 and R.schur_stable


# ----------------------------------------------------------------------------- exact Schur–Cohn
def test_charpoly_exact_matches_numpy_and_is_exact():
    A = np.random.default_rng(12).standard_normal((6, 6))
    c = charpoly_exact(A)
    assert c[-1] == 1 and all(isinstance(x, Fraction) for x in c)
    np.testing.assert_allclose([float(x) for x in c], np.poly(A)[::-1], rtol=1e-10, atol=1e-12)
    D = np.diag([0.5, 0.25, 0.125])
    assert charpoly_exact(D) == [Fraction(-1, 64), Fraction(7, 32), Fraction(-7, 8), Fraction(1)]


def test_schur_cohn_polynomials():
    assert schur_cohn([Fraction(-9, 20), Fraction(2, 5), 1])            # (z − 0.5)(z + 0.9)
    assert not schur_cohn([-1, 1])                                       # root on the circle
    assert not schur_cohn([Fraction(-101, 100), 1])
    assert schur_cohn([3]) and not schur_cohn([0, 0])
    assert schur_cohn([0, 0, 1])                                         # double root at 0


def test_schur_stable_exact_decides_at_the_last_ulp():
    one_minus = 1.0 - 2.0 ** -53
    assert schur_stable_exact(np.diag([one_minus, -one_minus, 0.3]))
    assert not schur_stable_exact(np.diag([1.0, 0.3]))
    assert not schur_stable_exact(np.diag([1.0 + 2.0 ** -52, 0.3]))
    # non-normal: huge off-diagonal does not change the verdict, the eigenvalues do
    assert schur_stable_exact(np.array([[0.999, 1e8], [0.0, 0.999]]))
    assert not schur_stable_exact(np.array([[0.5, 1.0], [1.0, 0.5]]))    # eigenvalues 1.5, −0.5
    assert schur_stable_exact(np.diag([0.6j, 0.97]))                     # complex via the real form
    assert not schur_stable_exact(np.array([[0.0, 1.01j], [1.0, 0.0]]) * 1.0)
    assert schur_stable_exact(np.ones((30, 30)), max_dim=24) is None
    with pytest.raises(E.ShapeError):
        schur_stable_exact(np.ones((2, 3)))


# ----------------------------------------------------------------------------- the relocated verbs
@pytest.mark.filterwarnings("ignore:.*is deprecated since resona 6.0.0:DeprecationWarning")
def test_relocated_verbs_are_the_legacy_objects():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import resona.lift as lift
        import resona.wkernel as wk
        import resona.cloud_flow as cf
    assert dynamics.carleman is lift.carleman_scalar
    assert dynamics.conserved_quantities is lift.conserved_charge
    assert dynamics.reduced_order_model is lift.shadow_rom
    assert dynamics.response_kernel_from_eigenbasis is wk.wkernel
    assert dynamics.spectral_hessian is wk.hessian
    assert dynamics.response_kernel is cf.cloud_wkernel


def test_carleman_integrates_the_logistic_equation():
    pytest.importorskip("scipy")
    from scipy.linalg import expm
    M = dynamics.carleman([0.0, 1.0, -1.0], 8)                          # ẋ = x − x²
    assert M.shape == (9, 9) and np.all(M[0] == 0)
    x, dt = 0.1, 0.01
    for _ in range(100):
        x = (expm(dt * M) @ x ** np.arange(9))[1]
    exact = 0.1 * np.e / (1 - 0.1 + 0.1 * np.e)
    assert abs(x - exact) < 1e-9


def test_conserved_quantities_finds_the_charges_of_an_integrable_pair():
    I, X, Z = np.eye(2), np.array([[0, 1], [1, 0.0]]), np.diag([1.0, -1.0])
    kron = np.kron
    H = kron(Z, I) + 0.7 * kron(I, Z)
    basis = [kron(Z, I), kron(I, Z), kron(X, I), kron(I, X), kron(X, X), kron(Z, Z)]
    charges, norms = dynamics.conserved_quantities(H, basis)
    assert np.sum(norms < 1e-7) == 3                                     # ZI, IZ, ZZ
    for Q, nq in zip(charges, norms):
        if nq < 1e-7:
            assert np.linalg.norm(H @ Q - Q @ H) < 1e-6


def test_reduced_order_model_transports_a_profile():
    x = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    U0 = np.array([np.exp(-8 * (1 - np.cos(x - 0.05 * t))) for t in range(40)]).T
    rec, predict = dynamics.reduced_order_model(U0, rank=2)
    assert np.abs(rec - U0).max() < 1e-6
    future = np.exp(-8 * (1 - np.cos(x - 0.05 * 45)))
    assert np.abs(predict(45.0) - future).max() < 1e-4
    with pytest.raises(E.ShapeError):
        dynamics.reduced_order_model(np.ones(16))


def test_response_kernel_from_eigenbasis_and_hessian_match_finite_differences():
    rng = np.random.default_rng(13)
    N = 12
    A = rng.standard_normal((N, N)); A = A + A.T
    B = rng.standard_normal((N, N)); B = B + B.T
    lam, V = np.linalg.eigh(A)
    W = dynamics.response_kernel_from_eigenbasis(V, [B])
    H = dynamics.spectral_hessian(lam, V, [B])
    h = 1e-4
    lp, lm = np.linalg.eigvalsh(A + h * B), np.linalg.eigvalsh(A - h * B)
    np.testing.assert_allclose(W[:, 0], (lp - lm) / (2 * h), atol=1e-6)
    np.testing.assert_allclose(H[:, 0, 0], (lp - 2 * lam + lm) / h ** 2, atol=1e-3)
    with pytest.raises(E.ShapeError):
        dynamics.response_kernel_from_eigenbasis(V[:, 0], [B])
    with pytest.raises(E.InvalidArgument):
        dynamics.response_kernel_from_eigenbasis(V, [B], eigvals=lam, gap_tol=-1.0)
    with pytest.raises(E.InvalidArgument):
        dynamics.spectral_hessian(lam, V, [B], tol=-1.0)
    with pytest.raises(E.OperatorAccessError):
        dynamics.spectral_hessian(lam[:3], V[:, :3], [B])                # partial basis needs A0


def test_response_kernel_non_hermitian_matches_finite_differences():
    rng = np.random.default_rng(14)
    N = 10
    A = rng.standard_normal((N, N))
    B = rng.standard_normal((N, N))
    ev = np.linalg.eigvals(A)
    target = ev[np.argmax(np.abs(ev.imag))]
    W = dynamics.response_kernel(A, [B], [target])
    h = 1e-6
    shift = lambda s: (lambda e: e[np.argmin(np.abs(e - target))])(np.linalg.eigvals(A + s * B))
    np.testing.assert_allclose(W[0, 0], (shift(h) - shift(-h)) / (2 * h), atol=1e-5)


def test_track_branches_both_tags_and_codes():
    A0 = np.diag([0.0, 1.0, 2.0, 3.0])
    B = np.diag([1.0, -1.0, 0.0, 0.0])
    path = np.linspace(0.0, 1.0, 11)[:, None]
    lams, _ = dynamics.track_branches(A0, [B], path)
    exact = np.array([np.diag(A0) + k * np.diag(B) for k in path[:, 0]])
    assert np.abs(lams - exact).max() < 1e-12
    lc = dynamics.track_branches(A0.astype(complex), [B], path, [2.0 + 0j], hermitian=False)
    np.testing.assert_allclose(np.ravel(lc), 2.0, atol=1e-10)
    with pytest.raises(E.InvalidArgument):
        dynamics.track_branches(A0, [B], path, hermitian="yes")
    with pytest.raises(E.InvalidArgument):
        dynamics.track_branches(A0, [B], path, steps=0)
    with pytest.raises(E.DomainError):
        dynamics.track_branches(np.triu(np.ones((4, 4))), [B], path)
    with pytest.raises(E.OperatorAccessError):
        dynamics.track_branches(A0, [lambda v: B @ v], path)


def test_kernel_condition_and_design_codes():
    A0 = np.diag([0.0, 1.0, 2.0])
    B = np.diag([1.0, 0.0, -1.0])
    with pytest.raises(E.InvalidArgument):
        dynamics.kernel_condition(A0, [B], [0.0], eps=0.0)
    with pytest.raises(E.InvalidArgument):
        dynamics.kernel_condition(A0, [B], [0.0], probes=0)
    with pytest.raises(E.InvalidArgument):
        dynamics.design_perturbation(np.eye(3), np.ones(3), reg=-1.0)


def test_singular_shift_invert_keeps_the_linalg_error():
    pytest.importorskip("scipy")
    import scipy.sparse as sp
    from resona.dynamics._cloud_flow import _band_solver
    M = sp.csr_matrix(np.diag([1.0, 2.0, 3.0]))
    with pytest.raises(np.linalg.LinAlgError):                         # 5.2.1 contract, still a ValueError
        _band_solver(M, 2.0, 3)


# ----------------------------------------------------------------------------- inverse-weight floor
def _wide_noisy(seed, n=100, T=60, sigma_rel=1.0, lams=(0.97, 0.9, 0.8, 0.7)):
    """A stable 4-mode system in a wide, short record with noise as large as the mean |signal|."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((n, len(lams))))[0]
    z = rng.standard_normal(len(lams)) * 3 + 5
    S = Q @ np.array([z * np.asarray(lams) ** t for t in range(T)]).T
    return S + sigma_rel * float(np.mean(np.abs(S))) * rng.standard_normal(S.shape)


def test_denoised_inverse_weights_are_floored_at_one_half():
    from resona.dynamics._koopman import _MIN_INVERSE_WEIGHT
    assert _MIN_INVERSE_WEIGHT == 0.5
    hit = 0
    for seed in range(8):
        r = dynamics.koopman(_wide_noisy(seed), affine=False, denoise="optshrink")
        w = np.asarray(r.certificate.weights)
        assert w.size == r.rank and np.all(w >= 0.5) and np.all(w <= 1.0)
        hit += int(np.any(w == 0.5))
        assert r.certificate.accept
    assert hit >= 4                       # the floor is active in this regime


def test_plain_truncation_is_better_for_heavy_noise_in_wide_short_records():
    """Documented regime: n ≫ T, noise ≈ mean|signal|.  The 1/w correction over-corrects the
    attenuation and pushes multipliers of a stable system out of the unit disc; truncation at
    the same rank (denoise=False, rank=r_mp) keeps them inside."""
    unstable_denoised, unstable_truncated = 0, 0
    for seed in range(8):
        X = _wide_noisy(seed)
        d = dynamics.koopman(X, affine=False, denoise="optshrink")
        t = dynamics.koopman(X, affine=False, rank=d.r_mp)
        assert t.rank == d.rank
        unstable_denoised += int(d.spectral_radius > 1.0)
        unstable_truncated += int(t.spectral_radius > 1.0)
    assert unstable_truncated == 0 and unstable_denoised >= 3
