"""resona.solve — joint_diag, polar, and the rayleigh_polish domain checks."""
import warnings

import numpy as np
import pytest

from resona.solve import joint_diag, polar, rayleigh_polish


def _orth(n, rng, complex_=False):
    Z = rng.standard_normal((n, n))
    if complex_:
        Z = Z + 1j * rng.standard_normal((n, n))
    Q, _ = np.linalg.qr(Z)
    return Q


def _basis_error(U, Q):
    """max_i |1 − max_j |⟨u_j, q_i⟩||: zero iff U = Q up to permutation and phases."""
    M = np.abs(U.conj().T @ Q)
    return float(np.max(np.abs(np.max(M, axis=0) - 1.0)))


def _criterion(U, A):
    return float(sum(np.sum(np.abs(np.diag(U.conj().T @ a @ U)) ** 2) for a in A))


def _pair_gradient(U, A):
    """Largest normalized off-diagonal coupling Σ_m g1·g2 over all index pairs
    (real symmetric case) — zero at a stationary point of the criterion."""
    H = [U.T @ (a + a.T) / 2 @ U for a in A]
    n = U.shape[0]
    worst, scale = 0.0, sum(np.linalg.norm(h) ** 2 for h in H)
    for p in range(n):
        for q in range(p + 1, n):
            g1 = np.array([h[p, p] - h[q, q] for h in H])
            g2 = np.array([h[p, q] + h[q, p] for h in H])
            worst = max(worst, abs(g1 @ g2) / scale)
    return worst


# ── joint_diag ───────────────────────────────────────────────────────────────

def test_joint_diag_lifts_individual_degeneracies():
    rng = np.random.default_rng(0)
    Q = _orth(6, rng)
    d1 = np.array([1.0, 1, 1, 2, 2, 3])          # A1 alone: 3- and 2-fold degenerate
    d2 = np.array([5.0, 6, 7, 5, 6, 5])          # A2 alone: 3- and 2-fold degenerate
    A1, A2 = Q @ np.diag(d1) @ Q.T, Q @ np.diag(d2) @ Q.T
    U, D = joint_diag([A1, A2])
    assert _basis_error(U, Q) < 1e-12
    assert np.linalg.norm(U.T @ U - np.eye(6)) < 1e-12
    assert D.shape == (2, 6)
    pairs = sorted(zip(D[0].round(10), D[1].round(10)))
    assert pairs == sorted(zip(d1, d2))
    for k, A in enumerate((A1, A2)):
        assert np.allclose(U.T @ A @ U, np.diag(D[k]), atol=1e-12)


def test_joint_diag_stack_and_sequence_agree():
    rng = np.random.default_rng(1)
    Q = _orth(5, rng)
    A = np.stack([Q @ np.diag(rng.standard_normal(5)) @ Q.T for _ in range(3)])
    U1, D1 = joint_diag(A)
    U2, D2 = joint_diag(list(A))
    assert np.allclose(U1, U2) and np.allclose(D1, D2)


@pytest.mark.filterwarnings("ignore:joint_diag stopped at max_iter:RuntimeWarning")
@pytest.mark.parametrize("unitary", [False, True])
@pytest.mark.parametrize("n", [6, 7])
def test_joint_diag_monotone_and_stationary_on_noisy_family(unitary, n):
    rng = np.random.default_rng(2 + n)
    Q = _orth(n, rng)
    A = [Q @ np.diag(rng.standard_normal(n)) @ Q.T
         + 0.05 * (lambda B: B + B.T)(rng.standard_normal((n, n))) for _ in range(5)]
    crit = [_criterion(joint_diag(A, unitary=unitary, max_iter=k)[0], A) for k in range(8)]
    assert all(b >= a - 1e-12 * abs(a) for a, b in zip(crit, crit[1:]))
    U, D = joint_diag(A, unitary=unitary)
    assert np.linalg.norm(U.conj().T @ U - np.eye(n)) < 1e-12
    assert _criterion(U, A) >= crit[-1] - 1e-12 * crit[-1]
    if not unitary:
        assert _pair_gradient(U, A) < 1e-10
    assert np.allclose(D, [np.diag(U.conj().T @ a @ U) for a in A], atol=1e-12)


def test_joint_diag_unitary_on_commuting_normal_complex_family():
    rng = np.random.default_rng(3)
    n = 8
    W = _orth(n, rng, complex_=True)
    lams = [rng.standard_normal(n) + 1j * rng.standard_normal(n) for _ in range(3)]
    A = [W @ np.diag(l) @ W.conj().T for l in lams]         # normal, non-Hermitian
    U, D = joint_diag(A, unitary=True)
    assert np.iscomplexobj(U) and D.dtype == np.complex128
    assert _basis_error(U, W) < 1e-12
    assert np.linalg.norm(U.conj().T @ U - np.eye(n)) < 1e-12
    for k in range(3):
        assert np.allclose(np.sort_complex(D[k]), np.sort_complex(lams[k]), atol=1e-12)


def test_joint_diag_unitary_real_skew_matrix():
    # real normal non-symmetric: eigenvalues ±i only appear in a complex basis
    A = np.array([[0.0, 1.0], [-1.0, 0.0]])
    U, D = joint_diag([A], unitary=True)
    assert np.allclose(np.sort(D[0].imag), [-1.0, 1.0], atol=1e-14)
    assert np.allclose(D[0].real, 0.0, atol=1e-14)
    # the orthogonal variant sees only the symmetric part (zero here)
    U, D = joint_diag([A])
    assert np.allclose(D, 0.0) and np.allclose(U.T @ U, np.eye(2))


def test_joint_diag_float32_stays_float32():
    rng = np.random.default_rng(4)
    n = 40
    Q = _orth(n, rng)
    A = np.stack([Q @ np.diag(rng.standard_normal(n)) @ Q.T for _ in range(4)]).astype(np.float32)
    U, D = joint_diag(A)
    assert U.dtype == np.float32 and D.dtype == np.float32
    U64 = U.astype(np.float64)
    assert np.linalg.norm(U64.T @ U64 - np.eye(n)) < 1e-5
    assert _basis_error(U64, Q) < 1e-4


def test_joint_diag_unidentifiable_common_subspace_terminates():
    # both matrices are degenerate on the SAME 2-plane: no basis inside it is
    # preferred — the sweeps must stop, not wander
    rng = np.random.default_rng(5)
    Q = _orth(5, rng)
    A1 = Q @ np.diag([1.0, 1.0, 2, 3, 4]) @ Q.T
    A2 = Q @ np.diag([7.0, 7.0, 1, 5, 2]) @ Q.T
    U, D = joint_diag([A1, A2], max_iter=50)
    assert np.linalg.norm(U.T @ U - np.eye(5)) < 1e-12
    for k, A in enumerate((A1, A2)):
        assert np.allclose(U.T @ A @ U, np.diag(D[k]), atol=1e-12)


def test_joint_diag_trivial_sizes():
    U, D = joint_diag(np.array([[[3.0]], [[-2.0]]]))
    assert U.shape == (1, 1) and np.allclose(D, [[3.0], [-2.0]])
    A = np.diag([1.0, 2.0, 3.0])
    U, D = joint_diag([A + np.triu(np.ones((3, 3)), 1)], max_iter=0)
    assert np.allclose(U, np.eye(3)) and np.allclose(D, [[1.0, 2.0, 3.0]])


def test_joint_diag_validates_inputs():
    with pytest.raises(ValueError):
        joint_diag([])
    with pytest.raises(ValueError):
        joint_diag(np.zeros((2, 3, 4)))
    with pytest.raises(ValueError):
        joint_diag(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="unitary=True"):
        joint_diag([np.eye(2) * 1j])
    with pytest.raises(ValueError):
        joint_diag([np.eye(2)], tol=-1.0)
    with pytest.raises(ValueError):
        joint_diag([np.eye(2)], max_iter=-1)
    with pytest.raises(ValueError):
        joint_diag([np.array([[np.nan, 0.0], [0.0, 1.0]])])


def test_joint_diag_torch_cpu_matches_numpy():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(6)
    Q = _orth(7, rng)
    A = np.stack([Q @ np.diag(rng.standard_normal(7)) @ Q.T for _ in range(3)])
    U, D = joint_diag(torch.as_tensor(A))
    assert isinstance(U, torch.Tensor) and isinstance(D, torch.Tensor)
    assert _basis_error(U.numpy(), Q) < 1e-12
    Uc, Dc = joint_diag(torch.as_tensor(A), unitary=True)
    assert Uc.dtype == torch.complex128
    assert _basis_error(Uc.numpy(), Q) < 1e-12


# ── polar ────────────────────────────────────────────────────────────────────

def _ref_polar(X):
    U, _, Vh = np.linalg.svd(X, full_matrices=False)
    return U @ Vh


def _with_condition(m, n, kappa, rng, dtype=np.float64):
    k = min(m, n)
    U, _ = np.linalg.qr(rng.standard_normal((m, k)))
    V, _ = np.linalg.qr(rng.standard_normal((n, k)))
    s = np.logspace(0, -np.log10(kappa), k)
    return ((U * s) @ V.T).astype(dtype)


@pytest.mark.parametrize("shape", [(9, 4), (4, 9), (6, 6), (2, 3, 7, 5), (5, 3, 8)])
def test_polar_matches_svd_reference(shape):
    rng = np.random.default_rng(10)
    X = rng.standard_normal(shape)
    Q = polar(X)
    assert Q.shape == X.shape and Q.dtype == np.float64
    ref = np.stack([_ref_polar(x) for x in X.reshape(-1, *shape[-2:])]).reshape(shape)
    assert np.max(np.abs(Q - ref)) < 1e-12
    m, n = shape[-2:]
    G = np.swapaxes(Q, -1, -2) @ Q if m >= n else Q @ np.swapaxes(Q, -1, -2)
    assert np.max(np.abs(G - np.eye(min(m, n)))) < 1e-13


@pytest.mark.parametrize("shape", [(7, 4), (4, 7)])
def test_polar_complex(shape):
    rng = np.random.default_rng(11)
    X = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    Q = polar(X)
    assert Q.dtype == np.complex128
    assert np.max(np.abs(Q - _ref_polar(X))) < 1e-12
    P = Q.conj().T @ X if shape[0] >= shape[1] else X @ Q.conj().T
    assert np.allclose(P, P.conj().T, atol=1e-12)                    # Hermitian factor
    assert np.min(np.linalg.eigvalsh(P)) > -1e-12                    # PSD


@pytest.mark.parametrize("shape", [(10, 6), (6, 10)])
def test_polar_rank_deficient_zeroes_null_directions(shape):
    rng = np.random.default_rng(12)
    m, n = shape
    X = rng.standard_normal((m, 3)) @ rng.standard_normal((3, n))
    Q = polar(X)
    s = np.linalg.svd(Q, compute_uv=False)
    assert np.allclose(s[:3], 1.0, atol=1e-12) and np.all(s[3:] < 1e-12)
    # still a polar decomposition: X = Q (Qᴴ X) for the tall case, (X Qᴴ) Q for wide
    R = Q @ (Q.T @ X) if m >= n else (X @ Q.T) @ Q
    assert np.allclose(R, X, atol=1e-12)


def test_polar_float32_kappa_1e7():
    rng = np.random.default_rng(13)
    X = _with_condition(200, 100, 1e7, rng, np.float32)
    Q = polar(X)
    assert Q.dtype == np.float32
    Q64 = Q.astype(np.float64)
    assert np.linalg.norm(Q64.T @ Q64 - np.eye(100)) < 1e-5
    # forward error is not resolvable here (sensitivity ~ ε₃₂ κ = O(1)); the
    # polar structure is: P = QᵀX symmetric to float32 rounding
    P = Q64.T @ X.astype(np.float64)
    assert np.linalg.norm(P - P.T) < 1e-5 * np.linalg.norm(P)
    # wide orientation
    Qw = polar(X.T).astype(np.float64)
    assert np.linalg.norm(Qw @ Qw.T - np.eye(100)) < 1e-5


@pytest.mark.parametrize("kappa", [1.0, 30.0, 1e3, 1e5, 1e10])
def test_polar_float64_any_conditioning(kappa):
    rng = np.random.default_rng(14)
    X = _with_condition(60, 40, kappa, rng)
    Q = polar(X)
    assert np.linalg.norm(Q.T @ Q - np.eye(40)) < 1e-12
    assert np.max(np.abs(Q - _ref_polar(X))) < 1e-12 + 1e-15 * kappa       # ~ ε κ


def test_polar_mixed_batch_matches_per_matrix():
    rng = np.random.default_rng(15)
    Xs = np.stack([_with_condition(12, 8, k, rng) for k in (1.0, 1e9, 10.0, 1e14)])
    Xs[1, :, 0] = 0.0                                                 # exactly rank deficient
    Q = polar(Xs)
    for x, q in zip(Xs, Q):
        assert np.allclose(q, polar(x), atol=1e-13)
    assert np.sum(np.linalg.svd(Q[1], compute_uv=False) > 0.5) == 7


def test_polar_float32_well_conditioned_path():
    rng = np.random.default_rng(16)
    X = rng.standard_normal((4, 300, 100)).astype(np.float32)
    Q = polar(X).astype(np.float64)
    for q, x in zip(Q, X):
        assert np.linalg.norm(q.T @ q - np.eye(100)) < 1e-5
        assert np.max(np.abs(q - _ref_polar(x.astype(np.float64)))) < 1e-5


def test_polar_edge_cases_and_validation():
    assert np.all(polar(np.zeros((4, 3))) == 0.0)
    Q = polar(np.array([[2, 0], [0, 3]]))                             # integers → float64
    assert Q.dtype == np.float64 and np.allclose(Q, np.eye(2))
    assert polar(np.zeros((0, 3))).shape == (0, 3)
    with pytest.raises(ValueError):
        polar(np.ones(3))
    with pytest.raises(ValueError):
        polar(np.array([[np.inf, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        polar(np.eye(3), rtol=-1.0)


def test_polar_denoise_suppresses_the_noise_bulk():
    rng = np.random.default_rng(17)
    m, n, r = 400, 200, 4
    U, _ = np.linalg.qr(rng.standard_normal((m, r)))
    V, _ = np.linalg.qr(rng.standard_normal((n, r)))
    S = (U * np.array([80.0, 60.0, 45.0, 35.0])) @ V.T
    X = S + rng.standard_normal((m, n))
    Qd = polar(X, denoise=True)
    w = np.linalg.svd(Qd, compute_uv=False)
    assert np.all(w[:r] > 0.3) and np.all(w[:r] < 1.0)                # signal kept, shrunk
    assert np.all(w[r:] < 1e-12)                                      # bulk removed
    target = U @ V.T
    assert np.linalg.norm(Qd - target) < 0.5 * np.linalg.norm(polar(X) - target)
    # pure noise: nothing (essentially) survives
    Z = rng.standard_normal((3, 300, 100))
    assert np.max(np.linalg.svd(polar(Z, denoise=True), compute_uv=False)) < 0.2
    # wide orientation is the conjugate transpose of the tall one
    assert np.allclose(polar(X.T, denoise=True), Qd.T, atol=1e-12)


def test_polar_torch_cpu_matches_numpy():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(18)
    X = rng.standard_normal((3, 9, 5))
    X[1] = _with_condition(9, 5, 1e7, rng)                            # the SVD path
    Q = polar(torch.as_tensor(X))
    assert isinstance(Q, torch.Tensor) and Q.dtype == torch.float64
    assert np.allclose(Q.numpy(), polar(X), atol=1e-8)                # forward error ~ ε κ
    Qf = polar(torch.as_tensor(X, dtype=torch.float32))
    assert Qf.dtype == torch.float32
    Qd = polar(torch.as_tensor(X), denoise=True)
    assert np.allclose(Qd.numpy(), polar(X, denoise=True), atol=1e-10)


# ── rayleigh_polish: domain checks and residual control ──────────────────────

def test_rayleigh_polish_rejects_negative_iters_and_tol():
    A = np.diag([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        rayleigh_polish(A, 2.1, iters=-1)
    with pytest.raises(ValueError):
        rayleigh_polish(A, 2.1, tol=-1e-3)


def test_rayleigh_polish_skew_symmetric_is_not_silent():
    A = np.array([[0.0, 1.0], [-1.0, 0.0]])             # eigenvalues ±i, vᵀAv ≡ 0
    with pytest.raises(ValueError, match="non-Hermitian"):
        rayleigh_polish(A, 0.9)
    with pytest.raises(ValueError, match="non-Hermitian"):
        rayleigh_polish(lambda x: A @ x, 0.9, N=2)
    with pytest.warns(RuntimeWarning, match="real eigenpair"):
        rayleigh_polish(A, 0.9, symmetric=False)
    with pytest.warns(RuntimeWarning, match="real eigenpair"):
        rayleigh_polish(lambda x: A @ x, 0.9, N=2, symmetric=False)


def test_rayleigh_polish_symmetric_inputs_unchanged_and_quiet():
    rng = np.random.default_rng(19)
    Q = _orth(30, rng)
    d = np.linspace(1.0, 10.0, 30)
    A = Q @ np.diag(d) @ Q.T
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lam = rayleigh_polish(A, d[7] + 1e-3)
        lam_mf = rayleigh_polish(lambda x: A @ x, d[7] + 1e-3, N=30)
    assert abs(lam - d[7]) < 1e-12 and abs(lam_mf - d[7]) < 1e-10


def test_rayleigh_polish_warns_on_too_few_iterations():
    A = np.diag([1.0, 2.0, 3.0])
    with pytest.warns(RuntimeWarning, match="real eigenpair"):
        rayleigh_polish(A, 2.4, iters=0)


def test_rayleigh_polish_complex_hermitian_dense():
    rng = np.random.default_rng(20)
    W = _orth(12, rng, complex_=True)
    d = np.linspace(-3.0, 4.0, 12)
    A = W @ np.diag(d) @ W.conj().T
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lam = rayleigh_polish(A, d[5] + 2e-3)
    assert isinstance(lam, float) and abs(lam - d[5]) < 1e-12
    B = A.copy(); B[0, 1] += 0.5                                      # break Hermiticity
    with pytest.raises(ValueError, match="non-Hermitian"):
        rayleigh_polish(B, d[5] + 2e-3)


class _FakeNS:
    """Minimal array namespace standing in for a device library."""
    float32, float64 = np.float32, np.float64
    complex64, complex128 = np.complex64, np.complex128

    @staticmethod
    def asarray(x, dtype=None, device=None):
        return _FakeDev(np.asarray(x._a if isinstance(x, _FakeDev) else x, dtype=dtype))

    @staticmethod
    def real(x):
        return _FakeDev(np.real(x._a))


class _FakeDev:
    """A 'device array': rejected by numpy-only code paths, readable via __array__."""
    device = "fake"

    def __init__(self, a):
        self._a = np.asarray(a)
        self.shape, self.dtype = self._a.shape, self._a.dtype

    def __array_namespace__(self):
        return _FakeNS

    def __array__(self, dtype=None, copy=None):
        return self._a if dtype is None else self._a.astype(dtype)


@pytest.mark.parametrize("hermitian", [True, False])
def test_rayleigh_polish_hermitian_probe_runs_on_the_operator_device(hermitian):
    from resona.solve import _check_hermitian
    rng = np.random.default_rng(21)
    M = rng.standard_normal((6, 6))
    A = M + M.T if hermitian else M
    Ad = _FakeDev(A)                                  # device-resident operator data

    def mv(x):
        if not isinstance(x, _FakeDev):
            raise TypeError("device operator got a host vector")
        return _FakeDev(Ad._a @ x._a)

    if hermitian:
        _check_hermitian(None, mv, 6, dense=False)
    else:
        with pytest.raises(ValueError, match="non-Hermitian"):
            _check_hermitian(None, mv, 6, dense=False)


def test_rayleigh_polish_hermitian_probe_torch():
    torch = pytest.importorskip("torch")
    from resona.solve import _check_hermitian
    rng = np.random.default_rng(22)
    M = rng.standard_normal((5, 5))
    T = torch.as_tensor(M + M.T)
    _check_hermitian(None, lambda x: T @ x, 5, dense=False)
    Tn = torch.as_tensor(M)
    with pytest.raises(ValueError, match="non-Hermitian"):
        _check_hermitian(None, lambda x: Tn @ x, 5, dense=False)


@pytest.mark.parametrize("scale", [1e20, 1e-25])
def test_polar_extreme_scale_float32_no_overflow(scale):
    X = np.eye(4, dtype=np.float32) * np.float32(scale)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Q = polar(X)
        Qb = polar(np.stack([X, np.zeros_like(X)]))
        Qd = polar(np.diag(np.array([3.0, 1.0, 2.0, 0.5], np.float32)) * np.float32(scale))
    assert Q.dtype == np.float32 and np.allclose(Q, np.eye(4), atol=1e-6)
    assert np.allclose(Qb[0], np.eye(4), atol=1e-6) and np.all(Qb[1] == 0)
    assert np.allclose(Qd, np.eye(4), atol=1e-6)
