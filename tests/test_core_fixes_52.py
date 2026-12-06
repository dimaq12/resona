"""Correctness fixes in free / defect / wkernel / spectral: the RIE trace and
the N > T regime, the adjoint of a matrix-free operator, degenerate
Hellmann–Feynman slopes, the snapshot of a dense input, and domain checks."""
import warnings

import numpy as np
import pytest

from resona import Spectral, defect, free, wkernel


def _wishart(N, T, spikes=(), seed=0):
    rng = np.random.default_rng(seed)
    d = rng.uniform(0.5, 2.0, N)
    d[:len(spikes)] = spikes
    X = rng.standard_normal((T, N)) * np.sqrt(d)
    lam, U = np.linalg.eigh(X.T @ X / T)
    return lam, np.einsum("ni,n,ni->i", U, d, U)


# ── free.rie_clean ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("N,T,spikes", [(200, 400, ()), (200, 400, (60, 25, 10)),
                                         (150, 170, ()), (300, 350, (60, 25, 10))])
def test_rie_trace_preserved_and_closer_to_oracle(N, T, spikes):
    lam, oracle = _wishart(N, T, spikes)
    old = free.rie_clean(lam, N / T, preserve_trace=False)
    xi = free.rie_clean(lam, N / T)
    assert old.sum() > 1.03 * lam.sum()                      # the leak being fixed
    assert np.isclose(xi.sum(), lam.sum(), rtol=1e-12)
    assert xi.min() >= 0.0 and xi.max() <= lam.max()
    assert np.linalg.norm(xi - oracle) < np.linalg.norm(old - oracle)
    if spikes:                                               # isolated spikes untouched
        assert abs(xi[-1] - old[-1]) < 1e-3 * old[-1]
    xi0 = free.rie_clean(lam, N / T, loo=False)
    assert np.isclose(xi0.sum(), lam.sum(), rtol=1e-12)
    assert np.allclose(free.rie_clean(3.0 * lam, N / T), 3.0 * xi, rtol=1e-12)


def test_rie_preserve_trace_false_is_the_previous_estimator():
    lam, _ = _wishart(120, 300)
    q = 120 / 300
    scale = np.median(np.abs(lam)); x = lam / scale; n = len(lam)
    eta = 1.0 / np.sqrt(n)
    D = x[:, None] - 1j * eta - x[None, :]
    np.fill_diagonal(D, np.inf)
    g_loo = (1.0 / D).sum(axis=1) / (n - 1)
    w = g_loo.imag ** 2 / (g_loo.imag ** 2 + 0.25)
    g = ((n - 1) * g_loo + w * (1j / eta)) / ((n - 1) + w)
    ref = np.clip(lam / np.abs(1 - q + q * x * g) ** 2, 0.0, lam.max())
    assert np.array_equal(free.rie_clean(lam, q, preserve_trace=False), ref)


@pytest.mark.parametrize("N,T", [(400, 200), (300, 100), (1000, 100)])
def test_rie_q_above_one_structural_zeros(N, T):
    lam, oracle = _wishart(N, T, (60, 25, 10), seed=1)
    xi = free.rie_clean(lam, N / T)
    pos = lam > 1e-10 * lam.max()
    assert pos.sum() == T
    assert np.all(xi[~pos] == 0.0)
    assert np.all(xi[pos] >= 0.0) and xi.max() <= lam.max()
    err = np.linalg.norm(xi[pos] - oracle[pos])
    assert err < 0.6 * np.linalg.norm(lam[pos] - oracle[pos])
    assert np.allclose(free.rie_clean(5.0 * lam, N / T), 5.0 * xi, rtol=1e-12)


def test_rie_domain():
    with pytest.raises(ValueError):
        free.rie_clean(np.ones(40), q=0.0)
    with pytest.raises(ValueError):
        free.rie_clean(np.ones(40), q=-0.5)
    with pytest.raises(ValueError, match="oriented"):
        free.rie_clean(np.ones(40), q=3.0)                   # 40 positive > N/q
    with pytest.raises(ValueError):
        free.rie_clean(np.linspace(1, 2, 40), q=0.5, eta=-0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xi = free.rie_clean([83.6, 257.6, 55675.3], q=3 / 36)
    assert np.isclose(xi.sum(), 83.6 + 257.6 + 55675.3, rtol=1e-12)
    assert xi[2] > 0.99 * 55675.3


# ── defect: the adjoint of a matrix-free operator ────────────────────────────

def test_sigma_min_and_normality_adjoint_resolution():
    rng = np.random.default_rng(0)
    N = 60
    G = rng.standard_normal((N, N)) / np.sqrt(N)
    z = 0.5
    exact = defect.sigma_min(G, z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        wrong = defect.sigma_min(lambda x: G @ x, z, N, rmatvec=lambda x: G @ x)
    assert abs(wrong - exact) > 0.5 * exact                  # what the old default returned
    with pytest.raises(ValueError, match="non-Hermitian matvec requires rmatvec"):
        defect.sigma_min(lambda x: G @ x, z, N)
    with pytest.raises(ValueError, match="non-Hermitian matvec requires rmatvec"):
        defect.normality(lambda x: G @ x, N)
    assert abs(defect.sigma_min(lambda x: G @ x, z, N, rmatvec=lambda x: G.T @ x) - exact) < 1e-8
    S = G + G.T                                              # self-adjoint: accepted
    assert abs(defect.sigma_min(lambda x: S @ x, z, N) - defect.sigma_min(S, z)) < 1e-8
    assert defect.normality(lambda x: S @ x, N)[0] < 1e-20
    H = G + 1j * G.T; H = H + H.conj().T                     # complex Hermitian: accepted
    assert abs(defect.sigma_min(lambda x: H @ x, 0.1j, N) - defect.sigma_min(H, 0.1j)) < 1e-8


def test_sigma_min_and_normality_linear_operator_adjoint():
    sla = pytest.importorskip("scipy.sparse.linalg")
    rng = np.random.default_rng(0)
    N = 60
    G = rng.standard_normal((N, N)) / np.sqrt(N)
    z = 0.5
    exact = defect.sigma_min(G, z)
    L = sla.aslinearoperator(G)                              # carries its own adjoint
    assert abs(defect.sigma_min(L, z, N) - exact) < 1e-8
    ref = defect.normality(lambda x: G @ x, N, rmatvec=lambda x: G.T @ x)
    assert np.allclose(defect.normality(L, N), ref, rtol=1e-12)
    with pytest.raises(ValueError):                          # LinearOperator without adjoint
        defect.normality(sla.LinearOperator((N, N), matvec=lambda x: G @ x), N)


def test_defect_domain():
    A = np.diag([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        defect.pseudospectrum(A, np.array([0.0]), eps=-1.0)
    with pytest.raises(ValueError):
        defect.pseudospectrum_radius(A, eps=0.0)
    with pytest.raises(ValueError):
        defect.pseudospectrum_radius(A, eps=1e-3, iters=-1)
    with pytest.raises(ValueError):
        defect.normality(lambda x: A @ x, 3, probes=0)
    with pytest.raises(ValueError):
        defect.sigma_min(lambda x: A @ x, 0.0, 3, k=0)
    with pytest.raises(ValueError):
        defect.hard_points(lambda k: A + k * np.eye(3), [0.0, 1.0], None, eta=-0.1)


# ── wkernel: degenerate levels ───────────────────────────────────────────────

def test_wkernel_degenerate_slopes():
    B = np.diag([1.0, -1.0])
    for th in (0.0, np.pi / 4, 0.7):
        V = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        W = wkernel.wkernel(V, [B], eigvals=[0.0, 0.0])
        assert np.allclose(W.ravel(), [-1.0, 1.0], atol=1e-14)
        Wc = wkernel.wkernel(V, [lambda x: B @ x], eigvals=[0.0, 0.0])
        assert np.allclose(Wc, W, atol=1e-14)
    V = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    assert np.allclose(wkernel.wkernel(V, [B]).ravel(), 0.0)    # basis-dependent diagonal
    rng = np.random.default_rng(0)
    N = 8
    Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    A0 = (Q * np.array([1, 1, 1, 2, 3, 3, 4, 5.0])) @ Q.T
    lam, V = np.linalg.eigh(A0)
    Bs = [rng.standard_normal((N, N)) for _ in range(2)]
    Bs = [b + b.T for b in Bs]
    W = wkernel.wkernel(V, Bs, eigvals=lam, gap_tol=1e-9)
    h = 1e-7
    for j, Bj in enumerate(Bs):
        fd = (np.linalg.eigvalsh(A0 + h * Bj) - lam) / h
        assert np.abs(W[:, j] - fd).max() < 1e-5
    lam2 = np.arange(N, dtype=float)                         # simple spectrum: unchanged
    assert np.array_equal(wkernel.wkernel(V, Bs, eigvals=lam2), wkernel.wkernel(V, Bs))
    with pytest.raises(ValueError):
        wkernel.wkernel(V, Bs, eigvals=lam[:3])


# ── spectral: dense snapshot and domain checks ───────────────────────────────

def test_of_dense_snapshot_immune_to_inplace_mutation():
    rng = np.random.default_rng(0)
    N = 150
    S = rng.standard_normal((N, N)); S = S + S.T
    s = Spectral.of(S, k=30, probes=4)
    t0 = s.trace(lambda x: x ** 2)
    z0 = s.zoom(-1.0, 1.0, probes=2)
    v = rng.standard_normal(N)
    a0 = s.matvec(v)
    S *= 2.0
    assert s.trace(lambda x: x ** 2) == t0
    assert np.array_equal(s.matvec(v), a0)
    assert np.allclose(s.zoom(-1.0, 1.0, probes=2).nodes, z0.nodes)
    calls = []
    s2 = Spectral.of(lambda x: (calls.append(1), S @ x)[1], N, k=10, probes=2)
    assert calls and s2.matvec is not None                   # callables are not copied


def test_spectral_domain():
    from resona import apply, local_density, quadform
    rng = np.random.default_rng(0)
    N = 60
    S = rng.standard_normal((N, N)); S = S + S.T
    s = Spectral.of(S, k=20, probes=2)
    v = rng.standard_normal(N)
    with pytest.raises(ValueError):
        s.density([0.0], eta=0.0)
    with pytest.raises(ValueError):
        s.density([0.0], eta=-0.1)
    with pytest.raises(ValueError):
        s.flow(-0.5, [0.0])
    with pytest.raises(ValueError):
        s.flow(0.5, [0.0], eta=-1e-3)
    with pytest.raises(ValueError):
        s.zoom(-1.0, 1.0, probes=0)
    with pytest.raises(ValueError):
        Spectral.of(S, probes=0)
    with pytest.raises(ValueError):
        Spectral.of(S, deflate=-1)
    with pytest.raises(ValueError):
        quadform(S, "exp", v, k=0)
    with pytest.raises(ValueError):
        local_density(S, v, [0.0], eta=0.0)
    assert np.isfinite(apply(S, np.exp, v / 10, k=20)).all()
    with pytest.raises(ValueError):
        wkernel.design(np.eye(2), [1.0, 1.0], reg=-1.0)
    with pytest.raises(ValueError):
        wkernel.hessian(np.zeros(2), np.eye(2), [np.eye(2)], gap_tol=-1.0)


def test_rie_trace_fit_with_lower_clip():
    from resona.free import _fit_trace, _rie_shrink
    xi = _fit_trace(np.array([1.0, 1.0, 4.0, 5.0]), 8.0, 10.0, np.array([1.0, 1.0, 0.1, 0.0]))
    assert np.allclose(xi, [0.0, 0.0, 3.0, 5.0]) and np.isclose(xi.sum(), 8.0, rtol=1e-12)
    xi = _fit_trace(np.array([1.0, 1.0, 1.0, 10.0]), 4.0, 10.0, np.array([1.0, 1.0, 0.1, 0.0]))
    assert np.isclose(xi.sum(), 4.0, rtol=1e-12) and xi.min() >= 0.0
    lam = np.abs(np.random.default_rng(0).standard_normal(50)) ** 4.0   # heavy-tailed PSD
    raw, w = _rie_shrink(lam, 0.3, None, True)
    raw = np.clip(raw, 0.0, lam.max())
    t = (lam.sum() - raw.sum()) / (w @ raw)
    assert np.any(1.0 + t * w < 0.0)                         # the first step undershoots 0
    xi = free.rie_clean(lam, 0.3)
    assert np.isclose(xi.sum(), lam.sum(), rtol=1e-12)
    assert xi.min() >= 0.0 and xi.max() <= lam.max()


# ── domain checks of the subordination fixed point and the cloud certificate ──

@pytest.mark.parametrize("kw", [dict(sigma2=-1.0), dict(sigma2=float("nan")), dict(iters=-1),
                                dict(iters=2.5), dict(tol=-1e-3), dict(damp=0.0), dict(damp=1.5)])
def test_pastur_rejects_invalid_parameters(kw):
    from resona.subordination import pastur
    args = dict(sigma2=0.5, iters=10, tol=1e-10, damp=0.5) | kw
    with pytest.raises(ValueError):
        pastur(lambda z: 1.0 / (2.0 - z), 0.3 + 0.5j, **args)


def test_pastur_valid_parameters_unchanged():
    from resona.subordination import pastur
    g = pastur(lambda z: 1.0 / (2.0 - z), 0.3 + 0.5j, 0.0)
    assert abs(g - 1.0 / (2.0 - (0.3 + 0.5j))) < 1e-12


def test_cloud_certify_rejects_negative_tol():
    import resona
    G = np.random.default_rng(0).standard_normal((40, 40))
    c = resona.cloud(G, k=10, probes=2)
    with pytest.raises(ValueError):
        c.certify(-0.1)
    assert len(c.certify(0.05).nodes) <= len(c.nodes)
