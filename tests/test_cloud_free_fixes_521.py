"""5.2.1 fixes: cloud entry validation and eigenvalue-level certification,
scale covariance of the default-η RIE estimators, and the scale-relative,
stall-aware Pastur fixed point.  Every check is against closed-form truth."""
import warnings

import numpy as np
import pytest

import resona
from resona import free
from resona.subordination import pastur, pastur_grid


# ── zoo with known spectra ────────────────────────────────────────────────
def _jordan16():
    n = 16
    return 0.5 * np.eye(n) + np.diag(np.ones(n - 1), 1), np.array([0.5 + 0j])


def _hatano_nelson(n=40, g=1.0):
    A = np.diag(np.full(n - 1, np.exp(g)), 1) + np.diag(np.full(n - 1, np.exp(-g)), -1)
    return A, 2 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1)) + 0j


def _triu70():
    n = 70
    A = np.triu(-np.ones((n, n)), 1) + np.diag(np.arange(1, n + 1) / n)
    return A, np.arange(1, n + 1) / n + 0j


def _control30():
    n = 30
    rng = np.random.default_rng(0)
    V = np.eye(n) + 0.1 * rng.standard_normal((n, n))
    return V @ np.diag(np.arange(1, n + 1, dtype=float)) @ np.linalg.inv(V), np.arange(1, n + 1) + 0j


def _dist(nodes, ev):
    return np.array([np.min(np.abs(ev - z)) for z in nodes])


def _hits(nodes, ev, thr):
    if len(nodes) == 0:
        return 0
    return int(sum(np.min(np.abs(nodes - e)) <= thr for e in ev))


# ── cloud(): entry validation ─────────────────────────────────────────────
@pytest.mark.parametrize("kw", [dict(k=0), dict(probes=0), dict(k=-3)])
def test_cloud_rejects_bad_counts(kw):
    A = np.random.default_rng(0).standard_normal((20, 20))
    with pytest.raises(ValueError):
        resona.cloud(A, **kw)


def test_cloud_rejects_empty_dimension():
    with pytest.raises(ValueError):
        resona.cloud(lambda v: v, 0)
    with pytest.raises(ValueError):
        resona.cloud(np.zeros((0, 0)))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_cloud_rejects_non_finite_matrix(bad):
    A = np.random.default_rng(0).standard_normal((20, 20))
    A[3, 4] = bad
    with pytest.raises(ValueError, match="non-finite"):
        resona.cloud(A, k=5)


def test_cloud_rejects_non_finite_callable():
    A = np.random.default_rng(0).standard_normal((20, 20))
    A[3, 4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        resona.cloud(lambda v: A @ v, 20, k=5)


def test_empty_cloud_repr():
    A, _ = _jordan16()
    c = resona.cloud(A, k=15, probes=4).certify()
    assert len(c.nodes) == 0
    assert "nodes=0" in repr(c)


# ── Cloud.certify: pseudospectral mirages rejected, eigenvalues kept ──────
@pytest.mark.parametrize("make", [_jordan16, _hatano_nelson, _triu70])
@pytest.mark.parametrize("callable_op", [False, True])
def test_certify_rejects_far_mirages(make, callable_op):
    """Residual-only certification kept 60/60 (Jordan16), 155/156
    (Hatano–Nelson g=1) and 171/192 (A_70) nodes farther than 1e-2·‖A‖_F
    from every eigenvalue; none may survive now."""
    A, ev = make()
    n = A.shape[0]
    fro = np.linalg.norm(A)
    op = (lambda v: A @ v) if callable_op else A
    cl = resona.cloud(op, n if callable_op else None, k=min(48, n - 1), probes=4)
    raw = cl.nodes[cl.residuals <= 0.05]
    assert np.sum(_dist(raw, ev) > 1e-2 * fro) > 0          # the mirages are there …
    c = cl.certify(0.05)
    assert np.sum(_dist(c.nodes, ev) > 1e-2 * fro) == 0      # … and are dropped


@pytest.mark.parametrize("tol", [0.05, 1e-3, 1e-8])
@pytest.mark.parametrize("callable_op", [False, True])
def test_certify_keeps_true_eigenvalues_control(tol, callable_op):
    A, ev = _control30()
    fro = np.linalg.norm(A)
    thr = 1e-6 * fro
    op = (lambda v: A @ v) if callable_op else A
    cl = resona.cloud(op, 30 if callable_op else None, k=29, probes=4)
    before = _hits(cl.nodes[cl.residuals <= tol], ev, thr)
    c = cl.certify(tol)
    assert before > 0
    assert _hits(c.nodes, ev, thr) == before
    assert np.sum(_dist(c.nodes, ev) > 1e-2 * fro) == 0


def test_certify_planted_modes_in_grcar():
    n = 200
    G = (np.diag(-np.ones(n - 1), -1) + np.eye(n) + np.diag(np.ones(n - 1), 1)
         + np.diag(np.ones(n - 2), 2) + np.diag(np.ones(n - 3), 3))
    planted = np.array([6.0, 7.0, -4.0, 8.0, -5.0])
    A = np.zeros((n + 5, n + 5)); A[:n, :n] = G; A[n:, n:] = np.diag(planted)
    c = resona.cloud(A, k=48, probes=2).certify(0.02)
    assert len(c.nodes) == 10                                   # 5 modes × 2 probes
    for lam in planted:
        assert np.sum(np.abs(c.nodes - lam) < 1e-8) == 2


def test_certify_probe_invariance_without_matrix():
    """A large defect plus planted modes, matrix-free: the Jordan rings
    are dropped, the planted modes stay."""
    n = 440
    J = 0.5 * np.eye(n) + np.diag(np.ones(n - 1), 1)
    planted = np.array([4.0, -3.0])
    N = n + 2
    A = np.zeros((N, N)); A[:n, :n] = J; A[n:, n:] = np.diag(planted)
    c = resona.cloud(lambda v: A @ v, N, k=40, probes=4).certify(1e-6)
    assert len(c.nodes) > 0
    assert np.all(_dist(c.nodes, planted + 0j) < 1e-8)
    for lam in planted:
        assert np.any(np.abs(c.nodes - lam) < 1e-8)


class _Counted:
    """A LinearOperator-like object (shape + matvec) that counts its calls."""

    def __init__(self, A):
        self.A, self.shape, self.dtype, self.calls = A, A.shape, A.dtype, 0

    def matvec(self, v):
        self.calls += 1
        return self.A @ v


@pytest.mark.parametrize("N", [50, 200])
@pytest.mark.parametrize("kind", ["callable", "operator"])
def test_certify_makes_no_matvecs(N, kind):
    A = np.random.default_rng(N).standard_normal((N, N)) / np.sqrt(N)
    k, probes = 48, 4
    if kind == "callable":
        calls = [0]

        def mv(v):
            calls[0] += 1
            return A @ v
        cl = resona.cloud(mv, N, k=k, probes=probes)
        count = lambda: calls[0]
    else:
        op = _Counted(A)
        cl = resona.cloud(op, k=k, probes=probes)
        count = lambda: op.calls
    built = count()
    # probes·k Arnoldi matvecs, plus the one device-placement probe of a
    # matvec (`spectral._device_ref`, unchanged since 5.x)
    assert probes * k <= built <= probes * k + 1
    for tol in (0.05, 1e-3, 1e-8):
        cl.certify(tol)
    assert count() == built


def test_certify_control_default_k_keeps_all_30():
    A, ev = _control30()
    c = resona.cloud(A, probes=4).certify()                 # k = 48 ≥ N: exact closure
    assert _hits(c.nodes, ev, 1e-6 * np.linalg.norm(A)) == 30
    assert np.sum(_dist(c.nodes, ev) > 1e-2 * np.linalg.norm(A)) == 0


@pytest.mark.parametrize("make", [_jordan16, _hatano_nelson, _triu70])
@pytest.mark.parametrize("probes", [1, 4])
def test_certify_rejects_all_nodes_when_unresolvable(make, probes):
    """At k ≥ N the projection closes exactly (residual 0): the ε-weighted
    conditioning alone rejects the Jordan block (κ ≈ 1e14), Hatano–Nelson
    g = 1 (κ ≈ e^{40}) and A_70 — even with a single probe."""
    A, _ = make()
    assert len(resona.cloud(A, k=80, probes=probes).certify().nodes) == 0


# ── rie_clean(loo=False) / rie_clean_additive: ξ(c·λ) = c·ξ(λ) ───────────
def _wishart(N, T, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, N)) * np.sqrt(np.linspace(0.5, 3.0, N))
    return np.linalg.eigvalsh(X.T @ X / T)


@pytest.mark.parametrize("c", [1e-8, 1e8])
@pytest.mark.parametrize("preserve_trace", [True, False])
def test_rie_clean_plain_scale_covariant(c, preserve_trace):
    N, T = 200, 500
    lam = _wishart(N, T)
    a = free.rie_clean(c * lam, N / T, loo=False, preserve_trace=preserve_trace)
    b = c * free.rie_clean(lam, N / T, loo=False, preserve_trace=preserve_trace)
    assert np.max(np.abs(a - b)) < 1e-12 * np.max(np.abs(b))


@pytest.mark.parametrize("c", [1e-8, 1e8])
def test_rie_clean_plain_scale_covariant_rank_deficient(c):
    N, T = 200, 100
    rng = np.random.default_rng(1)
    X = rng.standard_normal((T, N))
    lam = np.linalg.eigvalsh(X.T @ X / T)
    lam[lam < 1e-9 * lam.max()] = 0.0
    a = free.rie_clean(c * lam, N / T, loo=False)
    b = c * free.rie_clean(lam, N / T, loo=False)
    assert np.max(np.abs(a - b)) < 1e-12 * np.max(np.abs(b))


@pytest.mark.parametrize("c", [1e-8, 1e8])
def test_rie_clean_additive_scale_covariant(c):
    N, sigma = 200, 0.3
    rng = np.random.default_rng(2)
    W = rng.standard_normal((N, N)); W = (W + W.T) / np.sqrt(2 * N)
    le = np.linalg.eigvalsh(np.diag(np.linspace(1.0, 3.0, N)) + sigma * W)
    a = free.rie_clean_additive(c * le, c * sigma)
    b = c * free.rie_clean_additive(le, sigma)
    assert np.max(np.abs(a - b)) < 1e-12 * np.max(np.abs(b))


def test_rie_clean_explicit_eta_unchanged():
    """An explicit η keeps its absolute meaning (the 5.2.0 formula)."""
    N, T = 100, 400
    lam = _wishart(N, T)
    eta = 0.05
    z = lam - 1j * eta
    g = (1.0 / (z[:, None] - lam[None, :])).mean(axis=1)
    ref = lam / np.abs(1.0 - N / T + N / T * lam * g) ** 2
    ref = np.clip(ref, 0.0, lam.max())
    out = free.rie_clean(lam, N / T, eta=eta, loo=False, preserve_trace=False)
    assert np.allclose(out, ref, rtol=1e-13, atol=0.0)
    g2 = (1.0 / (z[:, None] - lam[None, :])).mean(axis=1)
    assert np.allclose(free.rie_clean_additive(lam, 0.2, eta=eta),
                       lam - 2 * 0.04 * g2.real, rtol=1e-13, atol=0.0)


# ── pastur / pastur_grid: relative tolerance and stall detection ─────────
_NODES = np.array([-1.0, 1.0])
_W = np.array([0.5, 0.5])


def _GA(c):
    return lambda zz: (_W / (zz - c * _NODES)).sum()


@pytest.mark.parametrize("z,s2", [(0.0 + 0.5j, 0.1), (1.0 + 1e-7j, 1e-3),
                                  (1.3 + 1e-9j, 0.1)])
def test_pastur_scale_identical(z, s2):
    calls = {}
    out = {}
    for c in (1e-10, 1.0, 1e10):
        n = [0]
        GA = _GA(c)

        def f(zz, GA=GA, n=n):
            n[0] += 1
            return GA(zz)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out[c] = pastur(f, c * z, c * c * s2) * c
        calls[c] = n[0]
    assert calls[1e-10] == calls[1.0] == calls[1e10]
    for c in (1e-10, 1e10):
        assert abs(out[c] - out[1.0]) < 1e-12 * abs(out[1.0])


def test_pastur_stall_stops_early_and_warns():
    """On the real axis inside the bulk there is no real fixed point: the
    iteration wanders — it must stop well before `iters` and warn."""
    n = [0]
    GA = _GA(1.0)

    def f(zz):
        n[0] += 1
        return GA(zz)
    with pytest.warns(RuntimeWarning, match="converge"):
        pastur(f, 0.3 + 0j, 0.6, iters=2000)
    assert n[0] < 1000


def test_pastur_grid_scale_identical_and_matches_scalar():
    zs = np.array([0.0 + 0.5j, 0.4 + 0.1j, 1.0 + 1e-3j, 1.6 + 0.2j, -0.7 + 0.05j])
    s2 = 0.2
    g1 = pastur_grid((_NODES, _W), zs, s2)
    for c in (1e-10, 1e10):
        gc = pastur_grid((c * _NODES, _W), c * zs, c * c * s2) * c
        assert np.max(np.abs(gc - g1) / np.abs(g1)) < 1e-12
    gs = np.array([pastur(_GA(1.0), z, s2) for z in zs])
    assert np.max(np.abs(gs - g1) / np.abs(g1)) < 1e-12


def test_pastur_grid_stalled_points_freeze():
    """Real-axis bulk points stall and freeze: a huge `iters` budget is not
    spent on them (same answer as with the default budget, in finite time)."""
    import time
    zs = np.array([0.3 + 0j, -0.2 + 0j, 0.0 + 0.5j])
    g = pastur_grid((_NODES, _W), zs, 0.6)
    t = time.perf_counter()
    g_big = pastur_grid((_NODES, _W), zs, 0.6, iters=10 ** 7)
    assert time.perf_counter() - t < 5.0
    assert np.array_equal(g, g_big)
    ref = pastur(_GA(1.0), zs[2], 0.6)
    assert abs(g[2] - ref) < 1e-12 * abs(ref)
