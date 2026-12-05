"""Scale-relative Krylov breakdown, non-finite / mutated-operator guards, and
multiplicity recovery in eigsh and Spectral.of(deflate=K)."""
import warnings

import numpy as np
import pytest

import resona
from resona import Spectral, brown
from resona._krylov import eigsh

SCALES = [1e-15, 1e-13, 1.0, 1e13]


def _goe(N, seed=1):
    G = np.random.default_rng(seed).standard_normal((N, N))
    return (G + G.T) / np.sqrt(2 * N)


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ── scale-relative breakdown: A → cA is exactly homogeneous ─────────────────
@pytest.mark.parametrize("c", SCALES)
def test_of_homogeneous(c):
    A = _goe(300)
    s1 = resona.of(A, k=40, probes=4)
    sc = resona.of(c * A, k=40, probes=4)
    assert len(sc.nodes) == len(s1.nodes) == 160
    assert _rel(sc.nodes, c * s1.nodes) < 1e-10
    assert _rel(sc.weights, s1.weights) < 1e-10


@pytest.mark.parametrize("c", SCALES)
@pytest.mark.parametrize("kw", [dict(reorth=False), dict(deflate=3), dict(engine="kpm")])
def test_of_variants_homogeneous(c, kw):
    A = _goe(300)
    s1 = resona.of(A, k=40, probes=4, **kw)
    sc = resona.of(c * A, k=40, probes=4, **kw)
    assert len(sc.nodes) == len(s1.nodes)
    assert _rel(sc.nodes, c * s1.nodes) < 1e-10


@pytest.mark.parametrize("c", SCALES)
def test_apply_homogeneous(c):
    A = _goe(300)
    v = np.random.default_rng(2).standard_normal(300)
    ref = c * (A @ v)
    for herm in (True, False):
        y = resona.apply(c * A, lambda x: x, v, hermitian=herm)
        assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 1e-10
    q = resona.quadform(c * A, lambda x: x, v)
    assert abs(q - v @ ref) / abs(v @ ref) < 1e-10


@pytest.mark.parametrize("c", SCALES)
def test_eigsh_homogeneous(c):
    A = _goe(300)
    w1, _ = eigsh(lambda x: A @ x, 300, k=3, which="LA")
    wc, _ = eigsh(lambda x: c * (A @ x), 300, k=3, which="LA")
    assert _rel(wc, c * w1) < 1e-10


@pytest.mark.parametrize("c", [1e-13, 1e13])
def test_log_potential_covariant(c):
    """S_{cA}(cz) = S_A(z) + log c.  The realified operator has every σ² twice,
    so SLQ re-runs differ at ~1e-6 from rounding alone (c = 3 does the same);
    before the relative breakdown, c = 1e-13 was off by 0.35."""
    rng = np.random.default_rng(0)
    N = 60
    A = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    zs = np.array([0.1 + 0.2j, 1.5, -0.3j])
    S1 = brown.log_potential(A, zs, k=40, probes=6)
    Sc = brown.log_potential(c * A, c * zs, k=40, probes=6)
    assert np.max(np.abs(Sc - np.log(c) - S1)) < 1e-4


@pytest.mark.parametrize("c", [1e-8, 1e8])
def test_brown_boxplus_covariant_with_scaled_parameters(c):
    """eta_free, sigma_floor and span_pad are in the operator's units: scaled
    with A, B and the grid, S shifts by log c and μ by 1/c²."""
    rng = np.random.default_rng(0)
    N = 40
    A = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    B = Q @ (np.diag(rng.standard_normal(N)) + np.diag(np.ones(N - 1), 1)) @ Q.T
    g = (-2.0, 2.0, -2.0, 2.0, 5)
    r1 = brown.brown_boxplus(A, B, grid=g, exact=True, nbins=40)
    rc = brown.brown_boxplus(c * A, c * B, grid=(-2 * c, 2 * c, -2 * c, 2 * c, 5), exact=True,
                             nbins=40, eta_free=1e-2 * c, sigma_floor=1e-3 * c, span_pad=0.5 * c)
    assert np.nanmax(np.abs(rc["S"] - np.log(c) - r1["S"])) < 1e-4
    assert abs(rc["mass"] - r1["mass"]) < 1e-4


def test_zero_operator_still_works():
    s = resona.of(lambda v: 0.0 * v, 50, k=10, probes=2)
    assert np.allclose(s.nodes, 0.0)
    assert np.allclose(resona.apply(lambda v: 0.0 * v, np.exp, np.ones(50)), np.ones(50))


# ── non-finite guard ───────────────────────────────────────────────────────
def _nan_op(N=60):
    B = _goe(N)
    B[0, 0] = np.nan
    return B


@pytest.mark.parametrize("call", [
    lambda B: Spectral.of(B),
    lambda B: Spectral.of(lambda v: B @ v, B.shape[0]),
    lambda B: Spectral.of(B, reorth=False),
    lambda B: Spectral.of(B, engine="kpm"),
    lambda B: Spectral.of(B, deflate=3),
    lambda B: resona.apply(B, np.exp, np.ones(B.shape[0])),
    lambda B: resona.apply(B, np.exp, np.ones(B.shape[0]), hermitian=False),
    lambda B: resona.apply(B, np.exp, np.ones((B.shape[0], 2))),
    lambda B: resona.quadform(B, np.exp, np.ones(B.shape[0])),
    lambda B: resona.local_density(B, np.ones(B.shape[0]), [0.0]),
    lambda B: resona.local_density(B, np.eye(B.shape[0])[:, :3], [0.0]),
    lambda B: eigsh(lambda x: B @ x, B.shape[0], k=2),
])
def test_non_finite_raises(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="non-finite"):
            call(_nan_op())


def test_inf_raises():
    C = _goe(60)
    C[3, 5] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="non-finite"):
            Spectral.of(lambda v: C @ v, 60)


# ── mutated-closure fingerprint ────────────────────────────────────────────
def test_mutated_closure_detected():
    A = _goe(120)
    s = Spectral.of(lambda v: A @ v, 120, k=30, probes=4)
    lo, _ = s.extreme()
    z = s.zoom(lo, 0.0, k=20, probes=2, degree=60)           # unchanged: fine
    s.reprobe(lambda v: A @ (A @ v))
    A *= 2
    for call in (lambda: s.zoom(lo, 0.0, k=20, probes=2, degree=60),
                 lambda: s.reprobe(lambda v: A @ v),
                 lambda: z.zoom(lo, 0.0, k=20, probes=2, degree=60)):
        with pytest.raises(ValueError, match="mutated"):
            call()


def test_fingerprint_no_false_positive():
    A = _goe(120)
    lo = float(np.linalg.eigvalsh(A)[0])
    D = A.copy()
    s = Spectral.of(D, k=20, probes=2)                       # dense input is copied
    D *= 2
    s.zoom(lo, 0.0, k=10, probes=2, degree=40)
    A32 = A.astype(np.float32)                               # float32 operator
    Spectral.of(lambda v: A32 @ v.astype(np.float32), 120, k=20, probes=2).zoom(
        lo, 0.0, k=10, probes=2, degree=40)
    rng = np.random.default_rng(0)                           # re-runs differ by rounding only
    Spectral.of(lambda v: (A @ v) * (1 + 1e-13 * rng.standard_normal()), 120, k=20,
                probes=2).zoom(lo, 0.0, k=10, probes=2, degree=40)


def test_fingerprint_costs_no_matvec_in_zoom():
    A = _goe(100)
    calls = [0]
    def mv(v):
        calls[0] += 1
        return A @ v
    s = Spectral.of(mv, 100, k=10, probes=2)
    lo, _ = s.extreme()
    before = calls[0]
    s.zoom(lo, 0.0, k=5, probes=1, degree=10)
    # one probe matvec (as in 5.2.0), degree filter matvecs, k Lanczos matvecs
    assert calls[0] - before == 1 + 10 + 5


# ── multiplicity recovery ──────────────────────────────────────────────────
def _block_cyclic(m, b):
    """I_m ⊗ (cycle Laplacian C_b): top eigenvalue 4 with multiplicity m."""
    def mv(x):
        X = x.reshape((m, b) + x.shape[1:])
        return (2 * X - np.roll(X, 1, axis=1) - np.roll(X, -1, axis=1)).reshape(x.shape)
    return mv


def _top_exact(m, b, k):
    lam = 2 - 2 * np.cos(2 * np.pi * np.arange(b) / b)
    return np.sort(np.repeat(lam, m))[-k:]


@pytest.mark.parametrize("m,b", [(3, 100), (6, 500)])
def test_eigsh_recovers_multiplicity(m, b):
    mv = _block_cyclic(m, b)
    calls = [0]
    def op(x):
        calls[0] += 1
        return mv(x)
    w, V = eigsh(op, m * b, k=6, which="LA")
    assert np.max(np.abs(w - _top_exact(m, b, 6))) < 1e-10
    assert np.sum(np.abs(w - 4.0) < 1e-10) == m
    assert np.linalg.norm(V.T @ V - np.eye(6)) < 1e-8
    assert calls[0] <= 6000                                  # bounded budget


@pytest.mark.parametrize("m,b", [(3, 100), (6, 500)])
def test_of_deflate_recovers_multiplicity(m, b):
    s = Spectral.of(_block_cyclic(m, b), m * b, k=20, probes=2, deflate=6)
    atoms = np.sort(s.nodes[-6:])
    assert np.max(np.abs(atoms - _top_exact(m, b, 6))) < 1e-10


def test_eigsh_blind_zone_v0():
    """v0 with exact zeros on two of three λ = 10 copies: the operator keeps
    the zeros, rounding never seeds them."""
    d = np.r_[10.0, 10.0, 10.0, 9.0, 8.0, 1e-3 * np.linspace(0, 4, 1000)]
    N = len(d)
    v0 = np.random.default_rng(0).standard_normal(N)
    v0[1:3] = 0.0
    w3, _ = eigsh(lambda x: d * x, N, k=3, which="LA", v0=v0)
    assert np.max(np.abs(w3 - 10.0)) < 1e-10
    w6, _ = eigsh(lambda x: d * x, N, k=6, which="LA", v0=v0)
    assert np.max(np.abs(w6 - np.sort(d)[-6:])) < 1e-10


def test_eigsh_triple_zero_with_dense_bulk():
    """Three copies of 0 under a dense bulk starting at 0.005: a short
    detection window must not declare 'nothing below' too early."""
    d = np.linspace(0.005, 2.0, 3000)
    d[:3] = 0.0
    w, _ = eigsh(lambda x: d * x, 3000, k=4, which="SA")
    assert np.max(np.abs(w[:3])) < 1e-10
    assert abs(w[3] - d[3]) < 1e-10


def test_eigsh_k1_v0_orthogonal_to_extreme():
    d = np.r_[10.0, 9.0, 8.0, np.linspace(0.0, 1.0, 2000)]
    v0 = np.ones(len(d))
    v0[0] = 0.0
    w, _ = eigsh(lambda x: d * x, len(d), k=1, which="LA", v0=v0)
    assert abs(w[0] - 10.0) < 1e-10


def test_eigsh_simple_spectrum_unchanged():
    A = _goe(400, seed=3)
    ex = np.linalg.eigvalsh(A)
    for which, ref in (("LA", ex[-4:]), ("SA", ex[:4])):
        w, _ = eigsh(lambda x: A @ x, 400, k=4, which=which)
        assert np.max(np.abs(w - ref)) < 1e-10
