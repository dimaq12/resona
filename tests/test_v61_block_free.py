"""free.block_subordination and free.block_caustic: reductions, certificates, planted faults, edge types."""
from __future__ import annotations

import math
import sys
import types
import warnings

import numpy as np
import pytest

from resona import free
from resona._core import errors as E
from resona._core.records import Spectrum
from resona.free import _block

EIGS = [np.array([-1.0, -0.8, -0.9]), np.array([1.0, 1.2]), np.array([0.9, 1.1, 1.3, -1.1])]
ALLX = np.concatenate(EIGS)
SIZES = np.array([3, 2, 4], float)
Z = np.array([0.3 + 0.05j, 1.0 + 0.01j, -2 + 0.2j])
SG = np.array([[0.2, 1.0, 0.3], [1.0, 0.1, 0.5], [0.3, 0.5, 0.7]])
TWO = [np.array([-1.0, 1.0])]
ONE = np.array([[1.0]])
NU_BLOCKS = [np.array([-1.0, -0.8]), np.array([1.0, 1.2, 0.9])]
NU_S = np.array([[0.2, 1.0], [1.0, 0.1]])


def _pastur(GA, z, s2):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return free.pastur_subordination(GA, z, s2, tol=1e-14)


# ----------------------------------------------------------------------------- block_subordination
def test_uniform_profile_reduces_to_scalar_pastur_for_unequal_block_sizes():
    r = free.block_subordination(EIGS, Z, variance_profile=np.full((3, 3), 1.0))
    GA = lambda zz: np.mean(1.0 / (zz - ALLX))  # noqa: E731
    for j, z in enumerate(Z):
        ref = _pastur(GA, z, 1.0)
        assert abs(r.g[j] - ref) / abs(ref) <= 2e-12
    assert np.all(r.cert.converged) and not np.any(r.cert.stalled)


def test_one_atom_block_is_the_semicircle():
    s2 = 0.5
    z = np.array([0.2 + 0.3j, 1.9 + 0.05j, -3 + 1j])
    r = free.block_subordination([np.array([0.0])], z, variance_profile=[[s2]])
    exact = (z - np.sqrt(z - 2 * math.sqrt(s2)) * np.sqrt(z + 2 * math.sqrt(s2))) / (2 * s2)
    np.testing.assert_allclose(r.G[0], exact, rtol=1e-11)
    sc = np.sqrt(np.maximum(4 * s2 - z.real ** 2, 0)) / (2 * math.pi * s2)
    assert r.density[0] == pytest.approx(-exact[0].imag / math.pi, rel=1e-11) and sc[0] > 0


def test_matches_a_sampled_wigner_type_matrix():
    rng = np.random.default_rng(5)
    n1, n2 = 300, 500
    N = n1 + n2
    A = np.diag(np.concatenate([rng.uniform(-1, 0, n1), rng.uniform(0.5, 2, n2)]))
    S = np.array([[1.0, 0.3], [0.3, 0.6]])
    var = np.block([[np.full((n1, n1), S[0, 0]), np.full((n1, n2), S[0, 1])],
                    [np.full((n2, n1), S[1, 0]), np.full((n2, n2), S[1, 1])]]) / N
    X = rng.standard_normal((N, N)) * np.sqrt(var)
    X = (X + X.T) / math.sqrt(2)
    H = A + X
    z = np.array([0.2 + 0.2j, 1.3 + 0.2j])
    r = free.block_subordination([A[:n1, :n1], A[n1:, n1:]], z, variance_profile=S)
    for j, zz in enumerate(z):
        Rz = np.linalg.inv(zz * np.eye(N) - H)
        emp = np.array([np.trace(Rz[:n1, :n1]) / n1, np.trace(Rz[n1:, n1:]) / n2])
        assert np.max(np.abs(emp - r.G[:, j])) <= 0.03


def test_certificate_residual_is_recomputable_and_rejects_planted_corruption():
    r = free.block_subordination(EIGS, Z, variance_profile=SG)
    nodes, weights, sizes = _block._parse_blocks(EIGS)
    from resona._core._block_stieltjes import dyson_residual, variance_operator
    W = variance_operator(SG, sizes)
    np.testing.assert_allclose(dyson_residual(nodes, weights, W, Z, r.G), r.cert.residual, rtol=1e-12)
    false_rejects = int(np.sum(r.cert.residual > 1e-10))
    misses = 0
    for j in range(Z.size):
        for k in range(3):
            bad = r.G.copy()
            bad[k, j] *= 1 + 1e-6
            misses += int(dyson_residual(nodes, weights, W, Z, bad)[j] <= 1e-10)
    assert false_rejects == 0 and misses == 0


def test_contraction_factor_below_one_and_herglotz():
    r = free.block_subordination(EIGS, np.array([0.05 + 0.02j, 3 + 1j]), variance_profile=SG)
    assert np.all(r.cert.contraction < 1) and np.all(r.cert.herglotz) and bool(r.cert)
    assert np.all(r.G.imag < 0) and np.all(r.density > 0)


def test_stall_detector_stops_a_critically_slow_point():
    r = free.block_subordination(TWO, np.array([1e-14j]), variance_profile=ONE, rtol=1e-15, iters=100000)
    assert r.cert.stalled[0] and r.cert.iterations[0] < 100000 and not r.cert.converged[0]


def test_spectrum_blocks_equal_matrix_blocks():
    rng = np.random.default_rng(3)
    M = rng.standard_normal((4, 4))
    M = M + M.T
    ev = np.linalg.eigvalsh(M)
    r1 = free.block_subordination([M, np.diag([2.0, 3.0])], Z, variance_profile=SG[:2, :2])
    r2 = free.block_subordination([Spectrum(ev, np.full(4, 0.25), 4), np.array([3.0, 2.0])], Z,
                                  variance_profile=SG[:2, :2])
    np.testing.assert_allclose(r1.G, r2.G, rtol=1e-12)


def test_scale_law_is_exact_and_permutation_law_holds():
    S = np.full((3, 3), 1.0)
    r = free.block_subordination(EIGS, Z, variance_profile=S)
    a = 2.0
    ra = free.block_subordination([a * e for e in EIGS], a * Z, variance_profile=a * a * S)
    assert np.max(np.abs(ra.G - r.G / a)) == 0.0
    perm = [2, 0, 1]
    rp = free.block_subordination([EIGS[i] for i in perm], Z, variance_profile=SG[np.ix_(perm, perm)])
    rq = free.block_subordination(EIGS, Z, variance_profile=SG)
    assert np.max(np.abs(rp.G - rq.G[perm])) <= 1e-15


@pytest.fixture
def fake_tensor(monkeypatch):
    mod = types.ModuleType("torch")

    class Tensor:
        def __init__(self, a):
            self._a = np.asarray(a)
            self.shape = self._a.shape
            self.dtype = self._a.dtype
            self.device = "cpu"
            self.ndim = self._a.ndim

    Tensor.__module__ = "torch"
    mod.Tensor = Tensor
    monkeypatch.setitem(sys.modules, "torch", mod)
    return Tensor


def test_subordination_planted_input_faults_raise_typed_errors(fake_tensor):
    S = np.full((3, 3), 1.0)
    faults = [
        (lambda: free.block_subordination(EIGS, Z, variance_profile=S - 2 * np.eye(3)), E.DomainError),
        (lambda: free.block_subordination(EIGS, Z, variance_profile=SG + np.triu(np.ones((3, 3)), 1) * 0.1),
         E.DomainError),
        (lambda: free.block_subordination([np.array([[1.0, 2.0], [0.0, 1.0]]), np.diag([1.0, 2.0])], Z,
                                          variance_profile=np.eye(2)), E.NotHermitian),
        (lambda: free.block_subordination(EIGS, np.array([0.3 - 0.1j]), variance_profile=S), E.InvalidArgument),
        (lambda: free.block_subordination(EIGS, np.array([0.3 + 0j]), variance_profile=S), E.InvalidArgument),
        (lambda: free.block_subordination(EIGS, Z, variance_profile=S, rtol=0.0), E.InvalidArgument),
        (lambda: free.block_subordination(EIGS, Z, variance_profile=S, iters=0), E.InvalidArgument),
        (lambda: free.block_subordination(EIGS, Z, variance_profile=np.eye(2)), E.ShapeError),
        (lambda: free.block_subordination(np.ones((2, 3, 3)), Z, variance_profile=np.eye(2)), E.ShapeError),
        (lambda: free.block_subordination([np.ones((2, 3, 3))], Z, variance_profile=ONE), E.ShapeError),
        (lambda: free.block_subordination([np.array([0.0, np.nan])], Z, variance_profile=ONE), E.NonFiniteInput),
        (lambda: free.block_subordination([fake_tensor(np.eye(2))], Z, variance_profile=ONE), E.BackendMismatch),
        (lambda: free.block_subordination([], Z, variance_profile=ONE), E.ShapeError),
    ]
    missed = []
    for i, (call, code) in enumerate(faults):
        try:
            call()
            missed.append(i)
        except code:
            pass
    assert missed == []


# ----------------------------------------------------------------------------- block_caustic
def test_uniform_profile_reduces_exactly_to_caustic_time():
    for sigma2 in (2.0, 0.37, 1e-3):
        r = free.block_caustic(EIGS, np.full((3, 3), sigma2))
        ct = free.caustic_time((ALLX, np.ones(ALLX.size) / ALLX.size)).t_c
        assert r.t_c == ct                                             # rel = 0.0
        assert r.sigma_bar2 == pytest.approx(sigma2) and r.kind == "cusp"
    rng = np.random.default_rng(11)
    for _ in range(5):
        blocks = [np.sort(rng.standard_normal(rng.integers(1, 6))) for _ in range(3)]
        allx = np.concatenate(blocks)
        r = free.block_caustic(blocks, np.full((3, 3), 0.8))
        assert r.t_c == free.caustic_time((allx, np.ones(allx.size) / allx.size)).t_c


def test_general_cusp_route_agrees_with_the_exact_scalar_value():
    """The traced-and-polished cusp, run on a uniform profile, reproduces the Biane value."""
    nodes, weights, sizes = _block._parse_blocks(EIGS)
    wts = sizes / sizes.sum()
    lam_u, w_u, cand = _block._union_gaps(nodes, weights, wts)
    tc, _, y, resid = _block._general_caustic(nodes, weights, wts, np.ones((3, 3)), lam_u, cand, None)
    ct = free.caustic_time((ALLX, np.ones(ALLX.size) / ALLX.size)).t_c
    assert abs(tc - ct) / ct <= 1e-12 and resid <= 1e-12


def test_general_route_equals_unpruned_search():
    rng = np.random.default_rng(4)
    blocks = [np.sort(rng.standard_normal(4)) + k for k in range(3)]
    S = np.array([[1, 0.3, 0.2], [0.3, 0.5, 0.4], [0.2, 0.4, 2.0]])
    r = free.block_caustic(blocks, S)
    nodes, weights, sizes = _block._parse_blocks(blocks)
    wts = sizes / sizes.sum()
    sbar2 = wts @ S @ wts
    lam_u, _, cand = _block._union_gaps(nodes, weights, wts)
    every = []
    for g in cand:
        L = _block._Local(nodes, weights, wts, S / sbar2, 0.5 * (lam_u[g] + lam_u[g + 1]), lam_u[g + 1] - lam_u[g])
        every.append(_block._gap_max(L)[0] * L.delta ** 2)
    assert r.t_c == pytest.approx(min(every), rel=1e-12)


def test_two_atom_closing_time_classification_and_analytic_gap():
    r = free.block_caustic(TWO, ONE)
    assert r.t_c == 1.0 and r.kind == "cusp" and r.x_star == 0.0
    h = free.block_caustic(TWO, ONE, t=0.5)
    assert h.kind == "fold"
    v = (2.5 - math.sqrt(2.5 ** 2 - 2.0)) / 2                 # (u² − 1)² = t(u² + 1) at t = 1/2
    u = math.sqrt(v)
    half = u + 0.5 * u / (u * u - 1)
    assert -h.edges[0] == pytest.approx(half, rel=1e-10) and h.edges[1] == pytest.approx(half, rel=1e-10)
    assert h.gap_width == pytest.approx(2 * half / 2.0, rel=1e-10)


def test_edge_exponents_one_half_fold_one_third_cusp():
    assert free.block_caustic(TWO, ONE, t=0.5).edge_exponent == pytest.approx(0.5, abs=1e-3)
    assert free.block_caustic(TWO, ONE).edge_exponent == pytest.approx(1 / 3, abs=1e-3)
    r = free.block_caustic(NU_BLOCKS, NU_S)
    assert r.kind == "cusp" and r.edge_exponent == pytest.approx(1 / 3, abs=2e-3)
    f = free.block_caustic(NU_BLOCKS, NU_S, t=0.5 * r.t_c)
    assert f.kind == "fold" and f.edge_exponent == pytest.approx(0.5, abs=1e-2)


def test_root_splitting_just_below_t_c_is_still_a_cusp():
    r = free.block_caustic(TWO, ONE, t=1.0 - 1e-12)
    assert r.kind == "cusp"


def test_nonuniform_profile_value_units_and_independent_closing_check():
    r = free.block_caustic(NU_BLOCKS, NU_S)
    w = np.array([2, 3]) / 5
    assert r.sigma_bar2 == pytest.approx(w @ NU_S @ w, rel=1e-15)
    assert r.t_c == pytest.approx(0.05757347211112371 * r.sigma_bar2, rel=1e-10)
    assert r.multiplier_c == pytest.approx(0.05757347211112371, rel=1e-10)
    assert r.residual <= 1e-12
    ok, _ = _block._closing_certificate(NU_BLOCKS, NU_S, r.t_c, r.x_star, n=801)
    assert ok


def test_closing_is_the_top_of_the_edge_curve_not_the_latest_first_entry():
    """In this profile the right gap edge first moves left, then right: points near the closing enter
    the spectrum and leave it again.  The first entry of x_star is well before t_c, yet the gap is
    still open just below t_c."""
    r = free.block_caustic(NU_BLOCKS, NU_S)
    nodes, weights, sizes = _block._parse_blocks(NU_BLOCKS)
    wts = sizes / sizes.sum()
    L = _block._Local(nodes, weights, wts, NU_S / r.sigma_bar2, 0.95, 0.1)
    first_entry = _block._fold_at(L, (r.x_star - 0.95) / 0.1)[0] * 0.01
    assert first_entry < 0.95 * r.t_c
    near = free.block_caustic(NU_BLOCKS, NU_S, t=r.t_c * (1 - 1e-3))
    lo, hi = near.edges
    mid = (0.5 * (lo + hi) - 0.95) / 0.1
    assert lo < hi
    assert _block._density_real(L, [mid], r.t_c * (1 - 1e-3) / 0.01)[0] < 1e-9


def test_closing_certificate_rejects_planted_faults():
    cases = [(NU_BLOCKS, NU_S), (TWO, ONE)]
    misses, false_rejects = 0, 0
    for blocks, S in cases:
        r = free.block_caustic(blocks, S)
        false_rejects += int(not _block._closing_certificate(blocks, S, r.t_c, r.x_star, n=801)[0])
        for t_bad, x_bad in [(r.t_c * 1.05, r.x_star), (r.t_c * 0.95, r.x_star),
                             (r.t_c, r.x_star + 0.3 * r.scale)]:
            misses += int(_block._closing_certificate(blocks, S, t_bad, x_bad, n=801)[0])
    assert misses == 0 and false_rejects == 0


def test_gap_edges_are_where_the_density_vanishes():
    r = free.block_caustic(NU_BLOCKS, NU_S, t=None)
    f = free.block_caustic(NU_BLOCKS, NU_S, t=0.6 * r.t_c)
    nodes, weights, sizes = _block._parse_blocks(NU_BLOCKS)
    wts = sizes / sizes.sum()
    L = _block._Local(nodes, weights, wts, NU_S / r.sigma_bar2, 0.95, 0.1)
    lo, hi = ((np.array(f.edges) - 0.95) / 0.1)
    width = hi - lo
    xs = np.array([lo - 1e-3 * width, lo + 1e-3 * width, 0.5 * (lo + hi), hi - 1e-3 * width, hi + 1e-3 * width])
    rho = _block._density_real(L, xs, 0.6 * r.t_c / 0.01)
    assert rho[0] > 1e-4 and rho[4] > 1e-4 and np.all(rho[1:4] < 1e-9)


def test_horizon_gapless_and_beyond_horizon_kinds():
    assert free.block_caustic(TWO, ONE, t_max=0.5).kind == "beyond_horizon"
    keep = free.block_caustic(TWO, ONE, t_max=1.0)
    assert keep.t_c == 1.0 and keep.kind == "cusp"
    edge = free.block_caustic(TWO, ONE, t_max=np.nextafter(1.0, 0.0))
    assert edge.t_c == math.inf and edge.kind == "beyond_horizon"
    after = free.block_caustic(TWO, ONE, t=1.5)
    assert after.kind == "gapless" and after.gap_width == 0.0
    single = free.block_caustic([np.array([0.7])], ONE)
    assert single.kind == "gapless" and single.t_c == math.inf
    zero = free.block_caustic(NU_BLOCKS, np.zeros((2, 2)))
    assert zero.kind == "beyond_horizon" and zero.t_c == math.inf


def test_caustic_scale_shift_and_permutation_laws():
    r = free.block_caustic(NU_BLOCKS, NU_S)
    a = 2.0
    ra = free.block_caustic([a * b for b in NU_BLOCKS], a * a * NU_S)
    assert ra.t_c == a * a * r.t_c
    rs = free.block_caustic([b + 0.37 for b in NU_BLOCKS], NU_S)
    assert rs.t_c == pytest.approx(r.t_c, rel=1e-12)
    rp = free.block_caustic(NU_BLOCKS[::-1], NU_S[::-1, ::-1])
    assert rp.t_c == pytest.approx(r.t_c, rel=1e-12)
    rt = free.block_caustic([-1.0 * b for b in NU_BLOCKS], NU_S)
    assert rt.t_c == pytest.approx(r.t_c, rel=1e-12)


def test_caustic_planted_input_faults_raise_typed_errors(fake_tensor):
    faults = [
        (lambda: free.block_caustic(TWO, -ONE), E.DomainError),
        (lambda: free.block_caustic(NU_BLOCKS, np.array([[0.2, 1.0], [0.9, 0.1]])), E.DomainError),
        (lambda: free.block_caustic([np.array([[1.0, 2.0], [0.0, 1.0]])], ONE), E.NotHermitian),
        (lambda: free.block_caustic(TWO, ONE, t=0.0), E.InvalidArgument),
        (lambda: free.block_caustic(TWO, ONE, t_max=-1.0), E.InvalidArgument),
        (lambda: free.block_caustic(TWO, ONE, cusp_rtol=1.0), E.InvalidArgument),
        (lambda: free.block_caustic(np.ones((2, 2, 2)), np.eye(2)), E.ShapeError),
        (lambda: free.block_caustic([fake_tensor(np.array([-1.0, 1.0]))], ONE), E.BackendMismatch),
    ]
    missed = []
    for i, (call, code) in enumerate(faults):
        try:
            call()
            missed.append(i)
        except code:
            pass
    assert missed == []
