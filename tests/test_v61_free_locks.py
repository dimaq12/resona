"""Lock tests of free.block_subordination and free.block_caustic: numeric-risk lattice cells and guards,
essential parameters, invariance laws, documented consequences and the partitions of profile and kind."""
from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest

from resona import free
from resona._core import errors as E
from resona._core._block_stieltjes import dyson_residual, variance_operator
from resona.free import _block

AXES = ("batched_nd", "complex_dtype", "torch_passthrough", "callable_linear_op", "rank_deficient",
        "rectangular_tall", "rectangular_wide", "tiny_scale_1e-30", "huge_scale_1e30", "edge_1x1",
        "non_normal_jordan", "clustered_multiplicity", "caustic_boundary", "nonsmooth_clarke_saddle",
        "rank_exceeds_memory")
STATUS = {
    "free.block_subordination": "GSGNSNNSSSGSSNN",
    "free.block_caustic":       "GNGNSNNSSSGSSNN",
}
CELLS = {
    "free.block_subordination": [
        ("complex_dtype", "rank_deficient", "tiny_scale_1e-30", "edge_1x1", "caustic_boundary"),
        ("complex_dtype", "rank_deficient", "tiny_scale_1e-30", "clustered_multiplicity", "caustic_boundary"),
        ("complex_dtype", "rank_deficient", "huge_scale_1e30", "edge_1x1", "caustic_boundary"),
        ("complex_dtype", "rank_deficient", "huge_scale_1e30", "clustered_multiplicity", "caustic_boundary"),
    ],
    "free.block_caustic": [
        ("rank_deficient", "tiny_scale_1e-30", "edge_1x1", "caustic_boundary"),
        ("rank_deficient", "tiny_scale_1e-30", "clustered_multiplicity", "caustic_boundary"),
        ("rank_deficient", "huge_scale_1e30", "edge_1x1", "caustic_boundary"),
        ("rank_deficient", "huge_scale_1e30", "clustered_multiplicity", "caustic_boundary"),
    ],
}
FORBIDDEN = [frozenset(p) for p in (
    ("rectangular_tall", "rectangular_wide"), ("tiny_scale_1e-30", "huge_scale_1e30"),
    ("edge_1x1", "rectangular_tall"), ("edge_1x1", "rectangular_wide"),
    ("edge_1x1", "non_normal_jordan"), ("edge_1x1", "clustered_multiplicity"),
    ("callable_linear_op", "batched_nd"))]
PROFILE = np.array([[0.6, 0.3, 0.2], [0.3, 0.9, 0.4], [0.2, 0.4, 0.5]])


def _maximal(fn):
    S = [AXES[i] for i, c in enumerate(STATUS[fn]) if c == "S"]
    import itertools
    out = []
    for k in range(len(S), -1, -1):
        for comb in itertools.combinations(S, k):
            c = frozenset(comb)
            if not any(f <= c for f in FORBIDDEN) and not any(c <= o for o in out):
                out.append(c)
    return sorted(out, key=lambda c: sorted(c))


@pytest.mark.parametrize("fn", sorted(STATUS))
def test_cells_are_the_maximal_feasible_supported_sets(fn):
    assert sorted(_maximal(fn), key=lambda c: sorted(c)) == sorted((frozenset(c) for c in CELLS[fn]),
                                                                   key=lambda c: sorted(c))


def _blocks(cell, a=1.0):
    """Three blocks carrying the axes of the cell, scaled by a."""
    rng = np.random.default_rng(1)
    if "complex_dtype" in cell:
        Q, _ = np.linalg.qr(rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))
        b0 = (Q * np.array([-1.0, -0.7, -0.4])) @ Q.conj().T
        b0 = 0.5 * (b0 + b0.conj().T)
    else:
        b0 = np.diag([-1.0, -0.7, -0.4])
    b1 = np.array([[0.6, 0.6], [0.6, 0.6]]) if "rank_deficient" in cell else np.diag([0.9, 1.4])
    if "edge_1x1" in cell:
        b2 = np.array([[2.0]])
    elif "clustered_multiplicity" in cell:
        b2 = np.diag([2.0, 2.0, 2.0, 2.3])
    else:
        b2 = np.diag([2.0, 2.3])
    return [a * b0, a * b1, a * b2]


def _scale(cell):
    return 1e-30 if "tiny_scale_1e-30" in cell else 1e30 if "huge_scale_1e30" in cell else 1.0


@pytest.mark.parametrize("cell", CELLS["free.block_subordination"], ids=lambda c: "+".join(c))
def test_block_subordination_cell(cell):
    a = _scale(cell)
    base = _blocks(cell)
    c = free.block_caustic(base, PROFILE)
    S_c = PROFILE * (c.t_c / c.sigma_bar2)                 # the profile at which a gap closes
    zs = np.array([0.3 + 0.2j, 1.2 + 0.05j, c.x_star + 1e-6j]) if "caustic_boundary" in cell else \
        np.array([0.3 + 0.2j, 1.2 + 0.05j])
    r1 = free.block_subordination(base, zs, variance_profile=S_c)
    ra = free.block_subordination(_blocks(cell, a), a * zs, variance_profile=a * a * S_c)
    np.testing.assert_allclose(ra.G[:, :2] * a, r1.G[:, :2], rtol=1e-12)
    np.testing.assert_allclose(ra.G * a, r1.G, rtol=1e-8)       # the boundary point converges slowly
    nodes, weights, sizes = _block._parse_blocks(base)
    W = variance_operator(S_c, sizes)
    np.testing.assert_allclose(dyson_residual(nodes, weights, W, zs, r1.G), r1.cert.residual, rtol=1e-10)
    assert np.all(r1.cert.herglotz) and np.all(r1.density >= 0)
    ok = r1.cert.converged
    assert np.all(r1.cert.residual[ok] <= 1e-10)
    assert np.all(ok | r1.cert.stalled | (r1.cert.iterations == 2000))
    assert ok[:2].all()


@pytest.mark.parametrize("cell", CELLS["free.block_caustic"], ids=lambda c: "+".join(c))
def test_block_caustic_cell(cell):
    a = _scale(cell)
    r1 = free.block_caustic(_blocks(cell), PROFILE)
    ra = free.block_caustic(_blocks(cell, a), a * a * PROFILE)
    assert math.isfinite(r1.t_c) and ra.t_c == pytest.approx(a * a * r1.t_c, rel=1e-12)
    assert ra.kind == r1.kind == "cusp"
    # caustic boundary: the horizon exactly at t_c keeps it, one ulp below loses it
    assert free.block_caustic(_blocks(cell, a), a * a * PROFILE, t_max=ra.t_c).t_c == ra.t_c
    below = free.block_caustic(_blocks(cell, a), a * a * PROFILE, t_max=np.nextafter(ra.t_c, 0.0))
    assert below.t_c == math.inf and below.kind == "beyond_horizon"


@pytest.fixture
def device_tensor(monkeypatch):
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


Z1 = np.array([0.3 + 0.1j])
GUARDS = [
    ("free.block_subordination", "batched_nd",
     lambda T: free.block_subordination(np.ones((2, 3, 3)), Z1, variance_profile=np.eye(2)), E.ShapeError),
    ("free.block_subordination", "torch_passthrough",
     lambda T: free.block_subordination([T(np.eye(2))], Z1, variance_profile=np.eye(1)), E.BackendMismatch),
    ("free.block_subordination", "non_normal_jordan",
     lambda T: free.block_subordination([np.array([[1.0, 1.0], [0.0, 1.0]])], Z1, variance_profile=np.eye(1)),
     E.NotHermitian),
    ("free.block_caustic", "batched_nd",
     lambda T: free.block_caustic(np.ones((2, 3, 3)), np.eye(2)), E.ShapeError),
    ("free.block_caustic", "torch_passthrough",
     lambda T: free.block_caustic([T(np.array([-1.0, 1.0]))], np.eye(1)), E.BackendMismatch),
    ("free.block_caustic", "non_normal_jordan",
     lambda T: free.block_caustic([np.array([[1.0, 1.0], [0.0, 1.0]])], np.eye(1)), E.NotHermitian),
]


@pytest.mark.parametrize("fn, axis, call, code", GUARDS, ids=[f"{g[0]}-{g[1]}" for g in GUARDS])
def test_guarded_axis_raises_its_code(fn, axis, call, code, device_tensor):
    assert STATUS[fn][AXES.index(axis)] == "G"
    with pytest.raises(code):
        call(device_tensor)


def test_every_guard_is_listed():
    listed = {(f, a) for f, a, _, _ in GUARDS}
    want = {(fn, AXES[i]) for fn in STATUS for i, c in enumerate(STATUS[fn]) if c == "G"}
    assert want == listed


# ----------------------------------------------------------------------------- essential parameters
EIGS = [np.array([-1.0, -0.8, -0.9]), np.array([1.0, 1.2]), np.array([0.9, 1.1, 1.3, -1.1])]
Z = np.array([0.3 + 0.05j, 1.0 + 0.01j, -2 + 0.2j])
S1 = np.full((3, 3), 1.0)
SG = np.array([[0.2, 1.0, 0.3], [1.0, 0.1, 0.5], [0.3, 0.5, 0.7]])
TWO = [np.array([-1.0, 1.0])]
ONE = np.array([[1.0]])


def _differ(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape != b.shape or not np.array_equal(a, b)


def test_every_block_subordination_parameter_is_essential():
    G = free.block_subordination(EIGS, Z, variance_profile=S1).G
    assert _differ(G, free.block_subordination([e + 0.1 for e in EIGS], Z, variance_profile=S1).G)
    assert _differ(G, free.block_subordination(EIGS, Z, variance_profile=SG).G)
    assert _differ(G, free.block_subordination(EIGS, Z + 0.1, variance_profile=S1).G)
    assert _differ(G, free.block_subordination(EIGS, Z, variance_profile=S1, rtol=1e-3).G)
    assert _differ(G, free.block_subordination(EIGS, Z, variance_profile=S1, iters=3).G)


def test_every_block_caustic_parameter_is_essential():
    base = free.block_caustic(TWO, ONE)
    nu = free.block_caustic([np.array([-1.0, -0.8]), np.array([1.0, 1.2, 0.9])], np.array([[0.2, 1.0], [1.0, 0.1]]))
    assert base.t_c != nu.t_c                                                       # A_blocks
    two_blocks = [np.array([-1.0, 0.5]), np.array([1.0, 2.0])]
    assert free.block_caustic(two_blocks, np.array([[1.0, 0.2], [0.2, 0.5]])).t_c != \
        free.block_caustic(two_blocks, np.array([[1.0, 0.6], [0.6, 0.5]])).t_c      # variance_profile
    assert base.kind != free.block_caustic(TWO, ONE, t=0.5).kind                    # t
    assert base.kind != free.block_caustic(TWO, ONE, t_max=0.5).kind                # t_max
    assert base.gap_width != free.block_caustic(TWO, ONE, cusp_rtol=1e-3).gap_width  # cusp_rtol


# ----------------------------------------------------------------------------- invariance laws
def test_law_block_scale():
    r = free.block_subordination(EIGS, Z, variance_profile=SG)
    ra = free.block_subordination([2 * e for e in EIGS], 2 * Z, variance_profile=4 * SG)
    assert np.max(np.abs(ra.G - r.G / 2)) == 0.0


def test_law_block_perm():
    perm = [2, 0, 1]
    rp = free.block_subordination([EIGS[i] for i in perm], Z, variance_profile=SG[np.ix_(perm, perm)])
    rq = free.block_subordination(EIGS, Z, variance_profile=SG)
    assert np.max(np.abs(rp.G - rq.G[perm])) <= 1e-15


def test_law_caustic_scale():
    assert free.block_caustic([2 * TWO[0]], 4 * ONE).t_c == 4 * free.block_caustic(TWO, ONE).t_c
    r = free.block_caustic(EIGS, SG)
    assert free.block_caustic([3 * e for e in EIGS], 9 * SG).t_c == pytest.approx(9 * r.t_c, rel=1e-12)


def test_law_caustic_shift():
    assert free.block_caustic([TWO[0] + 0.37], ONE).t_c == free.block_caustic(TWO, ONE).t_c
    r = free.block_caustic(EIGS, SG)
    assert free.block_caustic([e - 5.0 for e in EIGS], SG).t_c == pytest.approx(r.t_c, rel=1e-11)


# ----------------------------------------------------------------------------- documented consequences
def test_unique_fixed_point_from_the_contraction():
    """The averaged map contracts the hyperbolic metric: the solution does not depend on the batch
    the point is solved in, and the observed factor is below one."""
    zz = np.array([0.05 + 0.02j])
    one = free.block_subordination(EIGS, zz, variance_profile=SG)
    many = free.block_subordination(EIGS, np.concatenate([Z, zz]), variance_profile=SG)
    assert np.max(np.abs(one.G[:, 0] - many.G[:, -1])) <= 1e-12
    assert one.cert.contraction[0] < 1


def test_uniform_profile_equals_scalar_pastur():
    import warnings
    allx = np.concatenate(EIGS)
    r = free.block_subordination(EIGS, Z, variance_profile=np.full((3, 3), 0.7))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = [free.pastur_subordination(lambda zz: np.mean(1.0 / (zz - allx)), z, 0.7, tol=1e-14) for z in Z]
    assert np.max(np.abs(r.g - np.array(ref)) / np.abs(ref)) <= 2e-12


# ----------------------------------------------------------------------------- partitions
@pytest.mark.parametrize("S, accepted", [
    (np.array([[1.0, 0.2], [0.2, 0.5]]), True),
    (np.array([[1.0, -0.2], [-0.2, 0.5]]), False),
    (np.array([[1.0, -0.2], [0.3, 0.5]]), False),
    (np.array([[1.0, 0.2], [0.3, 0.5]]), False),
])
def test_profile_partition(S, accepted):
    blocks = [np.array([-1.0, 0.5]), np.array([1.0, 2.0])]
    for call in (lambda: free.block_subordination(blocks, Z, variance_profile=S),
                 lambda: free.block_caustic(blocks, S)):
        if accepted:
            call()
        else:
            with pytest.raises(E.DomainError):
                call()


def test_kind_partition_every_member_is_reached():
    kinds = {
        free.block_caustic(TWO, ONE, t=0.5).kind,                      # resolved gap, closes within
        free.block_caustic(TWO, ONE).kind,                             # zero gap at t_c
        free.block_caustic(TWO, ONE, t=1.0 - 1e-9).kind,               # below resolution
        free.block_caustic([np.array([0.3, 0.3])], ONE).kind,          # gapless at 0
        free.block_caustic(TWO, ONE, t_max=0.1).kind,                  # never within the horizon
    }
    assert kinds == {"fold", "cusp", "gapless", "beyond_horizon"}
    assert free.block_caustic(TWO, ONE, t=1.0 - 1e-9).kind == "cusp"
