"""Numeric-risk lattice lock: every maximal cell over the 15 risk axes, and every guard.

For each audited 6.0 function every axis is declared supported (S), guarded (G)
or structurally impossible (N).  A combination of supported axes is covered when
some test cell contains it; the minimal uncovered (blind) combinations are the
minimal transversals of {S_f minus C : C a cell} (Berge duality).  The cells
below are the maximal feasible subsets of S_f, so the blind family is empty by
construction; ``test_lattice_has_no_blind_zone`` re-derives that with two
independent dualisers, and every cell is then executed on the live API with all
of its axes at once.  Each guarded axis has one test that the typed error is
raised.  Cells containing ``torch_passthrough`` run once on numpy and once on
torch (skipped when torch is not installed).
"""
from __future__ import annotations

import itertools
import math
import sys
import types
import warnings
from fractions import Fraction

import numpy as np
import pytest

from resona import algebra, defect, dynamics, free, operator, rmt, solve
from resona._core import errors as E

AXES = ("batched_nd", "complex_dtype", "torch_passthrough", "callable_linear_op", "rank_deficient",
        "rectangular_tall", "rectangular_wide", "tiny_scale_1e-30", "huge_scale_1e30", "edge_1x1",
        "non_normal_jordan", "clustered_multiplicity", "caustic_boundary", "nonsmooth_clarke_saddle",
        "rank_exceeds_memory")
FORBIDDEN = [frozenset(p) for p in (
    ("rectangular_tall", "rectangular_wide"), ("tiny_scale_1e-30", "huge_scale_1e30"),
    ("edge_1x1", "rectangular_tall"), ("edge_1x1", "rectangular_wide"),
    ("edge_1x1", "non_normal_jordan"), ("edge_1x1", "clustered_multiplicity"),
    ("callable_linear_op", "batched_nd"))]
#            axis:  0123456789ABCDE
STATUS = {
    "algebra.polar":                 "SSSGSSSSSSNSNNS",
    "algebra.joint_diag":            "SSSGSNNSSSSSNNN",
    "rmt.shrink_singular":           "SSSGSSSSSGNSNNN",
    "rmt.clean_covariance":          "SSSGSNNSSGNSNNN",
    "rmt.dyson_ensemble":            "GNGNNNNNNSNNNNN",
    "dynamics.koopman":              "GSSNSSSSSGSSNNS",
    "free.caustic_time":             "GNGNNNNSSSNSSNN",
    "solve.nonsmooth_ravine":        "NGGNNNNSSSNNNSS",
    "solve.rayleigh_polish":         "GSGSSNNSSSSSNNN",
    "solve.polynomial_roots_exact":  "NSNNNNNSSSNSNNN",
    "operator.probe":                "GSSSSNNSSSSSNNS",
    "defect.sigma_min":              "GSGSSSSSSSSSNNN",
}


def _feasible(axes):
    return not any(f <= axes for f in FORBIDDEN)


def maximal_cells(fn):
    S = [AXES[i] for i, c in enumerate(STATUS[fn]) if c == "S"]
    out = []
    for k in range(len(S), -1, -1):
        for comb in itertools.combinations(S, k):
            c = frozenset(comb)
            if _feasible(c) and not any(c <= o for o in out):
                out.append(c)
    return sorted(out, key=lambda c: sorted(c))


def _minimal(family):
    fam = sorted(set(family), key=len)
    out = []
    for x in fam:
        if not any(y <= x for y in out):
            out.append(x)
    return out


def _transversals_exhaustive(edges, universe):
    tr = []
    for k in range(len(universe) + 1):
        for comb in itertools.combinations(sorted(universe), k):
            t = frozenset(comb)
            if all(e & t for e in edges):
                tr.append(t)
    return sorted(_minimal(tr), key=sorted)


def _transversals_berge(edges):
    tr = [frozenset()]
    for e in edges:
        nxt = []
        for t in tr:
            nxt += [t] if t & e else [t | {v} for v in e]
        tr = _minimal(nxt)
    return sorted(tr, key=sorted)


@pytest.mark.parametrize("fn", sorted(STATUS))
def test_lattice_has_no_blind_zone(fn):
    S = frozenset(AXES[i] for i, c in enumerate(STATUS[fn]) if c == "S")
    assert "U" not in STATUS[fn]
    cells = maximal_cells(fn)
    edges = [S - c for c in cells]
    t1, t2 = _transversals_exhaustive(edges, S), _transversals_berge(edges)
    assert t1 == t2
    blind = [t for t in t1 if t and _feasible(t)]
    assert blind == []
    # negative control: dropping any one cell opens a blind zone
    for j in range(len(cells)):
        rest = [S - c for i, c in enumerate(cells) if i != j]
        if not rest:
            continue
        assert [t for t in _transversals_berge(rest) if t and _feasible(t)]


def test_cell_count_is_the_locked_one():
    assert sum(len(maximal_cells(fn)) for fn in STATUS) == 45
    assert sum(STATUS[fn].count("G") for fn in STATUS) == 19


# ----------------------------------------------------------------------------- helpers
def _scale(cell):
    return 1e-30 if "tiny_scale_1e-30" in cell else 1e30 if "huge_scale_1e30" in cell else 1.0


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def _orth(n, rng, cplx=False):
    Z = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    Q, R = np.linalg.qr(Z)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def _torch():
    return pytest.importorskip("torch")


def _to(x, backend):
    if backend == "numpy":
        return x
    return _torch().from_numpy(np.ascontiguousarray(x))


def _np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _assert_backend(x, backend):
    if backend == "torch":
        assert type(x).__module__.startswith("torch"), type(x)


def _low_rank(m, n, svals, rng, cplx):
    k = len(svals)
    U = _orth(m, rng, cplx)[:, :k]
    V = _orth(n, rng, cplx)[:, :k]
    return (U * np.asarray(svals, float)) @ V.conj().T


# ----------------------------------------------------------------------------- cell drivers
def run_polar(cell, backend, rng):
    a = _scale(cell)
    cplx = "complex_dtype" in cell
    m, n = (1, 1) if "edge_1x1" in cell else (9, 5) if "rectangular_tall" in cell else \
        (5, 9) if "rectangular_wide" in cell else (6, 6)
    p = min(m, n)
    if "clustered_multiplicity" in cell:
        sv = [3.0, 3.0, 3.0, 1.0, 1.0][:p]
    else:
        sv = list(np.linspace(3.0, 1.0, p))
    if "rank_deficient" in cell:
        sv = sv[:max(p - 2, 0)]                 # 1×1: the zero matrix
    B = 2 if "batched_nd" in cell else 1
    X0 = np.stack([_low_rank(m, n, sv, rng, cplx) if sv else np.zeros((m, n), complex if cplx else float)
                   for _ in range(B)])
    if "batched_nd" not in cell:
        X0 = X0[0]
    X = a * X0
    r = algebra.polar(_to(X, backend))
    r0 = algebra.polar(X0)
    _assert_backend(r.factor, backend)
    Uf, P = _np(r.factor), _np(r.P)
    assert Uf.shape == X.shape and r.certificate.accept
    assert np.all(np.isfinite(Uf)) and np.all(np.isfinite(P))
    nx = max(float(np.linalg.norm(X)), 1e-300 * a)
    assert np.linalg.norm(Uf @ P - X) <= 1e-12 * nx + 1e-300
    assert _rel(P, a * _np(r0.P)) <= 1e-12 or np.linalg.norm(X0) == 0
    if "rank_exceeds_memory" in cell:
        # subspace solver with a sketch at least as wide as the matrix
        rr = algebra.polar(_to(X, backend), denoise="optshrink", solver="randomized", rank=p + 3)
        _assert_backend(rr.factor, backend)
        assert rr.certificate.accept and np.all(np.isfinite(_np(rr.factor)))
        assert np.all(np.asarray(_np(rr.rank)) <= p)


def run_joint_diag(cell, backend, rng):
    a = _scale(cell)
    cplx = "complex_dtype" in cell
    n = 1 if "edge_1x1" in cell else 5
    K = 3
    B = 2 if "batched_nd" in cell else 1

    def stack():
        if "non_normal_jordan" in cell:
            # commuting non-normal pair with one repeated eigenvalue: J and J²
            J = 0.7 * np.eye(n) + np.diag(np.ones(n - 1), 1)
            if "rank_deficient" in cell:
                J = J - 0.7 * np.eye(n)                     # nilpotent: singular
            ops = np.stack([J, J @ J, np.eye(n)]).astype(complex if cplx else float)
            return ops
        Q = _orth(n, rng, cplx)
        d = rng.standard_normal((K, n))
        if "clustered_multiplicity" in cell:
            d[:, 1:3] = d[:, [1]]
        if "rank_deficient" in cell and n > 1:
            d[:, -1] = 0.0
        if n == 1 and "rank_deficient" in cell:
            d[:] = 0.0
        return np.stack([(Q * dk) @ Q.conj().T for dk in d])

    ops0 = np.stack([stack() for _ in range(B)]) if B > 1 else stack()
    ops = a * ops0
    uni = cplx                                          # complex stacks: the unitary (normal) mode
    r = algebra.joint_diag(_to(ops, backend), unitary=uni)
    _assert_backend(r.basis, backend)
    U, D = _np(r.basis), _np(r.diagonals)
    assert np.all(np.isfinite(U)) and np.all(np.isfinite(D))
    assert r.certificate.ratios["orthogonality"] <= 1.0
    if "non_normal_jordan" in cell:
        # no joint eigenbasis exists: the record must say so in its own fields, never by raising
        Uu = U.reshape((-1, n, n))
        opsf = ops.reshape((-1, K, n, n))
        for i in range(Uu.shape[0]):
            H = opsf[i] if uni else 0.5 * (opsf[i] + np.swapaxes(opsf[i], -1, -2).conj())
            M = Uu[i].conj().T @ H @ Uu[i]
            off = M - np.einsum("kii->ki", M)[..., None] * np.eye(n)
            claimed = np.ravel(r.off_F)[i]
            assert abs(np.sqrt(np.sum(np.abs(off) ** 2)) - claimed) <= 1e-8 * max(np.abs(H).max(), 1e-300)
        ru = algebra.joint_diag(_to(ops, backend), unitary=True)
        assert np.all(np.isfinite(_np(ru.basis)))
        assert np.all(np.ravel(ru.off_F) > 0) or n == 1
        return
    assert r.certificate.accept
    assert np.all(np.ravel(r.off_F) <= 1e-8 * a * max(np.abs(ops0).max(), 1e-300) + 1e-300)
    assert np.all(np.ravel(r.converged))


def run_shrink(cell, backend, rng):
    a = _scale(cell)
    cplx = "complex_dtype" in cell
    m, n = (60, 30) if "rectangular_tall" in cell else (30, 60) if "rectangular_wide" in cell else (40, 40)
    sv = [8.0, 8.0, 8.0] if "clustered_multiplicity" in cell else [9.0, 6.0, 4.0]
    if "rank_deficient" not in cell:
        sv = sv + [3.0]
    B = 2 if "batched_nd" in cell else 1

    def one():
        S = _low_rank(m, n, sv, rng, cplx)
        Z = rng.standard_normal((m, n)) + (1j * rng.standard_normal((m, n)) if cplx else 0)
        return S + 0.1 * Z / (np.sqrt(2) if cplx else 1)

    X0 = np.stack([one() for _ in range(B)]) if B > 1 else one()
    out = rmt.shrink_singular(_to(a * X0, backend))
    _assert_backend(out, backend)
    out = _np(out)
    ref = rmt.shrink_singular(X0)
    assert out.shape == X0.shape and out.dtype == X0.dtype
    assert _rel(out, a * ref) <= 1e-12
    if B > 1:
        assert _rel(ref[1], rmt.shrink_singular(X0[1])) <= 1e-13
    for M in ref.reshape((-1, m, n)):
        assert np.linalg.matrix_rank(M, tol=1e-8 * np.linalg.norm(M, 2)) <= len(sv)


def run_clean_covariance(cell, backend, rng):
    a = _scale(cell)
    cplx = "complex_dtype" in cell
    N = 40
    T = 30 if "rank_deficient" in cell else 120          # N > T: a singular sample covariance
    cv = np.r_[np.ones(N // 2), 3.0 * np.ones(N - N // 2)] if "clustered_multiplicity" in cell \
        else np.linspace(0.5, 3.0, N)
    B = 2 if "batched_nd" in cell else 1

    def one():
        Q = _orth(N, rng, cplx)
        Z = rng.standard_normal((N, T)) + (1j * rng.standard_normal((N, T)) if cplx else 0)
        X = (Q * np.sqrt(cv)) @ Z / (np.sqrt(2) if cplx else 1)
        return X @ X.conj().T / T

    C0 = np.stack([one() for _ in range(B)]) if B > 1 else one()
    q = N / T
    r = rmt.clean_covariance(_to(a * C0, backend), q)
    _assert_backend(r.matrix, backend)
    M = _np(r.matrix)
    r0 = rmt.clean_covariance(C0, q)
    assert _rel(M, a * r0.matrix) <= 1e-10
    assert np.allclose(M, np.swapaxes(M, -1, -2).conj(), atol=1e-12 * np.abs(M).max())
    if "rank_deficient" in cell:
        with pytest.raises(E.DomainError):
            rmt.clean_covariance(_to(a * C0, backend), q, inverse=True)
        # the structural zeros stay zero
        ev = np.sort(_np(r.eigenvalues), axis=-1)
        assert np.all(ev[..., :N - T] <= 1e-10 * a * cv.max())
        return
    for prec in ("reciprocal", "zeta"):
        ri = rmt.clean_covariance(_to(a * C0, backend), q, inverse=True, precision=prec)
        _assert_backend(ri.matrix, backend)
        r0i = rmt.clean_covariance(C0, q, inverse=True, precision=prec)
        assert _rel(_np(ri.matrix), r0i.matrix / a) <= 1e-10
        assert np.all(np.linalg.eigvalsh(r0i.matrix) > 0)


def _trajectory(n_feat, T, rng, cell):
    if "non_normal_jordan" in cell:
        A = 0.9 * np.eye(4) + 0.3 * np.diag(np.ones(3), 1)        # one Jordan block, λ = 0.9 (×4)
    else:
        lam = [0.95, 0.95, 0.8, 0.6] if "clustered_multiplicity" in cell else [0.95, 0.85, 0.7, 0.5]
        A = _orth(4, rng) @ np.diag(lam) @ _orth(4, rng).T
    if "clustered_multiplicity" in cell and "non_normal_jordan" in cell:
        A = np.block([[A, np.zeros((4, 2))], [np.zeros((2, 4)), 0.9 * np.eye(2)]])   # 0.9 with multiplicity 6
    k = A.shape[0]
    x = rng.standard_normal(k) + 2.0
    Z = [x]
    for _ in range(T - 1):
        x = A @ x
        Z.append(x)
    Z = np.array(Z).T
    rank = k - 1 if "rank_deficient" in cell else k
    P = rng.standard_normal((n_feat, rank)) @ rng.standard_normal((rank, k))
    S = P @ Z
    if "complex_dtype" in cell:
        S = S * np.exp(0.3j) + 1j * 0.1 * (rng.standard_normal((n_feat, rank)) @ rng.standard_normal((rank, k))) @ Z
    return S, A


def run_koopman(cell, backend, rng):
    a = _scale(cell)
    n_feat, T = (40, 16) if "rectangular_tall" in cell else (6, 40)
    S0, A = _trajectory(n_feat, T, rng, cell)
    kw = dict(affine=False)
    if "rank_exceeds_memory" in cell:
        kw["rank"] = T + 5                              # a rank cap above n_times
    r = dynamics.koopman(_to(a * S0, backend), **kw)
    r0 = dynamics.koopman(S0, **kw)
    _assert_backend(r.basis, backend)
    assert r.certificate.accept and r0.certificate.accept
    assert r.rank == r0.rank <= min(n_feat, T - 1)
    # the projected propagator U M Uᴴ is gauge free and scale invariant (linear dynamics)
    U, M = _np(r.basis), _np(r.M)
    K, K0 = U @ M @ U.conj().T, r0.basis @ r0.M @ r0.basis.conj().T
    assert _rel(K, K0) <= 1e-8
    true = np.linalg.eigvals(A)
    mult = np.asarray(_np(r.multipliers))
    for lam in mult[np.abs(mult) > 1e-6]:
        tol = 2e-3 if "non_normal_jordan" in cell else 1e-6
        assert np.min(np.abs(true - lam)) <= tol


def run_caustic(cell, backend, rng):
    a = _scale(cell)
    if "edge_1x1" in cell:
        meas = (np.array([0.7]), np.array([1.0]))
        r = free.caustic_time((a * meas[0], meas[1]))
        assert r.t_c == math.inf and r.gapless
        base_lam, base_w = np.array([-1.0, 1.0]), np.array([0.5, 0.5])
    else:
        # three clustered atoms (merged), a gap, two atoms
        base_lam = np.array([-1.0, -1.0, -1.0, 0.5, 2.0])
        base_w = np.array([0.1, 0.1, 0.1, 0.3, 0.4])
        merged = free.caustic_time((np.array([-1.0, 0.5, 2.0]), np.array([0.3, 0.3, 0.4]))).t_c
        assert free.caustic_time((base_lam, base_w)).t_c == pytest.approx(merged, rel=1e-15)
    t0 = free.caustic_time((base_lam, base_w)).t_c
    ta = free.caustic_time((a * base_lam, base_w)).t_c
    assert ta == pytest.approx(a * a * t0, rel=4e-16)
    # caustic boundary: the horizon exactly at t_c keeps it, one ulp below loses it
    assert free.caustic_time((a * base_lam, base_w), t_max=ta).t_c == ta
    below = free.caustic_time((a * base_lam, base_w), t_max=np.nextafter(ta, 0.0))
    assert below.t_c == math.inf and not below.gapless
    if "edge_1x1" in cell:
        assert t0 == 1.0


class _DCSaddle:
    """f(x) = F·(½‖x/L‖² − ‖x/L‖₁): a Clarke point at 0 (not a minimum), minima at ±L, f* = −F·d/2."""

    def __init__(self, d, L, F):
        self.d, self.L, self.F = d, L, F

    def __call__(self, x):
        y = x / self.L
        return float(self.F * (0.5 * y @ y - np.abs(y).sum())), self.F / self.L * (y - np.sign(y))

    def quasidiff(self, x, kink_tol):
        """DC split f = g − h, g = F/2‖x/L‖², h = F‖x/L‖₁: ∂̲f = {∇g}, ∂̄f = −∂h."""
        y = x / self.L
        c = self.F / self.L
        act = np.abs(y) <= kink_tol * max(1.0, float(np.abs(y).max()))
        G_up = c * np.eye(self.d)[:, act]
        return c * y, np.zeros((self.d, 0)), np.where(act, 0.0, -c * np.sign(y)), G_up


def run_ravine(cell, backend, rng):
    L = _scale(cell)
    F = 1.0 / L if L != 1.0 else 1.0                     # x-scale and f-scale on opposite sides
    d = 1                                                # edge_1x1 is in both locked cells
    mr = 4                                               # memory_rank > d
    for oracle, level in ((_DCSaddle(d, L, F), "dc"),
                          ((lambda S: (lambda x: S(x)))(_DCSaddle(d, L, F)), "refute_only")):
        r = solve.nonsmooth_ravine(oracle, np.zeros(d), memory_rank=mr, verify_quasidiff=True)
        # the Clarke point x0 = 0 is left (refuted) and a minimiser is reached at any scale
        assert r.f == pytest.approx(-0.5 * d * F, rel=1e-12)
        assert np.abs(np.abs(r.x / L) - 1.0).max() <= 1e-6       # √ε: the minimum is smooth
        assert r.quasidiff["cert_level"] == level
        # at most a rounding-level descent rate remains (relative to the slope scale F/L)
        assert not r.quasidiff["refuted"] or abs(r.quasidiff["rate"]) <= 1e-6 * F / L
        assert r.memory_floats is not None


def run_rayleigh(cell, backend, rng):
    a = _scale(cell)
    cplx = "complex_dtype" in cell
    if "edge_1x1" in cell:
        A0 = np.array([[0.0 if "rank_deficient" in cell else 2.0]], dtype=complex if cplx else float)
        sig = 0.1
        want = A0[0, 0].real
    elif "non_normal_jordan" in cell:
        n = 6
        A0 = 0.9 * np.eye(n) + np.diag(np.ones(n - 1), 1)        # λ = 0.9, one block (clustered ×6)
        A0[-1, -1] = 0.0 if "rank_deficient" in cell else A0[-1, -1]
        A0 = A0.astype(complex if cplx else float)
        sig = 0.8
        want = None
    else:
        n = 8
        Q = _orth(n, rng, cplx)
        ev = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0])
        A0 = (Q * ev) @ Q.conj().T
        sig, want = 0.9, 1.0
    N = A0.shape[0]
    sym = "non_normal_jordan" not in cell
    A = a * A0
    mv = lambda v: A @ v                                 # noqa: E731
    for op in (A, mv):
        kw = dict(N=N) if callable(op) and not hasattr(op, "shape") else {}
        r = solve.rayleigh_polish(op, a * sig, symmetric=sym, max_iter=12, **kw)
        assert math.isfinite(float(r)) and r.stop_reason in ("converged", "budget")
        if want is not None:
            assert float(r) == pytest.approx(a * want, rel=1e-12, abs=1e-12 * a)
            assert r.converged
        else:
            # a defective eigenvalue: the polish must not claim more than it has
            assert abs(float(r) / a - 0.9) <= 1e-2 or not r.converged
            assert r.converged == (r.residual <= max(0.0, 256 * np.finfo(float).eps))


def run_roots(cell, backend, rng):
    pytest.importorskip("mpmath")                                   # every case carries the roots ±i
    a = Fraction(1, 10 ** 30) if "tiny_scale_1e-30" in cell else Fraction(10 ** 30)
    roots = [Fraction(-5, 4)] if "edge_1x1" in cell else [Fraction(1, 3)] * 3 + [Fraction(2)]
    hi_to_lo = solve.exact_polynomial(roots)                         # highest-first
    # complex roots: multiply by x² + 1
    cx = [Fraction(c) for c in hi_to_lo]
    cx = [c1 + c0 for c0, c1 in zip(cx + [0, 0], [0, 0] + cx)]   # (x² + 1)·p
    # roots scaled by a: q(x) = p(x/a)·a^deg, and coefficients scaled by a
    for coeffs, expect in ((cx, [complex(z) for z in roots] + [1j, -1j]),):
        r = solve.polynomial_roots_exact([c * a for c in coeffs])          # same roots
        got = np.sort_complex(np.repeat(np.asarray(r.roots, complex), np.asarray(r.multiplicity)))
        assert np.allclose(got, np.sort_complex(np.array(expect)), rtol=1e-14, atol=1e-14)
        deg = len(coeffs) - 1
        sc = [c * a ** k for k, c in enumerate(coeffs)]                    # p(x/a)·a^deg
        r2 = solve.polynomial_roots_exact(sc)
        got2 = np.sort_complex(np.repeat(np.asarray(r2.roots, complex), np.asarray(r2.multiplicity)))
        want2 = np.sort_complex(np.array(expect) * float(a))
        assert np.allclose(got2, want2, rtol=1e-13, atol=0)
        assert deg == len(got2)
    if "clustered_multiplicity" in cell:
        assert 3 in list(np.asarray(r.multiplicity))


def run_probe(cell, backend, rng):
    a = _scale(cell)
    cplx = "complex_dtype" in cell
    if "edge_1x1" in cell:
        A0 = np.array([[0.0 if "rank_deficient" in cell else 1.5]], dtype=complex if cplx else float)
    elif "non_normal_jordan" in cell:
        n = 8
        A0 = np.diag(np.r_[0.0 if "rank_deficient" in cell else 0.5, np.full(n - 1, 0.9)]) + \
            0.2 * np.diag(np.ones(n - 1), 1)
        A0 = A0.astype(complex if cplx else float)
    else:
        n = 10
        ev = np.r_[0.0, 0.0, np.full(4, 1.0), 2.0, 3.0, 4.0, 5.0] if "clustered_multiplicity" in cell \
            else np.r_[0.0, 0.0, np.linspace(1, 5, n - 2)]
        Q = _orth(n, rng, cplx)
        A0 = (Q * ev) @ Q.conj().T
    N = A0.shape[0]
    A = a * A0
    kd = N + 4 if "rank_exceeds_memory" in cell else max(N - 1, 1)
    herm = "non_normal_jordan" not in cell
    At = _to(A, backend)
    for op in (At, (lambda v: At @ v)):
        if callable(op) and not hasattr(op, "shape"):
            if herm:
                s = operator.probe(op, N, hermitian=True, krylov_dim=kd, probes=2, seed=1)
            else:
                with pytest.raises(E.DemandViolated):
                    operator.probe(op, N, hermitian=True, krylov_dim=kd)
                s = operator.probe(op, N, hermitian=False, krylov_dim=kd, seed=1)
        else:
            s = operator.probe(op, hermitian=herm, krylov_dim=kd, probes=2, seed=1)
        nodes = np.asarray(_np(s.nodes))
        assert np.all(np.isfinite(nodes))
        true = np.linalg.eigvals(A)
        if herm:
            true = true.real
            if "rank_exceeds_memory" in cell:
                for t in np.unique(np.round(true / a, 9)):
                    assert np.min(np.abs(nodes / a - t)) <= 1e-8
            assert nodes.min() >= true.min() - 1e-9 * a and nodes.max() <= true.max() + 1e-9 * a
        else:
            assert np.min(np.abs(nodes / a - 0.9)) <= 0.1


def run_sigma_min(cell, backend, rng):
    a = _scale(cell)
    cplx = "complex_dtype" in cell
    if "edge_1x1" in cell:
        A0 = np.array([[0.0 if "rank_deficient" in cell else 1.0 + 0.5j]], dtype=complex)
        z = 0.25
    else:
        m, n = (9, 6) if "rectangular_tall" in cell else (6, 9) if "rectangular_wide" in cell else (8, 8)
        p = min(m, n)
        J = 0.5 * np.eye(m, n) + 0.8 * np.eye(m, n, 1)          # non-normal, eigenvalue 0.5 clustered
        if "rank_deficient" in cell:
            J[:, -1] = 0.0
        A0 = J + (0.1j * np.eye(m, n) if cplx else 0)
        z = 0.45 + (0.05j if cplx else 0)
    m, n = A0.shape
    E_ = np.eye(m, n)
    A = a * A0
    want = np.linalg.svd(A - a * z * E_, compute_uv=False)[-1]
    dense = defect.smallest_singular_value(A, a * z)
    assert dense == pytest.approx(want, rel=1e-10, abs=1e-14 * a)
    mf = defect.smallest_singular_value(lambda v: A @ v, a * z, N=n, rmatvec=lambda u: A.conj().T @ u)
    assert mf == pytest.approx(want, rel=1e-6, abs=1e-9 * a)
    ref = defect.smallest_singular_value(A0, z)
    assert dense == pytest.approx(a * ref, rel=1e-10, abs=1e-14 * a)


DRIVERS = {"algebra.polar": run_polar, "algebra.joint_diag": run_joint_diag, "rmt.shrink_singular": run_shrink,
           "rmt.clean_covariance": run_clean_covariance, "dynamics.koopman": run_koopman,
           "free.caustic_time": run_caustic, "solve.nonsmooth_ravine": run_ravine,
           "solve.rayleigh_polish": run_rayleigh, "solve.polynomial_roots_exact": run_roots,
           "operator.probe": run_probe, "defect.sigma_min": run_sigma_min,
           "rmt.dyson_ensemble": None}


def _cases():
    out = []
    for fn in sorted(STATUS):
        for c in maximal_cells(fn):
            for backend in (("numpy", "torch") if "torch_passthrough" in c else ("numpy",)):
                tag = "+".join(a.split("_")[0] + ("" if not a.endswith(("tall", "wide")) else a[-4:])
                               for a in sorted(c))
                out.append(pytest.param(fn, c, backend, id=f"{fn}[{tag}]-{backend}"))
    return out


@pytest.mark.parametrize("fn, cell, backend", _cases())
def test_maximal_cell(fn, cell, backend):
    rng = np.random.default_rng(20261206)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if fn == "rmt.dyson_ensemble":
            assert cell == frozenset({"edge_1x1"})
            for beta in (1, 2, 4, 2.5):
                v = rmt.dyson_ensemble(beta, 1, seed=3)
                assert isinstance(v, np.ndarray) and v.shape == (1,) and np.isfinite(v).all()
                assert np.array_equal(v, rmt.dyson_ensemble(beta, 1, seed=3))
            return
        DRIVERS[fn](cell, backend, rng)


# ----------------------------------------------------------------------------- guards
@pytest.fixture
def device_tensor(monkeypatch):
    """A tensor of a device namespace: real torch when installed, else a minimal stand-in that the
    backend dispatch recognises as torch (enough to reach the guards, which fire before any math)."""
    try:
        import torch
        return lambda a: torch.from_numpy(np.ascontiguousarray(a))
    except ImportError:
        pass
    mod = types.ModuleType("torch")

    class Tensor:
        def __init__(self, a):
            self._a = np.asarray(a)
            self.shape = self._a.shape
            self.dtype = self._a.dtype
            self.device = "cpu"
            self.ndim = self._a.ndim

        def __len__(self):
            return len(self._a)

    Tensor.__module__ = "torch"
    mod.Tensor = Tensor
    monkeypatch.setitem(sys.modules, "torch", mod)
    return Tensor


def _mv(v):
    return v


GUARDS = [
    ("algebra.polar", "callable_linear_op", lambda T: algebra.polar(_mv), E.OperatorAccessError),
    ("algebra.joint_diag", "callable_linear_op", lambda T: algebra.joint_diag([_mv, _mv]), E.OperatorAccessError),
    ("rmt.shrink_singular", "callable_linear_op", lambda T: rmt.shrink_singular(_mv), E.OperatorAccessError),
    ("rmt.shrink_singular", "edge_1x1", lambda T: rmt.shrink_singular(np.array([[2.0]])), E.ResonaError),
    ("rmt.clean_covariance", "callable_linear_op", lambda T: rmt.clean_covariance(_mv, 0.5),
     E.OperatorAccessError),
    ("rmt.clean_covariance", "edge_1x1", lambda T: rmt.clean_covariance(np.array([[2.0]]), 0.5), E.ShapeError),
    ("rmt.dyson_ensemble", "batched_nd", lambda T: rmt.dyson_ensemble(2, (3, 4)), E.InvalidArgument),
    ("rmt.dyson_ensemble", "torch_passthrough", lambda T: rmt.dyson_ensemble(2, T(np.array([3, 4]))),
     E.InvalidArgument),
    ("dynamics.koopman", "batched_nd", lambda T: dynamics.koopman(np.ones((2, 3, 10))), E.ShapeError),
    ("dynamics.koopman", "edge_1x1", lambda T: dynamics.koopman(np.ones((1, 2))), E.ShapeError),
    ("free.caustic_time", "batched_nd", lambda T: free.caustic_time((np.ones((2, 3)), np.ones((2, 3)))),
     E.ShapeError),
    ("free.caustic_time", "torch_passthrough",
     lambda T: free.caustic_time((T(np.array([-1.0, 1.0])), T(np.array([0.5, 0.5])))), E.BackendMismatch),
    ("solve.nonsmooth_ravine", "complex_dtype",
     lambda T: solve.nonsmooth_ravine(lambda x: (float(np.abs(x).sum()), np.sign(x)), np.ones(3) + 1j),
     E.UnsupportedType),
    ("solve.nonsmooth_ravine", "torch_passthrough",
     lambda T: solve.nonsmooth_ravine(lambda x: (0.0, x), T(np.ones(3))), E.UnsupportedType),
    ("solve.rayleigh_polish", "batched_nd", lambda T: solve.rayleigh_polish(np.ones((2, 3, 3)), 0.1),
     E.ShapeError),
    ("solve.rayleigh_polish", "torch_passthrough", lambda T: solve.rayleigh_polish(T(np.eye(3)), 0.1),
     E.UnsupportedType),
    ("operator.probe", "batched_nd", lambda T: operator.probe(np.ones((2, 3, 3))), E.ShapeError),
    ("defect.sigma_min", "batched_nd", lambda T: defect.smallest_singular_value(np.ones((2, 3, 3)), 0.1),
     E.ShapeError),
]


@pytest.mark.parametrize("fn, axis, call, code", GUARDS, ids=[f"{g[0]}-{g[1]}" for g in GUARDS])
def test_guarded_axis_raises_its_code(fn, axis, call, code, device_tensor):
    assert STATUS[fn][AXES.index(axis)] == "G"
    with pytest.raises(code):
        call(device_tensor)


def test_sigma_min_on_a_device_matrix_is_computed_not_guarded():
    """The lock lists torch input of sigma_min as guarded; the live function computes the SVD on the
    tensor's device instead (a capability beyond the lock).  Checked where torch is installed."""
    torch = _torch()
    A = np.diag(np.arange(1.0, 6.0)) + np.diag(np.ones(4), 1)
    v = defect.smallest_singular_value(torch.from_numpy(A), 0.5)
    assert v == pytest.approx(np.linalg.svd(A - 0.5 * np.eye(5), compute_uv=False)[-1], rel=1e-10)


def test_every_guard_is_listed():
    listed = {(f, a) for f, a, _, _ in GUARDS}
    want = {(fn, AXES[i]) for fn in STATUS for i, c in enumerate(STATUS[fn]) if c == "G"}
    assert want - listed == {("defect.sigma_min", "torch_passthrough")}
