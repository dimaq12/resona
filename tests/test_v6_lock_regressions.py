"""Locked regressions on the live 6.0 API: W34, CGS2, the Clarke saddle, caustic_time and the
(V, s) eigen-witness Freivalds certificate."""
from __future__ import annotations

import math

import numpy as np
import pytest

from resona import algebra, free, solve
from resona._core import freivalds
from resona.solve import _ravine as R


# ----------------------------------------------------------------------------- W34
def _wilkinson(n, extra=()):
    """Integer coefficients (highest first) of Π_{i=1..n}(x − i)·Π_extra(x − e)."""
    p = [1]
    for r in list(range(1, n + 1)) + list(extra):
        p = [a - r * b for a, b in zip(p + [0], [0] + p)]
    return p


def test_w34_bigint_yun_sturm_krawczyk_certifies_all_roots():
    c = _wilkinson(34)
    assert max(abs(x).bit_length() for x in c) > 127               # beyond any fixed-width integer
    r = solve.polynomial_roots_exact(c)
    assert len(r.roots) == 34 and list(r.multiplicity) == [1] * 34
    assert np.array_equal(np.sort(np.asarray(r.roots, float)), np.arange(1.0, 35.0))
    assert r.certifies([float(i) for i in range(1, 35)])


def test_w34_planted_claims_rejected():
    c = _wilkinson(34, extra=(17, 17))
    r = solve.polynomial_roots_exact(c)
    good = [float(i) for i in range(1, 35)]
    mult = [3 if i == 17 else 1 for i in range(1, 35)]
    assert r.certifies(good, mult)
    moved = list(good)
    moved[9] += 1e-9
    assert not r.certifies(moved, mult)
    wm = list(mult)
    wm[16] = 2
    assert not r.certifies(good, wm)
    assert not r.certifies(good[:-1], mult[:-1])


# ----------------------------------------------------------------------------- CGS2
class _DenseShor:
    def __init__(self, d, alpha=2.0):
        self.B = np.eye(d)
        self.beta = 1.0 / alpha

    def BT(self, g):
        return self.B.T @ g

    def update(self, xi):
        self.B = self.B @ (np.eye(len(xi)) + (self.beta - 1.0) * np.outer(xi, xi))

    def H(self):
        return self.B @ self.B.T


def _cgs1(Q, v):
    c = Q.T @ v
    return v - Q @ c, c


def test_cgs1_drifts_cgs2_stays_exact(monkeypatch):
    """A step direction nearly inside the stored span (ρ ~ 1e-9 … 1e-13): one Gram–Schmidt pass loses
    orthogonality and the metric drifts from the dense Shor metric; two passes (_core.cgs2) do not."""
    rng = np.random.default_rng(6)
    d = 100
    D, S2, S1 = _DenseShor(d), R.SpectralAmbientMetric(d, 30, reorth_every=0), \
        R.SpectralAmbientMetric(d, 30, reorth_every=0)
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731

    def step(dg):
        for M in (D, S2):
            M.update(unit(M.BT(dg)))
        with monkeypatch.context() as mp:
            mp.setattr(R, "cgs2", _cgs1)
            S1.update(unit(S1.BT(dg)))

    for _ in range(5):
        step(rng.standard_normal(d))
    Q0 = S2.Q.copy()
    for eps in (1e-9, 1e-11, 1e-12, 1e-13):
        step(Q0 @ rng.standard_normal(Q0.shape[1]) + eps * rng.standard_normal(d))
    for _ in range(20):
        step(rng.standard_normal(d))
    assert S2.ortho_defect() < 1e-13 and float(np.max(np.abs(D.H() - S2.H()))) < 1e-13
    assert float(np.max(np.abs(D.H() - S1.H()))) > 1e-6


# ----------------------------------------------------------------------------- Clarke saddle
class _DCAbs:
    """f(x) = |u1ᵀx| − |u2ᵀx| + ½‖x‖²: 0 is a Clarke point (0 ∈ ∂_C f(0)) but not a minimum;
    the minima are ±u2 with f* = −½, and the steepest Dini descent at 0 has rate −1 along ±u2."""

    def __init__(self, u1, u2):
        self.u1, self.u2 = u1, u2

    def __call__(self, x):
        a, b = self.u1 @ x, self.u2 @ x
        return float(abs(a) - abs(b) + 0.5 * x @ x), np.sign(a) * self.u1 - np.sign(b) * self.u2 + x

    def quasidiff(self, x, kink_tol):
        a, b = self.u1 @ x, self.u2 @ x
        tol = kink_tol * max(1.0, float(np.linalg.norm(x)))
        cl = x + (np.sign(a) * self.u1 if abs(a) > tol else 0.0)
        Gl = self.u1[:, None] if abs(a) <= tol else np.zeros((len(x), 0))
        cu = -np.sign(b) * self.u2 if abs(b) > tol else np.zeros(len(x))
        Gu = self.u2[:, None] if abs(b) <= tol else np.zeros((len(x), 0))
        return cl, Gl, cu, Gu


def _saddle(d=30, seed=0):
    Qr, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, 2)))
    return _DCAbs(Qr[:, 0], Qr[:, 1])


def test_clarke_saddle_is_refuted_and_left():
    model = _saddle()
    x0 = np.zeros(30)
    plain = solve.nonsmooth_ravine(model, x0)
    assert plain.stop_reason == "zero_subgradient" and plain.f == 0.0          # the Clarke point traps L-Shor
    r = solve.nonsmooth_ravine(model, x0, verify_quasidiff=True)          # exact DC structure
    assert r.f == pytest.approx(-0.5, abs=1e-8)
    assert abs(abs(r.x @ model.u2) - 1.0) < 1e-6
    assert r.quasidiff["cert_level"] == "dc" and not r.quasidiff["refuted"]
    # a bare (f, g) oracle carries no superdifferential: the Clarke point is still refuted and left,
    # but the final iterate may sit ~1e-6 off the kink, where the one-sided test can refute it
    # again (platform-dependent rounding) -- only the escape is guaranteed, not certification
    r = solve.nonsmooth_ravine(lambda x: model(x), x0, verify_quasidiff=True)
    assert r.f == pytest.approx(-0.5, abs=1e-5)
    # near ±u2, f − f* = |u1ᵀx| + ½‖x ∓ u2‖² ≥ ½‖x ∓ u2‖²: the iterate is pinned only to the
    # square root of the value gap (2.4e-4 off u2 at a 3e-8 gap on manylinux OpenBLAS)
    # (the computed f carries a few ε of rounding on O(1) terms, hence the 8ε floor)
    gap = max(r.f + 0.5, 0.0) + 8 * np.finfo(float).eps
    assert abs(abs(r.x @ model.u2) - 1.0) <= np.sqrt(2.0 * gap)
    assert r.quasidiff["cert_level"] == "refute_only"
    assert not (r.quasidiff["refuted"] and r.converged)        # a refuted point is never reported converged


def test_dr_rejects_the_saddle_with_the_exact_descent_rate():
    from resona.solve._quasidiff import dr_inclusion
    model = _saddle()
    x0 = np.zeros(30)
    cl, Gl, cu, Gu = model.quasidiff(x0, 1e-10)
    res = dr_inclusion(("zono", cl, Gl), ("zono", cu, Gu))
    assert not res["stationary"] and abs(res["rate"] + 1.0) < 1e-12
    assert abs(abs(res["witness"] @ model.u2) - 1.0) < 1e-12
    # the convex sum |u1ᵀx| + |u2ᵀx| is DR-stationary at 0
    conv = ("zono", np.zeros(30), np.column_stack([model.u1, model.u2]))
    assert dr_inclusion(conv, ("zono", np.zeros(30), np.zeros((30, 0))))["stationary"]


# ----------------------------------------------------------------------------- caustic_time
def test_caustic_time_exact_cases_and_one_ulp_accuracy():
    assert free.caustic_time((np.array([-1.0, 1.0]), np.array([0.5, 0.5]))).t_c == 1.0
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    rng = np.random.default_rng(0)
    for n in (2, 3, 6):
        lam = np.sort(rng.uniform(-2, 2, n))
        w = rng.dirichlet(np.ones(n))
        L = [mp.mpf(float(x)) for x in lam]
        Wt = [mp.mpf(float(x)) for x in w]
        Wt = [x / sum(Wt) for x in Wt]
        ref = mp.inf
        for r in range(n - 1):
            a, b = L[r], L[r + 1]
            psi = lambda u: sum(wi / (u - li) ** 3 for wi, li in zip(Wt, L))  # noqa: E731
            lo, hi = a + (b - a) * mp.mpf(10) ** -40, b - (b - a) * mp.mpf(10) ** -40
            for _ in range(400):                       # ψ decreases from +∞ to −∞ on the gap
                mid = (lo + hi) / 2
                if psi(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            u = (lo + hi) / 2
            ref = min(ref, 1 / sum(wi / (u - li) ** 2 for wi, li in zip(Wt, L)))
        got = free.caustic_time((lam, w)).t_c
        assert abs(mp.mpf(got) - ref) / ref <= 1.5e-16


def test_caustic_time_multi_atom_regression_does_not_crash():
    lam = np.array([-1.0, -0.5, 0.25, 1.0])
    w = np.array([0.5, 0.3, 0.1, 0.02])
    r = free.caustic_time((lam, w))
    assert 0.0 < r.t_c < math.inf and not r.gapless
    # close atoms (where the 5.x evaluation divided by a vanishing gap)
    r2 = free.caustic_time((np.array([0.0, 1e-9, 1.0]), np.array([0.3, 0.3, 0.4])))
    assert 0.0 < r2.t_c < 1e-15


# ----------------------------------------------------------------------------- (V, s)-Freivalds
@pytest.fixture(scope="module")
def polar_case():
    rng = np.random.default_rng(1)
    m, n = 120, 80
    U = np.linalg.qr(rng.standard_normal((m, m)))[0][:, :n]
    V = np.linalg.qr(rng.standard_normal((n, n)))[0]
    X = U @ np.diag(np.logspace(0, -5, n)) @ V
    return X, algebra.polar(X)


def test_polar_certificate_accepts_the_correct_factor(polar_case):
    X, r = polar_case
    assert r.certificate.accept
    assert freivalds(X, r.factor, r.V, r.s).accept


def test_sign_flip_is_caught_by_the_eigen_witness(polar_case):
    """X = Q′P′ exactly with P′ indefinite: only the eigen-witness rejects it."""
    X, r = polar_case
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Qf = np.asarray(r.factor) - 2.0 * np.outer(U[:, -1], Vt[-1])
    Vw = Vt.T
    sw = s.copy()
    sw[-1] = -sw[-1]                                   # the honest witness of P′ = Qfᵀ X
    honest = freivalds(X, Qf, Vw, sw)
    assert not honest.accept and honest.ratios["psd"] > 1
    forged = freivalds(X, Qf, Vw, np.abs(sw))
    assert not forged.accept and forged.ratios["identity"] > 1


def test_rank_one_fault_detection_floor(polar_case):
    X, r = polar_case
    rng = np.random.default_rng(2)
    u = rng.standard_normal(X.shape[0])
    u /= np.linalg.norm(u)
    v = rng.standard_normal(X.shape[1])
    v /= np.linalg.norm(v)
    Q = np.asarray(r.factor)
    assert not freivalds(X, Q + 1e-8 * np.outer(u, v), r.V, r.s).accept
    assert freivalds(X, Q + 1e-15 * np.outer(u, v), r.V, r.s).accept        # below the float floor


def test_column_swap_rejected(polar_case):
    X, r = polar_case
    Q = np.asarray(r.factor)
    assert not freivalds(X, Q[:, np.r_[1, 0, 2:Q.shape[1]]], r.V, r.s).accept


def test_single_precision_factor_is_accepted_at_its_own_roundoff():
    """The rounding bound follows the operands' precision: a correct float32 factor passes, a
    float32-sized fault in a float64 factor does not."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((40, 25)).astype(np.float32)
    r = algebra.polar(X)
    assert np.asarray(r.factor).dtype == np.float32 and r.certificate.accept
    X64 = X.astype(np.float64)
    r64 = algebra.polar(X64)
    assert not freivalds(X64, np.asarray(r.factor, dtype=np.float64), r64.V, r64.s).accept
