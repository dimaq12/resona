"""resona 6.0 solve.nonsmooth_ravine: limited-memory r-algorithm, stall diagnostics, DR check."""
import types

import numpy as np
import pytest

from resona import solve
from resona._core import errors as E
from resona.solve import _ravine as R
from resona.solve._quasidiff import dr_inclusion, min_norm_point
from resona.solve._ravine import SpectralAmbientMetric, shiryaev_roberts_alarm


# ----------------------------------------------------------------------------- test problems
def _orth_rows(r, d, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    return np.ascontiguousarray(Q.T)


class Eremin:
    """½‖P⊥(x − x*)‖² + κ‖A x − b‖₁, A orthonormal rows, f* = 0 (exact L1 penalty)."""

    def __init__(self, d, r=25, kappa=1e5, seed=0):
        rng = np.random.default_rng(seed)
        self.A = _orth_rows(r, d, rng)
        self.xs = rng.standard_normal(d)
        self.kappa = kappa

    def __call__(self, x):
        e = x - self.xs
        Ae = self.A @ e
        pe = e - self.A.T @ Ae
        return 0.5 * float(pe @ pe) + self.kappa * float(np.abs(Ae).sum()), pe + self.kappa * (self.A.T @ np.sign(Ae))


class Polyhedral:
    """Σ wᵢ|uᵢᵀ(x − x*)| with log-spread weights."""

    def __init__(self, d, r=6, w_max=1e2, seed=0, scale=1.0):
        rng = np.random.default_rng(seed)
        self.U = _orth_rows(r, d, rng)
        self.w = np.logspace(0, np.log10(w_max), r)
        self.xs = scale * rng.standard_normal(d)

    def __call__(self, x):
        z = self.U @ (x - self.xs)
        return float(self.w @ np.abs(z)), self.U.T @ (self.w * np.sign(z))


class DCAbs:
    """½xᵀHx + Σ aᵢ|lᵢᵀx| (pair oracle, sign(0) = 0)."""

    def __init__(self, L, a, H):
        self.L = np.atleast_2d(np.asarray(L, float))
        self.a = np.asarray(a, float)
        self.H = H

    def __call__(self, x):
        z = self.L @ x
        return float(0.5 * x @ self.H @ x + self.a @ np.abs(z)), self.H @ x + self.L.T @ (self.a * np.sign(z))


class DCAbsQ(DCAbs):
    """The same function with its exact DC structure (zonotope quasidifferential)."""

    def quasidiff(self, x, kink_tol):
        z = self.L @ x
        act = np.abs(z) <= kink_tol
        cs, cp = self.H @ x, np.zeros(len(x))
        Gs, Gp = [], []
        for i, a in enumerate(self.a):
            if act[i]:
                (Gs if a > 0 else Gp).append(abs(a) * self.L[i])
            elif a > 0:
                cs = cs + a * np.sign(z[i]) * self.L[i]
            else:
                cp = cp + a * np.sign(z[i]) * self.L[i]
        d = len(x)
        return (cs, np.array(Gs).T if Gs else np.zeros((d, 0)), cp, np.array(Gp).T if Gp else np.zeros((d, 0)))


def _clarke(cls, d=50, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    u1, u2 = Q[:, 0], Q[:, 1]
    return cls([u1, u2], [1.0, -1.0], np.eye(d)), u1, u2          # |u1·x| − |u2·x| + ½‖x‖², f* = −½


# ----------------------------------------------------------------------------- the headline regressions
def test_eremin_ravine_kappa_1e5_r25_d2000_reaches_1e_minus_8():
    P = Eremin(2000, r=25, kappa=1e5, seed=0)
    res = solve.nonsmooth_ravine(P, np.zeros(2000))                # all defaults
    assert res.f < 1e-8
    assert np.max(np.abs(P.A @ (res.x - P.xs))) < 1e-9          # on the kink walls
    assert res.iterations <= 1500 and res.calls >= res.iterations
    assert res.memory_floats == 2 * 2000 * 33 + 32                 # O(m·d), never d²
    assert not res.converged                                     # a budget stop is not convergence


def test_cgs2_metric_stays_dense_while_single_pass_drifts():
    """Nearly dependent ξ (ρ ~ 1e-9 … 1e-13): two-pass Gram–Schmidt keeps H = BBᵀ of the dense
    r-algorithm to rounding; one pass loses orthogonality and the metric drifts."""
    class Dense:
        def __init__(self, d):
            self.B = np.eye(d)

        def BT(self, v):
            return self.B.T @ v

        def update(self, xi):
            self.B += -0.5 * np.outer(self.B @ xi, xi)

        def H(self):
            return self.B @ self.B.T

    def cgs1(Q, v):
        c = Q.T @ v
        return v - Q @ c, c

    rng = np.random.default_rng(6)
    d = 100
    D, S2, S1 = Dense(d), SpectralAmbientMetric(d, 30, reorth_every=0), SpectralAmbientMetric(d, 30, reorth_every=0)

    def step(dg):
        for M in (D, S2):
            v = M.BT(dg)
            M.update(v / np.linalg.norm(v))
        v = S1.BT(dg)
        old, R.cgs2 = R.cgs2, cgs1
        try:
            S1.update(v / np.linalg.norm(v))
        finally:
            R.cgs2 = old

    for _ in range(5):
        step(rng.standard_normal(d))
    Q0 = S2.Q.copy()
    for eps in (1e-9, 1e-11, 1e-12, 1e-13):
        step(Q0 @ rng.standard_normal(Q0.shape[1]) + eps * rng.standard_normal(d))
    for _ in range(20):
        step(rng.standard_normal(d))
    assert np.max(np.abs(D.H() - S2.H())) < 1e-12 and S2.ortho_defect() < 1e-12
    assert np.max(np.abs(D.H() - S1.H())) > 1e-4 and S1.ortho_defect() > 1e-2


def test_metric_update_uses_core_cgs2():
    import inspect
    assert R.cgs2 is __import__("resona._core", fromlist=["cgs2"]).cgs2
    assert "cgs2(" in inspect.getsource(SpectralAmbientMetric.update)


def test_clarke_saddle_pair_oracle_refuted_then_restart_reaches_minus_half():
    f, u1, u2 = _clarke(DCAbs)
    plain = solve.nonsmooth_ravine(f, np.zeros(50), memory_rank=10)
    assert plain.stop_reason == "zero_subgradient" and plain.f == 0.0      # 0 ∈ ∂_Clarke f: stuck
    res = solve.nonsmooth_ravine(f, np.zeros(50), memory_rank=10, verify_quasidiff=True)
    assert res.f == pytest.approx(-0.5, abs=1e-4)
    assert res.quasidiff["cert_level"] == "refute_only"
    assert not res.converged


def test_clarke_saddle_dc_structure_refutes_and_certifies_the_minimum():
    f, u1, u2 = _clarke(DCAbsQ)
    # at the saddle: the exact DR test refutes, steepest descent along ±u2 with rate −1
    lower = ("zono",) + tuple(f.quasidiff(np.zeros(50), 1e-10)[:2])
    upper = ("zono",) + tuple(f.quasidiff(np.zeros(50), 1e-10)[2:])
    t = dr_inclusion(lower, upper)
    assert not t["stationary"] and t["rate"] == pytest.approx(-1.0)
    assert abs(t["witness"] @ u2) == pytest.approx(1.0)
    # asymmetric kink (0 ∈ ∂̲f + ∂̄f but −∂̄f ⊄ ∂̲f): steepest descent is uniquely −u2, never +u2
    asym = dr_inclusion(("zono", 0.5 * u2, u1[:, None]), ("zono", np.zeros(50), 0.5 * u2[:, None]))
    assert not asym["stationary"] and asym["rate"] == pytest.approx(-1.0)
    assert float(asym["witness"] @ u2) == pytest.approx(-1.0)
    res = solve.nonsmooth_ravine(f, np.zeros(50), memory_rank=10, verify_quasidiff=True)
    assert res.f == pytest.approx(-0.5, abs=1e-8)
    assert res.quasidiff["cert_level"] == "dc" and not res.quasidiff["refuted"]


def test_stagnation_detector_never_marks_convergence():
    P = Eremin(300, r=25, kappa=1e5, seed=1)
    res = solve.nonsmooth_ravine(P, np.zeros(300))                 # default stagnation_tol = 1e-10
    assert res.stop_reason == "stagnation"
    assert res.converged is False
    loose = solve.nonsmooth_ravine(P, np.zeros(300), stagnation_tol=1e-2)
    # a looser tolerance never runs longer (both may fire at the same flat floor of f_best)
    assert loose.stop_reason == "stagnation" and not loose.converged and loose.iterations <= res.iterations


def test_stagnation_is_relative_to_the_gap_not_to_f_x0():
    """The window test compares the progress with the remaining gap |f_best − f_lower| (or
    |f_best| + progress), so a large f(x0) no longer stops the run early."""
    from resona.solve._ravine import _stagnated
    assert not _stagnated(1e-3, 9e-4, None, 1e-10)          # old rule (scale |f(x0)|=2e6) stopped here
    assert _stagnated(1.0, 1.0, None, 1e-10)                 # no progress at all
    assert _stagnated(0.0, 0.0, None, 1e-10)                 # f_best = 0 exactly: Δ = 0 stops
    assert not _stagnated(100.0 + 2e-8, 100.0 + 1e-8, None, 1e-10)
    assert _stagnated(100.0 + 2e-8, 100.0 + 1e-8, 100.0, 1.5)   # known lower bound: gap 1e-8


def test_known_lower_bound_is_used_by_the_stagnation_test():
    class Bounded(Eremin):
        lower_bound = 0.0
    P = Bounded(300, r=25, kappa=1e5, seed=1)
    res = solve.nonsmooth_ravine(P, np.zeros(300))
    assert res.f < 1e-8 and not res.converged
    tight = solve.nonsmooth_ravine(P, np.zeros(300), stagnation_tol=1e-3)
    assert tight.stop_reason == "stagnation" and not tight.converged
    # On a single-phase trajectory (no ralgb5->cos restart branch), looser tol is a strict prefix stop
    cos_res = solve.nonsmooth_ravine(P, np.zeros(300), step_rule="cos")
    cos_tight = solve.nonsmooth_ravine(P, np.zeros(300), step_rule="cos", stagnation_tol=1e-3)
    assert cos_tight.stop_reason == "stagnation" and cos_tight.iterations <= cos_res.iterations

    class Broken(Eremin):
        lower_bound = float("nan")
    with pytest.raises(E.InvalidArgument):
        solve.nonsmooth_ravine(Broken(30, r=6, seed=1), np.zeros(30))


def test_shiryaev_roberts_is_a_diagnostic_flag_only():
    P = Eremin(400, r=25, kappa=1e5, seed=0)
    res = solve.nonsmooth_ravine(P, np.zeros(400), stagnation_tol=0.0, max_iter=900)
    assert res.stalled and res.stop_reason == "max_iter" and not res.converged


def test_shiryaev_roberts_alarm_plateau_vs_geometric():
    geo = 1e3 * 0.5 ** np.arange(40)
    assert not shiryaev_roberts_alarm(geo)
    plateau = np.r_[1e3 * 0.5 ** np.arange(15), np.full(25, 1e3 * 0.5 ** 14)]
    assert shiryaev_roberts_alarm(plateau)
    floor = np.r_[1e3 * 0.1 ** np.arange(16), np.full(10, 1e-13)]
    assert not shiryaev_roberts_alarm(floor)                      # rounding floor of a zero minimum


def test_ralgb5_restarts_once_on_cos_after_a_stall():
    calls = []
    orig = R._phase

    def spy(*a, **k):
        calls.append(a[7])                                       # the step rule of each phase
        return orig(*a, **k)
    R._phase = spy
    try:
        solve.nonsmooth_ravine(Eremin(400, seed=0), np.zeros(400), stagnation_tol=0.0, max_iter=900)
    finally:
        R._phase = orig
    assert calls == ["ralgb5", "cos"]


# ----------------------------------------------------------------------------- quasidifferential machinery
def test_dr_inclusion_accepts_true_minima_rejects_saddle():
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    u1, u2 = Q[:, 0], Q[:, 1]
    zero = np.zeros(20)
    convex = dr_inclusion(("zono", zero, np.c_[u1, u2]), ("zono", zero, np.zeros((20, 0))))
    assert convex["stationary"]                                  # |x1| + |x2| at 0
    dominated = dr_inclusion(("zono", zero, 2 * u1[:, None]), ("zono", zero, u1[:, None]))
    assert dominated["stationary"]                               # 2|u1·x| − |u1·x|
    saddle = dr_inclusion(("zono", zero, u1[:, None]), ("zono", zero, u2[:, None]))
    assert not saddle["stationary"] and saddle["complete"]


def test_min_norm_point_matches_brute_force_projection():
    rng = np.random.default_rng(3)
    P = rng.standard_normal((5, 9)) + 1.5
    z = min_norm_point(lambda x: P[:, int(np.argmin(P.T @ x))], P[:, 0])
    # optimality: ⟨z, p − z⟩ ≥ 0 for every vertex p
    assert np.min(P.T @ z - z @ z) > -1e-10
    best = min(np.linalg.norm(lam @ P.T) for lam in rng.dirichlet(np.ones(9), 20000))
    assert np.linalg.norm(z) <= best + 1e-12


def test_triple_oracle_certifies_a_kink_minimum():
    d = 6
    U = np.eye(d)[:2]

    def f(x):
        z = U @ x
        cols = []
        for s1 in ((np.sign(z[0]),) if z[0] else (-1.0, 1.0)):
            for s2 in ((np.sign(z[1]),) if z[1] else (-1.0, 1.0)):
                cols.append(U.T @ np.array([s1, s2]) + 0.1 * x)
        return float(np.abs(z).sum() + 0.05 * x @ x), np.array(cols).T, np.zeros((d, 0))
    res = solve.nonsmooth_ravine(f, np.zeros(d), verify_quasidiff=True)
    assert res.quasidiff["cert_level"] == "quasidiff_oracle" and not res.quasidiff["refuted"]
    assert res.f == 0.0 and np.all(res.x == 0.0)
    assert res.stop_reason == "stagnation" and not res.converged      # certified point, budget-style stop


# ----------------------------------------------------------------------------- laws
def test_translation_law():
    P = Eremin(30, r=6, kappa=10.0, seed=2)
    c = np.linspace(-1, 1, 30)
    a = solve.nonsmooth_ravine(P, np.zeros(30), memory_rank=8, max_iter=1500, stagnation_tol=0.0)

    def shifted(x):
        return P(x - c)
    b = solve.nonsmooth_ravine(shifted, c, memory_rank=8, max_iter=1500, stagnation_tol=0.0)
    # equal up to the accuracy of the solve (rounding makes the two trajectories drift apart)
    assert np.allclose(b.x, a.x + c, atol=5e-4) and np.allclose(a.x, P.xs, atol=5e-4)


def test_rotation_law():
    P = Eremin(30, r=6, kappa=10.0, seed=2)
    Q, _ = np.linalg.qr(np.random.default_rng(9).standard_normal((30, 30)))
    x0 = np.ones(30)
    a = solve.nonsmooth_ravine(P, x0, memory_rank=8, max_iter=1500, stagnation_tol=0.0)

    def rotated(y):
        f, g = P(Q.T @ y)
        return f, Q @ g
    b = solve.nonsmooth_ravine(rotated, Q @ x0, memory_rank=8, max_iter=1500, stagnation_tol=0.0)
    assert np.allclose(b.x, Q @ a.x, atol=5e-4) and np.allclose(a.x, P.xs, atol=5e-4)


@pytest.mark.parametrize("scale", [1e-30, 1e30])
def test_extreme_scales(scale):
    P = Polyhedral(10, r=4, seed=1, scale=scale)
    res = solve.nonsmooth_ravine(P, np.zeros(10), memory_rank=8, max_iter=400)
    assert np.linalg.norm(P.U @ (res.x - P.xs)) <= 1e-8 * np.linalg.norm(P.xs)


def test_edge_1x1():
    res = solve.nonsmooth_ravine(lambda x: (abs(x[0] - 3.0), np.array([np.sign(x[0] - 3.0)])), np.array([0.0]))
    assert res.x.shape == (1,) and abs(res.x[0] - 3.0) < 1e-10


# ----------------------------------------------------------------------------- parameter essentiality
def test_budget_parameters_select_the_stop_reason():
    P = Polyhedral(8, r=4, w_max=300.0, seed=0)
    a = solve.nonsmooth_ravine(P, np.ones(8), memory_rank=3, max_iter=60, stagnation_tol=0.0)
    b = solve.nonsmooth_ravine(P, np.ones(8), memory_rank=3, max_iter=60, max_calls=40, stagnation_tol=0.0)
    assert b.stop_reason == "max_calls" and b.calls == 40
    assert a.stop_reason in ("max_iter", "zero_subgradient", "ftol") and a.stop_reason != b.stop_reason


@pytest.mark.parametrize("kw", [dict(step_rule="cos"), dict(memory_rank=1), dict(alpha=3.0), dict(max_iter=30)])
def test_parameters_are_essential(kw):
    P = Polyhedral(8, r=4, w_max=300.0, seed=0)
    base = dict(memory_rank=3, max_iter=60)
    a = solve.nonsmooth_ravine(P, np.ones(8), **base)
    b = solve.nonsmooth_ravine(P, np.ones(8), **{**base, **kw})
    assert not np.array_equal(a.x, b.x)


# ----------------------------------------------------------------------------- errors
def test_complex_and_device_x0_are_unsupported():
    f = Polyhedral(4, r=2)
    with pytest.raises(E.UnsupportedType):
        solve.nonsmooth_ravine(f, np.zeros(4, complex))

    class FakeDevice:
        shape = (4,)

        def __array_namespace__(self):
            return types.SimpleNamespace(__name__="fake_xp")
    with pytest.raises(E.UnsupportedType) as ei:
        solve.nonsmooth_ravine(f, FakeDevice())
    assert isinstance(ei.value, TypeError) and ei.value.code == "UnsupportedType"


@pytest.mark.parametrize("kw", [dict(memory_rank=0), dict(alpha=1.0), dict(step_rule="newton"),
                                dict(stagnation_tol=-1.0), dict(max_iter=-1), dict(max_calls=0),
                                dict(kink_tol=-1e-3), dict(verify_quasidiff="yes"), dict(memory_rank=2.5)])
def test_invalid_arguments(kw):
    with pytest.raises(E.InvalidArgument):
        solve.nonsmooth_ravine(Polyhedral(4, r=2), np.zeros(4), **kw)


def test_shape_and_finiteness_errors():
    with pytest.raises(E.ShapeError):
        solve.nonsmooth_ravine(Polyhedral(4, r=2), np.zeros((2, 2)))
    with pytest.raises(E.ShapeError):
        solve.nonsmooth_ravine(lambda x: (0.0, np.zeros(3)), np.zeros(4))
    with pytest.raises(E.NonFiniteInput):
        solve.nonsmooth_ravine(Polyhedral(4, r=2), np.array([0.0, np.nan, 0.0, 0.0]))
    with pytest.raises(E.NonFiniteInput):
        solve.nonsmooth_ravine(lambda x: (np.inf, np.zeros(4)), np.zeros(4))
