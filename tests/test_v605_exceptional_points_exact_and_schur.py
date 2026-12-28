"""resona 6.0.5 — Zero-bit-loss Algebraic EP/DP Atlas & Holomorphic Riesz-Schur (kappa = 1) EP Solver.

Verifies:
1. SOL-180 hidden 4x4 rational pencil over Q: separates EP_3 (mu*=0) from DP_2 (mu*=2 and
   mu*=(13 +- sqrt(41))/2 in Q(sqrt(41))) despite both having double roots in Delta(mu),
   and locates EP_2 at mu*=1 with exact Arnold jet transversality dP/dmu != 0.
2. SOL-193 hidden 4x4 irrational pencil over Q(sqrt(2)) and Q(sqrt(5)): exact quadratic
   radical EP_2 at 1 +- sqrt(2) (lambda* = 1 +- (1/2)*sqrt(2)), irrational DP_2 at
   (-5 +- sqrt(5))/4, rational DP_2 at {-11, 181/18}, and Galois conjugation invariance.
3. Complex quadratic Q(sqrt(-3)) EP_2, degree-3 irreducible cubic Q[mu]/(mu^3 - 2) EP_2,
   mixed Jordan block (J_2 (+) J_1 -> mixed_EP), identically degenerate pencil handling,
   and ResonaError input guards.
4. N26 Holomorphic Riesz-Schur (kappa = 1) polisher in dynamics.exceptional_point:
   - Exact Riesz projector idempotency ||P^2 - P|| < 1e-13 and commutation ||PA - AP|| < 1e-12.
   - 1D EP_2 polished to |k_ep| < 1e-14 with schur_cond == 1.0 (beating golden-section ~1e-7).
   - Embedded N = 10 non-normal order-3 EP_3 (2 parameters, real & complex) polished to
     ||k_vec - k_true|| < 1e-12 with schur_cond == 1.0 (crushing the float64 eps^{1/3} ~ 1e-5 barrier).
   - Clean collision_kind separation of "DP" vs "EP_2" even under non-unitary similarity.
   - engine="exact" delegation and zero scipy/sympy/mpmath imports.
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction
import math
import sys

import numpy as np
import pytest

from resona import dynamics
from resona._core import errors as E
from resona.dynamics._cloud_flow import _riesz_projector_schur, _schur_cluster_invariants


def _exact_inv_4x4(M: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(M)
    A = [
        [Fraction(v) for v in row] + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(M)
    ]
    for i in range(n):
        piv = next(r for r in range(i, n) if A[r][i] != 0)
        A[i], A[piv] = A[piv], A[i]
        pv = A[i][i]
        A[i] = [v / pv for v in A[i]]
        for r in range(n):
            if r != i and A[r][i] != 0:
                fac = A[r][i]
                A[r] = [a - fac * b for a, b in zip(A[r], A[i])]
    return [row[n:] for row in A]


def _exact_mm(X: list[list[Fraction]], Y: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(X)
    return [
        [sum(Fraction(X[i][t]) * Fraction(Y[t][j]) for t in range(n)) for j in range(n)]
        for i in range(n)
    ]


# ==============================================================================
# 1. SOL-180 Hidden 4x4 Rational Pencil (EP_3 vs DP_2 Double-Discriminant Split)
# ==============================================================================
def test_sol180_hidden_4x4_pencil_ep3_ep2_dp2_and_qsqrt41():
    """Companion of (lambda^3 - 3*mu*lambda - 2*mu) (+) [mu - 4] conjugated by unimodular S."""
    S = [
        [Fraction(1), Fraction(2), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(2)],
    ]
    S_inv = _exact_inv_4x4(S)

    # B(mu) = B0 + mu * B1
    B0 = [
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(-4)],
    ]
    B1 = [
        [Fraction(0), Fraction(0), Fraction(2), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(3), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
    ]
    A0 = _exact_mm(_exact_mm(S, B0), S_inv)
    A1 = _exact_mm(_exact_mm(S, B1), S_inv)

    atlas = dynamics.exceptional_points_exact(A0, A1)
    assert isinstance(atlas, dynamics.ExactEPAtlasResult)
    assert dataclasses.is_dataclass(atlas)
    with pytest.raises(dataclasses.FrozenInstanceError):
        atlas.discriminant_degree = 0  # type: ignore[misc]

    # Epistemic certificate checks (both attribute and dict subscript interfaces)
    cert = atlas.certificate
    assert bool(cert) and cert.accept is True and cert["accept"] is True
    assert cert.kind == "exact_algebraic_arnold_yun_faddeev"
    assert cert["kind"] == "exact_algebraic_arnold_yun_faddeev"
    assert cert.roundoff_accounted is True and cert.error_bound == 0.0 and cert.failure_probability == 0.0
    assert not atlas.identically_degenerate
    assert atlas.discriminant_degree == 9  # deg((mu - 1)^1 * [mu*(mu - 2)*(mu^2 - 13*mu + 32)]^2) == 9

    assert len(atlas.points) == 5
    assert len(atlas.ep_points) == 2
    assert len(atlas.dp_points) == 3

    by_exact = {p.mu_exact: p for p in atlas.points}

    # mu* = 0, lambda* = 0 -> EP_3 (Delta-multiplicity 2, Arnold transverse!)
    p0 = by_exact["0"]
    assert p0.kind == "EP_3"
    assert p0.order == 3 and p0.geometric_multiplicity == 1
    assert p0.nullity_profile == (1, 2, 3)
    assert p0.jordan_blocks == (3,)
    assert p0.discriminant_multiplicity == 2
    assert p0.arnold_dP_dmu_nonzero is True
    assert p0.milnor_number == 2
    assert p0.field == "Q" and p0.lambda_exact == "0"
    assert isinstance(p0.mu, float) and p0.mu == 0.0 and p0.lambda_ep == 0.0

    # mu* = 1, lambda* = -1 -> EP_2 (Delta-multiplicity 1, Arnold transverse!)
    p1 = by_exact["1"]
    assert p1.kind == "EP_2"
    assert p1.order == 2 and p1.geometric_multiplicity == 1
    assert p1.nullity_profile == (1, 2)
    assert p1.jordan_blocks == (2,)
    assert p1.discriminant_multiplicity == 1
    assert p1.arnold_dP_dmu_nonzero is True
    assert p1.milnor_number == 1
    assert p1.field == "Q" and p1.lambda_exact == "-1"
    assert p1.mu == 1.0 and p1.lambda_ep == -1.0

    # mu* = 2, lambda* = -2 -> DP_2 (ALSO Delta-multiplicity 2, cleanly separated from EP_3!)
    p2 = by_exact["2"]
    assert p2.kind == "DP_2"
    assert p2.order == 2 and p2.geometric_multiplicity == 2
    assert p2.nullity_profile == (2,)
    assert p2.jordan_blocks == (1, 1)
    assert p2.discriminant_multiplicity == 2
    assert p2.arnold_dP_dmu_nonzero is False
    assert p2.milnor_number == 0
    assert p2.field == "Q" and p2.lambda_exact == "-2"

    # Two irrational crossings mu* = (13 +- sqrt(41))/2 in Q(sqrt(41)) -> DP_2
    irr_pts = [p for p in atlas.points if p.field == "Q(sqrt(41))"]
    assert len(irr_pts) == 2
    expected_mus = sorted([(13.0 - math.sqrt(41.0)) / 2.0, (13.0 + math.sqrt(41.0)) / 2.0])
    for pt, mu_ref in zip(irr_pts, expected_mus):
        assert pt.kind == "DP_2"
        assert pt.nullity_profile == (2,)
        assert pt.jordan_blocks == (1, 1)
        assert pt.discriminant_multiplicity == 2
        assert pt.arnold_dP_dmu_nonzero is False
        assert pt.milnor_number == 0
        assert pt.minimal_polynomial == (Fraction(32), Fraction(-13), Fraction(1))
        assert isinstance(pt.mu, float) and pt.mu == pytest.approx(mu_ref, rel=0, abs=1e-14)
        assert pt.lambda_ep == pytest.approx(mu_ref - 4.0, rel=0, abs=1e-14)


# ==============================================================================
# 2. SOL-193 Hidden 4x4 Irrational Pencil over Q(sqrt(2)) & Q(sqrt(5)) + Galois Law
# ==============================================================================
def test_sol193_irrational_ep2_qsqrt2_and_dp2_qsqrt5_galois_invariance():
    """SOL-193 hidden 4x4 pencil with exact dyadic float inputs (0.5 -> Fraction(1, 2))."""
    half = Fraction(1, 2)
    B0 = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [-half, Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(10)],
    ]
    B1 = [
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
    ]
    P = [
        [Fraction(1), Fraction(2), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(2)],
    ]
    Pi = _exact_inv_4x4(P)
    A0_q = _exact_mm(_exact_mm(P, B0), Pi)
    A1_q = _exact_mm(_exact_mm(P, B1), Pi)

    atlas = dynamics.exceptional_points_exact(A0_q, A1_q)
    assert atlas.discriminant_degree == 10
    assert len(atlas.points) == 6
    assert len(atlas.ep_points) == 2
    assert len(atlas.dp_points) == 4

    # Also verify exact IEEE-754 dyadic float64 input (unimodular det == 1 similarity => denominators divide 2)
    U_uni = [
        [Fraction(1), Fraction(2), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
    ]
    U_uni_inv = _exact_inv_4x4(U_uni)
    A0_dyad = np.array([[float(x) for x in r] for r in _exact_mm(_exact_mm(U_uni, B0), U_uni_inv)], dtype=np.float64)
    A1_dyad = np.array([[float(x) for x in r] for r in _exact_mm(_exact_mm(U_uni, B1), U_uni_inv)], dtype=np.float64)
    atlas_dyad = dynamics.exceptional_points_exact(A0_dyad, A1_dyad)
    assert [p.mu_exact for p in atlas_dyad.points] == [p.mu_exact for p in atlas.points]
    assert [p.kind for p in atlas_dyad.points] == [p.kind for p in atlas.points]

    # 1 +- sqrt(2) in Q(sqrt(2)) -> EP_2 with lambda* = 1 +- (1/2)*sqrt(2)
    q2_pts = [p for p in atlas.points if p.field == "Q(sqrt(2))"]
    assert len(q2_pts) == 2
    assert {p.mu_exact for p in q2_pts} == {"1 - sqrt(2)", "1 + sqrt(2)"}
    assert {p.lambda_exact for p in q2_pts} == {"1 - (1/2)*sqrt(2)", "1 + (1/2)*sqrt(2)"}
    for p in q2_pts:
        assert p.kind == "EP_2" and p.is_ep and not p.is_dp
        assert p.nullity_profile == (1, 2) and p.jordan_blocks == (2,)
        assert p.discriminant_multiplicity == 1
        assert p.arnold_dP_dmu_nonzero is True and p.milnor_number == 1

    # (-5 +- sqrt(5))/4 in Q(sqrt(5)) -> DP_2 with lambda* = (1 -+ sqrt(5))/4
    q5_pts = [p for p in atlas.points if p.field == "Q(sqrt(5))"]
    assert len(q5_pts) == 2
    assert {p.mu_exact for p in q5_pts} == {"-5/4 - (1/4)*sqrt(5)", "-5/4 + (1/4)*sqrt(5)"}
    for p in q5_pts:
        assert p.kind == "DP_2" and p.is_dp and not p.is_ep
        assert p.nullity_profile == (2,) and p.jordan_blocks == (1, 1)
        assert p.discriminant_multiplicity == 2
        assert p.arnold_dP_dmu_nonzero is False and p.milnor_number == 0

    # Rational crossings {-11, 181/18} in Q -> DP_2 at lambda* = 10
    rat_pts = [p for p in atlas.points if p.field == "Q"]
    assert {p.mu_exact for p in rat_pts} == {"-11", "181/18"}
    for p in rat_pts:
        assert p.kind == "DP_2" and p.lambda_exact == "10" and p.lambda_ep == 10.0

    # Theorem 42.1.3 Galois conjugation invariance: points sharing minimal_polynomial must have identical Jordan profiles
    by_minpoly: dict[tuple[Fraction, ...], list] = {}
    for p in atlas.points:
        by_minpoly.setdefault(p.minimal_polynomial, []).append(p)
    for mp, group in by_minpoly.items():
        if len(mp) > 2:
            assert len(group) == len(mp) - 1
            ref = (group[0].kind, group[0].nullity_profile, group[0].jordan_blocks, group[0].arnold_dP_dmu_nonzero)
            for g in group[1:]:
                assert (g.kind, g.nullity_profile, g.jordan_blocks, g.arnold_dP_dmu_nonzero) == ref


# ==============================================================================
# 3. Complex Q(sqrt(-3)) & Cubic Q[mu]/(mu^3 - 2) EP_2s + mixed_EP + Edge Guards
# ==============================================================================
def test_complex_quadratic_qsqrt_minus3_and_cubic_cuberoot2_ep2():
    """Zero-bit-loss classification beyond real Q(sqrt(d)): Q(sqrt(-3)) and Q[mu]/(mu^3 - 2)."""
    # (a) 2x2 pencil A(mu) = [[mu, 1], [3/4, 0]] => P(lam, mu) = lam^2 - mu*lam - 3/4, Delta = mu^2 + 3
    A0_c = [["0", "1"], ["3/4", "0"]]
    A1_c = [["1", "0"], ["0", "0"]]
    res_c = dynamics.exceptional_points_exact(A0_c, A1_c)
    assert len(res_c.points) == 2
    for pt in res_c.points:
        assert pt.field == "Q(sqrt(-3))"
        assert pt.kind == "EP_2"
        assert pt.nullity_profile == (1, 2) and pt.jordan_blocks == (2,)
        assert pt.arnold_dP_dmu_nonzero is True
        assert isinstance(pt.mu, complex) and isinstance(pt.lambda_ep, complex)
        assert abs(pt.mu ** 2 + 3.0) < 1e-14
        assert pt.lambda_ep == pytest.approx(0.5 * pt.mu, abs=1e-14)
    assert {pt.mu_exact for pt in res_c.points} == {"-sqrt(-3)", "sqrt(-3)"}

    # (b) 3x3 integer pencil with P(lam, mu) = (lam - 1)^2 (lam + 2) - 2*mu^3 = lam^3 - 3*lam + 2 - 2*mu^3
    # Discriminant: -108 * mu^3 * (mu^3 - 2) -> DP_2 at mu*=0 (Delta-mult 3!) and three EP_2s at mu^3 = 2!
    A0_cub = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=int)
    A1_cub = np.array([[0, 1, 0], [0, 0, 1], [2, 0, 0]], dtype=int)
    res_cub = dynamics.exceptional_points_exact(A0_cub, A1_cub)
    assert res_cub.discriminant_degree == 6
    assert len(res_cub.points) == 4

    dp0 = [p for p in res_cub.points if p.field == "Q"]
    assert len(dp0) == 1
    assert dp0[0].mu_exact == "0" and dp0[0].kind == "DP_2"
    assert dp0[0].discriminant_multiplicity == 3 and dp0[0].arnold_dP_dmu_nonzero is False

    cub_eps = [p for p in res_cub.points if p.field == "Q[mu]/(mu^3 - 2)"]
    assert len(cub_eps) == 3
    real_cub = [p for p in cub_eps if isinstance(p.mu, float)]
    cplx_cub = [p for p in cub_eps if isinstance(p.mu, complex)]
    assert len(real_cub) == 1 and len(cplx_cub) == 2
    assert real_cub[0].mu == pytest.approx(2.0 ** (1.0 / 3.0), rel=0, abs=1e-14)
    for pt in cub_eps:
        assert pt.kind == "EP_2"
        assert pt.nullity_profile == (1, 2) and pt.jordan_blocks == (2,)
        assert pt.minimal_polynomial == (Fraction(-2), Fraction(0), Fraction(0), Fraction(1))
        assert pt.lambda_exact == "-1" and pt.lambda_ep == -1.0
        assert pt.arnold_dP_dmu_nonzero is True and pt.milnor_number == 1
        assert abs(pt.mu ** 3 - 2.0) < 1e-13


def test_mixed_ep_jordan_partition_and_identically_degenerate_and_guards():
    """Verify mixed_EP (J_2 (+) J_1 -> jordan_blocks == (2, 1)), identically degenerate pencils, and errors."""
    # At mu = 0, A(0) = J_2(0) (+) [0] => alg mult 3, geo mult 2 => mixed_EP with blocks (2, 1)
    A0_mix = [[0, 1, 0], [0, 0, 0], [0, 0, 0]]
    A1_mix = [[0, 0, 0], [1, 0, 0], [0, 0, 1]]
    res_mix = dynamics.exceptional_points_exact(A0_mix, A1_mix)
    p_mix = [p for p in res_mix.points if p.mu_exact == "0"][0]
    assert p_mix.kind == "mixed_EP"
    assert p_mix.order == 3 and p_mix.geometric_multiplicity == 2
    assert p_mix.nullity_profile == (2, 3)
    assert p_mix.jordan_blocks == (2, 1)

    # Identically degenerate pencil: A(mu) = diag(mu, mu, 2) has permanent double eigenvalue mu,
    # PLUS an isolated triple DP_3 collision at mu = 2!
    A0_deg = np.diag([0, 0, 2])
    A1_deg = np.diag([1, 1, 0])
    res_deg = dynamics.exceptional_points_exact(A0_deg, A1_deg)
    assert res_deg.identically_degenerate is True
    assert any(p.mu_exact == "2" and p.kind == "DP_3" and p.jordan_blocks == (1, 1, 1) for p in res_deg.points)

    # Typed ResonaError guards
    with pytest.raises(E.ShapeError):
        dynamics.exceptional_points_exact(np.ones((1, 1)), np.ones((1, 1)))
    with pytest.raises(E.ShapeError):
        dynamics.exceptional_points_exact(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(E.ShapeError):
        dynamics.exceptional_points_exact(np.ones((2, 2)), np.ones((3, 3)))
    with pytest.raises(E.NonFiniteInput):
        dynamics.exceptional_points_exact([[np.nan, 1.0], [0.0, 0.0]], np.eye(2))
    with pytest.raises(E.NonFiniteInput):
        dynamics.exceptional_points_exact([[np.inf, 1.0], [0.0, 0.0]], np.eye(2))
    with pytest.raises(E.UnsupportedType):
        dynamics.exceptional_points_exact(np.array([[True, False], [False, True]]), np.eye(2))


# ==============================================================================
# 4. N26 Holomorphic Riesz-Schur (kappa = 1) Polisher in dynamics.exceptional_point
# ==============================================================================
def test_riesz_schur_projector_identities_and_jacobian_vs_fd():
    """Explicitly check ||P^2 - P|| < 1e-13, ||PA - AP|| < 1e-12, cond(U_q) == 1, and J_tau vs FD."""
    rng = np.random.default_rng(20261206)
    N, q = 10, 3
    lam_ep = 1.5 - 0.4j
    J3 = np.array([[lam_ep, 1.0, 0.0], [0.0, lam_ep, 1.0], [0.0, 0.0, lam_ep]], dtype=np.complex128)
    bg = np.linspace(-4.0, -1.0, N - 3) + 1j * rng.uniform(-0.7, 0.7, size=N - 3)
    A_core = np.zeros((N, N), dtype=np.complex128)
    A_core[:3, :3] = J3
    A_core[3:, 3:] = np.diag(bg)

    S = np.eye(N) + 0.35 * (rng.standard_normal((N, N)) + 0.3j * rng.standard_normal((N, N))) / math.sqrt(N)
    S_inv = np.linalg.inv(S)
    A_ep = S @ A_core @ S_inv

    P, U_q, Vh_q, T11, sep = _riesz_projector_schur(A_ep, lam_ep, q)
    assert sep > 1.5
    assert np.linalg.cond(U_q) == pytest.approx(1.0, abs=1e-14)
    assert np.linalg.norm(P @ P - P) < 1e-13
    assert np.linalg.norm(P @ A_ep - A_ep @ P) < 1e-12

    B1 = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    B2 = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    Bs = [B1, B2]
    A_test = A_ep + 0.05 * B1 - 0.03 * B2
    _, tau0, _, J_an, _, _, _, _, _, _ = _schur_cluster_invariants(A_test, Bs, q, lam_ep)

    eps = 2e-4
    J_fd = np.zeros_like(J_an)
    for j in range(2):
        tp1 = _schur_cluster_invariants(A_test + eps * Bs[j], None, q, lam_ep)[1]
        tm1 = _schur_cluster_invariants(A_test - eps * Bs[j], None, q, lam_ep)[1]
        tp2 = _schur_cluster_invariants(A_test + 2 * eps * Bs[j], None, q, lam_ep)[1]
        tm2 = _schur_cluster_invariants(A_test - 2 * eps * Bs[j], None, q, lam_ep)[1]
        J_fd[:, j] = (8.0 * (tp1 - tm1) - (tp2 - tm2)) / (12.0 * eps)
    assert np.linalg.norm(J_an - J_fd) / np.linalg.norm(J_an) < 1e-9


def test_exceptional_point_1d_ep2_machine_precision_and_dp_vs_ep_classification():
    """1D EP_2 reaches |k_ep| < 1e-14 with schur_cond == 1.0, and collision_kind separates DP from EP_2."""
    # Canonical 2x2 EP_2 at k = 0 with bracket endpoint at -1e-12
    A0 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    B = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    out = dynamics.exceptional_point(A0, [B], bracket=(1.0, -1e-12), target_pair=[1.0, -1.0], n_scan=101)
    assert abs(out["k_ep"]) < 1e-14
    assert out["schur_cond"] == pytest.approx(1.0, abs=1e-13)
    assert out["collision_kind"] == "EP_2"
    assert out["tau_norm"] < 1e-14
    assert out["nilpotent_norm"] == pytest.approx(1.0, abs=1e-12)

    # Diagonalizable crossing DP_2 under non-unitary similarity S (k_true = 0.25)
    rng = np.random.default_rng(42)
    S = np.eye(4) + 0.4 * rng.standard_normal((4, 4))
    S_inv = np.linalg.inv(S)
    k_dp_true = 0.25
    D0 = np.diag([-k_dp_true, k_dp_true, 3.5, -3.5])
    D1 = np.diag([1.0, -1.0, 0.0, 0.0])
    A0_dp = S @ D0 @ S_inv
    B_dp = S @ D1 @ S_inv
    out_dp = dynamics.exceptional_point(
        A0_dp, [B_dp], bracket=(0.0, 0.7), target_pair=[-k_dp_true, k_dp_true], n_scan=41
    )
    assert abs(out_dp["k_ep"] - k_dp_true) < 1e-13
    assert out_dp["collision_kind"] == "DP"
    assert out_dp["nilpotent_norm"] < 1e-12
    assert out_dp["schur_cond"] == pytest.approx(1.0, abs=1e-13)


def test_exceptional_point_embedded_n10_order3_ep3_multiparameter():
    """Embedded N = 10 non-normal order-3 EP_3 (both complex and real 2-parameter families) to < 1e-12."""
    rng = np.random.default_rng(20260605)
    N = 10

    # (a) Complex N = 10 embedded EP_3 with 2 complex parameters
    lam_true_c = 1.4 - 0.35j
    J3_c = np.array([[lam_true_c, 1.0, 0.0], [0.0, lam_true_c, 1.0], [0.0, 0.0, lam_true_c]], dtype=np.complex128)
    bg_c = np.linspace(-3.5, -0.8, N - 3) + 1j * rng.uniform(-0.6, 0.6, size=N - 3)
    A_core_c = np.zeros((N, N), dtype=np.complex128)
    A_core_c[:3, :3] = J3_c
    A_core_c[3:, 3:] = np.diag(bg_c)
    S_c = np.eye(N) + 0.3 * (rng.standard_normal((N, N)) + 0.4j * rng.standard_normal((N, N))) / math.sqrt(N)
    S_c_inv = np.linalg.inv(S_c)

    E1_c = np.zeros((N, N), dtype=np.complex128)
    E1_c[2, 0] = 1.0
    E1_c[1, 0] = 0.35 - 0.15j
    E2_c = np.zeros((N, N), dtype=np.complex128)
    E2_c[2, 1] = 1.0
    E2_c[0, 2] = -0.2 + 0.1j
    B1_c = S_c @ E1_c @ S_c_inv
    B2_c = S_c @ E2_c @ S_c_inv
    k_true_c = np.array([0.31 - 0.19j, -0.24 + 0.16j], dtype=np.complex128)
    A0_c = S_c @ A_core_c @ S_c_inv - k_true_c[0] * B1_c - k_true_c[1] * B2_c

    out_c = dynamics.exceptional_point(
        A0_c, [B1_c, B2_c], target_pair=[lam_true_c], order=3, k0=np.zeros(2, dtype=np.complex128)
    )
    assert np.linalg.norm(out_c["k_vec"] - k_true_c) < 1e-12
    assert abs(out_c["lambda_ep"] - lam_true_c) < 1e-13
    assert out_c["schur_cond"] == pytest.approx(1.0, abs=1e-12)
    assert out_c["collision_kind"] == "EP_3"
    assert out_c["order"] == 3
    assert out_c["tau_norm"] < 1e-13

    # (b) Real N = 10 embedded EP_3 with 2 real parameters
    lam_true_r = 1.75
    J3_r = np.array([[lam_true_r, 1.0, 0.0], [0.0, lam_true_r, 1.0], [0.0, 0.0, lam_true_r]], dtype=float)
    bg_r = np.linspace(-4.0, -1.0, N - 3)
    A_core_r = np.zeros((N, N), dtype=float)
    A_core_r[:3, :3] = J3_r
    A_core_r[3:, 3:] = np.diag(bg_r)
    S_r = np.eye(N) + 0.3 * rng.standard_normal((N, N)) / math.sqrt(N)
    S_r_inv = np.linalg.inv(S_r)
    E1_r = np.zeros((N, N), dtype=float); E1_r[2, 0] = 1.0; E1_r[1, 0] = 0.25
    E2_r = np.zeros((N, N), dtype=float); E2_r[2, 1] = 1.0
    B1_r = S_r @ E1_r @ S_r_inv
    B2_r = S_r @ E2_r @ S_r_inv
    k_true_r = np.array([0.28, -0.22], dtype=float)
    A0_r = S_r @ A_core_r @ S_r_inv - k_true_r[0] * B1_r - k_true_r[1] * B2_r

    out_r = dynamics.exceptional_point(
        A0_r, [B1_r, B2_r], target_pair=[lam_true_r], order=3, k0=[0.0, 0.0]
    )
    assert out_r["k_vec"].dtype == np.float64
    assert np.linalg.norm(out_r["k_vec"] - k_true_r) < 1e-12
    assert out_r["schur_cond"] == pytest.approx(1.0, abs=1e-12)
    assert out_r["collision_kind"] == "EP_3"


def test_exceptional_point_exact_engine_delegation_and_no_forbidden_deps():
    """engine='exact' delegates cleanly to exceptional_points_exact, and zero scipy/sympy/mpmath loaded."""
    A0 = [[0, 1], [0, 0]]
    A1 = [[0, 0], [1, 0]]
    atlas = dynamics.exceptional_point(A0, [A1], engine="exact")
    assert isinstance(atlas, dynamics.ExactEPAtlasResult)
    assert len(atlas.ep_points) == 1
    assert atlas.ep_points[0].kind == "EP_2" and atlas.ep_points[0].mu_exact == "0"

    with pytest.raises(E.InvalidArgument):
        dynamics.exceptional_point(A0, [A1, A1], engine="exact")
    with pytest.raises(E.InvalidArgument):
        dynamics.exceptional_point(A0, [A1], engine="unknown_engine")
    with pytest.raises(E.InvalidArgument):
        dynamics.exceptional_point(A0, [A1])

    import pathlib
    import subprocess
    repo_root = str(pathlib.Path(dynamics.__file__).resolve().parents[2])
    code = (
        "import sys, numpy as np; from resona import dynamics; "
        "dynamics.exceptional_points_exact([[0, 1], [0, 0]], [[0, 0], [1, 0]]); "
        "dynamics.exceptional_point(np.array([[0., 1.], [0., 0.]], complex), "
        "[np.array([[0., 0.], [1., 0.]], complex)], bracket=(1.0, -1e-9), target_pair=[1.0, -1.0]); "
        "assert 'scipy' not in sys.modules and 'sympy' not in sys.modules and 'mpmath' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": repo_root, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
