"""Equivariance lock: the 42 symmetry laws of the audited 6.0 functions, on the live API.

Generators: X ↦ αX (α > 0: degree of homogeneity; α = −1: the sign element),
X ↦ U X Vᴴ (unitary/orthogonal equivariance), A ↦ Aᴴ (adjoint), x ↦ x + c
(shift) and complex conjugation.  Each law is stated with the deviation it is
allowed (relative, rounding level unless the law is approximate by nature).
"""
from __future__ import annotations

import warnings
from fractions import Fraction

import numpy as np
import pytest

from resona import algebra, defect, dynamics, free, operator, rmt, solve


def _orth(n, rng):
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    return Q * np.sign(np.diag(R))


def _rel(a, b):
    a, b = np.asarray(a, complex).ravel(), np.asarray(b, complex).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def _spiked(m, n, rng, r=3):
    S = (rng.standard_normal((m, r)) * np.array([9, 6, 4][:r])) @ rng.standard_normal((r, n)) / np.sqrt(n)
    return S + rng.standard_normal((m, n)) / np.sqrt(n)


def _roots(coeffs):
    r = solve.polynomial_roots_exact(coeffs)
    return np.sort_complex(np.repeat(np.asarray(r.roots, complex), np.asarray(r.multiplicity)))


def laws():
    rng = np.random.default_rng(7)
    L = []

    def add(module, fn, gen, law, check, tol=1e-8):
        L.append(pytest.param(check, tol, id=f"{module}.{fn}|{gen}|{law}"))

    # operator.probe (krylov_dim = N: the nodes are the eigenvalues)
    G = rng.standard_normal((30, 30))
    A = (G + G.T) / 2
    nodes = lambda M: np.sort(np.asarray(operator.probe(M, krylov_dim=30, probes=1, seed=0).nodes, float))  # noqa: E731
    base = nodes(A)
    Q = _orth(30, rng)
    add("operator", "probe", "scale", "nodes(αA) = α·nodes(A)", lambda: _rel(nodes(2.7 * A), 2.7 * base))
    add("operator", "probe", "sign", "nodes(−A) = −nodes(A) reversed", lambda: _rel(nodes(-A), -base[::-1]))
    add("operator", "probe", "unitary", "nodes(Q A Qᵀ) = nodes(A)", lambda: _rel(nodes(Q @ A @ Q.T), base))
    add("operator", "probe", "shift", "nodes(A + cI) = nodes(A) + c",
        lambda: _rel(nodes(A + 0.37 * np.eye(30)), base + 0.37))

    # free.caustic_time
    mu = (np.array([-1.3, -0.2, 0.9, 2.0]), np.array([0.1, 0.4, 0.3, 0.2]))
    tc = lambda m: free.caustic_time(m).t_c  # noqa: E731
    t0 = tc(mu)
    add("free", "caustic_time", "scale", "t_c(αμ) = α²·t_c(μ)", lambda: _rel(tc((2.7 * mu[0], mu[1])), 2.7 ** 2 * t0))
    add("free", "caustic_time", "sign", "t_c(−μ) = t_c(μ)", lambda: _rel(tc((-mu[0], mu[1])), t0))
    add("free", "caustic_time", "shift", "t_c(μ + c) = t_c(μ)", lambda: _rel(tc((mu[0] + 0.37, mu[1])), t0))

    # rmt.shrink_singular
    X = _spiked(60, 40, rng)
    U6, V4 = _orth(60, rng), _orth(40, rng)
    sh = lambda M: np.asarray(rmt.shrink_singular(M, method="optshrink"))  # noqa: E731
    S0 = sh(X)
    add("rmt", "shrink_singular", "scale", "S(αX) = α·S(X)", lambda: _rel(sh(2.7 * X), 2.7 * S0))
    add("rmt", "shrink_singular", "sign", "S(−X) = −S(X)", lambda: _rel(sh(-X), -S0))
    add("rmt", "shrink_singular", "unitary", "S(U X Vᵀ) = U S(X) Vᵀ", lambda: _rel(sh(U6 @ X @ V4.T), U6 @ S0 @ V4.T))
    add("rmt", "shrink_singular", "adjoint", "S(Xᵀ) = S(X)ᵀ", lambda: _rel(sh(X.T), S0.T))

    # rmt.clean_covariance (direct and precision)
    Y = rng.standard_normal((200, 40)) @ np.diag(np.linspace(0.5, 2, 40))
    C = Y.T @ Y / 200
    Qc = _orth(40, rng)
    cc = lambda M, inv=False: rmt.clean_covariance(M, 0.2, inverse=inv).matrix  # noqa: E731
    C0, Ci = cc(C), cc(C, True)
    add("rmt", "clean_covariance", "scale", "Ξ(αC) = α·Ξ(C)", lambda: _rel(cc(2.7 * C), 2.7 * C0))
    add("rmt", "clean_covariance", "unitary", "Ξ(Q C Qᵀ) = Q Ξ(C) Qᵀ", lambda: _rel(cc(Qc @ C @ Qc.T), Qc @ C0 @ Qc.T))
    add("rmt", "clean_covariance(inverse)", "scale", "Ξ_inv(αC) = α⁻¹·Ξ_inv(C)", lambda: _rel(cc(2.7 * C, True), Ci / 2.7))
    add("rmt", "clean_covariance(inverse)", "unitary", "Ξ_inv(Q C Qᵀ) = Q Ξ_inv(C) Qᵀ",
        lambda: _rel(cc(Qc @ C @ Qc.T, True), Qc @ Ci @ Qc.T))

    # algebra.polar (exact and denoised)
    pol = lambda M, **k: np.asarray(algebra.polar(M, **k).factor)  # noqa: E731
    P0 = pol(X)
    add("algebra", "polar", "scale", "U(αX) = U(X)", lambda: _rel(pol(2.7 * X), P0))
    add("algebra", "polar", "sign", "U(−X) = −U(X)", lambda: _rel(pol(-X), -P0))
    add("algebra", "polar", "unitary", "U(W X Vᵀ) = W U(X) Vᵀ", lambda: _rel(pol(U6 @ X @ V4.T), U6 @ P0 @ V4.T))
    add("algebra", "polar", "adjoint", "U(Xᵀ) = U(X)ᵀ", lambda: _rel(pol(X.T), P0.T))
    Xc = X + 1j * _spiked(60, 40, rng)
    Pc = pol(Xc)
    add("algebra", "polar", "conj", "U(X̄) = conj U(X)", lambda: _rel(pol(np.conj(Xc)), np.conj(Pc)))
    Po = pol(X, denoise="optshrink")
    add("algebra", "polar(denoise='optshrink')", "scale", "Û(αX) = Û(X)",
        lambda: _rel(pol(2.7 * X, denoise="optshrink"), Po))
    add("algebra", "polar(denoise='optshrink')", "sign", "Û(−X) = −Û(X)", lambda: _rel(pol(-X, denoise="optshrink"), -Po))
    add("algebra", "polar(denoise='optshrink')", "unitary", "Û(W X Vᵀ) = W Û(X) Vᵀ",
        lambda: _rel(pol(U6 @ X @ V4.T, denoise="optshrink"), U6 @ Po @ V4.T))

    # algebra.joint_diag: joint eigenvalues, invariant under a simultaneous rotation, degree 1
    Qj = _orth(6, rng)
    D = rng.standard_normal((3, 6))
    ops = np.array([Qj @ np.diag(d) @ Qj.T for d in D])

    def jvals(o):
        V = np.asarray(algebra.joint_diag(o).basis)
        return np.sort(np.einsum("ji,kjl,li->ki", V, o, V), axis=1)
    J0 = jvals(ops)
    Qr = _orth(6, rng)
    add("algebra", "joint_diag", "unitary", "joint eigenvalues of {Q A_k Qᵀ} = those of {A_k}",
        lambda: _rel(jvals(np.array([Qr @ a @ Qr.T for a in ops])), J0), tol=1e-7)
    add("algebra", "joint_diag", "scale", "joint eigenvalues of {α A_k} = α·…", lambda: _rel(jvals(2.7 * ops), 2.7 * J0),
        tol=1e-7)

    # dynamics.koopman
    Ad = _orth(5, rng) @ np.diag([0.95, 0.9, 0.7, 0.5, 0.3]) @ _orth(5, rng).T
    x = rng.standard_normal(5)
    T = [x]
    for _ in range(30):
        x = Ad @ x
        T.append(x)
    T = np.array(T).T
    kev = lambda M, aff=False: np.sort_complex(np.asarray(dynamics.koopman(M, affine=aff).multipliers))  # noqa: E731
    K0 = kev(T)
    Qk = _orth(5, rng)
    c5 = 0.37 * np.ones((5, 1))
    add("dynamics", "koopman", "unitary", "eig K(Q X) = eig K(X)", lambda: _rel(kev(Qk @ T), K0))
    add("dynamics", "koopman", "scale", "eig K(αX) = eig K(X)", lambda: _rel(kev(2.7 * T), K0))
    add("dynamics", "koopman(affine=True)", "shift", "eig K(X + c) = eig K(X) (the offset cancels)",
        lambda: _rel(kev(T + c5, True), kev(T, True)))
    add("dynamics", "koopman(affine=False)", "shift",
        "NOT invariant: a linear model cannot absorb x ↦ x + c (deviation > 1e-3 expected)",
        lambda: 1.0 / max(_rel(kev(T + c5), K0), 1e-300), tol=1e3)

    # defect.smallest_singular_value (5.x sigma_min)
    Ad2 = rng.standard_normal((20, 20)) + 3 * np.diag(np.ones(19), 1)
    z = 0.3 + 0.2j
    sm = lambda M, zz: float(defect.smallest_singular_value(M, zz))  # noqa: E731
    s0 = sm(Ad2, z)
    Qd = _orth(20, rng)
    add("defect", "sigma_min", "scale", "σ_min(αA − αz) = |α| σ_min(A − z)", lambda: _rel(sm(2.7 * Ad2, 2.7 * z), 2.7 * s0),
        tol=1e-7)
    add("defect", "sigma_min", "sign", "σ_min(−A + z) = σ_min(A − z)", lambda: _rel(sm(-Ad2, -z), s0), tol=1e-7)
    add("defect", "sigma_min", "unitary", "σ_min(Q A Qᵀ − z) = σ_min(A − z)", lambda: _rel(sm(Qd @ Ad2 @ Qd.T, z), s0),
        tol=1e-7)
    add("defect", "sigma_min", "adjoint", "σ_min(A* − z̄) = σ_min(A − z)", lambda: _rel(sm(Ad2.T, np.conj(z)), s0), tol=1e-7)
    add("defect", "sigma_min", "shift", "σ_min((A + cI) − (z + c)) = σ_min(A − z)",
        lambda: _rel(sm(Ad2 + 0.37 * np.eye(20), z + 0.37), s0), tol=1e-7)

    # solve.rayleigh_polish
    Gs = rng.standard_normal((25, 25))
    As = (Gs + Gs.T) / 2
    ev = np.linalg.eigvalsh(As)
    sig = float(ev[7] + 0.02 * (ev[8] - ev[6]))
    rq = lambda M, s_: float(solve.rayleigh_polish(M, s_, max_iter=8))  # noqa: E731
    l0 = rq(As, sig)
    Qs = _orth(25, rng)
    add("solve", "rayleigh_polish", "shift", "λ(A + cI, σ + c) = λ(A, σ) + c",
        lambda: _rel(rq(As + 0.37 * np.eye(25), sig + 0.37), l0 + 0.37), tol=1e-12)
    add("solve", "rayleigh_polish", "scale", "λ(αA, ασ) = α λ(A, σ)", lambda: _rel(rq(2.7 * As, 2.7 * sig), 2.7 * l0),
        tol=1e-12)
    add("solve", "rayleigh_polish", "sign", "λ(−A, −σ) = −λ(A, σ)", lambda: _rel(rq(-As, -sig), -l0), tol=1e-12)
    add("solve", "rayleigh_polish", "unitary", "λ(Q A Qᵀ, σ) = λ(A, σ)", lambda: _rel(rq(Qs @ As @ Qs.T, sig), l0),
        tol=1e-12)

    # solve.nonsmooth_ravine (short runs: the iterates themselves are equivariant)
    d = 6
    Wm = _orth(d, rng) @ np.diag([1, 1, 3, 10, 30, 100.0])
    cvec = rng.standard_normal(d)
    Qn = _orth(d, rng)

    def mk(shift=np.zeros(d), R=np.eye(d)):
        def f(x):
            y = Wm @ (R.T @ (x - shift))
            return float(np.sum(np.abs(y))), R @ (Wm.T @ np.sign(y))
        return f
    x0 = np.ones(d)
    run = lambda f, x: solve.nonsmooth_ravine(f, x, memory_rank=3, stagnation_tol=0.0, max_iter=40).x  # noqa: E731
    xs0 = run(mk(), x0)
    add("solve", "nonsmooth_ravine", "shift", "x*(f(· − c), x0 + c) = x*(f, x0) + c",
        lambda: _rel(run(mk(shift=cvec), x0 + cvec), xs0 + cvec), tol=1e-6)
    add("solve", "nonsmooth_ravine", "unitary", "x*(f(Qᵀ ·), Q x0) = Q x*(f, x0)",
        lambda: _rel(run(mk(R=Qn), Qn @ x0), Qn @ xs0), tol=1e-6)

    # solve.polynomial_roots_exact: exact rational rescaling and shift of the roots
    roots = [Fraction(1, 3), Fraction(1, 3), 2, Fraction(-5, 4)]
    base_r = _roots(solve.exact_polynomial(roots))
    add("solve", "polynomial_roots_exact", "scale", "roots(p(x/α)) = α·roots(p), α = 3",
        lambda: _rel(_roots(solve.exact_polynomial([3 * r for r in roots])), 3 * base_r), tol=1e-12)
    add("solve", "polynomial_roots_exact", "shift", "roots(p(x − c)) = roots(p) + c, c = 1/2",
        lambda: _rel(_roots(solve.exact_polynomial([r + Fraction(1, 2) for r in roots])), base_r + 0.5), tol=1e-12)
    return L


LAWS = laws()


def test_there_are_42_laws_over_7_subsystems():
    assert len(LAWS) == 42
    mods = {p.id.split(".")[0] for p in LAWS}
    assert mods == {"operator", "free", "rmt", "algebra", "dynamics", "defect", "solve"}


@pytest.mark.parametrize("check, tol", LAWS)
def test_equivariance_law(check, tol):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dev = float(check())
    assert dev <= tol
