"""Essentiality lock: every audited parameter (and output field) changes the result.

A parameter p of f is essential iff two admissible calls that differ only in p
give different results (output, certificate or typed outcome).  Each of the 47
locked witnesses is executed here as a real pair of calls on the live 6.0 API.
"""
from __future__ import annotations

import dataclasses
import warnings
from fractions import Fraction

import numpy as np
import pytest

from resona import algebra, dynamics, free, operator, rmt, solve
from resona._core.errors import ResonaError


def _view(x):
    """A comparable view of a result: records become dicts, typed errors their class name."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _view(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, float) and type(x) is not float:          # float subclasses (RayleighResult)
        d = {"value": float(x)}
        d.update({k: _view(v) for k, v in vars(x).items()})
        return d
    if hasattr(x, "nodes") and hasattr(x, "weights"):
        return {"nodes": np.asarray(x.nodes), "weights": np.asarray(x.weights)}
    return x


def _differs(a, b, rtol=1e-12):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) != set(b) or any(_differs(a[k], b[k]) for k in a)
    if a is None or b is None:
        return (a is None) != (b is None)
    if isinstance(a, str) or isinstance(b, str):
        return a != b
    try:
        A, B = np.asarray(a), np.asarray(b)
        if A.shape != B.shape:
            return True
        if A.dtype.kind in "fciub" and B.dtype.kind in "fciub":
            return not np.allclose(A, B, rtol=rtol, atol=1e-300, equal_nan=True)
        return bool(np.any(A != B))
    except Exception:  # noqa: BLE001
        return a is not b


def _outcome(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return _view(f())
        except ResonaError as e:           # the typed outcome of a call is part of its output
            return f"{type(e).__name__}"


def _spiked(m, n, rng, r=3):
    S = (rng.standard_normal((m, r)) * np.array([9, 6, 4][:r])) @ rng.standard_normal((r, n)) / np.sqrt(n)
    return S + rng.standard_normal((m, n)) / np.sqrt(n)


def _traj(rng, noise=0.0):
    A = np.linalg.qr(rng.standard_normal((5, 5)))[0] @ np.diag([0.95, 0.9, 0.7, 0.5, 0.3])
    x = rng.standard_normal(5)
    T = [x]
    for _ in range(40):
        x = A @ x
        T.append(x)
    T = np.array(T).T + 0.37
    return T + noise * rng.standard_normal(T.shape)


def _ravine_f(d=8, seed=3, cond=300.0):
    rng = np.random.default_rng(seed)
    W = np.linalg.qr(rng.standard_normal((d, d)))[0] @ np.diag(np.geomspace(1, cond, d))

    def f(x):
        y = W @ x
        return float(np.sum(np.abs(y))), W.T @ np.sign(y)
    return f


def _witnesses():
    rng = np.random.default_rng(11)
    X = _spiked(60, 40, rng)
    Y = rng.standard_normal((200, 40)) @ np.diag(np.linspace(0.5, 2, 40))
    C = Y.T @ Y / 200
    T = _traj(rng, 0.02)
    f = _ravine_f()
    x0 = np.ones(8)
    G = rng.standard_normal((25, 25))
    As = (G + G.T) / 2
    ev = np.linalg.eigvalsh(As)
    sig = float(ev[7] + 0.3 * (ev[8] - ev[6]))
    near = [Fraction(1), Fraction(1) + Fraction(1, 10 ** 4), Fraction(3), Fraction(-2)]
    ops = np.array([np.diag(d) for d in rng.standard_normal((3, 6))])
    Rq = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    ops = np.array([Rq @ a @ Rq.T for a in ops]) + 1e-3 * rng.standard_normal((3, 6, 6))
    ops = (ops + ops.transpose(0, 2, 1)) / 2
    Hc = ops + 1j * 1e-2 * (lambda Z: Z - Z.transpose(0, 2, 1))(rng.standard_normal((3, 6, 6)))
    Gh = rng.standard_normal((30, 30))
    rng3 = np.random.default_rng(3)
    Xg = rng3.standard_normal((30, 20))
    Xr = np.diag([3.0, 1.0, 0.0, 1e-3, 0.5, 0.0, 0.0, 0.0])
    Xr[0, 3] = 0.2
    lam40 = np.sort(np.linalg.eigvalsh((lambda Z: Z @ Z.T / 120)(np.random.default_rng(5).standard_normal((40, 120)))))
    m2 = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    m25 = (np.array([-2.5, 2.5]), np.array([0.5, 0.5]))
    jd = lambda **k: algebra.joint_diag(ops, **k)  # noqa: E731
    pol = algebra.polar
    cc = rmt.clean_covariance
    kp = dynamics.koopman
    rv = solve.nonsmooth_ravine
    rq = solve.rayleigh_polish
    pr = solve.polynomial_roots_exact
    ep = solve.exact_polynomial

    W = []

    def add(fn, p, a, b, kind="parameter"):
        W.append(pytest.param(a, b, id=f"{fn}.{p}"))

    add("algebra.joint_diag", "max_iter", lambda: jd(max_iter=1), lambda: jd(max_iter=50))
    add("algebra.joint_diag", "tol", lambda: jd(tol=1e-12), lambda: jd(tol=1e-1))
    add("algebra.joint_diag", "unitary", lambda: algebra.joint_diag(Hc, unitary=False),
        lambda: algebra.joint_diag(Hc, unitary=True))
    add("algebra.polar", "X", lambda: pol(X), lambda: pol(_spiked(60, 40, np.random.default_rng(5))))
    add("algebra.polar", "denoise", lambda: pol(Xg, denoise=False), lambda: pol(Xg, denoise="gavish_donoho"))
    add("algebra.polar", "power_iterations",
        lambda: pol(X, denoise="optshrink", solver="randomized", rank=3, power_iterations=0),
        lambda: pol(X, denoise="optshrink", solver="randomized", rank=3, power_iterations=2))
    add("algebra.polar", "rank", lambda: pol(X, denoise="optshrink", solver="randomized", rank=2),
        lambda: pol(X, denoise="optshrink", solver="randomized", rank=3))
    add("algebra.polar", "result.retained_energy", lambda: pol(X, denoise="optshrink").retained_energy,
        lambda: pol(10 * _spiked(60, 40, np.random.default_rng(9), r=1), denoise="bulk_filter").retained_energy,
        kind="output_field")
    add("algebra.polar", "rtol", lambda: pol(Xr, rtol=1e-12), lambda: pol(Xr, rtol=0.9))
    add("algebra.polar", "solver", lambda: pol(X, denoise="optshrink", solver="svd"),
        lambda: pol(X, denoise="optshrink", solver="randomized", rank=3, power_iterations=0))
    Tg = np.random.default_rng(2).standard_normal((6, 40))
    add("dynamics.koopman", "affine", lambda: kp(Tg, affine=False), lambda: kp(Tg, affine=True))
    add("dynamics.koopman", "denoise", lambda: kp(T, denoise=False), lambda: kp(T, denoise=True))
    add("dynamics.koopman", "dt", lambda: kp(T, dt=1.0), lambda: kp(T, dt=0.1))
    add("dynamics.koopman", "rank", lambda: kp(Tg, rank=2), lambda: kp(Tg, rank=4))
    add("dynamics.koopman", "rtol", lambda: kp(Tg, rtol=1e-10), lambda: kp(Tg, rtol=0.9))
    add("dynamics.koopman", "snapshots", lambda: kp(T), lambda: kp(_traj(np.random.default_rng(2), 0.02)))
    add("free.caustic_time", "spectrum", lambda: free.caustic_time((np.array([-1.0, 1.0]), np.array([0.3, 0.7]))),
        lambda: free.caustic_time((np.array([-1.0, 1.0]), np.array([0.5, 0.5]))))
    add("free.caustic_time", "t_max", lambda: free.caustic_time(m25, t_max=4.0), lambda: free.caustic_time(m25, t_max=10.0))
    add("free.shock_time", "eta", lambda: free.shock_time(m2, eta=0.002), lambda: free.shock_time(m2, eta=0.02))
    add("free.shock_time", "spectral", lambda: free.shock_time(m2), lambda: free.shock_time((0.5 * m2[0], m2[1])))
    add("free.shock_time", "t_max", lambda: free.shock_time(m25, t_max=4.0), lambda: free.shock_time(m25, t_max=10.0))
    add("operator.probe", "hermitian", lambda: operator.probe(Gh, hermitian=True, krylov_dim=30, probes=1),
        lambda: operator.probe(Gh, hermitian=False, krylov_dim=30))
    add("rmt.clean_covariance", "C", lambda: cc(C, 0.2), lambda: cc(C + np.diag(np.linspace(0, 1, 40)), 0.2))
    add("rmt.clean_covariance", "aspect_ratio", lambda: cc(C, 0.2), lambda: cc(C, 0.5))
    add("rmt.clean_covariance", "eta", lambda: cc(lam40, 1 / 3, eta=0.01), lambda: cc(lam40, 1 / 3, eta=0.2))
    add("rmt.clean_covariance", "inverse", lambda: cc(C, 0.2), lambda: cc(C, 0.2, inverse=True))
    add("rmt.clean_covariance", "loo", lambda: cc(lam40, 1 / 3, loo=True), lambda: cc(lam40, 1 / 3, loo=False))
    add("rmt.clean_covariance", "mode", lambda: cc(C, 0.2, noise_sigma=0.1),
        lambda: cc(C, 0.2, mode="additive", noise_sigma=0.1))
    add("rmt.clean_covariance", "noise_sigma", lambda: cc(lam40, mode="additive", noise_sigma=0.2),
        lambda: cc(lam40, mode="additive", noise_sigma=0.5))
    add("rmt.clean_covariance", "preserve_trace", lambda: cc(lam40, 1 / 3, preserve_trace=True),
        lambda: cc(lam40, 1 / 3, preserve_trace=False))
    add("rmt.dyson_ensemble", "beta", lambda: rmt.dyson_ensemble(1.0, 50), lambda: rmt.dyson_ensemble(4.0, 50))
    add("rmt.dyson_ensemble", "n", lambda: rmt.dyson_ensemble(2.0, 50), lambda: rmt.dyson_ensemble(2.0, 60))
    add("solve.nonsmooth_ravine", "alpha", lambda: rv(f, x0, memory_rank=3, alpha=2.0, max_iter=60),
        lambda: rv(f, x0, memory_rank=3, alpha=3.0, max_iter=60))
    add("solve.nonsmooth_ravine", "func", lambda: rv(f, x0, memory_rank=3, max_iter=60),
        lambda: rv(_ravine_f(seed=4), x0, memory_rank=3, max_iter=60))
    add("solve.nonsmooth_ravine", "max_calls", lambda: rv(f, x0, memory_rank=3, max_iter=60, max_calls=40),
        lambda: rv(f, x0, memory_rank=3, max_iter=60))
    add("solve.nonsmooth_ravine", "max_iter", lambda: rv(f, x0, memory_rank=3, max_iter=30),
        lambda: rv(f, x0, memory_rank=3, max_iter=60))
    add("solve.nonsmooth_ravine", "memory_rank", lambda: rv(f, x0, memory_rank=2, max_iter=60),
        lambda: rv(f, x0, memory_rank=5, max_iter=60))
    f10 = _ravine_f(cond=10.0)
    # the locked pair (1e-12 vs 1e-2 on the cond-10 ravine, 400 iterations): the gap estimate of the
    # stagnation test is floored at stagnation_tol·|f(x0)|, so at 1e-2 the run stops on stagnation
    # (progress per window below 1e-4·|f(x0)|) while at 1e-12 it runs to max_iter.  The second pair
    # (cond-300 ravine, 0 vs 1e-12) separates through one step-control restart.
    W.append(pytest.param(lambda: rv(f10, x0, memory_rank=8, stagnation_tol=1e-12, max_iter=400),
                          lambda: rv(f10, x0, memory_rank=8, stagnation_tol=1e-2, max_iter=400),
                          id="solve.nonsmooth_ravine.stagnation_tol[locked-pair]"))
    add("solve.nonsmooth_ravine", "stagnation_tol", lambda: rv(f, x0, memory_rank=8, stagnation_tol=0.0, max_iter=400),
        lambda: rv(f, x0, memory_rank=8, stagnation_tol=1e-12, max_iter=400))
    add("solve.nonsmooth_ravine", "step_rule", lambda: rv(f, x0, memory_rank=3, max_iter=60),
        lambda: rv(f, x0, memory_rank=3, step_rule="cos", max_iter=60))
    add("solve.nonsmooth_ravine", "verify_quasidiff", lambda: rv(f, x0, memory_rank=3, max_iter=60),
        lambda: rv(f, x0, memory_rank=3, max_iter=60, verify_quasidiff=True))
    add("solve.nonsmooth_ravine", "x0", lambda: rv(f, x0, memory_rank=3, max_iter=60),
        lambda: rv(f, 2 * x0, memory_rank=3, max_iter=60))
    add("solve.polynomial_roots_exact", "cluster_tol", lambda: pr(ep(near), cluster_tol="auto").q,
        lambda: pr(ep(near), cluster_tol=1e-3).q)
    add("solve.polynomial_roots_exact", "coeffs", lambda: pr(ep([1, 2, 3])).roots, lambda: pr(ep([1, 2, 4])).roots)
    add("solve.polynomial_roots_exact", "target_digits", lambda: pr(ep(near), 15).dps, lambda: pr(ep(near), 30).dps)
    add("solve.rayleigh_polish", "max_iter", lambda: rq(As, sig, max_iter=1), lambda: rq(As, sig, max_iter=2))
    add("solve.rayleigh_polish", "sigma", lambda: rq(As, sig), lambda: rq(As, float(ev[3]) + 1e-3))
    add("solve.rayleigh_polish", "tol", lambda: rq(As, sig, tol=1e-12), lambda: rq(As, sig, tol=1e-4))
    return W


WITNESSES = _witnesses()
LOCKED_PARAMS = {
    "algebra.polar": ["X", "denoise", "solver", "rank", "power_iterations", "rtol", "result.retained_energy"],
    "rmt.clean_covariance": ["C", "aspect_ratio", "mode", "inverse", "preserve_trace", "loo", "eta", "noise_sigma"],
    "dynamics.koopman": ["snapshots", "dt", "affine", "denoise", "rank", "rtol"],
    "free.caustic_time": ["spectrum", "t_max"], "free.shock_time": ["spectral", "t_max", "eta"],
    "solve.nonsmooth_ravine": ["func", "x0", "memory_rank", "alpha", "step_rule", "stagnation_tol", "max_iter",
                               "max_calls", "verify_quasidiff"],
    "operator.probe": ["hermitian"], "rmt.dyson_ensemble": ["beta", "n"],
    "solve.rayleigh_polish": ["sigma", "max_iter", "tol"],
    "solve.polynomial_roots_exact": ["coeffs", "target_digits", "cluster_tol"],
    "algebra.joint_diag": ["unitary", "tol", "max_iter"],
}


def test_every_locked_parameter_has_a_witness():
    ids = {p.id for p in WITNESSES if not p.id.endswith("[locked-pair]")}
    want = {f"{fn}.{p}" for fn, ps in LOCKED_PARAMS.items() for p in ps}
    assert len(ids) == 47 and ids == want


@pytest.mark.parametrize("a, b", WITNESSES)
def test_parameter_is_essential(a, b):
    oa, ob = _outcome(a), _outcome(b)
    assert _differs(oa, ob)


def test_precision_keyword_is_essential():
    """The 6.0 ``precision`` keyword of clean_covariance(inverse=True) (added after the lock)."""
    rng = np.random.default_rng(0)
    Y = rng.standard_normal((200, 40)) @ np.diag(np.linspace(0.5, 2, 40))
    C = Y.T @ Y / 200
    a = _outcome(lambda: rmt.clean_covariance(C, 0.2, inverse=True, precision="reciprocal"))
    b = _outcome(lambda: rmt.clean_covariance(C, 0.2, inverse=True, precision="zeta"))
    assert _differs(a, b)


def test_locked_stagnation_pair_separates_by_the_stop_reason():
    """The locked witness of stagnation_tol: 1e-2 stops on stagnation, 1e-12 exhausts max_iter."""
    f10 = _ravine_f(cond=10.0)
    x0 = np.ones(8)
    lax = solve.nonsmooth_ravine(f10, x0, memory_rank=8, stagnation_tol=1e-2, max_iter=400)
    tight = solve.nonsmooth_ravine(f10, x0, memory_rank=8, stagnation_tol=1e-12, max_iter=400)
    assert lax.stop_reason == "stagnation" and not lax.converged and lax.iterations < 400
    assert tight.stop_reason == "max_iter" and tight.iterations == 400
    assert tight.f < lax.f
    # scale-free: f ↦ c·f leaves the stop unchanged
    scaled = lambda x: tuple(1e6 * v for v in f10(x))  # noqa: E731
    assert solve.nonsmooth_ravine(scaled, x0, memory_rank=8, stagnation_tol=1e-2,
                                  max_iter=400).iterations == lax.iterations
