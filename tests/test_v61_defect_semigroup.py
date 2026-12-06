"""defect.semigroup_certificate: a-posteriori error of S(t/n)^n u0 from n, 2n, 4n."""
from __future__ import annotations

import dataclasses
import inspect
import math

import numpy as np
import pytest

from resona import defect
from resona._core import errors as E
from resona.defect import SemigroupCertificate, semigroup_certificate

EPS = np.finfo(float).eps


def expm(A):
    """exp(A) by scaling and squaring of a 30-term Taylor series (test reference, numpy only)."""
    nrm = np.linalg.norm(A, 1)
    s = max(0, int(math.ceil(math.log2(nrm / 0.25))) if nrm > 0 else 0)
    B = A / 2 ** s
    out = np.eye(A.shape[0], dtype=A.dtype)
    term = np.eye(A.shape[0], dtype=A.dtype)
    for k in range(1, 30):
        term = term @ B / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


def make_steps(L):
    n = L.shape[0]
    Id = np.eye(n)
    cache = {}

    def euler(u, dt):
        return u + dt * (L @ u)

    def heun(u, dt):
        k1 = L @ u
        return u + 0.5 * dt * (k1 + L @ (u + dt * k1))

    def cn(u, dt):
        if dt not in cache:
            cache[dt] = np.linalg.solve(Id - 0.5 * dt * L, Id + 0.5 * dt * L)
        return cache[dt] @ u

    def rk4(u, dt):
        k1 = L @ u
        k2 = L @ (u + 0.5 * dt * k1)
        k3 = L @ (u + 0.5 * dt * k2)
        k4 = L @ (u + dt * k3)
        return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return dict(euler=(euler, 1), heun=(heun, 2), cn=(cn, 2), rk4=(rk4, 4))


def _problem(seed, n=20, top=5.0, nonnormal=False, cplx=False):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    L = (Q * -np.geomspace(0.1, top, n)) @ Q.T
    L = 0.5 * (L + L.T)
    if nonnormal:
        L = L + 0.5 * np.triu(rng.standard_normal((n, n)), 1)
    u0 = rng.standard_normal(n)
    if cplx:
        L = L + 2j * np.diag(rng.standard_normal(n))
        u0 = u0 + 1j * rng.standard_normal(n)
    return L, u0


def test_signature_is_the_locked_one():
    sig = inspect.signature(semigroup_certificate)
    assert list(sig.parameters) == ["step", "u0", "t", "n_steps", "nominal_order", "rtol", "safety", "generator"]
    d = {k: v.default for k, v in sig.parameters.items()}
    assert d["nominal_order"] == 1 and d["rtol"] is None and d["safety"] == 2.0 and d["generator"] is None
    for k in ("nominal_order", "rtol", "safety", "generator"):
        assert sig.parameters[k].kind is inspect.Parameter.KEYWORD_ONLY
    assert defect.semigroup_certificate is semigroup_certificate


def test_clean_runs_accept_and_bound():
    L, u0 = _problem(1)
    ex = expm(L) @ u0
    for name, (st, p) in make_steps(L).items():
        c = semigroup_certificate(st, u0, 1.0, 64, nominal_order=p)
        assert isinstance(c, SemigroupCertificate)
        assert c.accept and bool(c) and c.verdict in ("accept", "roundoff"), (name, c.verdict, c.p_obs)
        assert c.E_est >= np.linalg.norm(c.solution - ex)
        c2 = semigroup_certificate(st, u0, 1.0, 64, nominal_order=p, generator=lambda x: L @ x)
        assert c2.accept and c2.consistent


def test_estimate_never_understates_on_accepted_runs():
    """Sweep: 4 schemes × 10 resolutions × 8 operators (normal, non-normal, stiff, complex)."""
    accepted = lies = 0
    for seed in range(8):
        L, u0 = _problem(100 + seed, n=16, top=10.0 ** (1 + seed % 3), nonnormal=seed % 2 == 1, cplx=seed >= 6)
        ex = expm(L) @ u0
        for name, (st, p) in make_steps(L).items():
            for ns in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
                c = semigroup_certificate(st, u0, 1.0, ns, nominal_order=p)
                if c.accept:
                    accepted += 1
                    lies += int(c.E_est < np.linalg.norm(c.solution - ex))
    assert accepted >= 100 and lies == 0


def test_verdict_rules_recomputed_from_fields():
    L, u0 = _problem(1)
    st = make_steps(L)["heun"][0]
    c = semigroup_certificate(st, u0, 1.0, 64, nominal_order=2)

    def recheck(c):
        p_obs = math.log2(c.d1 / c.d2)
        if abs(p_obs - c.p_obs) > 1e-12 * abs(p_obs):
            return False
        p = c.nominal_order
        scale = float(np.linalg.norm(c.solution))
        floor = 64 * EPS * scale * math.sqrt(4 * c.n_steps)
        if c.verdict == "accept":
            return (abs(p_obs - p) <= c.rtol * p and c.d1 <= 0.5 * scale
                    and c.E_est == pytest.approx(max(c.safety * c.d2 / (2 ** p - 1), floor), rel=1e-12))
        if c.verdict == "pre_asymptotic":
            return not (abs(p_obs - p) <= c.rtol * p and c.d1 <= 0.5 * scale) and c.E_est == math.inf
        return True

    assert c.verdict == "accept" and recheck(c)
    assert not recheck(dataclasses.replace(c, p_obs=c.p_obs + 0.3))
    assert not recheck(dataclasses.replace(c, E_est=0.1 * c.E_est))
    pre = semigroup_certificate(st, u0, 1.0, 64, nominal_order=3)
    assert pre.verdict == "pre_asymptotic" and recheck(pre)


# ----------------------------------------------------------------------------- planted faults
def test_planted_faults():
    rng = np.random.default_rng(1)
    n = 20
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    L, u0 = _problem(1)
    heun = make_steps(L)["heun"][0]

    def buggy(u, dt):               # declared order 2, carries an O(dt^1.5) local defect
        return heun(u, dt) + dt ** 1.5 * 0.1 * u

    def inconsistent(u, dt):        # converges at order 2 to e^{t(L + 0.05 I)}
        return heun(u, dt) * math.exp(0.05 * dt)

    stiff = (Q * -np.geomspace(0.1, 500, n)) @ Q.T
    stiffer = (Q * -np.geomspace(0.1, 1e4, n)) @ Q.T
    faults = {
        "buggy_order": semigroup_certificate(buggy, u0, 1.0, 16, nominal_order=2),
        "inconsistent_generator": semigroup_certificate(inconsistent, u0, 1.0, 16, nominal_order=2,
                                                        generator=lambda x: L @ x),
        "unstable_euler": semigroup_certificate(make_steps(stiff)["euler"][0], u0, 1.0, 8, nominal_order=1),
        "pre_asymptotic_cn": semigroup_certificate(make_steps(stiffer)["cn"][0], u0, 1.0, 2, nominal_order=2),
        "wrong_nominal_order": semigroup_certificate(heun, u0, 1.0, 64, nominal_order=1),
        "nan_step": semigroup_certificate(lambda u, dt: u * np.nan, u0, 1.0, 4),
    }
    expected = {"buggy_order": "pre_asymptotic", "inconsistent_generator": "inconsistent",
                "unstable_euler": "unstable", "pre_asymptotic_cn": "pre_asymptotic",
                "wrong_nominal_order": "pre_asymptotic", "nan_step": "unstable"}
    miss = sum(int(c.accept) for c in faults.values())
    assert miss == 0
    assert {k: c.verdict for k, c in faults.items()} == expected
    assert all(c.E_est == math.inf for c in faults.values())
    # without the generator the inconsistent step is (honestly) certified against its own limit
    blind = semigroup_certificate(inconsistent, u0, 1.0, 16, nominal_order=2)
    assert blind.accept
    ex_own = expm(L + 0.05 * np.eye(len(u0))) @ u0
    assert blind.E_est >= np.linalg.norm(blind.solution - ex_own)


def test_roundoff_verdict_for_an_exact_step():
    L, u0 = _problem(2)
    P = {}

    def exact(u, dt):
        if dt not in P:
            P[dt] = expm(dt * L)
        return P[dt] @ u
    c = semigroup_certificate(exact, u0, 1.0, 8, nominal_order=2)
    assert c.verdict == "roundoff" and c.accept
    assert c.E_est >= np.linalg.norm(c.solution - expm(L) @ u0)


def test_growth_witness_non_normal():
    n = 12
    J = -0.5 * np.eye(n) + 4.0 * np.diag(np.ones(n - 1), 1)       # Jordan-like: transient growth
    u0 = np.zeros(n)
    u0[-1] = 1.0
    st, p = make_steps(J)["rk4"]
    c = semigroup_certificate(st, u0, 2.0, 64, nominal_order=p)
    assert c.growth > 10.0 and c.accept
    assert c.E_est >= np.linalg.norm(c.solution - expm(2.0 * J) @ u0)


# ----------------------------------------------------------------------------- essentiality
def test_each_parameter_changes_output():
    L, u0 = _problem(1)
    steps = make_steps(L)
    heun = steps["heun"][0]
    base = semigroup_certificate(heun, u0, 1.0, 64, nominal_order=2)
    E0 = base.E_est
    assert semigroup_certificate(steps["rk4"][0], u0, 1.0, 64, nominal_order=2).E_est != E0
    assert semigroup_certificate(heun, 3.0 * u0, 1.0, 64, nominal_order=2).E_est != E0
    assert semigroup_certificate(heun, u0, 2.0, 64, nominal_order=2).E_est != E0
    assert semigroup_certificate(heun, u0, 1.0, 32, nominal_order=2).E_est != E0
    assert semigroup_certificate(heun, u0, 1.0, 64, nominal_order=1).verdict != base.verdict
    assert semigroup_certificate(heun, u0, 1.0, 64, nominal_order=2, safety=4.0).E_est == pytest.approx(2 * E0)
    with_g = semigroup_certificate(heun, u0, 1.0, 64, nominal_order=2, generator=lambda x: L @ x)
    assert with_g.consistency is not None and base.consistency is None


def test_rtol_is_essential():
    L, u0 = _problem(1)
    heun = make_steps(L)["heun"][0]
    found = False
    for ns in (1, 2, 3, 4, 6, 8):
        a = semigroup_certificate(heun, u0, 1.0, ns, nominal_order=2, rtol=0.01)
        b = semigroup_certificate(heun, u0, 1.0, ns, nominal_order=2, rtol=0.5)
        found |= a.verdict != b.verdict
    assert found


# ----------------------------------------------------------------------------- laws
def test_homogeneity_for_linear_steps():
    L, u0 = _problem(1)
    heun = make_steps(L)["heun"][0]
    c1 = semigroup_certificate(heun, u0, 1.0, 64, nominal_order=2)
    for c in (3.0, -1e-30, 1e30, 2j):
        cc = semigroup_certificate(heun, c * u0, 1.0, 64, nominal_order=2)
        assert cc.verdict == c1.verdict
        assert cc.E_est == pytest.approx(abs(c) * c1.E_est, rel=1e-9)


def test_time_rescaling():
    L, u0 = _problem(1)
    heun = make_steps(L)["heun"][0]
    c1 = semigroup_certificate(heun, u0, 1.0, 64, nominal_order=2)
    for al in (4.0, 0.25, 1e6):
        c = semigroup_certificate(lambda u, dt: heun(u, dt / al), u0, al, 64, nominal_order=2)
        assert c.verdict == c1.verdict and c.E_est == pytest.approx(c1.E_est, rel=1e-9)


# ----------------------------------------------------------------------------- numeric-risk lattice
@pytest.mark.parametrize("scale", [1e-30, 1e30])
@pytest.mark.parametrize("edge", [True, False])
def test_lattice_complex_callable_rank_deficient(scale, edge):
    """complex dtype, callable operator, rank-deficient generator, tiny/huge scale, 1×1 or non-normal."""
    if edge:
        L = np.array([[-0.7 + 1.3j]])
        u0 = np.array([0.4 - 0.2j])
    else:
        L, u0 = _problem(5, n=10, nonnormal=True, cplx=True)
        L[:, 0] = 0.0                                         # rank deficient
        L[0, :] = 0.0
    mv = lambda x: L @ x                                      # noqa: E731  (access by a callable only)

    def rk4(u, dt):
        k1 = mv(u)
        k2 = mv(u + 0.5 * dt * k1)
        k3 = mv(u + 0.5 * dt * k2)
        return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + mv(u + dt * k3))

    c0 = semigroup_certificate(rk4, u0, 1.0, 16, nominal_order=4, generator=mv)
    c = semigroup_certificate(rk4, scale * u0, 1.0, 16, nominal_order=4, generator=mv)
    assert c0.accept and c.accept and c.verdict == c0.verdict
    assert c.E_est == pytest.approx(scale * c0.E_est, rel=1e-8)
    assert c.E_est >= np.linalg.norm(c.solution - scale * (expm(L) @ u0))
    assert np.iscomplexobj(c.solution)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_passthrough(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    L, u0 = _problem(1)
    Lt = torch.from_numpy(L).to(device)
    heun = lambda u, dt: u + 0.5 * dt * (Lt @ u + Lt @ (u + dt * (Lt @ u)))  # noqa: E731
    c = semigroup_certificate(heun, torch.from_numpy(u0).to(device), 1.0, 32, nominal_order=2,
                              generator=lambda x: Lt @ x)
    ref = semigroup_certificate(make_steps(L)["heun"][0], u0, 1.0, 32, nominal_order=2,
                                generator=lambda x: L @ x)
    assert type(c.solution).__module__.startswith("torch") and c.solution.device.type == device
    # the generator term of E_est sits at the rounding level, so it may differ in the last digits
    assert c.verdict == ref.verdict and c.E_est == pytest.approx(ref.E_est, rel=1e-6)
    assert c.consistent


def test_guard_batched():
    L, u0 = _problem(1)
    with pytest.raises(E.ShapeError):
        semigroup_certificate(lambda u, dt: u, np.ones((2, 3)), 1.0, 4)


def test_errors():
    L, u0 = _problem(1)
    heun = make_steps(L)["heun"][0]
    bad = [dict(n_steps=0), dict(n_steps=1.5), dict(nominal_order=0), dict(t=0.0), dict(t=-1.0),
           dict(rtol=0.0), dict(rtol=1.0), dict(safety=0.5), dict(generator=3)]
    for kw in bad:
        args = dict(step=heun, u0=u0, t=1.0, n_steps=4)
        args.update(kw)
        with pytest.raises(E.InvalidArgument):
            semigroup_certificate(args.pop("step"), args.pop("u0"), args.pop("t"), args.pop("n_steps"), **args)
    with pytest.raises(E.InvalidArgument):                    # a fixed-dt closure cannot be refined
        semigroup_certificate(lambda u: u, u0, 1.0, 4)
    with pytest.raises(E.InvalidArgument):
        semigroup_certificate("heun", u0, 1.0, 4)
    with pytest.raises(E.NonFiniteInput):
        semigroup_certificate(heun, u0 * np.inf, 1.0, 4)


def test_zero_state():
    L, _ = _problem(1)
    c = semigroup_certificate(make_steps(L)["heun"][0], np.zeros(20), 1.0, 4, nominal_order=2)
    assert c.verdict == "roundoff" and c.accept and np.all(c.solution == 0)


def test_generator_check_no_false_rejects_and_detects():
    false_rejects = accepted = missed = 0
    for seed in range(6):
        L, u0 = _problem(200 + seed, n=12, top=10.0 ** (seed % 3), nonnormal=seed % 2 == 1, cplx=seed >= 4)
        g = lambda x, L=L: L @ x  # noqa: E731
        for name, (st, p) in make_steps(L).items():
            for ns in (4, 16, 64):
                if semigroup_certificate(st, u0, 1.0, ns, nominal_order=p).accept:
                    accepted += 1
                    c = semigroup_certificate(st, u0, 1.0, ns, nominal_order=p, generator=g)
                    false_rejects += int(not c.accept)
        if seed % 3 == 0:                                       # mild spectra: the drift is resolvable
            for name, (st, p) in make_steps(L).items():
                bad = lambda u, dt, st=st: st(u, dt) * math.exp(0.3 * dt)  # noqa: E731
                missed += int(semigroup_certificate(bad, u0, 1.0, 16, nominal_order=p, generator=g).accept)
    assert accepted >= 40 and false_rejects == 0 and missed == 0
