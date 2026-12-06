"""operator.z_resolvent: the Richardson-extrapolated Laplace series of a stepper,
its observed-order certificate, planted faults, guards, laws and parameter
essentiality."""
import inspect
import math

import numpy as np
import pytest

from resona import operator as op
from resona._core.errors import DomainError, InvalidArgument, NonFiniteInput, ResonaError, ShapeError


def _expm_sym(M, t):
    lam, U = np.linalg.eigh(M)
    return (U * np.exp(t * lam)) @ U.T


@pytest.fixture(scope="module")
def gen():
    rng = np.random.default_rng(1)
    n = 40
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = -np.geomspace(0.1, 10, n)
    L = (Q * lam) @ Q.T
    L = 0.5 * (L + L.T)
    cache = {}

    def exact(u, dt):
        if dt not in cache:
            cache[dt] = _expm_sym(L, dt)
        return cache[dt] @ u

    def rk2(u, dt):
        k1 = L @ u
        return u + 0.5 * dt * (k1 + L @ (u + dt * k1))

    def euler(u, dt):
        return u + dt * (L @ u)

    f = rng.standard_normal(n)
    return dict(L=L, exact=exact, rk2=rk2, euler=euler, f=f, n=n)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


LZ = 0.5 + 1j


def test_signature_is_the_locked_one():
    sig = inspect.signature(op.z_resolvent)
    got = [(p.name, "kw" if p.kind == p.KEYWORD_ONLY else "pos",
            "<required>" if p.default is p.empty else repr(p.default)) for p in sig.parameters.values()]
    assert got == [("step", "pos", "<required>"), ("z", "pos", "<required>"), ("rhs", "pos", "<required>"),
                   ("dt", "pos", "<required>"), ("nominal_order", "kw", "None"),
                   ("richardson_levels", "kw", "3"), ("growth_bound", "kw", "None"), ("rtol", "kw", "None")]


def test_runs_match_measured_behaviour(gen):
    ref = np.linalg.solve(LZ * np.eye(gen["n"]) - gen["L"], gen["f"])
    runs = {}
    for name, so in [("exact", None), ("rk2", 2), ("euler", 1)]:
        runs[name] = op.z_resolvent(gen[name], LZ, gen["f"], 0.05, nominal_order=so, rtol=1e-6)
    ex = runs["exact"]
    assert rel(ex.y, ref) < 1e-9 and ex.accept and bool(ex)
    assert ex.orders_assumed == (2, 4) and abs(ex.orders_observed[0] - 2.0) < 0.1
    assert len(ex.defects) == 2 and len(ex.terms) == 3 and ex.estimate <= 1e-6
    assert runs["rk2"].orders_assumed == (2, 3) and runs["euler"].orders_assumed == (1, 2)
    assert abs(runs["euler"].orders_observed[0] - 1.0) < 0.1
    assert rel(runs["rk2"].y, ref) < 1e-5 and rel(runs["euler"].y, ref) < 1e-5


def test_order_drop_is_not_accepted(gen):
    """An Euler stepper declared exact: even orders assumed, order 1 observed → reject."""
    r = op.z_resolvent(gen["euler"], LZ, gen["f"], 0.05, nominal_order=None, rtol=1e-6)
    assert r.accept is False and abs(r.orders_observed[0] - 1.0) < 0.1


def test_real_parameter_gives_real_result(gen):
    r = op.z_resolvent(gen["exact"], 2.0, gen["f"], 0.05, rtol=1e-6)
    assert not np.iscomplexobj(r.y)
    ref = np.linalg.solve(2.0 * np.eye(gen["n"]) - gen["L"], gen["f"])
    assert rel(r.y, ref) < 1e-8


def test_levels_one_and_two(gen):
    r1 = op.z_resolvent(gen["exact"], LZ, gen["f"], 0.05, richardson_levels=1)
    assert r1.estimate is None and r1.accept is False and r1.orders_assumed == ()
    r2 = op.z_resolvent(gen["exact"], LZ, gen["f"], 0.05, richardson_levels=2)
    assert r2.orders_assumed == (2,) and r2.orders_observed == () and len(r2.defects) == 1


def test_edge_scalar_and_complex_generator():
    lam = -1.0 + 3j
    step = lambda u, dt: np.exp(lam * dt) * u              # noqa: E731
    r = op.z_resolvent(step, 1.0 + 0.5j, np.array([1.0 + 0j]), 0.05, rtol=1e-6)
    assert abs(r.y[0] - 1.0 / ((1.0 + 0.5j) - lam)) < 1e-8 and r.accept


def test_guards(gen):
    f = gen["f"]
    with pytest.raises(InvalidArgument):                    # a fixed-dt closure cannot halve dt
        op.z_resolvent(lambda u: gen["exact"](u, 0.05), LZ, f, 0.05)
    with pytest.raises(InvalidArgument):
        op.z_resolvent(gen["exact"], LZ, f, 0.0)
    with pytest.raises(InvalidArgument):
        op.z_resolvent(gen["exact"], LZ, f, 0.05, richardson_levels=0)
    with pytest.raises(InvalidArgument):
        op.z_resolvent(gen["exact"], LZ, f, 0.05, nominal_order=0)
    with pytest.raises(InvalidArgument):
        op.z_resolvent(gen["exact"], LZ, f, 0.05, rtol=0.0)
    with pytest.raises(InvalidArgument):
        op.z_resolvent("step", LZ, f, 0.05)
    with pytest.raises(NonFiniteInput):
        op.z_resolvent(gen["exact"], LZ, np.r_[np.nan, f[1:]], 0.05)
    with pytest.raises(NonFiniteInput):
        op.z_resolvent(gen["exact"], complex("inf"), f, 0.05)


def test_step_with_extra_params_is_accepted(gen):
    def step(u, dt, *params):
        return gen["exact"](u, dt)
    r = op.z_resolvent(step, LZ, gen["f"], 0.05, rtol=1e-6)
    assert r.accept


# ----------------------------------------------------------------- planted faults
def test_planted_faults_caught_and_no_false_rejects(gen):
    Lg = gen["L"] + 0.8 * np.eye(gen["n"])
    cache = {}

    def grow(u, dt):
        if dt not in cache:
            cache[dt] = _expm_sym(Lg, dt)
        return cache[dt] @ u

    def raised(fn):
        try:
            fn()
        except ResonaError as e:
            return type(e).__name__
        return None
    f = gen["f"]
    faults = {
        "left_of_growth": raised(lambda: op.z_resolvent(grow, 0.5, f, 0.1)),
        "left_of_growth_with_bound": raised(lambda: op.z_resolvent(grow, 0.5, f, 0.1, growth_bound=0.79)),
        "fixed_dt_closure": raised(lambda: op.z_resolvent(lambda u: gen["exact"](u, 0.05), LZ, f, 0.05)),
    }
    euler_as_exact = op.z_resolvent(gen["euler"], LZ, f, 0.05, rtol=1e-6).accept
    assert faults == {"left_of_growth": "DomainError", "left_of_growth_with_bound": "DomainError",
                      "fixed_dt_closure": "InvalidArgument"}
    miss = sum(v is None for v in faults.values()) + int(bool(euler_as_exact))
    assert miss == 0
    clean = op.z_resolvent(gen["exact"], LZ, f, 0.05, rtol=1e-6)
    assert clean.accept                                      # 0 false rejects on the clean run


# ----------------------------------------------------------------- laws and essentiality
def test_laws(gen):
    al = 3.0
    L = gen["L"]
    cache = {}

    def ex2(u, dt):
        if dt not in cache:
            cache[dt] = _expm_sym(al * L, dt)
        return cache[dt] @ u
    y1 = op.z_resolvent(gen["exact"], LZ, gen["f"], 0.05).y
    y2 = op.z_resolvent(ex2, al * LZ, gen["f"], 0.05 / al).y
    y3 = op.z_resolvent(gen["exact"], LZ, 2.5 * gen["f"], 0.05).y
    assert rel(y2, y1 / al) < 1e-12
    assert rel(y3, 2.5 * y1) < 1e-12


def test_every_parameter_is_essential(gen):
    zr = op.z_resolvent
    ex, f = gen["exact"], gen["f"]

    def d(a, b):
        if isinstance(a, str) or isinstance(b, str):
            return not (isinstance(a, str) and isinstance(b, str) and a == b)
        return not np.array_equal(a, b)

    def call(fn):
        try:
            return fn()
        except ResonaError as e:
            return "raise:" + type(e).__name__
    W = {"step": d(zr(ex, LZ, f, 0.05).y, zr(gen["rk2"], LZ, f, 0.05).y),
         "z": d(zr(ex, LZ, f, 0.05).y, zr(ex, LZ + 1, f, 0.05).y),
         "rhs": d(zr(ex, LZ, f, 0.05).y, zr(ex, LZ, 2 * f, 0.05).y),
         "dt": d(zr(ex, LZ, f, 0.05).y, zr(ex, LZ, f, 0.1).y),
         "nominal_order": d(zr(gen["euler"], LZ, f, 0.05).y, zr(gen["euler"], LZ, f, 0.05, nominal_order=1).y),
         "richardson_levels": d(zr(ex, LZ, f, 0.05, richardson_levels=2).y, zr(ex, LZ, f, 0.05).y),
         "growth_bound": d(call(lambda: zr(ex, 0.5, f, 0.05).y), call(lambda: zr(ex, 0.5, f, 0.05, growth_bound=0.6).y)),
         "rtol": zr(gen["rk2"], LZ, f, 0.05, nominal_order=2, rtol=1e-3).accept
         != zr(gen["rk2"], LZ, f, 0.05, nominal_order=2, rtol=1e-8).accept}
    assert all(W.values()), W


def test_operand_cells_nonnormal_scales_rank_clustered_block():
    """Non-normal generator, tiny / huge time scales, a zero mode, a cluster, a block rhs."""
    n = 12
    rng = np.random.default_rng(7)
    lam = np.r_[np.zeros(2), np.full(5, -1.0), -np.linspace(1.5, 4, 5)]
    L = np.diag(lam) + 0.4 * np.triu(rng.standard_normal((n, n)), 1)
    expm = pytest.importorskip("scipy.linalg").expm      # L is defective: no eigenbasis

    def make(scale):
        cache = {}

        def step(u, dt):
            if dt not in cache:
                cache[dt] = expm((dt * scale) * L)
            return cache[dt] @ u
        return step
    f = rng.standard_normal(n)
    z = 0.7 + 0.2j
    ref = np.linalg.solve(z * np.eye(n) - L, f)
    for scale in (1e-30, 1.0, 1e30):
        r = op.z_resolvent(make(scale), scale * z, f, 0.05 / scale, rtol=1e-6)
        assert rel(scale * r.y, ref) < 1e-6, scale
    F = rng.standard_normal((n, 2))
    rb = op.z_resolvent(make(1.0), z, F, 0.05, rtol=1e-6)
    assert rb.y.shape == (n, 2) and rel(rb.y, np.linalg.solve(z * np.eye(n) - L, F)) < 1e-6
    with pytest.raises(ShapeError):                         # batched stacks: one stepper per call
        op.z_resolvent(make(1.0), z, np.ones((3, n, 2)), 0.05)


def test_slow_but_geometric_decay_still_converges():
    lam = np.array([0.0, -1.0])
    r = op.z_resolvent(lambda u, dt: np.exp(dt * lam) * u, 0.05, np.ones(2), 0.1,
                       richardson_levels=3)
    assert np.allclose(r.y, 1.0 / (0.05 - lam), rtol=1e-9)
    assert max(r.terms) > 1000


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_torch_block_rhs_and_complex_z_on_device(dev):
    torch = pytest.importorskip("torch")
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    lam = -np.linspace(0.3, 2.0, 12)
    Lt = torch.tensor(lam, dtype=torch.float64, device=dev)
    rhs = torch.tensor(np.random.default_rng(3).standard_normal((12, 2)), dtype=torch.float64, device=dev)
    z = 0.7 + 1.3j
    r = op.z_resolvent(lambda u, dt: torch.exp(dt * Lt)[:, None] * u, z, rhs, 0.05, rtol=1e-7)
    assert isinstance(r.y, torch.Tensor) and r.y.device.type == dev and r.y.is_complex()
    ref = rhs.cpu().numpy() / (z - lam)[:, None]
    assert np.linalg.norm(r.y.cpu().numpy() - ref) / np.linalg.norm(ref) < 1e-8
    assert r.accept
