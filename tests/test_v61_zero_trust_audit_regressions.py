"""Regressions of the zero-trust audit of the operator, free, dynamics and defect kernels:
each test reproduces one audited defect and fails on the audited revision."""


# ═════════════════════════════════════════════════════════════════════════════
# X1 section: F2, F3, F4, F5 (Chebyshev propagation, fractional power, z-resolvent)
# ═════════════════════════════════════════════════════════════════════════════
import numpy as _x1_np
import pytest as _x1_pytest

from resona import operator as _x1_op
from resona._core import _backend as _x1_backend
from resona._core.errors import (DemandViolated as _X1DemandViolated, DomainError as _X1DomainError,
                                 PrecisionLoss as _X1PrecisionLoss)
from resona.operator import _fractional as _x1_FR


def _x1_rel(a, b):
    a, b = _x1_np.asarray(a), _x1_np.asarray(b)
    return float(_x1_np.linalg.norm(a - b) / _x1_np.linalg.norm(b))


def _x1_herm(n, lo, hi, seed, cplx=False):
    rng = _x1_np.random.default_rng(seed)
    M = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    Q, _ = _x1_np.linalg.qr(M)
    lam = _x1_np.linspace(lo, hi, n)
    return (Q * lam) @ Q.conj().T, Q, lam


# ── F2: K = 0 under certify must look at the operator once ──────────────────
def test_x1_f2_k0_fake_interval_rejected():
    with _x1_pytest.raises(_X1DomainError):
        _x1_op.apply(_x1_np.zeros((4, 4)), ("exp", -1e-3j), _x1_np.ones(4), engine="chebyshev",
                     spectral_interval=(1e6, 1e6 + 1e-10), rtol=1e-12, certify=True)


def test_x1_f2_k0_true_interval_checked_with_one_matvec():
    v = _x1_np.ones(4)
    y, c = _x1_op.apply(_x1_np.zeros((4, 4)), ("exp", -1e-3j), v, engine="chebyshev",
                        spectral_interval=(-1e-10, 1e-10), rtol=1e-12, certify=True)
    assert c.K == 0 and c.matvecs == 1 and c.interval_ok is True and c.accept is True
    assert _x1_rel(y, v) < 1e-12


# ── F3: shifted-solve flags, and no host copy on torch ───────────────────────
def _x1_spd_callable(n=30, seed=1):
    A, Q, lam = _x1_herm(n, 0.5, 4.0, seed)
    return (lambda u: A @ u), A, Q, lam


def test_x1_f3_minres_failure_flag_is_not_ignored(monkeypatch):
    mv, A, Q, lam = _x1_spd_callable()
    v = _x1_np.random.default_rng(2).standard_normal(30)
    real_minres = _x1_FR.minres

    def short_minres(op, b, **kw):                     # a solve that stopped halfway, info = 1
        x, _ = real_minres(op, b, **kw)
        return 0.5 * x, 1
    monkeypatch.setattr(_x1_FR, "minres", short_minres)
    r = _x1_op.fractional_power(mv, 0.5, v, rtol=1e-8)
    assert r.accept is False and r.estimate > 1e-8
    with _x1_pytest.raises(_X1PrecisionLoss):
        _x1_op.fractional_power(mv, 0.5, v, rtol=1e-8, certify=False)


def test_x1_f3_gmres_failure_flag_is_not_ignored(monkeypatch):
    rng = _x1_np.random.default_rng(3)
    n = 25
    T = _x1_np.triu(rng.standard_normal((n, n)), 1) * 0.1 + _x1_np.diag(_x1_np.linspace(1.0, 3.0, n))
    v = rng.standard_normal(n)
    assert _x1_op.fractional_power(lambda u: T @ u, 0.5, v, rtol=1e-6).accept is True
    real_gmres = _x1_FR.gmres

    def short_gmres(op, b, **kw):
        x, _ = real_gmres(op, b, **kw)
        return 0.5 * x, 1
    monkeypatch.setattr(_x1_FR, "gmres", short_gmres)
    r = _x1_op.fractional_power(lambda u: T @ u, 0.5, v, rtol=1e-6)
    assert r.accept is False
    with _x1_pytest.raises(_X1PrecisionLoss):
        _x1_op.fractional_power(lambda u: T @ u, 0.5, v, rtol=1e-6, certify=False)


def _x1_torch():
    return _x1_pytest.importorskip("torch")


def _x1_devices():
    torch = _x1_pytest.importorskip("torch")
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


class _x1_HostLog:
    """Records the size of every device → host export made through the backend."""

    def __init__(self, monkeypatch):
        self.sizes = []
        orig = _x1_backend._XP.host
        log = self.sizes

        def host(xp_self, x):
            log.append(int(_x1_np.prod(tuple(x.shape))) if hasattr(x, "shape") else 1)
            return orig(xp_self, x)
        monkeypatch.setattr(_x1_backend._XP, "host", host)


@_x1_pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_x1_f3_fractional_power_torch_callable_on_device(dev, monkeypatch):
    torch = _x1_torch()
    if dev == "cuda" and not torch.cuda.is_available():
        _x1_pytest.skip("no CUDA device")
    n = 40
    A, Q, lam = _x1_herm(n, 0.5, 4.0, 4)
    v = _x1_np.random.default_rng(5).standard_normal(n)
    ref = (Q * lam ** 0.5) @ (Q.T @ v)
    At = torch.tensor(A, dtype=torch.float64, device=dev)
    vt = torch.tensor(v, dtype=torch.float64, device=dev)
    seen = []

    def mv(u):
        seen.append((type(u).__module__.partition(".")[0], str(getattr(u, "device", "host"))))
        return At @ u
    log = _x1_HostLog(monkeypatch)
    r = _x1_op.fractional_power(mv, 0.5, vt, rtol=1e-8)
    assert isinstance(r.y, torch.Tensor) and r.y.device.type == dev
    assert r.accept is True
    assert _x1_rel(r.y.cpu().numpy(), ref) < 1e-7
    assert seen and all(m == "torch" and d.startswith(dev) for m, d in seen)
    assert max(log.sizes, default=0) < n * n             # never the operator on the host


@_x1_pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_x1_f3_fractional_power_torch_dense_no_host_copy(dev, monkeypatch):
    torch = _x1_torch()
    if dev == "cuda" and not torch.cuda.is_available():
        _x1_pytest.skip("no CUDA device")
    n = 48
    A, Q, lam = _x1_herm(n, 0.2, 6.0, 6)
    v = _x1_np.random.default_rng(7).standard_normal(n)
    ref = (Q * lam ** 0.3) @ (Q.T @ v)
    At = torch.tensor(A, dtype=torch.float64, device=dev)
    vt = torch.tensor(v, dtype=torch.float64, device=dev)
    log = _x1_HostLog(monkeypatch)
    r = _x1_op.fractional_power(At, 0.3, vt, rtol=1e-10)
    assert isinstance(r.y, torch.Tensor) and r.y.device.type == dev and r.y.dtype == torch.float64
    assert r.accept is True and _x1_rel(r.y.cpu().numpy(), ref) < 1e-9
    assert max(log.sizes, default=0) < n * n


@_x1_pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_x1_f3_fractional_power_torch_nonhermitian_callable(dev):
    torch = _x1_torch()
    if dev == "cuda" and not torch.cuda.is_available():
        _x1_pytest.skip("no CUDA device")
    rng = _x1_np.random.default_rng(8)
    n = 30
    T = _x1_np.triu(rng.standard_normal((n, n)), 1) * 0.2 + _x1_np.diag(_x1_np.linspace(1.0, 3.0, n))
    v = rng.standard_normal(n)
    w, V = _x1_np.linalg.eig(T)
    ref = (V @ (w ** 0.5 * _x1_np.linalg.solve(V, v))).real
    Tt = torch.tensor(T, dtype=torch.float64, device=dev)
    vt = torch.tensor(v, dtype=torch.float64, device=dev)
    r = _x1_op.fractional_power(lambda u: Tt @ u, 0.5, vt, rtol=1e-8)
    assert isinstance(r.y, torch.Tensor) and r.y.device.type == dev
    assert _x1_rel(r.y.cpu().numpy(), ref) < 1e-6


@_x1_pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_x1_f3_z_resolvent_torch_stays_on_device(dev, monkeypatch):
    torch = _x1_torch()
    if dev == "cuda" and not torch.cuda.is_available():
        _x1_pytest.skip("no CUDA device")
    n = 20
    lam = -_x1_np.linspace(0.5, 3.0, n)
    Lt = torch.tensor(lam, dtype=torch.float64, device=dev)
    rhs = torch.ones(n, dtype=torch.float64, device=dev)
    seen = []

    def step(u, dt):
        seen.append(isinstance(u, torch.Tensor) and u.device.type == dev)
        return torch.exp(dt * Lt) * u
    log = _x1_HostLog(monkeypatch)
    r = _x1_op.z_resolvent(step, 1.0, rhs, 0.05)
    assert isinstance(r.y, torch.Tensor) and r.y.device.type == dev
    assert all(seen)
    assert log.sizes == []                               # no device → host export at all
    assert _x1_rel(r.y.cpu().numpy(), 1.0 / (1.0 - lam)) < 1e-8


# ── F4: Re z = ω must exit at once ──────────────────────────────────────────
def _x1_counted(step):
    calls = [0]

    def s(u, dt):
        calls[0] += 1
        return step(u, dt)
    return s, calls


def test_x1_f4_identity_stepper_at_z0_exits_fast():
    step, calls = _x1_counted(lambda u, dt: u)
    with _x1_pytest.raises(_X1DomainError):
        _x1_op.z_resolvent(step, 0.0, _x1_np.ones(3), 0.1)
    assert calls[0] < 5000


def test_x1_f4_kernel_plateau_exits_fast():
    lam = _x1_np.array([0.0, -1.0])
    step, calls = _x1_counted(lambda u, dt: _x1_np.exp(dt * lam) * u)
    with _x1_pytest.raises(_X1DomainError):
        _x1_op.z_resolvent(step, 0.0, _x1_np.ones(2), 0.1)
    assert calls[0] < 5000


# ── F5: probe records are interior nodes; complex probes on C^N ──────────────
def test_x1_f5_probe_record_as_interval():
    rng = _x1_np.random.default_rng(0)
    Q, _ = _x1_np.linalg.qr(rng.standard_normal((200, 200)))
    lam = _x1_np.linspace(-3, 5, 200)
    H = Q @ _x1_np.diag(lam) @ Q.T
    spec = _x1_op.probe(H, krylov_dim=15, certify=True)
    v = rng.standard_normal(200)
    y, c = _x1_op.apply(H, ("exp", -50j), v, engine="chebyshev", spectral_interval=spec)
    ref = Q @ (_x1_np.exp(-50j * lam) * (Q.T @ v))
    assert c.accept is True and c.spectral_interval[0] <= -3.0 and c.spectral_interval[1] >= 5.0
    assert _x1_rel(y, ref) < 1e-10


def test_x1_f5_complex_probe_catches_conjugation():
    rng = _x1_np.random.default_rng(1)
    vc = rng.standard_normal(12) + 1j * rng.standard_normal(12)
    with _x1_pytest.raises(_X1DemandViolated):
        _x1_op.apply(lambda z: _x1_np.conj(z), ("exp", -1j), vc, engine="chebyshev",
                     spectral_interval=(-1.5, 1.5))


# ═════════════════════════════════════════════════════════════════════════════
# X2 section: F1, F6, F7, F8 (semigroup certificate, block caustic, Duhamel
# gradient certificate, Birkhoff probe)
# ═════════════════════════════════════════════════════════════════════════════
import math as _x2_math

import numpy as _x2_np

from resona import dynamics as _x2_dyn
from resona import free as _x2_free
from resona.defect import semigroup_certificate as _x2_semigroup
from resona.free import _block as _x2_block


def _x2_sym_problem(seed=2, n=4, top=10.0):
    rng = _x2_np.random.default_rng(seed)
    Q, _ = _x2_np.linalg.qr(rng.standard_normal((n, n)))
    L = (Q * -_x2_np.geomspace(0.1, top, n)) @ Q.T
    return 0.5 * (L + L.T), rng


def _x2_expm_sym(L, t=1.0):
    w, V = _x2_np.linalg.eigh(L)
    return (V * _x2_np.exp(t * w)) @ V.T


def _x2_rk4(A):
    def step(u, dt):
        k1 = A @ u
        k2 = A @ (u + 0.5 * dt * k1)
        k3 = A @ (u + 0.5 * dt * k2)
        return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + A @ (u + dt * k3))
    return step


# ── F1: the generator check must not understate the error to e^{tL} u0 ──────
def test_x2_f1_shifted_generator_is_not_certified_with_a_tiny_error():
    """RK4 for L + 2e-3·I checked against L: the old certificate accepted with E_est ≈ 3.8e-10
    while ‖U_4n − e^{tL}u0‖ ≈ 6.5e-4."""
    L, rng = _x2_sym_problem()
    u0 = rng.standard_normal(4)
    c = _x2_semigroup(_x2_rk4(L + 2e-3 * _x2_np.eye(4)), u0, 1.0, 32, nominal_order=4,
                      generator=lambda x: L @ x)
    err = float(_x2_np.linalg.norm(c.solution - _x2_expm_sym(L) @ u0))
    assert err > 1e-4
    assert c.E_est >= err                      # never understated (here: rejected, E_est = inf)
    assert not c.accept and c.verdict == "inconsistent" and c.consistent is False


def test_x2_f1_non_decreasing_residual_is_inconsistent():
    """A step that converges at order 4 but whose consistency residual at h/2 jumps to O(1)
    (cs ≈ [0.07, 1.0, 0.10]) used to pass ‖r(0)‖ ≤ 3·unc on an inflated uncertainty."""
    L, rng = _x2_sym_problem()
    u0, w = rng.standard_normal(4), rng.standard_normal(4)
    rk4 = _x2_rk4(L)
    h = 1.0 / (4 * 16)

    def bad(u, dt):
        k = int(round(_x2_math.log2(h / dt)))
        amp = 0.0 if k <= 0 else (1.0 if k % 2 else 0.1)
        return rk4(u, dt) + dt * amp * _x2_np.linalg.norm(L @ u) * w / _x2_np.linalg.norm(w)
    c = _x2_semigroup(bad, u0, 1.0, 16, nominal_order=4, generator=lambda x: L @ x)
    assert c.consistency[1] > c.consistency[0]
    assert not c.accept and c.verdict == "inconsistent" and c.E_est == _x2_math.inf


def test_x2_f1_never_understates_with_a_generator_on_shifted_and_exact_steps():
    """Sweep: 4 schemes × 7 resolutions × 4 operators × generator shifts 0, 1e-6, 2e-3."""
    def steps(A):
        n = A.shape[0]
        Id = _x2_np.eye(n)

        def euler(u, dt):
            return u + dt * (A @ u)

        def heun(u, dt):
            k1 = A @ u
            return u + 0.5 * dt * (k1 + A @ (u + dt * k1))

        def cn(u, dt):
            return _x2_np.linalg.solve(Id - 0.5 * dt * A, u + 0.5 * dt * (A @ u))
        return [(euler, 1), (heun, 2), (cn, 2), (_x2_rk4(A), 4)]

    accepted = lies = false_rejects = 0
    for seed in range(4):
        rng = _x2_np.random.default_rng(300 + seed)
        n = 10
        Q, _ = _x2_np.linalg.qr(rng.standard_normal((n, n)))
        L = (Q * -_x2_np.geomspace(0.1, 10.0 ** (1 + seed % 2), n)) @ Q.T
        if seed % 2:
            L = L + 0.5 * _x2_np.triu(rng.standard_normal((n, n)), 1)
        u0 = rng.standard_normal(n)
        w, V = _x2_np.linalg.eig(L)
        ex = (V @ (_x2_np.exp(w) * _x2_np.linalg.solve(V, u0))).real
        for delta in (0.0, 1e-6, 2e-3):
            for st, p in steps(L + delta * _x2_np.eye(n)):
                for ns in (2, 4, 8, 16, 32, 64, 128):
                    c = _x2_semigroup(st, u0, 1.0, ns, nominal_order=p, generator=lambda x, L=L: L @ x)
                    if c.accept:
                        accepted += 1
                        lies += int(c.E_est < _x2_np.linalg.norm(c.solution - ex))
                    elif delta == 0.0 and _x2_semigroup(st, u0, 1.0, ns, nominal_order=p).accept:
                        false_rejects += 1
    assert accepted >= 40 and lies == 0 and false_rejects == 0


# ── F6: a frozen block (zero row of S) next to a flowing one ─────────────────
def _x2_inner_edge_time(a):
    """Two atoms ±1 under a semicircle of variance s = 3t/2: the inner edge sits at
    x = 2u³/(u² + 1) at s = (u² − 1)²/(u² + 1); the time it reaches |x| = |a|."""
    if a == 0.0:
        return 2.0 / 3.0
    roots = _x2_np.roots([2.0, -abs(a), 0.0, -abs(a)])
    u = [z.real for z in roots if abs(z.imag) < 1e-12 and 0 < z.real < 1][0]
    return 2.0 * ((u * u - 1) ** 2 / (u * u + 1)) / 3.0


def test_x2_f6_half_zero_profile_frozen_atom_on_the_cusp():
    blocks = [_x2_np.array([0.0]), _x2_np.array([-1.0, 1.0])]
    S = _x2_np.array([[0.0, 0.0], [0.0, 1.0]])
    r = _x2_free.block_caustic(blocks, S)                    # -W error: no RuntimeWarning
    assert abs(r.t_c - 2.0 / 3.0) < 1e-10 and r.kind == "cusp" and r.x_star == 0.0
    assert _x2_math.isfinite(r.residual) and r.residual < 1e-10
    assert _x2_block._closing_certificate(blocks, S, r.t_c, r.x_star, n=801)[0]


def test_x2_f6_frozen_atom_reached_by_a_fold_edge():
    S = _x2_np.array([[0.0, 0.0], [0.0, 1.0]])
    for a in (0.2, -0.5, 2.0):
        blocks = [_x2_np.array([a]), _x2_np.array([-1.0, 1.0])]
        r = _x2_free.block_caustic(blocks, S)
        ref = _x2_inner_edge_time(a) if abs(a) < 1 else None
        if ref is not None:
            assert abs(r.t_c - ref) < 1e-10
        assert r.kind == "fold" and r.x_star == a and r.residual < 1e-10
        assert r.edge_exponent is not None and abs(r.edge_exponent - 0.5) < 1e-2
        assert _x2_block._closing_certificate(blocks, S, r.t_c, r.x_star, n=801)[0]
        for t_bad, x_bad in [(1.05 * r.t_c, r.x_star), (0.95 * r.t_c, r.x_star),
                             (r.t_c, r.x_star + 0.3 * r.scale)]:
            assert not _x2_block._closing_certificate(blocks, S, t_bad, x_bad, n=801)[0]
        assert _x2_free.block_caustic(blocks, S, t=1.01 * r.t_c).kind == "gapless"
        # the frozen limit of a vanishing self-noise on the frozen block
        eps = _x2_free.block_caustic(blocks, _x2_np.array([[1e-10, 0.0], [0.0, 1.0]])).t_c
        assert abs(eps - r.t_c) <= 1e-3 * r.t_c


# ── F7: the directional check at a stationary point, and complex θ ───────────
def _x2_poly_family(seed=5, n=5):
    rng = _x2_np.random.default_rng(seed)
    A0 = -_x2_np.eye(n) + 0.3 * rng.standard_normal((n, n))
    A1, A2 = 0.5 * rng.standard_normal((n, n)), 0.4 * rng.standard_normal((n, n))

    def A(th):
        return A0 + (th[0] ** 2 + th[0] ** 3) * A1 + (th[1] ** 2 - 2 * th[1] ** 3) * A2

    def step(u, dt, th):
        return u + dt * (A(th) @ u)

    def vjp(u, dt, th, w):
        dA = [(2 * th[0] + 3 * th[0] ** 2) * A1, (2 * th[1] - 6 * th[1] ** 2) * A2]
        return w + dt * (A(th).conj().T @ w), _x2_np.array([float(_x2_np.vdot(dt * (D @ u), w).real) for D in dA])
    return step, vjp, rng.standard_normal(n), rng.standard_normal(n), (A0, A1, A2)


def test_x2_f7_exact_gradient_at_a_stationary_point_is_accepted():
    step, vjp, u0, c, _ = _x2_poly_family()
    r = _x2_dyn.duhamel_grad(step, vjp, u0, c, 1.0, 40, theta=_x2_np.zeros(2), certify=True)
    assert _x2_np.all(r.grad == 0.0)
    assert r.certificate.accept is True and r.certificate.dir_check <= 1e-6

    def offset_vjp(u, dt, th, w):                         # wrong by a constant: still caught at g ≈ 0
        wu, g = vjp(u, dt, th, w)
        return wu, g + 1e-6 * dt
    bad = _x2_dyn.duhamel_grad(step, offset_vjp, u0, c, 1.0, 40, theta=_x2_np.zeros(2), certify=True)
    assert bad.certificate.accept is False


def test_x2_f7_complex_theta_keeps_its_imaginary_part():
    _, _, u0, c, (A0, A1, A2) = _x2_poly_family()

    def step(u, dt, th):
        return u + dt * ((A0 + th[0] * A1 + th[1] * A2) @ u)

    def vjp(u, dt, th, w):
        M = A0 + th[0] * A1 + th[1] * A2
        return w + dt * (M.conj().T @ w), _x2_np.array([_x2_np.vdot(dt * (D @ u), w) for D in (A1, A2)])

    def conj_vjp(u, dt, th, w):                           # the conjugated (wrong) convention
        wu, g = vjp(u, dt, th, w)
        return wu, _x2_np.conj(g)
    th = _x2_np.array([0.2 + 0.3j, -0.1 + 0.05j])
    u0c, cc = u0.astype(complex), c.astype(complex)
    r = _x2_dyn.duhamel_grad(step, vjp, u0c, cc, 1.0, 40, theta=th, certify=True)   # -W error: no ComplexWarning
    assert r.certificate.accept is True and r.certificate.dir_check < 1e-8
    assert _x2_dyn.duhamel_grad(step, conj_vjp, u0c, cc, 1.0, 40, theta=th, certify=True).certificate.accept is False


# ── F8: one nearly constant observable must not hide chaos ───────────────────
def _x2_standard_map(K, theta0, p0, T):
    th, p = theta0, p0
    out = _x2_np.empty((2, T))
    for k in range(T):
        p = p + K * _x2_math.sin(th)
        th = (th + p) % (2 * _x2_math.pi)
        out[0, k], out[1, k] = _x2_math.cos(th), _x2_math.sin(p)
    return out


def test_x2_f8_nearly_constant_feature_does_not_hide_chaos():
    x = _x2_standard_map(5.0, 0.3, 0.2, 20000)
    flat = 1.0 + 1e-12 * _x2_np.sin(0.1 * _x2_np.arange(x.shape[1]))
    r0 = _x2_dyn.birkhoff_probe(x)
    r = _x2_dyn.birkhoff_probe(_x2_np.vstack([x, flat]))
    assert r0.orbit_class == "chaotic"
    assert r.orbit_class == "chaotic" and r.drift_rel == r0.drift_rel and r.rtol_effective == r0.rtol_effective
    assert _x2_dyn.birkhoff_probe(flat).orbit_class == "undetermined"      # alone it resolves nothing


def test_x2_f8_nearly_constant_feature_does_not_hide_a_torus():
    phi = (_x2_math.sqrt(5) - 1) / 2
    k = _x2_np.arange(4096)
    th = 2 * _x2_math.pi * (0.1 + phi * k)
    tor = _x2_np.vstack([_x2_np.cos(th) + 0.3 * _x2_np.sin(2 * th), _x2_np.sin(th)])
    r = _x2_dyn.birkhoff_probe(_x2_np.vstack([tor, 1.0 + 1e-12 * _x2_np.sin(0.1 * k)]))
    assert r.orbit_class == "quasi_periodic" and abs(r.rotation_number - (1 - phi)) < 1e-9


# ---------------------------------------------------------------------------
# F8 follow-up: a strictly constant row next to a live one
# ---------------------------------------------------------------------------

import numpy as _x3_np


def test_x3_birkhoff_constant_row_beside_live_row_is_warning_free():
    """A row with std exactly 0 carries an infinite precision floor; its tolerance must be the
    data floor, not inf·0 = nan (which warned under -W error and fed nan into the period search)."""
    import warnings
    from resona import dynamics
    phi = (5 ** 0.5 - 1) / 2
    t = _x3_np.arange(512)
    x = _x3_np.vstack([_x3_np.cos(2 * _x3_np.pi * phi * t), _x3_np.ones(512)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = dynamics.birkhoff_probe(x)
        r_alone = dynamics.birkhoff_probe(x[:1])
    assert r.orbit_class == r_alone.orbit_class == "quasi_periodic"
    assert _x3_np.isfinite(r.drift_rel) and _x3_np.isfinite(r.rtol_effective)

