"""dynamics.duhamel_grad: exact reverse-mode gradient of an n-step map, checkpointing, Richardson."""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from resona import dynamics
from resona._core import errors as E
from resona.dynamics import DuhamelGradResult, duhamel_grad


def expm(A):
    nrm = np.linalg.norm(A, 1)
    s = max(0, int(math.ceil(math.log2(nrm / 0.25))) if nrm > 0 else 0)
    B = A / 2 ** s
    out = np.eye(A.shape[0], dtype=B.dtype)
    term = np.eye(A.shape[0], dtype=B.dtype)
    for k in range(1, 30):
        term = term @ B / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


def family(n=6, p=3, seed=0, stiff=1.0, zero_dir=None, A0=None):
    """u' = A(θ) u with A(θ) = A0 + Σ θ_j A_j; Heun and Euler steps with exact vjps."""
    rng = np.random.default_rng(seed)
    A0 = -stiff * np.eye(n) + 0.3 * rng.standard_normal((n, n)) if A0 is None else A0
    As = [0.2 * rng.standard_normal((n, n)) for _ in range(p)]
    if zero_dir is not None:
        As[zero_dir] = np.zeros((n, n))

    def A(theta):
        M = A0.astype(complex if np.iscomplexobj(theta) else float).copy()
        for th, Aj in zip(theta, As):
            M = M + th * Aj
        return M

    def heun(u, dt, theta):
        M = A(theta)
        k1 = M @ u
        return u + 0.5 * dt * (k1 + M @ (u + dt * k1))

    def heun_vjp(u, dt, theta, w):
        M = A(theta)
        P = np.eye(len(u)) + dt * M + 0.5 * dt * dt * M @ M
        gt = np.array([np.real(np.vdot(w, (dt * Aj + 0.5 * dt * dt * (Aj @ M + M @ Aj)) @ u)) for Aj in As])
        return P.conj().T @ w, gt

    def euler(u, dt, theta):
        return u + dt * (A(theta) @ u)

    def euler_vjp(u, dt, theta, w):
        M = A(theta)
        return w + dt * (M.conj().T @ w), np.array([dt * np.real(np.vdot(w, Aj @ u)) for Aj in As])

    return dict(A=A, As=As, heun=heun, heun_vjp=heun_vjp, euler=euler, euler_vjp=euler_vjp)


@pytest.fixture(scope="module")
def setup():
    F = family()
    rng = np.random.default_rng(1)
    return F, rng.standard_normal(6), rng.standard_normal(6), np.array([0.3, -0.2, 0.5]), 1.0


def _loss_cs(F, u0, c, th, t, n, step="heun"):
    """Complex-step derivative of the n-step loss (reference)."""
    out = []
    for j in range(len(th)):
        tc = th.astype(complex)
        tc[j] += 1e-30j
        u = u0.astype(complex)
        for _ in range(n):
            u = F[step](u, t / n, tc)
        out.append((c @ u).imag / 1e-30)
    return np.array(out)


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / max(np.linalg.norm(b), 1e-300))


def test_signature_is_the_locked_one():
    sig = inspect.signature(duhamel_grad)
    assert list(sig.parameters) == ["step", "vjp_step", "u0", "cotangent", "t", "n_steps", "theta",
                                    "richardson_levels", "nominal_order", "memory", "certify"]
    P = sig.parameters
    assert P["theta"].kind is inspect.Parameter.KEYWORD_ONLY and P["theta"].default is inspect.Parameter.empty
    assert (P["richardson_levels"].default, P["nominal_order"].default, P["memory"].default,
            P["certify"].default) == (0, 1, "full", False)
    assert dynamics.duhamel_grad is duhamel_grad


@pytest.mark.parametrize("n", [1, 10, 100, 400])
def test_exact_gradient_of_the_n_step_map(setup, n):
    F, u0, c, th, t = setup
    r = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, n, theta=th)
    assert isinstance(r, DuhamelGradResult)
    assert rel(r.grad, _loss_cs(F, u0, c, th, t, n)) < 1e-12
    assert r.certificate.peak_vectors == n + 1 and r.certificate.replay_ok is None
    assert r.loss == pytest.approx(float(c @ r.u_final))


@pytest.mark.parametrize("n", [1, 2, 7, 10, 100, 400, 1001])
def test_checkpoint_is_bitwise_identical(setup, n):
    F, u0, c, th, t = setup
    full = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, n, theta=th)
    ck = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, n, theta=th, memory="checkpoint")
    assert np.array_equal(full.grad, ck.grad) and np.array_equal(full.u_final, ck.u_final)
    assert ck.certificate.replay_ok is True
    assert ck.certificate.peak_vectors <= 2 * math.ceil(math.sqrt(n)) + 1
    if n >= 10:
        assert ck.certificate.peak_vectors < full.certificate.peak_vectors


def test_checkpoint_bitwise_with_richardson(setup):
    F, u0, c, th, t = setup
    a = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, richardson_levels=2, nominal_order=2)
    b = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, richardson_levels=2, nominal_order=2,
                     memory="checkpoint")
    assert np.array_equal(a.grad, b.grad)


def test_discrete_duhamel_identity():
    rng = np.random.default_rng(1)
    Y = rng.standard_normal((5, 5)) * 0.4
    Z = Y + 1e-3 * rng.standard_normal((5, 5))
    n = 12
    mp = np.linalg.matrix_power
    lhs = mp(Z, n) - mp(Y, n)
    rhs = sum(mp(Z, n - 1 - k) @ (Z - Y) @ mp(Y, k) for k in range(n))
    assert rel(rhs, lhs) < 1e-13


def _continuum(F, u0, c, th, t):
    out = []
    for j in range(len(th)):
        tc = th.astype(complex)
        tc[j] += 1e-30j
        out.append((c @ (expm(t * F["A"](tc)) @ u0)).imag / 1e-30)
    return np.array(out)


def test_richardson_debiases_to_the_continuum_gradient(setup):
    F, u0, c, th, t = setup
    ref = _continuum(F, u0, c, th, t)
    errs = []
    for lv in (0, 1, 2, 3):
        r = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, richardson_levels=lv, nominal_order=2)
        errs.append(rel(r.grad, ref))
        if lv:
            assert r.certificate.converged is True
            assert len(r.certificate.orders_observed) == lv and len(r.certificate.defects) == lv + 1
            assert abs(r.certificate.orders_observed[0] - 2) < 0.1
        else:
            assert r.certificate.converged is None and r.certificate.orders_observed == ()
    assert errs[0] > 1e-4 and errs[1] < 1e-6 and errs[2] < 1e-9 and errs[3] < 1e-12


def test_euler_first_order(setup):
    F, u0, c, th, t = setup
    r = duhamel_grad(F["euler"], F["euler_vjp"], u0, c, t, 40, theta=th, richardson_levels=2, nominal_order=1)
    assert r.certificate.converged and rel(r.grad, _continuum(F, u0, c, th, t)) < 1e-5


def test_certify_accepts_correct_vjp(setup):
    F, u0, c, th, t = setup
    r = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 50, theta=th, certify=True)
    assert r.certificate.accept is True and r.certificate.dir_check < 1e-8
    assert duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 50, theta=th).certificate.dir_check is None


# ----------------------------------------------------------------------------- planted faults
def _ns_family(F):
    def ns_step(u, dt, theta):
        M = F["A"](theta)
        f1 = M @ u - 0.5 * np.abs(u - 0.3)
        f2 = M @ (u + dt * f1) - 0.5 * np.abs(u + dt * f1 - 0.3)
        return u + 0.5 * dt * (f1 + f2)

    def ns_vjp(u, dt, theta, w):
        h = 1e-7
        J = np.empty((len(u), len(u)))
        for j in range(len(u)):
            e = np.zeros(len(u))
            e[j] = h
            J[:, j] = (ns_step(u + e, dt, theta) - ns_step(u - e, dt, theta)) / (2 * h)
        gt = np.empty(len(theta))
        for j in range(len(theta)):
            e = np.zeros(len(theta))
            e[j] = h
            gt[j] = w @ (ns_step(u, dt, theta + e) - ns_step(u, dt, theta - e)) / (2 * h)
        return J.T @ w, gt
    return ns_step, ns_vjp


def test_planted_faults(setup):
    F, u0, c, th, t = setup
    noise = np.random.default_rng(0)

    def nondet(u, dt, theta):
        return F["heun"](u, dt, theta) + 1e-13 * noise.standard_normal(len(u))

    def bad_theta_vjp(u, dt, theta, w):
        wu, gt = F["heun_vjp"](u, dt, theta, w)
        gt = gt.copy()
        gt[1] = -gt[1]
        return wu, gt

    def bad_state_vjp(u, dt, theta, w):            # forgets the transpose
        M = F["A"](theta)
        P = np.eye(len(u)) + dt * M + 0.5 * dt * dt * M @ M
        return P @ w, F["heun_vjp"](u, dt, theta, w)[1]

    def stale_vjp(u, dt, theta, w):                # linearises at u0 instead of u_k (nonlinear step)
        return nl_vjp(u0, dt, theta, w)

    def nl_step(u, dt, theta):
        return F["heun"](u, dt, theta) - dt * 0.1 * u ** 3

    def nl_vjp(u, dt, theta, w):
        wu, gt = F["heun_vjp"](u, dt, theta, w)
        return wu - dt * 0.3 * u ** 2 * w, gt

    ns_step, ns_vjp = _ns_family(F)
    miss = 0
    with pytest.raises(E.DemandViolated):
        duhamel_grad(nondet, F["heun_vjp"], u0, c, t, 50, theta=th, memory="checkpoint")
    for bad in (bad_theta_vjp, bad_state_vjp):
        miss += int(bool(duhamel_grad(F["heun"], bad, u0, c, t, 50, theta=th, certify=True).certificate.accept))
    miss += int(bool(duhamel_grad(nl_step, stale_vjp, u0, c, t, 50, theta=th, certify=True).certificate.accept))
    ns = duhamel_grad(ns_step, ns_vjp, u0, c, t, 20, theta=th, richardson_levels=1, nominal_order=2)
    miss += int(bool(ns.certificate.converged))
    # wrong nominal order is flagged by the observed order
    miss += int(bool(duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, richardson_levels=1,
                                  nominal_order=1).certificate.converged))
    assert miss == 0
    # no false rejects: the correct nonlinear vjp passes
    assert duhamel_grad(nl_step, nl_vjp, u0, c, t, 50, theta=th, certify=True).certificate.accept


# ----------------------------------------------------------------------------- essentiality
def test_each_parameter_changes_output(setup):
    F, u0, c, th, t = setup
    g = lambda *a, **k: duhamel_grad(*a, **k).grad  # noqa: E731
    base = g(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th)

    def bad_vjp(u, dt, theta, w):
        wu, gt = F["heun_vjp"](u, dt, theta, w)
        return wu, -gt
    differ = lambda a: not np.allclose(a, base, rtol=1e-12, atol=0)  # noqa: E731
    assert differ(g(F["euler"], F["euler_vjp"], u0, c, t, 20, theta=th))
    assert differ(g(F["heun"], bad_vjp, u0, c, t, 20, theta=th))
    assert differ(g(F["heun"], F["heun_vjp"], 2 * u0 + 1, c, t, 20, theta=th))
    assert differ(g(F["heun"], F["heun_vjp"], u0, 2 * c, t, 20, theta=th))
    assert differ(g(F["heun"], F["heun_vjp"], u0, c, 1.5, 20, theta=th))
    assert differ(g(F["heun"], F["heun_vjp"], u0, c, t, 21, theta=th))
    assert differ(g(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th + 0.1))
    assert differ(g(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, richardson_levels=1, nominal_order=2))
    r2 = g(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, richardson_levels=1, nominal_order=2)
    r1 = g(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, richardson_levels=1, nominal_order=1)
    assert not np.allclose(r1, r2, rtol=1e-12, atol=0)
    a = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 100, theta=th)
    b = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 100, theta=th, memory="checkpoint")
    assert a.certificate.peak_vectors != b.certificate.peak_vectors
    assert (duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, certify=True).certificate.dir_check
            is not None)


# ----------------------------------------------------------------------------- laws
def test_linear_in_cotangent(setup):
    F, u0, c, th, t = setup
    c2 = np.random.default_rng(9).standard_normal(6)
    g1 = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 50, theta=th).grad
    g2 = duhamel_grad(F["heun"], F["heun_vjp"], u0, c2, t, 50, theta=th).grad
    g12 = duhamel_grad(F["heun"], F["heun_vjp"], u0, 2 * c - 3 * c2, t, 50, theta=th).grad
    assert rel(g12, 2 * g1 - 3 * g2) < 1e-13


@pytest.mark.parametrize("s", [3.0, -1e-30, 1e30])
def test_u0_homogeneity_on_linear_steps(setup, s):
    F, u0, c, th, t = setup
    g1 = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 50, theta=th).grad
    gs = duhamel_grad(F["heun"], F["heun_vjp"], s * u0, c, t, 50, theta=th).grad
    assert rel(gs, s * g1) < 1e-13


# ----------------------------------------------------------------------------- numeric-risk lattice
def _cell_family(edge, nonsmooth_kink=True):
    """Complex states, access to the operator by a callable only, a dead parameter direction
    (rank-deficient Jacobian in θ), a |θ_0| kink, 1×1 or a non-normal Jordan generator."""
    if edge:
        A0 = np.array([[-0.4]])
    else:
        A0 = -0.5 * np.eye(5) + 2.0 * np.diag(np.ones(4), 1)
    n = A0.shape[0]
    rng = np.random.default_rng(3)
    As = [rng.standard_normal((n, n)) * 0.3, np.zeros((n, n)), rng.standard_normal((n, n)) * 0.3]

    def A(theta):
        k0 = abs(theta[0]) if nonsmooth_kink else theta[0]
        return A0 + k0 * As[0] + theta[1] * As[1] + theta[2] * As[2]

    def dA(theta):
        s0 = np.sign(theta[0]) if nonsmooth_kink else 1.0
        return [s0 * As[0], As[1], As[2]]

    def matvec_of(theta):
        M = A(theta)
        return lambda x: M @ x

    def step(u, dt, theta):
        mv = matvec_of(theta)
        k1 = mv(u)
        return u + 0.5 * dt * (k1 + mv(u + dt * k1))

    def vjp(u, dt, theta, w):
        M = A(theta)
        P = np.eye(n) + dt * M + 0.5 * dt * dt * M @ M
        gt = np.array([np.real(np.vdot(w, (dt * D + 0.5 * dt * dt * (D @ M + M @ D)) @ u)) for D in dA(theta)])
        return P.conj().T @ w, gt
    return step, vjp, n


@pytest.mark.parametrize("scale", [1e-30, 1e30])
@pytest.mark.parametrize("edge", [True, False])
def test_lattice_cells(scale, edge):
    step, vjp, n = _cell_family(edge)
    rng = np.random.default_rng(4)
    u0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    c = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    th = np.array([0.4, 0.7, -0.3])
    N = 400                                                    # n ≫ memory: checkpointed
    ref = duhamel_grad(step, vjp, u0, c, 1.0, N, theta=th, certify=True)
    r = duhamel_grad(step, vjp, scale * u0, c, 1.0, N, theta=th, memory="checkpoint", certify=True)
    assert ref.certificate.accept and r.certificate.accept
    assert rel(r.grad, scale * ref.grad) < 1e-12
    assert r.grad[1] == 0.0                                    # the dead direction
    assert r.certificate.peak_vectors <= 2 * math.ceil(math.sqrt(N)) + 1
    full = duhamel_grad(step, vjp, scale * u0, c, 1.0, N, theta=th)
    assert np.array_equal(full.grad, r.grad)
    assert np.iscomplexobj(r.u_final)


def test_nonsmooth_step_reports_not_converged(setup):
    F, u0, c, th, t = setup
    ns_step, ns_vjp = _ns_family(F)
    r = duhamel_grad(ns_step, ns_vjp, u0, c, t, 20, theta=th, richardson_levels=1, nominal_order=2)
    assert r.certificate.converged is False


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_passthrough(setup, device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    F, u0, c, th, t = setup
    A0 = F["A"](np.zeros(3))
    At = [torch.from_numpy(a).to(device) for a in F["As"]]
    A0t = torch.from_numpy(A0).to(device)

    def M(theta):
        out = A0t.clone()
        for j in range(3):
            out = out + theta[j] * At[j]
        return out

    def step(u, dt, theta):
        Mt = M(theta)
        k1 = Mt @ u
        return u + 0.5 * dt * (k1 + Mt @ (u + dt * k1))

    def vjp(u, dt, theta, w):
        Mt = M(theta)
        P = torch.eye(len(u), dtype=u.dtype, device=u.device) + dt * Mt + 0.5 * dt * dt * Mt @ Mt
        gt = torch.stack([w @ ((dt * Aj + 0.5 * dt * dt * (Aj @ Mt + Mt @ Aj)) @ u) for Aj in At])
        return P.T @ w, gt
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
    r = duhamel_grad(step, vjp, T(u0), T(c), t, 50, theta=T(th), memory="checkpoint", certify=True,
                     richardson_levels=1, nominal_order=2)
    ref = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 50, theta=th, richardson_levels=1, nominal_order=2)
    assert type(r.grad).__module__.startswith("torch") and r.grad.device.type == device
    assert rel(r.grad.cpu().numpy(), ref.grad) < 1e-12 and r.certificate.accept
    assert r.certificate.replay_ok is True


def test_guard_batched(setup):
    F, u0, c, th, t = setup
    with pytest.raises(E.ShapeError):
        duhamel_grad(F["heun"], F["heun_vjp"], np.ones((2, 6)), np.ones((2, 6)), t, 5, theta=th)


def test_errors(setup):
    F, u0, c, th, t = setup
    s, v = F["heun"], F["heun_vjp"]
    for kw in (dict(n_steps=0), dict(n_steps=2.0), dict(t=0.0), dict(t=float("nan")), dict(richardson_levels=-1),
               dict(nominal_order=0), dict(memory="disk"), dict(certify="yes")):
        args = dict(t=t, n_steps=5, theta=th)
        args.update(kw)
        with pytest.raises(E.InvalidArgument):
            duhamel_grad(s, v, u0, c, args.pop("t"), args.pop("n_steps"), **args)
    with pytest.raises(E.InvalidArgument):
        duhamel_grad(lambda u, dt: u, v, u0, c, t, 5, theta=th)
    with pytest.raises(E.InvalidArgument):
        duhamel_grad(s, lambda u, dt, th: (u, th), u0, c, t, 5, theta=th)
    with pytest.raises(E.InvalidArgument):
        duhamel_grad(s, None, u0, c, t, 5, theta=th)
    with pytest.raises(E.ShapeError):
        duhamel_grad(s, v, u0, c[:3], t, 5, theta=th)
    with pytest.raises(E.ShapeError):
        duhamel_grad(s, v, u0, c, t, 5, theta=np.ones((3, 1)))
    with pytest.raises(E.NonFiniteInput):
        duhamel_grad(s, v, u0 * np.nan, c, t, 5, theta=th)
    with pytest.raises(E.NonFiniteInput):
        duhamel_grad(s, lambda u, dt, th_, w: (w, np.full(3, np.inf)), u0, c, t, 5, theta=th)


def test_certificate_fields_recomputed(setup):
    """orders_observed from the returned defects; converged from the rule; dir_check by rerun."""
    F, u0, c, th, t = setup
    r = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th, richardson_levels=2, nominal_order=2,
                     certify=True)
    cert = r.certificate
    d = cert.defects
    obs = [math.log2(d[i] / d[i + 1]) for i in range(len(d) - 1)]
    assert np.allclose(obs, cert.orders_observed, rtol=1e-12)
    assert cert.converged == (abs(obs[0] - 2) <= 0.5)
    base = duhamel_grad(F["heun"], F["heun_vjp"], u0, c, t, 20, theta=th)
    rng = np.random.default_rng(20261206)
    rdir = rng.standard_normal(3)
    rdir /= np.linalg.norm(rdir)
    h = 1e-5 * max(1.0, float(np.linalg.norm(th)))

    def L(tt):
        u = u0
        for _ in range(20):
            u = F["heun"](u, t / 20, tt)
        return float(c @ u)
    fd = (L(th + h * rdir) - L(th - h * rdir)) / (2 * h)
    dc = abs(base.grad @ rdir - fd) / max(abs(fd), np.linalg.norm(base.grad))
    assert cert.dir_check == pytest.approx(dc, rel=1e-6, abs=1e-14)
