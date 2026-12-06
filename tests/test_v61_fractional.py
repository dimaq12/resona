"""operator.fractional_power: accuracy, the node rule derived from rtol, the
two-rule certificate (step AND window), planted faults, guards, laws and
parameter essentiality."""
import inspect

import numpy as np
import pytest

from resona import operator as op
from resona.operator import _fractional as FR
from resona._core.errors import DomainError, InvalidArgument, NonFiniteInput, ResonaError, ShapeError


def psd(n, lo, hi, seed, geom=True):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.geomspace(lo, hi, n) if geom else np.linspace(lo, hi, n)
    A = (Q * lam) @ Q.T
    return 0.5 * (A + A.T), Q, lam


def powref(Q, lam, beta, v):
    return Q @ ((lam ** beta)[:, None] * (Q.T @ v) if np.ndim(v) == 2 else lam ** beta * (Q.T @ v))


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture(scope="module")
def sys60():
    A, Q, lam = psd(60, 1e-2, 1e2, 3)
    v = np.random.default_rng(4).standard_normal(60)
    return A, Q, lam, v


def test_signature_is_the_locked_one():
    sig = inspect.signature(op.fractional_power)
    got = [(p.name, "kw" if p.kind == p.KEYWORD_ONLY else "pos",
            "<required>" if p.default is p.empty else repr(p.default)) for p in sig.parameters.values()]
    assert got == [("A", "pos", "<required>"), ("exponent", "pos", "<required>"), ("v", "pos", "<required>"),
                   ("n_nodes", "kw", "None"), ("rtol", "kw", "None"), ("certify", "kw", "True")]


@pytest.mark.parametrize("beta", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("rt", [1e-6, 1e-10])
def test_accuracy_and_estimate_bounds_error(sys60, beta, rt):
    A, Q, lam, v = sys60
    r = op.fractional_power(A, beta, v, rtol=rt)
    e = rel(r.y, powref(Q, lam, beta, v))
    assert r.accept is True and bool(r)
    assert e <= r.estimate * 1.01 + 1e-15
    assert r.estimate <= rt
    assert r.shift_solves == r.n_nodes + r.n_nodes_fine
    assert not np.iscomplexobj(r.y)


def test_node_count_derived_from_rtol(sys60):
    A, Q, lam, v = sys60
    got = {rt: op.fractional_power(A, 0.5, v, rtol=rt, certify=False).n_nodes for rt in (1e-4, 1e-6, 1e-8, 1e-10)}
    for rt, want in {1e-4: 26, 1e-6: 52, 1e-8: 86, 1e-10: 128}.items():
        assert abs(got[rt] - want) <= 1, (rt, got[rt])
    r = op.fractional_power(A, 0.5, v, n_nodes=35)
    assert r.n_nodes == 35
    e = rel(r.y, powref(Q, lam, 0.5, v))
    assert 1e-7 < e < 1e-4                    # ≈ 6e-6: a fixed budget of 35 nodes is not rtol 1e-10
    assert r.accept is False and e <= r.estimate


def test_matrix_free_hermitian_and_general(sys60):
    A, Q, lam, v = sys60
    r = op.fractional_power(lambda x: A @ x, 0.5, v, rtol=1e-8)
    assert rel(r.y, powref(Q, lam, 0.5, v)) < 1e-8 and r.accept
    rng = np.random.default_rng(5)
    Bn = np.diag(np.linspace(1, 5, 60)) + 0.3 * np.triu(rng.standard_normal((60, 60)), 1)
    lb, Wb = np.linalg.eig(Bn)
    ref = (Wb * lb ** 0.3) @ np.linalg.solve(Wb, v)
    # non-normal accretive: the step rule assumes a normal operator, so the coarse rule
    # lands a little above rtol; the estimate measures that coarse rule and stays an upper bound
    rd = op.fractional_power(Bn, 0.3, v, rtol=1e-6)
    ed = rel(rd.y, ref.real)
    assert ed < 1e-9 and ed <= rd.estimate < 10 * 1e-6
    rm = op.fractional_power(lambda x: Bn @ x, 0.3, v, rtol=1e-8)
    em = rel(rm.y, ref.real)
    assert em < 1e-7 and em <= rm.estimate < 10 * 1e-8


def test_block_complex_edge_and_scales():
    A, Q, lam = psd(30, 0.5, 4.0, 8)
    V = np.random.default_rng(1).standard_normal((30, 3))
    r = op.fractional_power(A, 0.4, V, rtol=1e-9)
    assert r.y.shape == (30, 3) and rel(r.y, powref(Q, lam, 0.4, V)) < 1e-9
    rm = op.fractional_power(lambda x: A @ x, 0.4, V, rtol=1e-8)
    assert rel(rm.y, powref(Q, lam, 0.4, V)) < 1e-8
    # complex Hermitian
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.standard_normal((20, 20)) + 1j * rng.standard_normal((20, 20)))
    lc = np.linspace(0.1, 3, 20)
    C = (U * lc) @ U.conj().T
    C = 0.5 * (C + C.conj().T)
    w = rng.standard_normal(20) + 1j * rng.standard_normal(20)
    rc = op.fractional_power(C, 0.5, w)
    assert rel(rc.y, U @ (np.sqrt(lc) * (U.conj().T @ w))) < 1e-9
    # 1×1, tiny and huge scales
    assert abs(op.fractional_power(np.array([[4.0]]), 0.5, np.array([3.0])).y[0] - 6.0) < 1e-9
    for c in (1e-30, 1e30):
        rs = op.fractional_power(c * A, 0.3, V[:, 0])
        assert rel(rs.y, c ** 0.3 * powref(Q, lam, 0.3, V[:, 0])) < 1e-9
    z = op.fractional_power(np.zeros((4, 4)), 0.5, np.ones(4))
    assert np.all(z.y == 0) and z.accept


def test_psd_singular_admissible_and_honest(sys60):
    A, Q, lam, v = sys60
    lam2 = lam.copy()
    lam2[:3] = 0.0
    A2 = (Q * lam2) @ Q.T
    A2 = 0.5 * (A2 + A2.T)
    r = op.fractional_power(A2, 0.5, v, rtol=1e-10)
    e = rel(r.y, Q @ (np.sqrt(lam2) * (Q.T @ v)))
    assert e < 1e-5                                   # Hölder floor (n·ε)^β ≈ 1e-7
    assert r.estimate >= 0.3 * e                      # the estimate sees the floor
    assert r.accept is False                          # rtol 1e-10 is not attainable: no false claim


@pytest.mark.parametrize("delta", [1e-18, 1e-16, 1e-15, 1e-14, -1e-17, -1e-15])
def test_psd_singular_estimate_sees_rounded_zero_modes(sys60, monkeypatch, delta):
    """A LAPACK (Accelerate, MKL, OpenBLAS) returns the zero modes of a singular
    PSD matrix as ±O(ε‖A‖), and λ ↦ λ^β turns a positive δ into δ^β ≫ ε, which
    both quadrature rules reproduce alike: the estimate must carry that floor,
    and a negative rounded zero must not put the pole of λ/(t + λ) in the window."""
    A, Q, lam, v = sys60
    lam2 = lam.copy()
    lam2[:3] = 0.0
    A2 = 0.5 * ((Q * lam2) @ Q.T + ((Q * lam2) @ Q.T).T)
    eigh = np.linalg.eigh

    def rounded(M):
        w, V = eigh(M)
        w = w.copy()
        w[np.argsort(np.abs(w))[:3]] = delta * np.array([1.0, 0.5, 0.3])
        return w, V
    monkeypatch.setattr(np.linalg, "eigh", rounded)
    r = op.fractional_power(A2, 0.5, v, rtol=1e-10)
    e = rel(r.y, Q @ (np.sqrt(lam2) * (Q.T @ v)))
    assert r.estimate >= e and r.accept is False
    if delta < 0:
        assert e < 1e-12                              # rounded zero modes enter as zero


def test_guards(sys60):
    A, Q, lam, v = sys60
    for b in (0.0, 1.0, -0.2, 1.5, True, "0.5"):
        with pytest.raises(InvalidArgument):
            op.fractional_power(A, b, v)
    with pytest.raises(InvalidArgument):
        op.fractional_power(A, 0.5, v, n_nodes=3)
    with pytest.raises(InvalidArgument):
        op.fractional_power(A, 0.5, v, rtol=2.0)
    with pytest.raises(InvalidArgument):
        op.fractional_power(A, 0.5, v, certify=None)
    with pytest.raises(DomainError):
        op.fractional_power(A - 2.0 * np.outer(Q[:, 0], Q[:, 0]), 0.5, v)
    with pytest.raises(DomainError):                  # matrix-free: the Lanczos read sees the cut
        op.fractional_power(lambda x: A @ x - 2.0 * Q[:, 0] * (Q[:, 0] @ x), 0.5, v)
    with pytest.raises(DomainError):                  # non-accretive rotation
        op.fractional_power(np.array([[0.0, -1.0], [1.0, -0.1]]), 0.5, np.ones(2))
    with pytest.raises(ShapeError):
        op.fractional_power(np.stack([A, A]), 0.5, v)
    with pytest.raises(ShapeError):
        op.fractional_power(A, 0.5, np.ones(61))
    with pytest.raises(NonFiniteInput):
        op.fractional_power(A, 0.5, np.r_[np.inf, v[1:]])


# ----------------------------------------------------------------- planted faults
def _shrunk_window(shift):
    base = FR._window

    def w(lmax, beta, L):
        y0, y1 = base(lmax, beta, L)
        return y0 + shift, y1
    return w


def test_planted_faults_caught(sys60, monkeypatch):
    A, Q, lam, v = sys60
    ref = powref(Q, lam, 0.5, v)
    lies = 0
    for sh in (5.0, 6.0, 7.0, 8.0, 10.0, 12.0):        # truncated window, the step stays fine
        with monkeypatch.context() as m:
            m.setattr(FR, "_window", _shrunk_window(sh))
            r = op.fractional_power(A, 0.5, v, rtol=1e-6, certify=True)
            q1 = op.fractional_power(A, 0.5, v, rtol=1e-6, certify=False)
        lies += int(r.accept and rel(q1.y, ref) > 1e-6)
    assert lies == 0
    with monkeypatch.context() as m:
        m.setattr(FR, "_window", _shrunk_window(8.0))
        r8 = op.fractional_power(A, 0.5, v, rtol=1e-6)
    assert r8.accept is False and r8.estimate > 1e-6

    base = FR._shift_apply_factory                     # one inexact shifted solve (node 40)

    def faulty(Aop, N, rtol):
        sa, ev = base(Aop, N, rtol)
        k = [0]

        def sa2(shift, x):
            out = sa(shift, x)
            k[0] += 1
            return out * (1 + 1e-3) if k[0] - 1 == 40 else out
        return sa2, ev
    with monkeypatch.context() as m:
        m.setattr(FR, "_shift_apply_factory", faulty)
        rs = op.fractional_power(A, 0.5, v, rtol=1e-10)
    assert rs.accept is False

    def raised(fn):
        try:
            fn()
        except ResonaError as e:
            return type(e).__name__
        return None
    branch = raised(lambda: op.fractional_power(A - 2.0 * np.outer(Q[:, 0], Q[:, 0]), 0.5, v))
    beta1 = raised(lambda: op.fractional_power(A, 1.0, v))
    miss = int(r8.accept) + int(rs.accept) + int(branch is None) + int(beta1 is None) + lies
    assert miss == 0 and branch == "DomainError" and beta1 == "InvalidArgument"


def test_no_false_rejects_on_clean_runs(sys60):
    A, Q, lam, v = sys60
    bad = 0
    for beta in (0.2, 0.5, 0.8):
        for rt in (1e-6, 1e-10):
            r = op.fractional_power(A, beta, v, rtol=rt)
            bad += int(not r.accept)
    assert bad == 0


# ----------------------------------------------------------------- laws and essentiality
def test_laws(sys60):
    A, Q, lam, v = sys60
    y1 = op.fractional_power(A, 0.3, v, rtol=1e-10).y
    for c in (1e-6, 3.7, 1e6):
        assert rel(op.fractional_power(c * A, 0.3, v, rtol=1e-10).y, c ** 0.3 * y1) < 1e-11
    R, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((60, 60)))
    assert rel(op.fractional_power(R @ A @ R.T, 0.3, R @ v, rtol=1e-10).y, R @ y1) < 1e-11
    assert rel(op.fractional_power(A, 0.3, -2.5 * v, rtol=1e-10).y, -2.5 * y1) < 1e-13
    lam2 = lam.copy()
    lam2[0] = 0.0
    A2 = (Q * lam2) @ Q.T
    A2 = 0.5 * (A2 + A2.T)
    kern = op.fractional_power(A2, 0.5, Q[:, 0]).y
    assert np.linalg.norm(kern) < 1e-6 * lam.max() ** 0.5     # zero mode → 0 up to the Hölder floor


def test_every_parameter_is_essential(sys60):
    A, Q, lam, v = sys60
    fp = op.fractional_power

    def d(a, b):
        return not np.array_equal(a.y, b.y)
    W = {"A": d(fp(A, 0.3, v), fp(2 * A, 0.3, v)),
         "exponent": d(fp(A, 0.3, v), fp(A, 0.6, v)),
         "v": d(fp(A, 0.3, v), fp(A, 0.3, 2 * v)),
         "n_nodes": d(fp(A, 0.3, v), fp(A, 0.3, v, n_nodes=35)),
         "rtol": d(fp(A, 0.3, v, rtol=1e-6), fp(A, 0.3, v, rtol=1e-10)),
         "certify": d(fp(A, 0.3, v, certify=True), fp(A, 0.3, v, certify=False))}
    assert all(W.values()), W


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_torch_complex_hermitian_callable_block(dev):
    torch = pytest.importorskip("torch")
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(21)
    n = 24
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    lam = np.linspace(0.3, 5.0, n)
    A = (Q * lam) @ Q.conj().T
    A = 0.5 * (A + A.conj().T)
    V = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
    At = torch.tensor(A, dtype=torch.complex128, device=dev)
    Vt = torch.tensor(V, dtype=torch.complex128, device=dev)
    r = op.fractional_power(lambda u: At @ u, 0.5, Vt, rtol=1e-8)
    ref = Q @ ((lam ** 0.5)[:, None] * (Q.conj().T @ V))
    assert isinstance(r.y, torch.Tensor) and r.y.device.type == dev and tuple(r.y.shape) == (n, 2)
    assert r.accept and rel(r.y.cpu().numpy(), ref) < 1e-7


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_torch_dense_nonhermitian_on_device(dev):
    torch = pytest.importorskip("torch")
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(22)
    n = 20
    T = np.triu(rng.standard_normal((n, n)), 1) * 0.1 + np.diag(np.linspace(1.0, 3.0, n))
    v = rng.standard_normal(n)
    w, V = np.linalg.eig(T)
    ref = (V @ (w ** 0.5 * np.linalg.solve(V, v))).real
    r = op.fractional_power(torch.tensor(T, device=dev), 0.5, torch.tensor(v, device=dev), rtol=1e-8)
    assert isinstance(r.y, torch.Tensor) and r.y.device.type == dev
    assert rel(np.real(r.y.cpu().numpy()), ref) < 1e-7
