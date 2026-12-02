"""Array-namespace dispatch (invisible GPU, EPIC Phase C).

A matvec that consumes/returns torch (or any array-API) arrays must take the
device code path with ZERO new API and agree with the numpy path; the numpy
path itself dispatches before any arithmetic (bit-parity is exercised by every
other test in this suite, which all run pure numpy).

Two backends are tested:
  * a minimal array-API shim defined here (always runs, pins the dispatch
    logic without any extra dependency);
  * torch CPU tensors (skipped cleanly when torch is not installed).
"""
import numpy as np
import pytest

from resona.spectral import Spectral, apply, _xp

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _sym(N, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N))
    return (A + A.T) / (2 * np.sqrt(N))


# ── dispatch happens before any arithmetic: numpy stays numpy ─────────────────

def test_xp_is_none_for_numpy_business():
    assert _xp(np.ones(3)) is None
    assert _xp(np.ones((2, 2))) is None
    assert _xp(3.0) is None
    assert _xp([1.0, 2.0]) is None
    assert _xp(np.float64(1.0)) is None


# ── a minimal array-API shim (no torch needed) ───────────────────────────────

def _u(x):
    return x._a if isinstance(x, ShimArray) else x


class ShimArray:
    """The smallest array-API citizen: wraps numpy, owns __array_namespace__."""

    def __init__(self, a):
        self._a = np.asarray(a)

    def __array_namespace__(self, api_version=None):
        return _SHIM_NS

    # introspection
    shape = property(lambda self: self._a.shape)
    dtype = property(lambda self: self._a.dtype)
    device = property(lambda self: "shim")
    T = property(lambda self: ShimArray(self._a.T))

    # indexing
    def __getitem__(self, ix):
        return ShimArray(self._a[ix])

    def __setitem__(self, ix, val):
        self._a[ix] = _u(val)

    # arithmetic
    def __add__(self, o):  return ShimArray(self._a + _u(o))
    def __radd__(self, o): return ShimArray(_u(o) + self._a)
    def __sub__(self, o):  return ShimArray(self._a - _u(o))
    def __rsub__(self, o): return ShimArray(_u(o) - self._a)
    def __mul__(self, o):  return ShimArray(self._a * _u(o))
    def __rmul__(self, o): return ShimArray(_u(o) * self._a)
    def __truediv__(self, o):  return ShimArray(self._a / _u(o))
    def __rtruediv__(self, o): return ShimArray(_u(o) / self._a)
    def __matmul__(self, o):   return ShimArray(self._a @ _u(o))
    def __pow__(self, o):      return ShimArray(self._a ** _u(o))
    def __neg__(self):         return ShimArray(-self._a)

    # host crossings
    def __float__(self):   return float(self._a)
    def __complex__(self): return complex(self._a)
    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._a, dtype)


class _ShimLinalg:
    @staticmethod
    def vector_norm(x):
        return ShimArray(np.linalg.norm(_u(x)))


class _ShimNS:
    float32 = np.dtype(np.float32)
    float64 = np.dtype(np.float64)
    complex64 = np.dtype(np.complex64)
    complex128 = np.dtype(np.complex128)
    linalg = _ShimLinalg

    @staticmethod
    def asarray(x, dtype=None, device=None):
        return ShimArray(np.asarray(_u(x), dtype))

    @staticmethod
    def zeros(shape, dtype=None, device=None):
        return ShimArray(np.zeros(shape, dtype))

    @staticmethod
    def sum(x, axis=None):
        return ShimArray(np.sum(_u(x), axis=axis))

    @staticmethod
    def conj(x):
        return ShimArray(np.conj(_u(x)))

    @staticmethod
    def real(x):
        return ShimArray(np.real(_u(x)))

    @staticmethod
    def imag(x):
        return ShimArray(np.imag(_u(x)))

    @staticmethod
    def abs(x):
        return ShimArray(np.abs(_u(x)))

    @staticmethod
    def astype(x, dtype):
        return ShimArray(_u(x).astype(dtype))


_SHIM_NS = _ShimNS


def test_shim_of_matches_numpy():
    N = 200
    A = _sym(N)
    s_np = Spectral.of(lambda v: A @ v, N, k=24, probes=4)
    s_sh = Spectral.of(lambda v: ShimArray(A @ _u(v)), N, k=24, probes=4)
    # host-side object out, device recurrence in: same draws, same math
    assert isinstance(s_sh.nodes, np.ndarray)
    assert np.allclose(s_np.nodes, s_sh.nodes, atol=1e-10)
    assert np.allclose(s_np.weights, s_sh.weights, atol=1e-10)


def test_shim_apply_hermitian_and_arnoldi():
    N = 150
    A = _sym(N)
    rng = np.random.default_rng(3)
    x = rng.standard_normal(N)
    y_np = apply(lambda v: A @ v, np.exp, x, k=32)
    y_sh = apply(lambda v: ShimArray(A @ _u(v)), np.exp, ShimArray(x.copy()), k=32)
    assert isinstance(y_sh, ShimArray)
    assert np.allclose(y_np, _u(y_sh), atol=1e-10)

    B = rng.standard_normal((N, N)) / np.sqrt(N)
    f = lambda lam: np.exp(-1j * lam)
    z_np = apply(lambda v: B @ v, f, x, k=32, hermitian=False)
    z_sh = apply(lambda v: ShimArray(B @ _u(v)), f, ShimArray(x.copy()), k=32,
                 hermitian=False)
    assert np.allclose(z_np, _u(z_sh), atol=1e-10)


def test_shim_complex_hermitian_of():
    N = 120
    rng = np.random.default_rng(5)
    H = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    H = (H + H.conj().T) / (2 * np.sqrt(N))
    s_np = Spectral.of(lambda v: H @ v, N, k=24, probes=3)
    s_sh = Spectral.of(lambda v: ShimArray(H @ _u(v)), N, k=24, probes=3)
    assert np.allclose(s_np.nodes, s_sh.nodes, atol=1e-10)
    assert np.allclose(s_np.weights, s_sh.weights, atol=1e-10)


def test_shim_apply_complex_hermitian():
    # the Phase D contract on the device: hermitian=True with a complex
    # HERMITIAN operator (real v promoted) and complex f on a real spectrum
    N = 120
    rng = np.random.default_rng(7)
    H = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    H = (H + H.conj().T) / (2 * np.sqrt(N))
    x = rng.standard_normal(N)
    f = lambda lam: np.exp(-1j * lam)                   # e^{-iHt}, t=1
    y_np = apply(lambda v: H @ v, f, x, k=32)
    y_sh = apply(lambda v: ShimArray(H @ _u(v)), f, ShimArray(x.copy()), k=32)
    assert isinstance(y_sh, ShimArray)
    assert np.allclose(y_np, _u(y_sh), atol=1e-10)


def test_shim_kpm_deflate_zoom_match_numpy():
    # every engine, deflation and zoom run on a device operator (the shim here).
    # The device path sums in a different order than numpy; unconverged interior Ritz
    # / KPM nodes amplify that (identical with OpenBLAS, ~1e-7 apart with Apple
    # Accelerate) and the deflated harvest drops massless nodes below 1e-14, so the
    # node lists need not even have the same length: compare what the nodes are used for.
    N = 160
    A = _sym(N) + 3 * np.eye(N)
    mv_np = lambda v: A @ v
    mv_sh = lambda v: ShimArray(A @ _u(v))
    fs = (np.log, np.sqrt, lambda x: x ** 2, np.exp)
    for kw in ({"deflate": 3}, {"engine": "kpm"}):
        s_np = Spectral.of(mv_np, N, k=24, probes=4, **kw)
        s_sh = Spectral.of(mv_sh, N, k=24, probes=4, **kw)
        for f in fs:
            assert np.isclose(s_np.trace(f), s_sh.trace(f), rtol=1e-9), kw
        for p_ in (1, 2, 3, 4):
            assert np.isclose(s_np.moment(p_), s_sh.moment(p_), rtol=1e-9), kw
    z_np = Spectral.of(mv_np, N, k=24, probes=4).zoom(2.5, 3.5, k=16, probes=2, degree=40)
    z_sh = Spectral.of(mv_sh, N, k=24, probes=4).zoom(2.5, 3.5, k=16, probes=2, degree=40)
    for g in (lambda x: np.ones_like(x), lambda x: x, lambda x: x ** 2):   # window count and moments
        assert np.isclose((z_np.weights * g(z_np.nodes)).sum(), (z_sh.weights * g(z_sh.nodes)).sum(), rtol=1e-9)


def test_shim_chosen_vector_reads_match_numpy():
    from resona.spectral import quadform, local_spectrum, local_density
    N = 150
    A = _sym(N) + 3 * np.eye(N)
    rng = np.random.default_rng(9)
    v = rng.standard_normal(N); V = rng.standard_normal((N, 3))
    mv_sh = lambda x: ShimArray(A @ _u(x))
    assert np.isclose(quadform(lambda x: A @ x, np.log, v, k=30),
                      quadform(mv_sh, np.log, ShimArray(v.copy()), k=30), rtol=1e-12)
    th_np, w_np = local_spectrum(lambda x: A @ x, v, k=30)
    th_sh, w_sh = local_spectrum(mv_sh, ShimArray(v.copy()), k=30)
    assert np.allclose(th_np, th_sh, atol=1e-10) and np.allclose(w_np, w_sh, atol=1e-12)
    xs = np.linspace(1, 5, 9)
    assert np.allclose(local_density(lambda x: A @ x, V, xs, k=30),
                       local_density(mv_sh, ShimArray(V.copy()), xs, k=30), atol=1e-10)


def test_colnorms_is_a_real_norm_on_complex_blocks():
    from resona.spectral import _XP
    X = ShimArray(np.array([[1j, 2j], [3j, 4j]]))
    n = _XP(_SHIM_NS).colnorms(X)
    assert not np.iscomplexobj(n)
    assert np.allclose(n, [np.sqrt(10), np.sqrt(20)])


def test_shim_complex_hermitian_block_harvest():
    # complex Hermitian device operator: block harvest (block-capable matvec) == host
    N = 140
    rng = np.random.default_rng(4)
    H = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    H = (H + H.conj().T) / (2 * np.sqrt(N))
    s_np = Spectral.of(lambda v: H @ v, N, k=20, probes=4)
    s_sh = Spectral.of(lambda v: ShimArray(H @ _u(v)), N, k=20, probes=4)
    assert np.allclose(s_np.nodes, s_sh.nodes, atol=1e-10)
    assert np.allclose(s_np.weights, s_sh.weights, atol=1e-10)


# ── torch CPU tensors (skipped when torch is absent) ─────────────────────────

def test_torch_of_float64_matches_numpy():
    torch = pytest.importorskip("torch")
    N = 400
    A = _sym(N)
    At = torch.from_numpy(A)
    s_np = Spectral.of(lambda v: A @ v, N, k=32, probes=4)
    s_t = Spectral.of(lambda v: At @ v, N, k=32, probes=4)
    assert isinstance(s_t.nodes, np.ndarray)            # host-side object out
    assert np.allclose(s_np.nodes, s_t.nodes, atol=1e-10)
    assert np.allclose(s_np.weights, s_t.weights, atol=1e-10)
    assert abs(s_np.trace("exp") - s_t.trace("exp")) < 1e-8


def test_torch_only_matvec_rejecting_numpy():
    torch = pytest.importorskip("torch")
    N = 300
    A = _sym(N)
    At = torch.from_numpy(A)

    def strict_mv(v):
        assert isinstance(v, torch.Tensor)              # refuses the numpy probe
        return At @ v

    s_np = Spectral.of(lambda v: A @ v, N, k=24, probes=4)
    s_t = Spectral.of(strict_mv, N, k=24, probes=4)
    assert np.allclose(s_np.nodes, s_t.nodes, atol=1e-10)


def test_torch_apply_stays_on_device():
    torch = pytest.importorskip("torch")
    N = 250
    A = _sym(N) @ _sym(N).T + np.eye(N)                 # SPD
    At = torch.from_numpy(A)
    rng = np.random.default_rng(2)
    x = rng.standard_normal(N)
    y_np = apply(lambda v: A @ v, np.exp, x)
    y_t = apply(lambda v: At @ v, np.exp, torch.from_numpy(x.copy()))
    assert isinstance(y_t, torch.Tensor)                # result stays a tensor
    assert np.allclose(y_np, y_t.numpy(), atol=1e-10)
    # dense ground truth
    lam, V = np.linalg.eigh(A)
    truth = V @ (np.exp(lam) * (V.T @ x))
    assert np.allclose(y_t.numpy(), truth, atol=1e-8 * np.linalg.norm(truth))


def test_torch_arnoldi_real_operator_complex_f():
    torch = pytest.importorskip("torch")
    N = 200
    rng = np.random.default_rng(4)
    B = rng.standard_normal((N, N)) / np.sqrt(N)
    Bt = torch.from_numpy(B)
    x = rng.standard_normal(N)
    f = lambda lam: np.exp(-1j * lam)
    z_np = apply(lambda v: B @ v, f, x, hermitian=False)
    # torch refuses real-matrix @ complex-vector; the dispatch must route
    # around it (A(x+iy) = Ax + i·Ay) without any user-side change
    z_t = apply(lambda v: Bt @ v, f, torch.from_numpy(x.copy()), hermitian=False)
    assert isinstance(z_t, torch.Tensor)
    assert np.allclose(z_np, z_t.numpy(), atol=1e-10)


def test_torch_complex_hermitian_of():
    torch = pytest.importorskip("torch")
    N = 200
    rng = np.random.default_rng(6)
    H = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    H = (H + H.conj().T) / (2 * np.sqrt(N))
    Ht = torch.from_numpy(H)
    s_np = Spectral.of(lambda v: H @ v, N, k=24, probes=3)
    s_t = Spectral.of(lambda v: Ht @ v, N, k=24, probes=3)
    assert np.allclose(s_np.nodes, s_t.nodes, atol=1e-10)
    assert np.allclose(s_np.weights, s_t.weights, atol=1e-10)


def test_torch_apply_complex_hermitian():
    torch = pytest.importorskip("torch")
    N = 150
    rng = np.random.default_rng(8)
    H = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    H = (H + H.conj().T) / (2 * np.sqrt(N))
    Ht = torch.from_numpy(H)
    x = rng.standard_normal(N)
    f = lambda lam: np.exp(-1j * lam)
    y_np = apply(lambda v: H @ v, f, x, k=32)
    # torch's complex matrix REJECTS the real tensor — the hermitian device
    # path must promote v to complex itself, exactly like the host branch
    y_t = apply(lambda v: Ht @ v, f, torch.from_numpy(x.copy()), k=32)
    assert isinstance(y_t, torch.Tensor)
    assert np.allclose(y_np, y_t.numpy(), atol=1e-10)


def test_torch_float32_works_with_honest_precision():
    torch = pytest.importorskip("torch")
    N = 300
    A = _sym(N)
    At32 = torch.from_numpy(A).to(torch.float32)        # torch's default world
    s64 = Spectral.of(lambda v: torch.from_numpy(A) @ v, N, k=24, probes=4)
    s32 = Spectral.of(lambda v: At32 @ v, N, k=24, probes=4)
    rel = abs(s32.moment(2) - s64.moment(2)) / abs(s64.moment(2))
    assert rel < 1e-2                                    # ~2-3 digits: the honest fp32 story
    # and apply keeps the user's dtype
    x32 = torch.from_numpy(np.random.default_rng(0).standard_normal(N)).to(torch.float32)
    y32 = apply(lambda v: At32 @ v, np.exp, x32, k=24)
    assert y32.dtype == torch.float32


# ── CuPy on a CUDA device (skipped without cupy / a GPU) ─────────────────────

def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    return cp


def _gpu_cases():
    from resona import spectral as S, cost, defect, free, wkernel as WK
    import resona
    N = 240
    rng = np.random.default_rng(1)
    A = _sym(N) + 3 * np.eye(N)
    G = rng.standard_normal((N, N)) / np.sqrt(N)
    B1 = _sym(N, seed=2)
    v = rng.standard_normal(N); V = rng.standard_normal((N, 4)); X = rng.standard_normal((N, N // 2))
    lam, Vev = np.linalg.eigh(A)
    xs = np.linspace(1, 5, 7)
    fam = lambda xp: (lambda t: xp.asarray(A) + t * xp.asarray(B1))
    return N, A, {
        "of": lambda M, xp: S.Spectral.of(M, k=30, probes=4).trace(np.log),
        "of_kpm": lambda M, xp: S.Spectral.of(M, k=30, probes=4, engine="kpm").trace(np.log),
        "of_deflate": lambda M, xp: S.Spectral.of(M, k=30, probes=4, deflate=2).trace(np.log),
        "zoom": lambda M, xp: S.Spectral.of(M, k=30, probes=4).zoom(2.5, 3.5, k=16, probes=2, degree=40).weights,
        "apply": lambda M, xp: S.apply(M, np.exp, xp.asarray(v), k=30),
        "apply_block": lambda M, xp: S.apply(M, np.exp, xp.asarray(V), k=30),
        "quadform": lambda M, xp: S.quadform(M, np.log, xp.asarray(v), k=30),
        "local_spectrum": lambda M, xp: S.local_spectrum(M, xp.asarray(v), k=30)[1],
        "local_density": lambda M, xp: S.local_density(M, xp.asarray(V), xs, k=30),
        "mp_rank": lambda M, xp: cost.mp_rank(xp.asarray(X)),
        "mp_rank_center": lambda M, xp: cost.mp_rank(M, center=True),
        "sigma_min": lambda M, xp: defect.sigma_min(xp.asarray(G), 0.3 + 0.1j),
        "sigma_min_matvec": lambda M, xp: defect.sigma_min(lambda x: xp.asarray(G) @ x, 0.3 + 0.1j, N,
                                                           rmatvec=lambda x: xp.asarray(G).T @ x),
        "normality": lambda M, xp: defect.normality(xp.asarray(G))[0],
        "normality_matvec": lambda M, xp: defect.normality(lambda x: xp.asarray(G) @ x, N,
                                                           rmatvec=lambda x: xp.asarray(G).T @ x)[0],
        "hard_points": lambda M, xp: defect.hard_points(fam(xp), np.linspace(-1, 1, 4), xp.asarray(B1),
                                                        E=3.0, probes=2)[1],
        "hard_points_blind": lambda M, xp: defect.hard_points(fam(xp), np.linspace(-1, 1, 12), None,
                                                              E=None, probes=4)[1],
        "freeness_defect": lambda M, xp: free.freeness_defect(lambda x: M @ x, lambda x: xp.asarray(B1) @ x, N),
        "cloud": lambda M, xp: np.sort_complex(resona.cloud(xp.asarray(G), k=20, probes=2).nodes),
        "kappa_w": lambda M, xp: WK.kappa_w(M, [xp.asarray(B1)], np.zeros(1), modes=2, probes=2),
        "track": lambda M, xp: WK.track(M, [xp.asarray(B1)], np.linspace(0, 0.3, 4)[:, None], modes=2)[0],
        "hessian": lambda M, xp: WK.hessian(lam[:2], xp.asarray(Vev[:, :2]), [xp.asarray(B1)], A0=M),
    }


@pytest.mark.parametrize("name", list(_gpu_cases()[2]))
def test_cupy_entry_point_matches_numpy(name):
    cp = _cupy()
    _, A, cases = _gpu_cases()
    f = cases[name]
    ref = f(A, np)
    out = f(cp.asarray(A), cp)
    if name.startswith("apply"):
        assert isinstance(out, cp.ndarray)              # the result stays on the device
    out = cp.asnumpy(out) if isinstance(out, cp.ndarray) else np.asarray(out)
    tol = 1e-6 if name == "hard_points" else 1e-9       # CG tolerance 1e-7 in hard_points
    assert np.allclose(out, ref, rtol=tol, atol=tol)
