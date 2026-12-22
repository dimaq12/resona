"""operator.apply engine dispatch: the default Krylov engine is unchanged, the
Chebyshev engine is reached by engine='chebyshev', parameters are scoped to
their engine, and every parameter observably changes the output."""
import inspect

import numpy as np
import pytest

import resona
from resona import operator as op
from resona._core._chebyshev import ChebyshevCert
from resona._core.errors import (DemandViolated, DomainError, InvalidArgument, NotHermitian,
                                 PrecisionLoss, ResonaError)


def herm(n, lo, hi, seed):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.linspace(lo, hi, n)
    A = (Q * lam) @ Q.T
    return 0.5 * (A + A.T), Q, lam


@pytest.fixture(scope="module")
def sys120():
    A, Q, lam = herm(120, -3.0, 5.0, 1)
    v = np.random.default_rng(2).standard_normal(120)
    return A, Q, lam, v


def differ(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return not (isinstance(a, str) and isinstance(b, str) and a == b)
    return not np.array_equal(np.asarray(a), np.asarray(b))


def call(fn):
    try:
        return fn()
    except ResonaError as e:
        return "raise:" + type(e).__name__


def test_signature_is_the_locked_one():
    sig = inspect.signature(op.apply)
    got = [(p.name, "kw" if p.kind == p.KEYWORD_ONLY else "pos",
            "<required>" if p.default is p.empty else repr(p.default)) for p in sig.parameters.values()]
    assert got == [("matvec", "pos", "<required>"), ("f", "pos", "<required>"), ("v", "pos", "<required>"),
                   ("k", "pos", "48"), ("hermitian", "pos", "True"), ("engine", "kw", "'krylov'"),
                   ("spectral_interval", "kw", "None"), ("rtol", "kw", "None"), ("certify", "kw", "True")]
    assert resona.apply is op.apply


def test_krylov_default_is_bit_identical(sys120):
    A, Q, lam, v = sys120
    f = lambda x: np.exp(-1j * x)            # noqa: E731
    a = op.apply(A, f, v)
    b = op.apply(A, f, v, engine="krylov")
    c = op.apply(lambda x: A @ x, np.exp, v, 30, True)
    d = op.apply(lambda x: A @ x, np.exp, v, 30, True, engine="krylov", certify=True)
    assert np.allclose(a, b, rtol=1e-14, atol=1e-14) and np.allclose(c, d, rtol=1e-14, atol=1e-14)
    assert isinstance(a, np.ndarray)


def test_exp_pair_under_both_engines(sys120):
    A, Q, lam, v = sys120
    ref = Q @ (np.exp(-1j * lam) * (Q.T @ v))
    yk = op.apply(A, ("exp", -1j), v)
    yc, cert = op.apply(A, ("exp", -1j), v, engine="chebyshev")
    assert np.linalg.norm(yk - ref) < 1e-10 * np.linalg.norm(ref)
    assert np.linalg.norm(yc - ref) < 1e-12 * np.linalg.norm(ref)
    assert isinstance(cert, ChebyshevCert) and cert.accept and bool(cert)
    yr = op.apply(A, ("exp", -0.5), v)
    assert not np.iscomplexobj(yr)


def test_engine_scoping_and_guards(sys120):
    A, Q, lam, v = sys120
    with pytest.raises(InvalidArgument):
        op.apply(A, ("exp", -1j), v, engine="lanczos")
    with pytest.raises(InvalidArgument):
        op.apply(A, ("exp", -1j), v, hermitian=False, engine="chebyshev")
    with pytest.raises(InvalidArgument):
        op.apply(A, np.exp, v, engine="chebyshev")
    with pytest.raises(InvalidArgument):
        op.apply(A, ("sin", 1.0), v, engine="chebyshev")
    with pytest.raises(InvalidArgument):
        op.apply(A, np.exp, v, spectral_interval=(-4, 6))
    with pytest.raises(InvalidArgument):
        op.apply(A, np.exp, v, rtol=1e-8)
    with pytest.raises(InvalidArgument):
        op.apply(A, ("sin", 1.0), v)
    N = A + 1e-3 * np.triu(np.ones_like(A), 1)
    with pytest.raises(NotHermitian):
        op.apply(N, ("exp", -1j), v, engine="chebyshev")
    with pytest.raises(DemandViolated):
        op.apply(lambda x: N @ x, ("exp", -1j), v, engine="chebyshev")
    with pytest.raises(DomainError):
        op.apply(A, ("exp", -30j), v, engine="chebyshev", spectral_interval=(-2.0, 4.0))
    with pytest.raises(PrecisionLoss):
        op.apply(A, ("exp", 800.0), v, engine="chebyshev", spectral_interval=(-3.0001, 5.0001))


def test_every_parameter_is_essential(sys120):
    """Each parameter changes the output (a raise counts as an output)."""
    A, Q, lam, v = sys120
    cheb = lambda **kw: op.apply(A, kw.pop("f", ("exp", -1j)), v, engine="chebyshev", **kw)   # noqa: E731
    W = {
        "engine": differ(op.apply(A, lambda x: np.exp(-1j * x), v, k=48), cheb()[0]),
        "f": differ(cheb()[0], cheb(f=("exp", -2j))[0]),
        "spectral_interval": differ(cheb()[0], cheb(spectral_interval=(-6, 8))[0]),
        "rtol": differ(cheb(rtol=1e-4)[0], cheb(rtol=1e-14)[0]),
        "certify": differ(str(cheb(certify=True)[1].interval_ok), str(cheb(certify=False)[1].interval_ok)),
        "k[krylov]": differ(op.apply(A, lambda x: np.exp(-1j * x), v, k=5),
                            op.apply(A, lambda x: np.exp(-1j * x), v, k=40)),
        "hermitian[krylov]": differ(op.apply(A, lambda x: np.exp(-1j * x), v, hermitian=True),
                                    op.apply(A, lambda x: np.exp(-1j * x), v, hermitian=False)),
        "hermitian[chebyshev]": differ(call(lambda: cheb(hermitian=True)[0]),
                                       call(lambda: cheb(hermitian=False)[0])),
        "matvec": differ(cheb()[0], op.apply(2 * A, ("exp", -1j), v, engine="chebyshev")[0]),
        "v": differ(cheb()[0], op.apply(A, ("exp", -1j), 2 * v, engine="chebyshev")[0]),
    }
    assert all(W.values()), {k: x for k, x in W.items() if not x}


def test_torch_conj_bit_resolved_when_available():
    torch = pytest.importorskip("torch")
    A, Q, lam = herm(30, 0.0, 2.0, 4)
    vt = torch.randn(30, dtype=torch.complex128).conj()
    At = torch.from_numpy(A)
    y, c = op.apply(At, ("exp", -1j), vt, engine="chebyshev", spectral_interval=(-0.01, 2.01))
    ref = Q @ (np.exp(-1j * lam) * (Q.T @ vt.resolve_conj().numpy()))
    assert isinstance(y, torch.Tensor)
    assert np.linalg.norm(y.numpy() - ref) < 1e-11 * np.linalg.norm(ref) and c.accept
