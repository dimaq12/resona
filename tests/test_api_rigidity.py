"""API seams: __all__ parity, capability introspection, N=None safety,
complex-node guard, and with_err on the lifted reads and free-probability reads."""
import importlib
import warnings

import numpy as np
import pytest

import resona
from resona import free

MODULES = ["spectral", "cloud", "solve", "beta", "brown", "cloud_flow", "cost", "defect",
           "flow", "free", "lift", "subordination", "thermal", "wkernel"]


@pytest.mark.parametrize("name", MODULES)
def test_every_module_declares_a_real_all(name):
    mod = importlib.import_module(f"resona.{name}")
    assert hasattr(mod, "__all__") and len(mod.__all__) > 0
    for sym in mod.__all__:
        assert hasattr(mod, sym), f"resona.{name}.__all__ names missing {sym!r}"
    public_defs = {k for k, v in vars(mod).items()
                   if callable(v) and not k.startswith("_")
                   and getattr(v, "__module__", None) == mod.__name__}
    assert public_defs <= set(mod.__all__), public_defs - set(mod.__all__)


def test_top_level_all_resolves_and_spectral_parity():
    for sym in resona.__all__:
        assert hasattr(resona, sym)
    assert {"synthesize", "grad_trace"} <= set(resona.spectral.__all__)


def _psd(N=300, seed=0):
    A = np.random.default_rng(seed).standard_normal((N, N))
    return A @ A.T / N


def test_capabilities_by_construction():
    A = _psd()
    s = resona.of(A, k=30, probes=4)
    assert s.capabilities == ("matvec", "err", "certified")
    assert resona.of(A, k=30, probes=4, engine="kpm").capabilities == ("matvec", "err")
    assert resona.of(A, k=30, probes=1).capabilities == ("matvec", "certified")
    z = s.zoom(0.5, 2.0, k=24, probes=4)
    assert "certified" not in z.capabilities and z.has_matvec
    b = s.boxplus(s, order=4, as_spectral=True)
    assert b.capabilities == () and b.N == s.N
    assert "caps=matvec,err,certified" in repr(s)


def test_measure_without_N_is_safe_and_clear():
    m = resona.Spectral(np.array([1.0, 2.0]), np.array([0.5, 0.5]))
    r = repr(m)                                     # used to raise TypeError
    assert "N=None" in r and "measure-only" in r
    with pytest.raises(ValueError, match="needs N"):
        m.trace(np.log)


def test_complex_nodes_are_refused():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="cloud"):
            resona.Spectral(np.array([1.0 + 1j, 2.0]), np.array([0.5, 0.5]))
        ok = resona.Spectral(np.array([1.0 + 0j, 2.0]), np.array([0.5, 0.5]), N=2)
    assert ok.nodes.dtype == float


def test_lifted_reads_with_err():
    A = _psd()
    s8 = resona.of(A, k=30, probes=8, seed=1)
    s32 = resona.of(A, k=30, probes=32, seed=1)
    z = np.array([3.0 + 0.5j, 5.0 + 0.1j])
    for read, x in ((lambda s, **kw: s.cauchy(z, **kw), None),
                    (lambda s, **kw: s.cauchy(4.0 + 1j, **kw), None),
                    (lambda s, **kw: s.r(np.array([0.1, 0.2]), **kw), None),
                    (lambda s, **kw: s.s(0.3, **kw), None)):
        v, se = read(s8, with_err=True)
        assert np.array_equal(np.asarray(v), np.asarray(read(s8)))
        assert np.all(np.asarray(se) > 0)
        assert np.mean(np.asarray(read(s32, with_err=True)[1])) < np.mean(np.asarray(se))
    with pytest.raises(ValueError):
        resona.of(A, k=30, probes=1).cauchy(4.0 + 1j, with_err=True)


def test_free_reads_with_err():
    N = 400
    rng = np.random.default_rng(0)
    A = np.diag(rng.standard_normal(N))
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    B = Q @ np.diag(rng.standard_normal(N)) @ Q.T
    Amv, Bmv = (lambda v: A @ v), (lambda v: B @ v)
    v0 = free.freeness_defect(Amv, Bmv, N)
    v1, se = free.freeness_defect(Amv, Bmv, N, with_err=True)
    assert v1 == v0 and se > 0
    c0 = free.cross_moment({"A": Amv, "B": Bmv}, "AB", N)
    c1, se2 = free.cross_moment({"A": Amv, "B": Bmv}, "AB", N, with_err=True)
    assert c1 == c0 and se2 > 0
    assert abs(c1 - np.trace(A @ B) / N) < 5 * se2
