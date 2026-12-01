"""Optional C99 kernels (resona._accel) agree with the pure-numpy fallbacks."""
import numpy as np
import pytest

_accel = pytest.importorskip("resona._accel")


def test_golub_welsch_matches_dense_eigh():
    rng = np.random.default_rng(0)
    for k in (1, 2, 8, 64, 200):
        p = 5; al = rng.standard_normal((p, k)); be = np.abs(rng.standard_normal((p, max(k - 1, 1)))) + 0.1
        lens = np.array([k, max(k - 1, 1), k, max(k // 2, 1), k], np.int64)
        th = np.empty((p, k)); w = np.empty((p, k))
        _accel.golub_welsch(al, be, lens, th, w)
        for r in range(p):
            n = lens[r]; T = np.diag(al[r, :n]) + np.diag(be[r, :n - 1], 1) + np.diag(be[r, :n - 1], -1)
            t0, S = np.linalg.eigh(T)
            assert np.abs(th[r, :n] - t0).max() < 1e-12 and np.abs(w[r, :n] - S[0] ** 2).max() < 1e-12


def test_free_cumulants_c_matches_numpy_recursion():
    import resona.spectral as rs
    from resona import free
    m = list(np.random.default_rng(1).standard_normal(14))
    c = free.free_cumulants(m)
    saved, rs._ACCEL = rs._ACCEL, None
    try:
        import importlib; f2 = importlib.reload(free)
        ref = f2.free_cumulants(m); back = f2.moments_from_cumulants(ref)
    finally:
        rs._ACCEL = saved; importlib.reload(free)
    assert np.allclose(c, ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(back, m, rtol=1e-9, atol=1e-9)


def test_hessenberg_logabsdet_c_matches_slogdet():
    from resona._krylov import hessenberg
    rng = np.random.default_rng(2); n = 60
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    H = np.ascontiguousarray(hessenberg(M)); Z = np.ascontiguousarray([0.0, 0.5 + 0.5j, -2.0 + 1j], complex)
    out = np.empty(3); _accel.hessenberg_logabsdet(H, Z, out)
    ref = [np.linalg.slogdet(M - z * np.eye(n))[1] for z in Z]
    assert np.allclose(out, ref, atol=1e-10)
