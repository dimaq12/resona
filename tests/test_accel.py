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
    import json
    import subprocess
    import sys
    import resona._core._backend as rb
    import resona.spectral as rs
    from resona import free
    assert rb._ACCEL is not None
    m = list(np.random.default_rng(1).standard_normal(14))
    c = free.free_cumulants(m)
    saved_rs, saved_rb = rs._ACCEL, rb._ACCEL
    rs._ACCEL = None
    rb._ACCEL = None
    try:
        ref = free.free_cumulants(m)
        back = free.moments_from_cumulants(ref)
    finally:
        rs._ACCEL = saved_rs
        rb._ACCEL = saved_rb
    assert np.allclose(c, ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(back, m, rtol=1e-9, atol=1e-9)
    # Independent process verification blocking resona._accel import completely.
    import os
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import json, sys; sys.modules['resona._accel'] = None; sys.modules['resona._core._accel'] = None; "
        "import resona._core._backend as rb; assert rb._ACCEL is None; "
        "from resona import free; "
        f"m = {json.dumps(m)}; "
        "c = free.free_cumulants(m); b = free.moments_from_cumulants(c); "
        "print(json.dumps([list(map(float, c)), list(map(float, b))]))"
    )
    env = {**os.environ, "PYTHONPATH": repo_root + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
    out = subprocess.check_output([sys.executable, "-c", code], cwd=repo_root, env=env, text=True)
    ref_sub, back_sub = json.loads(out)
    assert np.allclose(c, ref_sub, rtol=1e-12, atol=1e-12)
    assert np.allclose(back_sub, m, rtol=1e-9, atol=1e-9)


def test_hessenberg_logabsdet_c_matches_slogdet():
    from resona._krylov import hessenberg
    rng = np.random.default_rng(2); n = 60
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    H = np.ascontiguousarray(hessenberg(M)); Z = np.ascontiguousarray([0.0, 0.5 + 0.5j, -2.0 + 1j], complex)
    out = np.empty(3); _accel.hessenberg_logabsdet(H, Z, out)
    ref = [np.linalg.slogdet(M - z * np.eye(n))[1] for z in Z]
    assert np.allclose(out, ref, atol=1e-10)


def test_failed_buffer_acquisition_releases_earlier_buffers():
    """A bad second argument must not pin the first array (Py_buffer released on error)."""
    import sys
    a = np.zeros((2, 4)); before = sys.getrefcount(a)
    for _ in range(200):
        with pytest.raises(TypeError):
            _accel.golub_welsch(a, "not a buffer", np.zeros(2, np.int64), np.zeros((2, 4)), np.zeros((2, 4)))
    assert sys.getrefcount(a) == before
    th = np.zeros((1, 3)); w = np.zeros((1, 3))
    _accel.golub_welsch(np.zeros((1, 3)), np.zeros((1, 2)), np.array([0], np.int64), th, w)   # empty matrix: no-op
    out = np.ones(2); _accel.hessenberg_logabsdet(np.zeros((0, 0), complex), np.zeros(2, complex), out)
    assert np.all(out == 0)


def test_beta_ppf_c_matches_numpy_path():
    from resona.beta import _beta_ppf, _beta_ppf_np
    q = (np.arange(300) + 0.5) / 300
    for a, b in ((1e-3, 2.5), (0.5, 0.5), (2.5, 3.5), (100, 300)):
        assert np.abs(_beta_ppf(q, a, b) - _beta_ppf_np(q, a, b)).max() < 5e-13
