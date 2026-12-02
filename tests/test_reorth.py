"""of(reorth=False): the three-term recurrence, and the chunked harvest.

Ground truth is the exact Hutchinson value with the SAME probes — mean over
probes of N·zᵀf(A)z/‖z‖² — which every k-step SLQ estimates; the gap to it is
the Lanczos quadrature error alone (no probe noise).  Run with -s for the
numbers quoted in the CHANGELOG."""
import numpy as np
import pytest

import resona.spectral as S
from resona.spectral import Spectral, _lanczos_block, _gauss_rules


def _stiff(N=2000, seed=0):
    rng = np.random.default_rng(seed)
    return np.r_[1e4, np.sort(rng.uniform(0.1, 2.0, N - 1))]   # one giant eigenvalue + a bulk


def _hutchinson_truth(lam, f, probes, seed=0):
    """N·mean_p zᵀf(A)z/‖z‖² for of()'s own draws (diagonal A: exact)."""
    Z = np.random.default_rng(seed).standard_normal((probes, len(lam)))
    return len(lam) * np.mean((Z ** 2 * f(lam)).sum(1) / (Z ** 2).sum(1))


def test_no_reorth_matches_reorth_on_stiff_spectrum():
    lam = _stiff(); N = len(lam)
    mv = lambda X: (lam[:, None] * X) if X.ndim == 2 else lam * X
    s_r = Spectral.of(mv, N, k=80, probes=8)
    s_3 = Spectral.of(mv, N, k=80, probes=8, reorth=False)
    for name, f in (("sqrt", np.sqrt), ("log", np.log), ("exp(-x)", lambda x: np.exp(-x))):
        t = _hutchinson_truth(lam, f, 8)
        e_r, e_3 = abs(s_r.trace(f) - t) / abs(t), abs(s_3.trace(f) - t) / abs(t)
        print(f"\n  stiff N=2000 k=80 Tr {name}: reorth err {e_r:.1e}   three-term err {e_3:.1e}")
        assert e_3 < 1e-9 and e_r < 1e-9
    assert abs(s_3.weights.sum() - 1.0) < 1e-12                  # mass exact after merging
    # the ghosts exist in the bare rules — and are merged to one atom per probe
    V0 = np.random.default_rng(0).standard_normal((8, N)).T
    raw = _gauss_rules(_lanczos_block(lambda X: lam[:, None] * X, V0, 80, reorth=False))
    copies = [int(np.sum(np.abs(t - 1e4) < 1.0)) for t, _ in raw]
    merged = int(np.sum(np.abs(s_3.nodes - 1e4) < 1.0))
    print(f"  copies of 1e4 per probe: bare {copies} -> merged {merged} (= probes)")
    assert min(copies) >= 5 and merged == 8
    assert s_r.is_certifiable and not s_3.is_certifiable
    lo3, hi3 = s_3.extreme(); lo, hi = s_r.extreme()
    print(f"  extreme(): lambda_min {lam.min():.6f}  reorth {lo:.6f}  three-term {lo3:.6f};  "
          f"lambda_max err {abs(hi - 1e4):.1e} / {abs(hi3 - 1e4):.1e}")
    assert abs(hi3 - 1e4) < 1e-8 and lam.min() - 1e-12 <= lo3 < lam.min() + 1e-3   # inner, close


def test_no_reorth_complex_hermitian():
    rng = np.random.default_rng(3); N = 300
    H = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)); H = (H + H.conj().T) / 2
    a = Spectral.of(H, k=40, probes=6); b = Spectral.of(H, k=40, probes=6, reorth=False)
    for p in (1, 2, 4):
        assert np.isclose(a.moment(p), b.moment(p), rtol=1e-10)


def test_chunked_harvest_equals_unchunked(monkeypatch):
    rng = np.random.default_rng(1); N = 400
    A = rng.standard_normal((N, N)); A = (A + A.T) / (2 * np.sqrt(N))
    full = Spectral.of(A, k=30, probes=8)
    monkeypatch.setattr(S, "_WORKSPACE", 3 * 30 * N * 8)       # → chunks of 3, 3, 2
    chunked = Spectral.of(A, k=30, probes=8)
    assert chunked.is_certifiable and chunked.probe_sizes == full.probe_sizes
    assert np.allclose(chunked.nodes, full.nodes, atol=1e-12, rtol=0)
    assert np.allclose(chunked.weights, full.weights, atol=1e-14, rtol=0)
    for kw in ({"deflate": 2}, {"reorth": False}):             # chunks also under deflation / 3-term
        assert np.isclose(Spectral.of(A, k=30, probes=8, **kw).trace(np.exp),
                          Spectral.of(A, k=30, probes=8, **kw).trace(np.exp), rtol=1e-12)


@pytest.mark.parametrize("backend", ["cupy", "torch_cuda"])
def test_no_reorth_on_device_matches_numpy(backend):
    from test_gpu_dispatch import _backend
    b = _backend(backend)
    lam = _stiff(N=400)
    d = b.asarray(lam)
    s_h = Spectral.of(lambda X: (lam[:, None] * X) if X.ndim == 2 else lam * X, 400, k=60, probes=4, reorth=False)
    s_d = Spectral.of(lambda X: (d[:, None] * X) if len(X.shape) == 2 else d * X, 400, k=60, probes=4, reorth=False)
    for f in (np.sqrt, np.log):
        assert np.isclose(s_h.trace(f), s_d.trace(f), rtol=1e-9)
    assert abs(s_d.weights.sum() - 1.0) < 1e-12
