"""cost.mp_spikes: the signal rank of X = S + σZ from the Marchenko–Pastur bulk.

Ground truth: the exact MP median against large Wisharts, planted ranks (incl.
giant outliers and near-edge spikes), pure noise, and the Gavish–Donoho
denoiser it feeds (Frobenius error to the planted S).  Run with -s to see the
numbers quoted in the CHANGELOG."""
import numpy as np
import pytest

from resona import cost
from resona.cost import _mp_median


def _planted(m, n, scales, sigma=1.0, seed=0):
    """S of rank len(scales), singular values `scales` × the BBP threshold σ√D·β^¼."""
    rng = np.random.default_rng(seed)
    d, D = min(m, n), max(m, n)
    r = len(scales)
    U = np.linalg.qr(rng.standard_normal((m, r)))[0] if r else np.zeros((m, 0))
    V = np.linalg.qr(rng.standard_normal((n, r)))[0] if r else np.zeros((n, 0))
    S = (U * (sigma * np.sqrt(D) * (d / D) ** 0.25 * np.asarray(scales))) @ V.T
    return S, S + sigma * rng.standard_normal((m, n))


def _plain_gd_count(X):
    """5.0-style read for comparison: σ̂² = median/μ_β, count above (1+√β)²σ̂²."""
    m, n = X.shape; d, D = min(m, n), max(m, n); beta = d / D
    lam = np.linalg.eigvalsh(X.T @ X if n <= m else X @ X.T) / D
    return int(np.sum(lam > np.median(lam) / _mp_median(beta) * (1 + np.sqrt(beta)) ** 2))


@pytest.mark.parametrize("beta", [0.1, 0.375, 0.7, 1.0])
def test_mp_median_matches_wishart(beta):
    rng = np.random.default_rng(0)
    n = 4000; m = int(beta * n)
    emp = np.mean([np.median(np.linalg.eigvalsh((Z := rng.standard_normal((n, m))).T @ Z / n))
                   for _ in range(3)])
    print(f"\n  MP median beta={beta}: exact {_mp_median(beta):.6f}  Wishart(4000) {emp:.6f}")
    assert abs(_mp_median(beta) - emp) < 2e-3                 # Wishart sampling scatter ~1e-3
    from resona.cost import _mp_cdf                              # the quadrature itself: unit mass
    assert abs(_mp_cdf((1 + np.sqrt(beta)) ** 2 * (1 - 1e-13), beta) - 1.0) < 1e-10


@pytest.mark.parametrize("m,n,scales,truth", [
    (1500, 1000, np.linspace(1.6, 4, 120), 120),
    (1000, 1500, np.linspace(1.6, 4, 120), 120),                       # wide: same read
    (3200, 2400, np.r_[np.full(3, 1e4), np.full(177, 1.6)], 180),      # 3 giant + 177 near-edge
    (400, 150, np.linspace(2, 3, 10), 10),
    (2000, 2000, np.zeros(0), 0),                                      # pure noise
])
def test_mp_spikes_counts_planted_rank(m, n, scales, truth):
    reads = [cost.mp_spikes(_planted(m, n, scales, seed=s)[1]) for s in range(3)]
    plain = [_plain_gd_count(_planted(m, n, scales, seed=s)[1]) for s in range(3)]
    sk = cost.mp_rank(_planted(m, n, scales)[1])[0]
    print(f"\n  {m}x{n} planted {truth}: mp_spikes {[r.spikes for r in reads]}  "
          f"plain GD median {plain}  mp_rank sketch {sk:.0f}  sigma2 {[round(r.sigma2, 3) for r in reads]}")
    assert all(abs(r.spikes - truth) <= 1 for r in reads)
    assert all(abs(r.sigma2 - 1.0) < 0.03 for r in reads)


def test_mp_spikes_transpose_and_scale_invariant():
    _, X = _planted(600, 300, np.linspace(2, 3, 12), seed=4)
    a, b, c = cost.mp_spikes(X), cost.mp_spikes(X.T), cost.mp_spikes(7.0 * X)
    assert a.spikes == b.spikes == c.spikes and a.gd_rank == b.gd_rank == c.gd_rank
    assert np.isclose(c.sigma2, 49 * a.sigma2, rtol=1e-12)


def test_gd_rank_truncation_denoises():
    """Truncating the SVD at gd_rank is the GD hard-threshold denoiser."""
    S, X = _planted(400, 150, np.linspace(2, 3, 10), seed=1)
    r = cost.mp_spikes(X).gd_rank
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Xr = (U[:, :r] * s[:r]) @ Vt[:r]
    e_raw, e_gd = (np.linalg.norm(Y - S) / np.linalg.norm(S) for Y in (X, Xr))
    print(f"\n  400x150 rank 10: |X-S|/|S| {e_raw:.3f} -> truncated at gd_rank={r}: {e_gd:.3f}")
    assert e_gd < 0.5 * e_raw


def test_mp_spikes_center_removes_mean_spike():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((800, 300)) + 5.0                       # a mean: one rank-1 spike
    assert cost.mp_spikes(X).spikes == 1 and cost.mp_spikes(X, center=True).spikes == 0


@pytest.mark.parametrize("backend", ["cupy", "torch_cuda"])
def test_mp_spikes_on_device_matches_numpy(backend):
    from test_gpu_dispatch import _backend
    b = _backend(backend)
    _, X = _planted(1500, 1000, np.linspace(1.6, 4, 120), seed=0)
    h, d = cost.mp_spikes(X, center=True), cost.mp_spikes(b.asarray(X), center=True)
    assert (h.spikes, h.gd_rank) == (d.spikes, d.gd_rank) and np.isclose(h.sigma2, d.sigma2, rtol=1e-10)
