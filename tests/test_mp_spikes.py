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


def _mp_median_bisect(beta):
    """Reference: the bisection with a fresh 64-point Gauss–Legendre rule per CDF call."""
    def cdf(x):
        lo, hi = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
        if x <= lo:
            return 0.0
        if x >= hi:
            return 1.0
        th1 = np.arccos(1.0 - 2.0 * (x - lo) / (hi - lo))
        g, w = np.polynomial.legendre.leggauss(64)
        th = 0.5 * th1 * (g + 1.0)
        t = lo + 0.5 * (hi - lo) * (1.0 - np.cos(th))
        h = 0.5 * (hi - lo)
        return float(0.5 * th1 * np.sum(w * (h * np.sin(th)) ** 2 / (2 * np.pi * beta * t)))
    a, b = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    for _ in range(60):
        c = 0.5 * (a + b)
        a, b = (c, b) if cdf(c) < 0.5 else (a, c)
    return 0.5 * (a + b)


def test_mp_median_memoised_is_bit_identical():
    betas = np.r_[np.linspace(1e-3, 1.0, 97), [(64 - r) / (128 - r) for r in range(8)]]
    for beta in betas:
        ref = _mp_median_bisect(float(beta))
        assert _mp_median(float(beta)) == ref
        assert _mp_median(np.float32(beta)) == _mp_median_bisect(float(np.float32(beta)))
        assert _mp_median(np.float64(beta)) == ref


_TIMING_SCRIPT = """
import time, numpy as np
from resona import cost
rng = np.random.default_rng(5)
Xs = [rng.standard_normal((64, 64)) for _ in range(200)]
cost.mp_spikes(Xs[0])
best = np.inf
for _ in range(3):
    t0 = time.perf_counter()
    for X in Xs:
        cost.mp_spikes(X)
    best = min(best, time.perf_counter() - t0)
print(best)
"""


def test_mp_spikes_repeated_small_calls_are_fast():
    """200 calls on 64×64 (memoised MP median, module-level quadrature rule).
    Timed in a child process with single-threaded BLAS, best of 3: a 64×64
    eigvalsh on an oversubscribed multi-threaded BLAS measures the scheduler,
    not this code."""
    import os
    import subprocess
    import sys
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, "-c", _TIMING_SCRIPT], env=env, cwd=root,
                         capture_output=True, text=True, check=True)
    elapsed = float(out.stdout.strip().splitlines()[-1])
    print(f"\n  200 x mp_spikes(64x64): {elapsed:.3f} s")
    assert elapsed < 0.15                                      # ~0.03 s memoised, ~17 s before


def test_mp_spikes_memoised_equals_uncached(monkeypatch):
    rng = np.random.default_rng(6)
    Xs = [rng.standard_normal((64, 64 - k)) for k in range(0, 40, 4)]
    cached = [cost.mp_spikes(X) for X in Xs]
    monkeypatch.setattr(cost, "_mp_median_cached", cost._mp_median_cached.__wrapped__)
    for X, a in zip(Xs, cached):
        b = cost.mp_spikes(X)
        assert (a.spikes, a.gd_rank) == (b.spikes, b.gd_rank)
        assert np.allclose([a.edge, a.sigma2], [b.edge, b.sigma2], rtol=0, atol=1e-15)


def _exact_low_rank(m, n, r, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((m, r)) @ rng.standard_normal((r, n))).astype(dtype)


@pytest.mark.parametrize("m,n,r", [(96, 48, 4), (48, 96, 4), (96, 48, 40), (200, 200, 7), (64, 64, 1)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_mp_spikes_noiseless_low_rank_reads_exact_rank(m, n, r, dtype):
    """Round-off eigenvalues ±1e-16 of an exact rank-r Gram used to read σ̂² < 0
    and min(m, n) phantom spikes."""
    res = cost.mp_spikes(_exact_low_rank(m, n, r, dtype=dtype))
    assert res.sigma2 == 0.0 and res.spikes == res.gd_rank == r
    assert res.edge > 0.0 and isinstance(res.edge, float) and isinstance(res.sigma2, float)


def test_mp_spikes_zero_matrix():
    assert tuple(cost.mp_spikes(np.zeros((30, 20)))) == (0, 0, 0.0, 0.0)
    assert tuple(cost.mp_spikes(np.zeros((1, 7)))) == (0, 0, 0.0, 0.0)


@pytest.mark.parametrize("shape", [(1, 50), (50, 1), (1, 1), (2, 300)])
def test_mp_spikes_degenerate_shapes(shape):
    rng = np.random.default_rng(7)
    res = cost.mp_spikes(rng.standard_normal(shape))
    assert 0 <= res.spikes <= min(shape) and 0 <= res.gd_rank <= min(shape)
    assert np.isfinite(res.edge) and res.sigma2 > 0
    ones = cost.mp_spikes(np.ones(shape))                          # noiseless rank 1
    assert ones.sigma2 >= 0.0 and np.isfinite(ones.edge)


@pytest.mark.parametrize("bad", [np.zeros((0, 5)), np.zeros((5, 0)), np.zeros(5), np.zeros((2, 3, 4)),
                                 np.array([[1.0, np.nan], [0.0, 1.0]]),
                                 np.array([[1.0, np.inf], [0.0, 1.0], [2.0, 2.0]])])
def test_mp_spikes_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        cost.mp_spikes(bad)


@pytest.mark.parametrize("beta", [0.0, -0.5, 1.5, float("nan")])
def test_mp_median_rejects_invalid_ratio(beta):
    with pytest.raises(ValueError):
        _mp_median(beta)


def test_mp_spikes_float32_giant_outlier_keeps_the_bulk():
    """A float32 Gram squares the condition number: with 1e4×BBP outliers the
    bulk drowned in round-off and the read was (3 spikes, σ̂² = 0).  Single
    precision reads singular values instead and matches double precision."""
    _, X = _planted(1600, 1200, np.r_[np.full(3, 1e4), np.full(87, 1.6)], seed=0)
    r64, r32 = cost.mp_spikes(X), cost.mp_spikes(X.astype(np.float32))
    print(f"\n  1600x1200 3 giant + 87 near-edge: float64 {tuple(r64)}  float32 {tuple(r32)}")
    assert abs(r32.spikes - 90) <= 1 and abs(r32.sigma2 - 1.0) < 0.03
    assert (r32.spikes, r32.gd_rank) == (r64.spikes, r64.gd_rank)
    assert np.isclose(r32.sigma2, r64.sigma2, rtol=1e-4)


def test_mp_spikes_noiseless_floor_is_not_inflated_by_dimension():
    """The round-off floor is relative to λ_max only: a rank-5 matrix whose
    smallest mode is 1e-6 of the largest still reads rank 5 in float64."""
    rng = np.random.default_rng(12)
    U = np.linalg.qr(rng.standard_normal((3000, 5)))[0]
    V = np.linalg.qr(rng.standard_normal((1000, 5)))[0]
    A = (U * np.array([1.0, 1e-1, 1e-2, 1e-4, 1e-6])) @ V.T
    res = cost.mp_spikes(A)
    assert res.sigma2 == 0.0 and res.spikes == res.gd_rank == 5
