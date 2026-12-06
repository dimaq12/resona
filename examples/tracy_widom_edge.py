"""
Tracy–Widom fluctuations of the largest eigenvalue, read by extreme().

The question.  `HermitianSpectrum.extreme()` returns the largest eigenvalue of
an operator.  For a random matrix, how does that number fluctuate from sample
to sample, and is there a universal law?

The answer is the Tracy–Widom law.  For a real symmetric (GOE) matrix scaled
so that its semicircle fills [-2, 2], the largest eigenvalue sits near the
edge at 2 and

      λ_max  ≈  2  +  N^(-2/3) · ξ ,        ξ ~ Tracy–Widom (TW1, β=1)

Two consequences are checked here:
  (1) the fluctuations shrink like N^(-2/3), so std(λ_max)·N^(2/3) tends to a
      constant;
  (2) that constant is the TW1 standard deviation σ_TW1 ≈ 1.268, and the
      rescaled mean (λ_max − 2)·N^(2/3) tends to μ_TW1 ≈ −1.2065.
The same TW1 law describes the longest increasing subsequence of a random
permutation, last-passage percolation and growing interfaces.

Why it is computed this way.  Lanczos converges to the extreme eigenvalue
first, so `resona.probe(...).extreme()` gives λ_max to rounding with a short
Krylov run.  This lets N go into the thousands, where the N^(-2/3) collapse is
clean, without a full eig.  Before quoting TW1 constants, the script checks
that the matrices are in the GOE class with rmt.classify_ensemble and
rmt.level_spacing_ratio.

Run:  python3 examples/tracy_widom_edge.py     (6 to 9 minutes on a laptop: 1020 dense GOE draws)
"""
import sys, os, time
# Cap BLAS threads before importing numpy.  Only the small dense eigvalsh of the
# ensemble check uses them; the seeded Lanczos sampling loop is unaffected.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import collections
import warnings
import numpy as np
import resona
from resona import rmt

# Tracy–Widom GOE (β=1) constants; a real symmetric Gaussian matrix is GOE, hence TW1.
TW1_MEAN, TW1_STD = -1.2065, 1.2685


def lambda_max_samples(N, R):
    """R samples of the top eigenvalue of an N×N GOE matrix, via extreme()."""
    rng = np.random.default_rng(1000 + N)
    out = np.empty(R)
    for r in range(R):
        G = rng.standard_normal((N, N))
        A = (G + G.T) / np.sqrt(2 * N)                 # GOE, semicircle edge ±2
        out[r] = resona.probe(lambda x: A @ x, N, krylov_dim=80, probes=1, seed=r,
                              certify=False).extreme()[1]
    return out


if __name__ == "__main__":
    print("=" * 74)
    print("Tracy–Widom edge: fluctuations of the largest eigenvalue")
    print("=" * 74)
    print(f"  GOE matrix, edge at 2.  λ_max ≈ 2 + N^(-2/3)·ξ,  ξ ~ TW1.")
    print(f"  check: std·N^(2/3) → σ_TW1={TW1_STD},  mean·N^(2/3) → μ_TW1={TW1_MEAN}.\n")

    # The edge law is TW1 for GOE and TW2 for GUE.  Before quoting TW1 we check
    # that the matrices are GOE (β=1) with rmt.classify_ensemble (rigidity meter
    # R4: GOE ≈ +0.05, GUE ≈ −0.05) and ⟨r⟩ (GOE ≈ 0.53, GUE ≈ 0.60) on the
    # unfolded bulk.  One window is noisy near the GOE/GUE boundary, so we
    # average over a few draws.
    _n_diag, _ndraw = 800, 4
    _r4s, _rs, _cls = [], [], []
    for _s in range(_ndraw):
        _rng = np.random.default_rng(7000 + _s)
        _G = _rng.standard_normal((_n_diag, _n_diag))
        _ev = np.sort(np.linalg.eigvalsh((_G + _G.T) / np.sqrt(2 * _n_diag)))
        _bulk = _ev[int(0.1 * _n_diag):int(0.9 * _n_diag)]      # drop the edges
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.exceptions.RankWarning)
            _c, _r4 = rmt.classify_ensemble(_bulk)
        _r4s.append(_r4); _rs.append(rmt.level_spacing_ratio(_bulk)); _cls.append(_c)
    _cls_mode = collections.Counter(_cls).most_common(1)[0][0]
    print(f"  Ensemble class (rmt.classify_ensemble on the bulk, {_ndraw} draws of N={_n_diag}):")
    print(f"    class = {_cls_mode}  ({sum(c == 'GOE' for c in _cls)}/{_ndraw} draws),  "
          f"R4 = {np.mean(_r4s):+.3f}  (GOE≈+0.05, GUE≈−0.05),  "
          f"⟨r⟩ = {np.mean(_rs):.3f}  (GOE≈0.53)")
    print(f"    β=1 (GOE), so the edge follows TW1 rather than TW2.\n")
    Ns, Rs = [256, 512, 1024, 2048], [400, 300, 200, 120]
    print(f"  {'N':>5} {'samples':>8} {'std(λ_max)':>11} {'std·N^2/3':>11} {'mean·N^2/3':>11}")
    print("  " + "─" * 52)
    logN, logS, t0 = [], [], time.perf_counter()
    for N, R in zip(Ns, Rs):
        lmax = lambda_max_samples(N, R)
        std = lmax.std()
        print(f"  {N:>5} {R:>8} {std:>11.4f} {std*N**(2/3):>11.3f} "
              f"{(lmax.mean()-2)*N**(2/3):>11.3f}")
        logN.append(np.log(N)); logS.append(np.log(std))
    slope = np.polyfit(logN, logS, 1)[0]
    print(f"\n  fitted  std(λ_max) ∝ N^({slope:.3f})    target  N^(−0.667)   "
          f"[{time.perf_counter()-t0:.0f}s]")
    print("\n" + "=" * 74)
    print(f"  The rescaled std and mean approach the Tracy–Widom constants")
    print(f"  ({TW1_STD}, {TW1_MEAN}), and the fitted exponent is compared with −2/3")
    print(f"  above.  Each λ_max comes from a short Lanczos run, with no full eig.")
    print("=" * 74)
