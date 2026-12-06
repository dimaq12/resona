"""
Spectral analysis of a 1D signal through its trajectory covariance.

resona works on operators, not on raw signals.  A signal becomes an operator
(a covariance, a trajectory or Hankel matrix, a graph, a Koopman operator),
which is what one builds anyway for denoising, PCA, source counting or
direction finding.  resona then reads the operator's spectrum, effective rank
and spectral functionals matrix-free.

Demo: a noisy three-tone signal is embedded in a trajectory (Hankel) matrix X,
and the covariance C = XXᵀ is applied as v ↦ X(Xᵀv), never formed.  The script
recovers the dominant components above the noise floor and then reads:
s.condition() (dynamic range); rmt.levels (the Beta-closure spectrum, compared
with dense eigh, with its limitation on spiked spectra stated);
solve.rayleigh_polish (λ₁ to machine precision, matrix-free); and
solve.lift_rank / solve.is_extractable, which check that the raw signal has a
small linear chart.  The same recipe applies to images (patch covariance, see
image_anomaly.py) and to antenna arrays (channel covariance, MUSIC-style
source counting).

Run:  python3 examples/signals.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import linalg
import resona
from resona import rmt, solve

rng = np.random.default_rng(0)


def main():
    L, W = 5000, 150
    t = np.arange(L)
    freqs, amps = [0.05, 0.12, 0.23], [3.0, 2.0, 1.5]              # 3 tones (sources)
    x = sum(a * np.cos(2 * np.pi * f * t + rng.uniform(0, 6))
            for f, a in zip(freqs, amps)) + 0.8 * rng.standard_normal(L)

    # trajectory (Hankel) embedding; covariance C = X Xᵀ (W×W), never formed
    K = L - W + 1
    X = np.lib.stride_tricks.sliding_window_view(x, W).T[:, :K]    # (W, K)
    matvec = lambda v: X @ (X.T @ v)                              # C·v, matrix-free

    s = resona.probe(matvec, W, krylov_dim=60, probes=12)    # trace and Φ₁ (averaged)
    s1 = resona.probe(matvec, W, krylov_dim=50, probes=1)    # one Lanczos run: top eigenvalues

    print("=" * 64)
    print("A signal: 3 tones + noise, read through the trajectory covariance")
    print("=" * 64)
    C = X @ X.T
    ev = np.sort(linalg.eigvalsh(C))[::-1]
    top_ritz = np.sort(s1.nodes)[::-1][:6]
    print(f"  {'#':>2} {'resona eigenvalue':>18} {'true':>14}")
    for i in range(6):
        print(f"  {i+1:>2} {top_ritz[i]:>18.1f} {ev[i]:>14.1f}")
    floor = float(np.median(ev))
    n_sig = int(np.sum(ev > 5 * floor))
    print(f"\n  noise floor (median eigenvalue) = {floor:.1f}")
    print(f"  components above the floor: {n_sig}  (3 tones give 6 modes)")
    print(f"  effective rank Φ₁ = {s.effective_rank():.1f}  (≪ W={W}: the signal is low-rank)")
    print(f"  top eigenvalue  resona = {top_ritz[0]:.1f}   true = {ev[0]:.1f}   "
          f"err = {abs(top_ritz[0]-ev[0])/ev[0]:.1%}")

    # further reads on the same operator, no extra dense work
    kappa = s.condition()                                  # dynamic range of C
    lam1 = solve.rayleigh_polish(matvec, float(top_ritz[0]), N=W)
    rel1 = abs(lam1 - ev[0]) / ev[0]
    lam_beta = rmt.levels(s, W)                            # Beta closure: W eigenvalues from 4 numbers
    edge_err = abs(lam_beta[-1] - ev[0]) / ev[0]
    print(f"\n  further reads on the same operator:")
    print(f"  condition κ = λ_max/λ_min = {kappa:.2e}   (s.condition(): dynamic range of C)")
    print(f"  λ₁ via solve.rayleigh_polish (matrix-free) = {lam1:.3f}")
    print(f"     vs dense eigh {ev[0]:.3f}   rel err = {rel1:.1e}  (machine precision)")
    print(f"  rmt.levels(s, {W}) Beta closure: top edge within {edge_err:.1%} of dense λ₁.")
    print(f"     This spectrum is spiked (6 outliers over a noise bulk), which a smooth")
    print(f"     closure cannot resolve; for spikes, read s.nodes (table above).")

    # is the raw signal low-rank extractable?
    lift_r = solve.lift_rank(x, k=W)
    extractable, ranks = solve.is_extractable(x)
    print(f"  solve.lift_rank(x, k={W}) = {lift_r:.1f}  (Hankel chart size ≈ 2 × 3 tones)")
    print(f"  solve.is_extractable(x) -> {extractable}  "
          f"(rank saturates across windows: {', '.join(f'{r:.1f}' for r in ranks)})")

    print("\n  C is W×W and never formed.  The same recipe reads image patch")
    print("  covariances (PCA, denoising), audio and radio trajectories (periods,")
    print("  sources) and array covariances (number of emitters), matrix-free.")
    print("=" * 64)


if __name__ == "__main__":
    main()
