"""
The BBP detection threshold for a rank-one signal in noise.

The question.  Given a large noisy symmetric matrix, is there a faint rank-one
signal θ·vvᵀ in it, or only noise?  PCA, covariance estimation and anomaly
detection all reduce to this question.

The answer is a sharp phase transition (Baik, Ben Arous and Péché).  The noise
alone has a semicircular spectrum on [-2, 2].  With the spike added, the top
eigenvalue behaves as follows:
      θ ≤ 1:  it stays at the bulk edge, λ_max ≈ 2, and the signal is invisible;
      θ > 1:  it separates to λ_max = θ + 1/θ, and its position gives θ.
Below θ_c = 1 the spike leaves no trace in the top eigenvalue (and, in the
large-N limit, no spectral method can detect it).

How resona reads it.  The operator is given only by its matvec
noise·x + θ·v·(vᵀx) and is never formed.  `resona.probe(...).extreme()` reads
the top eigenvalue matrix-free; extreme eigenvalues are what Lanczos resolves
first.

Run:  python3 examples/spike_detection.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import resona

rng = np.random.default_rng(7)
N = 2000
G = rng.standard_normal((N, N))
noise = (G + G.T) / np.sqrt(2 * N)                    # semicircle bulk, edge ±2
v = rng.standard_normal(N); v /= np.linalg.norm(v)    # the (unknown) signal direction


if __name__ == "__main__":
    print("=" * 70)
    print("Signal in noise: the BBP detection threshold")
    print("=" * 70)
    print("  rank-1 signal θ·vvᵀ on a noise bulk (edge 2).  θ_c=1, λ_out=θ+1/θ.")
    print("  The top eigenvalue is read matrix-free; the operator is never formed.\n")
    print(f"  {'θ (signal)':>11} {'λ_max (resona)':>16} {'BBP λ=θ+1/θ':>14} {'verdict':>16}")
    print("  " + "─" * 60)
    for theta in [0.4, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0]:
        mv = lambda x: noise @ x + theta * v * (v @ x)        # signal + noise, matvec only
        lam = resona.probe(mv, N, krylov_dim=120, probes=1).extreme()[1]
        pred = theta + 1.0 / theta if theta > 1.0 else 2.0
        verdict = "detected" if theta > 1.0 else "buried (noise)"
        print(f"  {theta:>11.1f} {lam:>16.4f} {pred:>14.4f} {verdict:>16}")
    print("\n" + "=" * 70)
    print("  Below θ_c=1 the top eigenvalue stays at the bulk edge (λ≈2).  Above")
    print("  θ_c it separates to θ+1/θ and is read directly from the top of the")
    print("  spectrum, matrix-free.")
    print("=" * 70)
