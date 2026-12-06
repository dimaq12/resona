"""
free_convolution_flow.py: composing spectra without a joint matvec, and the band merger.
==============================================================================
`s + t` re-probes the combined operator through (A+B)x = Ax + Bx.  When A and B
are in general position (asymptotically free), free probability composes the
two spectra directly, with no joint matvec:

      κ_n(A ⊞ B) = κ_n(A) + κ_n(B)        (free cumulants add)

so the moments of the sum follow from μ_A and μ_B alone (`free.boxplus` with
level='moments').  Adding free semicircular noise of variance σ² averages over
disorder; its density solves the Pastur subordination equation
g = G_A(z − σ²g) and needs no sampled realisations (`free.averaged_density`).
Taking the noise variance as a time t gives the complex Burgers equation
∂_tG + G∂_zG = 0.  Two spectral bands merge at a critical time t_c, which
`free.shock_time` estimates by scanning and `free.caustic_time` solves in closed
form for the given measure (here the probed one, so it is exact up to the SLQ read).

Run:  python3 examples/spectral_phenomena/free_convolution_flow.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import linalg
import resona
from resona import free

rng = np.random.default_rng(0)


if __name__ == "__main__":
    print("=" * 72)
    print("Free convolution and the Burgers band merger, without a joint matvec")
    print("=" * 72)

    # Part 1: moments of A⊞B from the two measures alone
    M = 600; d = rng.uniform(-1, 1, M); A = np.diag(d)
    Q, _ = linalg.qr(rng.standard_normal((M, M))); B = Q @ A @ Q.T          # free copy
    sA = resona.probe(lambda v: A @ v, M, krylov_dim=40, probes=8)
    sB = resona.probe(lambda v: B @ v, M, krylov_dim=40, probes=8)
    mpred = free.boxplus(sA, sB, order=4, level="moments")                 # no joint matvec
    mtrue = [np.trace(np.linalg.matrix_power(A + B, n)) / M for n in range(1, 5)]
    print("\n  [1] κ_n(A⊞B)=κ_n(A)+κ_n(B): moments of A⊞B from μ_A and μ_B only")
    print(f"      {'n':>3} {'predicted':>12} {'measured':>12}")
    for n in range(4):
        print(f"      {n+1:>3} {mpred[n]:>12.4f} {mtrue[n]:>12.4f}")
    print(f"      max|Δm| = {max(abs(p-t) for p,t in zip(mpred,mtrue)):.4f}")

    # Part 2: disorder-averaged DOS of A + σ·GOE in closed form, against Monte Carlo
    N = 600
    A2 = np.diag(np.concatenate([-np.ones(N // 2), np.ones(N // 2)]))        # atoms ±1
    s2 = resona.probe(lambda v: A2 @ v, N, krylov_dim=80, probes=8)
    sigma = 0.5; xs = np.linspace(-3, 3, 1500)
    rho = free.averaged_density(s2, sigma, xs, eta=2e-3)
    m2_closed = float(np.trapezoid(xs ** 2 * rho, xs))
    mc = np.concatenate([linalg.eigvalsh(A2 + sigma * ((W := rng.standard_normal((N, N)))
                         + W.T) / np.sqrt(2 * N)) for _ in range(4)])
    print("\n  [2] ⟨DOS⟩ of A+σ·GOE via Pastur subordination (no eig, no realisations)")
    print(f"      ∫ρ dx = {np.trapezoid(rho, xs):.3f}   m2: closed {m2_closed:.3f}"
          f"  Monte-Carlo {np.mean(mc**2):.3f}   (= m2(A)+σ² = {1+sigma**2:.3f})")

    # Part 3: the Burgers band merger at t_c
    tc = free.shock_time(s2)
    cz = free.caustic_time(s2)
    print("\n  [3] free heat flow μ_t = μ_0 ⊞ semicircle(t): the bands at ±1 merge")
    print(f"      band-merger time, scan estimate  free.shock_time   t_c ≈ {tc:.2f}")
    print(f"      band-merger time, caustic        free.caustic_time t_c = {cz.t_c:.6f}"
          "   (exact t_c = 1.0)")
    print("\n" + "=" * 72)
    print("  Free cumulants compose spectra without a joint matvec.  Free addition of a")
    print("  semicircle is disorder averaging in closed form (Pastur).  As a flow it is")
    print("  complex Burgers, and the band merger is where a spectral edge forms.")
    print("=" * 72)
