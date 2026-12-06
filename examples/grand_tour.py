"""
A chained tour: probe, compose, flow, perturb, extrapolate, classify.

Each step feeds the next and the results are checked against each other and
against dense references.  The steps use several subsystems:

  Part 1  operator.probe reads the spectra of A and of a randomly rotated copy
          B; free.freeness_defect checks that A and B are free; free.boxplus
          predicts the moments of A + B from the two spectra alone; and
          rmt.beta_levels turns those moments into a full set of eigenvalues.
  Part 2  the R-transform linearises free addition (R_{A⊞B} = R_A + R_B);
          free.shock_time and free.caustic_time find the merger time of two
          bands under the free heat flow; free.averaged_density gives the Pastur density of A + σ·GOE.
  Part 3  dynamics.response_kernel_from_eigenbasis builds W = ∂λ/∂k and
          dynamics.design_perturbation inverts it; defect.richardson_limit
          extrapolates a 1/n sequence; solve.is_extractable separates a
          periodic signal from aˣ mod N.

Run:  python3 examples/grand_tour.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import linalg
import resona
from resona import free, rmt, dynamics, defect, solve

rng = np.random.default_rng(0)


def banner(s): print("\n" + "═" * 74 + f"\n{s}\n" + "═" * 74)


if __name__ == "__main__":
    banner("Part 1: the spectrum of A + B without forming A + B")
    M = 900
    A = np.diag(rng.uniform(-1.5, 1.5, M))                              # structured spectrum
    Q, _ = linalg.qr(rng.standard_normal((M, M))); B = Q @ A @ Q.T       # a free copy
    sA = resona.probe(lambda v: A @ v, M, krylov_dim=40, probes=16)
    sB = resona.probe(lambda v: B @ v, M, krylov_dim=40, probes=16)
    print(f"  probe:    support(A) = [{sA.extreme()[0]:+.2f}, {sA.extreme()[1]:+.2f}]"
          f"   (uniform spectrum)")
    fd = free.freeness_defect(lambda v: A @ v, lambda v: B @ v, M, probes=20)
    print(f"  free:     freeness defect = {fd:.4f}  (near 0: A and B are free, so ⊞ applies)")
    m_pred = free.boxplus(sA, sB, order=2)                               # moments, no joint matvec
    m_true = [np.trace(np.linalg.matrix_power(A + B, n)) / M for n in range(1, 3)]
    print(f"  boxplus:  moments m₁,m₂ of A⊞B from μ_A and μ_B alone, max|Δm| = "
          f"{max(abs(p-t) for p,t in zip(m_pred, m_true)):.4f}")
    s = np.sqrt(m_pred[1] - m_pred[0] ** 2)                              # free σ
    lev = rmt.beta_levels(m_pred[0] - 2 * s, m_pred[0] + 2 * s,
                          m_pred[0], m_pred[1], M)                       # read as a spectrum
    mae = np.mean(np.abs(np.sort(lev) - np.sort(linalg.eigvalsh(A + B)))) / (4 * s)
    print(f"  beta:     reconstructed spectrum of A⊞B vs eig(A+B): MAE = {mae*100:.1f}%")

    banner("Part 2: free addition as a flow, with a shock")
    wg = np.linspace(0.05, 0.4, 6)
    RA = free.r_transform(sA, wg); RB = free.r_transform(sB, wg)
    sAB = resona.probe(lambda v: (A + B) @ v, M, krylov_dim=40, probes=8)
    RAB = free.r_transform(sAB, wg)
    print(f"  R-transform: R_(A⊞B) = R_A + R_B,  rel.err = "
          f"{np.max(np.abs(RAB-(RA+RB)))/np.max(np.abs(RAB)):.4f}")
    N = 600
    A2 = np.diag(np.concatenate([-np.ones(N // 2), np.ones(N // 2)]))    # two bands ±1
    s2 = resona.probe(lambda v: A2 @ v, N, krylov_dim=80, probes=6)
    tc = free.shock_time(s2)
    print(f"  flow:     bands ±1 under μ_t = μ_0 ⊞ sc(t) merge at t_c ≈ {tc:.2f}  (exact 1.0)")
    tcc = free.caustic_time(s2).t_c
    print(f"            (free.shock_time is a grid read: centre density at 2% of the peak.)")
    print(f"            free.caustic_time solves Biane's gap-closing condition: t_c = {tcc:.6f}")
    xs = np.linspace(-3, 3, 1500)
    m2 = np.trapezoid(xs ** 2 * free.averaged_density(s2, 0.5, xs, 2e-3), xs)
    print(f"  Pastur:   mean DOS of A + σ·GOE (σ = 0.5) in closed form, m₂ = {m2:.3f}"
          f"  (expected m₂(A) + σ² = 1.25)")
    print("            The band merger is where the density develops an edge singularity.")

    banner("Part 3: eigenvalue response, extrapolation, extractability")
    n = 140; H = rng.standard_normal((n, n)); A0 = (H + H.T) / 2
    Bs = [np.diag((np.arange(n) == i).astype(float)) for i in range(0, n, 20)]
    _, V = linalg.eigh(A0)
    W = dynamics.response_kernel_from_eigenbasis(V[:, :len(Bs)], Bs)     # ∂λ/∂k
    dk = dynamics.design_perturbation(W, np.full(len(Bs), 0.05))         # inverse design
    print(f"  response: W = ∂λ/∂k built; design_perturbation solves W·dk = target to "
          f"{np.max(np.abs(W@dk-np.full(len(Bs),0.05))):.1e}")
    lim = defect.richardson_limit([np.pi + 1.3/k + 0.7/k**2 for k in (25, 50, 100, 200)],
                                  (25, 50, 100, 200))
    print(f"  defect:   Richardson tableau on a 1/n sequence recovers π to {abs(lim-np.pi):.1e}")
    x = np.arange(300)
    ep, _ = solve.is_extractable(np.sin(2 * np.pi * x / 7))
    eg, _ = solve.is_extractable(np.array([pow(3, int(i), 100003*100019) for i in x], float))
    print(f"  cost:     periodic signal: {'extractable' if ep else 'not extractable'};"
          f"  aˣ mod N: {'extractable' if eg else 'not extractable'}")

    banner("Summary")
    print("  The moments of a probed spectrum compose under free addition, which is")
    print("  valid when the parts are free (the freeness defect is near 0).  The")
    print("  resolvent side (response kernel, subordination, free heat flow) resolves")
    print("  individual eigenvalues and edges.  The R-transform makes free addition")
    print("  linear, and the band merger of Part 2 is the point where the density")
    print("  develops an edge singularity.")
    print("═" * 74)
