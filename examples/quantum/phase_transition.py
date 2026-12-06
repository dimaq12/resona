"""
quantum/phase_transition.py
==============================================================================
Locating a quantum phase transition without diagonalization.

The problem.  As a parameter h of a Hamiltonian H(h) is varied, the ground
state changes qualitatively at a critical value h_c: a quantum phase
transition.  Scanning h with full diagonalization costs O(D^3) per grid point,
D = 2^n, which is infeasible beyond about a dozen qubits.

The idea.  Measure the response of the low-energy states to the knob
B = dH/dh through the resolvent susceptibility

      Phi_eta(E_0) = (eta/pi)^2 * Tr[ B R B R ],     R = ((H - E_0)^2 + eta^2)^(-1).

R is a smoothed projector onto states within about eta of the ground energy
E_0, and Phi_eta measures how strongly B couples them to their neighbours.  As
the gap closes near h_c, the ground state becomes more susceptible and Phi_eta
rises.

Everything is matrix-free:
  * E_0 from resona.probe(...).extreme() (stochastic Lanczos);
  * Phi_eta from defect.hard_points, which solves with the shifted operator by
    conjugate gradients and estimates the trace with Hutchinson probes.
At eta = 0.5 the shifted operator (H - E_0)^2 + eta^2 is well conditioned and CG
converges; for small eta it is not, and hard_points warns when CG does not
converge.  The cost is O(probes * iterations * D) per value of h.

Model.  TFIM  H(h) = -sum Z_i Z_{i+1} - h sum X_i,  knob B = dH/dh = -sum X_i.
In the thermodynamic limit the transition is at h_c = 1 (ordered for h < 1,
disordered for h > 1).  The gap minimum is not a good locator here: the ordered
phase has a nearly degenerate doublet, so a gap scan is misleading.

Finite-size caveat.  At n = 12 and eta = 0.5 the rise of Phi_eta is broad: its
steepest rise and its maximum fall on either side of h_c = 1, and the estimate
is good to about one or two grid steps, not better.

Run:  python3 examples/quantum/phase_transition.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import sparse as sp
import resona

rng = np.random.default_rng(7)


def build_tfim_parts(n):
    """Return D, the diagonal of -sum ZZ, and the -sum X flip operator (the knob B)."""
    D = 1 << n
    states = np.arange(D, dtype=np.int64)
    diag = np.zeros(D)
    for i in range(n):
        j = (i + 1) % n
        diag -= (1 - 2 * ((states >> i) & 1)) * (1 - 2 * ((states >> j) & 1))
    rows = np.tile(states, n)            # bit-major, to align with cols below
    cols = np.concatenate([states ^ (1 << i) for i in range(n)])
    Hx = sp.coo_matrix((-np.ones(D * n), (rows, cols)), shape=(D, D)).tocsr()
    return D, diag, Hx


def susceptibility(matH, matB, N, E0, eta, n_probe=16):
    """Phi_eta(E_0) = (eta/pi)^2 Tr[B R B R], R = ((H - E_0)^2 + eta^2)^(-1).

    Computed by resona.defect.hard_points (Hutchinson trace, CG solves, matvecs
    only) at the single point E = E_0(h).
    """
    _, profile = resona.defect.hard_points(lambda k: matH, [0.0], matB, N=N, E=E0,
                                           eta=eta, probes=n_probe)
    return float(profile[0])


if __name__ == "__main__":
    n = 12
    print("=" * 74)
    print(f"Quantum phase transition located matrix-free: TFIM n={n} (D={1<<n})")
    print("=" * 74)
    print("  A grid of dense eigh calls would cost O(D^3) per point.  We use only the")
    print("  ground energy E_0 (resona.probe) and Phi_eta (CG solves + Hutchinson trace).\n")
    D, diag, Hx = build_tfim_parts(n)
    matB = lambda v: Hx @ v
    hs = np.linspace(0.5, 1.5, 11)
    chis = []
    for h in hs:
        H = (sp.diags(diag) + h * Hx).tocsr()
        matH = lambda v, H=H: H @ v
        E0 = resona.probe(matH, D, krylov_dim=120, probes=4).extreme()[0]  # ground energy, no eig
        chis.append(susceptibility(matH, matB, D, E0, eta=0.5, n_probe=16))
    chis = np.array(chis)
    # Phi_eta rises across the transition and stays large in the disordered phase,
    # so we take the steepest rise between grid points as the estimate of h_c.
    rise = np.diff(chis)
    j = int(np.argmax(rise))
    h_star = 0.5 * (hs[j] + hs[j + 1])

    print(f"  {'h':>6} {'Phi_eta':>16}")
    print("  " + "-" * 30)
    for h, c in zip(hs, chis):
        bar = "#" * int(38 * c / max(chis.max(), 1e-30))
        print(f"  {h:>6.2f} {c:>16.3e} {bar}")
    ok = abs(h_star - 1.0) <= 1.5 * (hs[1] - hs[0]) + 1e-9
    print(f"\n  steepest rise of Phi_eta at h = {h_star:.2f}, maximum at h = {hs[int(np.argmax(chis))]:.2f}"
          f"   (h_c = 1.0 in the thermodynamic limit)")
    print(f"  within 1.5 grid steps of h_c: {'yes' if ok else 'no'}")
    print("  Phi_eta stays large for h > h_c: the paramagnet remains susceptible, so the")
    print("  transition shows up as the onset of the rise rather than a symmetric peak.")
    print("\n" + "=" * 74)
    print("  As the gap closes near h_c, the ground state becomes susceptible to the knob")
    print("  and Phi_eta rises.  Only H.v products are used (CG solves, Hutchinson trace,")
    print("  Lanczos ground energy), so each point costs O(D).  At n=12 and eta=0.5 the")
    print("  finite-size broadening limits the estimate to about one or two grid steps.")
    print("=" * 74)
