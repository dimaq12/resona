"""
nonnormal_convergence.py: GMRES follows the pseudospectrum, not the spectrum.

Two upper-triangular operators share the spectrum λ ∈ [1, 2] (same diagonal).
An eigenvalue argument (κ = λmax/λmin = 2) predicts the same fast GMRES
convergence for both.  In practice

    normal      converges in about 14 iterations,
    non-normal  needs thousands,

because convergence is governed by the ε-pseudospectrum
Λ_ε = {z : σ_min(A − zI) < ε}.  For the non-normal operator Λ_ε grows from the
segment [1, 2] into a region that contains the origin: the operator is
numerically singular although every eigenvalue is ≥ 1.
`defect.pseudospectral_radius` measures this before any iteration is spent,
and `defect.normality_defect` gives the global non-normality ‖[A, A*]‖²_F.

Run:  python3 examples/spectral_phenomena/nonnormal_convergence.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
from scipy.sparse.linalg import gmres
from resona.defect import pseudospectral_radius, smallest_singular_value, normality_defect

N = 200
lam = np.linspace(1.0, 2.0, N)                       # the shared spectrum
A_normal = np.diag(lam)
A_nonnorm = np.diag(lam) + np.diag(np.full(N - 1, 1.5), 1)   # same eigenvalues
b = np.ones(N) / np.sqrt(N)


def run_gmres(A, maxiter=500):
    its = [0]
    x, _ = gmres(A, b, rtol=1e-10, restart=None, maxiter=maxiter,
                 callback=lambda r: its.__setitem__(0, its[0] + 1),
                 callback_type='pr_norm')
    return its[0], float(np.linalg.norm(A @ x - b))


if __name__ == "__main__":
    print("=" * 72)
    print("GMRES follows the pseudospectrum, not the spectrum")
    print("=" * 72)
    print(f"\n  Two triangular operators, N={N}, the same spectrum λ ∈ [1, 2]")
    print(f"  (so the eigenvalue bound κ = λmax/λmin = 2 predicts fast convergence for both).\n")

    print(f"  {'operator':>12} {'eig range':>12} {'‖[A,A*]‖²':>11} {'σ_min(A)':>10} {'GMRES iters':>12} {'residual':>10}")
    for name, A in [("normal", A_normal), ("non-normal", A_nonnorm)]:
        it, res = run_gmres(A)
        sm = smallest_singular_value(A, 0.0)
        nn, _ = normality_defect(A)                   # global departure from normality
        evr = f"[{lam[0]:.0f}, {lam[-1]:.0f}]"
        itxt = str(it) if res < 1e-8 else f"{it} (stalled)"
        print(f"  {name:>12} {evr:>12} {nn:>11.2e} {sm:>10.1e} {itxt:>12} {res:>10.1e}")
    print("  ‖[A,A*]‖²_F (defect.normality_defect) is 0 exactly for a normal operator: a cheap")
    print("  global flag that eigenvalues may mislead, before any local σ_min or pseudospectrum read.")

    eps = 1e-6
    print(f"\n  The explanation is geometric. The ε-pseudospectrum (ε={eps:.0e}):")
    for name, A in [("normal", A_normal), ("non-normal", A_nonnorm)]:
        rad = pseudospectral_radius(A, eps, z0=1.0, direction=-1.0, r_max=1.5)
        verdict = ("trivial ε-fattening: the spectrum is reliable" if rad < 10 * eps
                   else "the region reaches the origin: numerically singular, GMRES stalls")
        print(f"  {name:>12}: bloom radius from λ_min toward 0 = {rad:>8.4f}   {verdict}")

    print("\n" + "=" * 72)
    print("  Same spectrum, opposite behaviour.  σ_min(A) and one pseudospectral_radius")
    print("  call measure the difficulty before iterating.  For a non-normal operator")
    print("  the spectrum is a set of points, but GMRES behaves as if the spectrum")
    print("  were the whole region Λ_ε.")
    print("=" * 72)
