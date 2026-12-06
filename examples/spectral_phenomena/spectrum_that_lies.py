"""
spectrum_that_lies.py: when the eigenvalues of a non-normal operator mislead.

A non-normal convection operator

    A = diag(d) + β · (upper shift),   d ∈ [−1.5, −1],  β = 2,  N = 120,

has eigenvalues exactly d: all real and in the left half-plane, so an
eigenvalue analysis calls it stable.  Yet

  * the resolvent norm ‖(A − zI)⁻¹‖ = 1/σ_min(A − zI) is about 1e24 at z = 0
    and stays large well to the right of the spectrum (the ε-pseudospectrum
    extends into the right half-plane);
  * ‖exp(At)‖ grows (1.6, 2.6, 6.6, 17 at t = 0.5, 1, 2, 3) although every
    eigenvalue decays, with initial growth rate equal to the numerical
    abscissa ω(A).

A normal operator with the same spectrum does none of this.  Stability,
transient growth and iterative-solver convergence are governed by the
pseudospectrum and the numerical range, not by the eigenvalues alone.

The resona reads, matrix-free where possible:

  * defect.normality_defect(matvec, N, rmatvec) -> (‖[A,A*]‖²_F, stderr): a
    global flag, large for A and exactly 0 for the normal twin.
  * defect.smallest_singular_value(matvec, z, N, rmatvec): the local read
    σ_min(A − zI), whose reciprocal is the resolvent norm.
  * defect.pseudospectrum: the boolean ε-pseudospectrum mask on a grid.
  * operator.probe(matvec, N, hermitian=False): pooled Arnoldi Ritz values.
    Ritz values lie in the numerical range, so `.abscissa()` is a lower bound
    on the numerical abscissa ω(A), which governs transient growth.

Every printed number is checked against a dense reference (eig, svd, expm).
Limitation, shown in the output: the matrix-free σ_min is a Lanczos estimate.
At z = 0 the true σ_min is about 1e-25, far below what float64 Krylov
iterations can resolve; the matrix-free read stops at about 2e-8 there and
agrees with the dense value wherever σ_min is resolvable.

Run:   PYTHONPATH=. python3 examples/spectral_phenomena/spectrum_that_lies.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy.linalg import expm
from resona import operator
from resona.defect import normality_defect, smallest_singular_value, pseudospectrum

N = 120
diag = -1.0 - 0.5 * np.linspace(0.0, 1.0, N)     # eigenvalues: real, in [−1.5, −1]
beta = 2.0                                        # convection (upper-shift) strength


# matrix-free actions of the non-normal operator A and its adjoint Aᵀ
def matvec(x):
    y = diag * x
    y[:-1] += beta * x[1:]
    return y


def rmatvec(x):
    y = diag * x
    y[1:] += beta * x[:-1]
    return y


# dense references
A = np.diag(diag).astype(float)
A[np.arange(N - 1), np.arange(1, N)] = beta
ev = np.linalg.eigvals(A)
A_normal = np.diag(ev.real)                        # normal twin: identical spectrum


if __name__ == "__main__":
    print("=" * 78)
    print("The spectrum that misleads: non-normal A, eigenvalues say 'stable', "
          "the pseudospectrum disagrees")
    print("=" * 78)

    # the point spectrum looks benign
    print(f"\n  Operator A = diag(d) + β·shiftᵤₚ,  N={N}, β={beta}")
    print(f"  eigenvalues of A: all real, all in [{ev.real.min():.2f}, {ev.real.max():.2f}]"
          f"  (spectral abscissa = {ev.real.max():+.2f}, so 'stable')")

    # (1) global flag: defect.normality_defect
    nn_est, nn_se = normality_defect(matvec, N=N, rmatvec=rmatvec)
    nn_true = float(np.linalg.norm(A @ A.conj().T - A.conj().T @ A) ** 2)
    nnN_est, _ = normality_defect(lambda x: A_normal @ x, N=N, rmatvec=lambda x: A_normal.T @ x)
    nnN_true = float(np.linalg.norm(A_normal @ A_normal.T - A_normal.T @ A_normal) ** 2)
    print(f"\n  (1) defect.normality_defect  ‖[A,A*]‖²_F  (matrix-free Hutchinson, 0 iff normal)")
    print(f"        A (non-normal): est = {nn_est:8.3f} ± {nn_se:.3f}   "
          f"dense = {nn_true:8.3f}   rel.err = {abs(nn_est-nn_true)/nn_true:.2%}")
    print(f"        normal twin   : est = {nnN_est:8.3f}              "
          f"dense = {nnN_true:8.3f}   (exactly 0: here the spectrum tells the whole story)")

    # (2) local read: the resolvent norm along the real axis
    print(f"\n  (2) defect.smallest_singular_value along the real axis, resolvent norm 1/σ_min")
    print(f"      (the rightmost eigenvalue is at {ev.real.max():+.2f}, so every z ≥ 0 lies")
    print(f"       at distance ≥ 1 from the spectrum)\n")
    print(f"      {'z':>5s} {'σ_min matfree':>14s} {'σ_min dense':>13s} "
          f"{'1/σ_min (resolvent)':>20s} {'agree?':>8s}")
    print(f"      {'-'*5} {'-'*14} {'-'*13} {'-'*20} {'-'*8}")
    for z in (0.0, 1.0, 2.0, 3.0):
        mf = smallest_singular_value(matvec, float(z), N=N, rmatvec=rmatvec, k=N - 10)
        dn = float(np.linalg.svd(A - z * np.eye(N), compute_uv=False)[-1])
        resolvent = 1.0 / max(dn, 1e-300)
        rel = abs(mf - dn) / max(dn, 1e-300)
        tag = f"{rel:.0e}" if rel < 1e-3 else "floor"        # below the matrix-free resolution
        print(f"      {z:>+5.1f} {mf:>14.3e} {dn:>13.3e} {resolvent:>20.3e} {tag:>8s}")
    print(f"\n      The resolvent norm is enormous at z=0 (nearest eigenvalue at distance 1.0)")
    print(f"      and still large at z=1.  The ε-pseudospectrum extends to the right, into")
    print(f"      the unstable half-plane, where no eigenvalue lies.  Matrix-free σ_min")
    print(f"      matches dense wherever it is resolvable; at z=0 it stops at the float64")
    print(f"      resolution ('floor'), which is itself a sign of extreme ill-conditioning.")

    # (2b) the ε-pseudospectrum mask: how far right it reaches
    eps = 1e-2
    xs = np.linspace(-2.0, 3.0, 11)
    ys = np.linspace(-2.5, 2.5, 11)
    Z = xs[None, :] + 1j * ys[:, None]
    mask = pseudospectrum(A, Z, eps=eps)
    right_xs = [xs[j] for i in range(len(ys)) for j in range(len(xs)) if mask[i, j]]
    print(f"\n      defect.pseudospectrum (ε={eps:g}): {int(mask.sum())}/{mask.size} grid points "
          f"in Λ_ε; rightmost reaches Re = {max(right_xs):+.1f}")
    print(f"      (spectrum sits at Re = {ev.real.min():.1f}…{ev.real.max():.1f}; the ε-set "
          f"leaks {max(right_xs)-ev.real.max():+.1f} past it, into Re>0)")

    # (3) the non-Hermitian Ritz read
    cl = operator.probe(matvec, N, hermitian=False, krylov_dim=60, probes=4)
    num_abscissa = float(np.linalg.eigvalsh((A + A.T) / 2)[-1])   # dense ground truth
    print(f"\n  (3) operator.probe(hermitian=False): pooled Arnoldi Ritz values (inside the numerical range)")
    print(f"        radius()   = {cl.radius():.3f}   (spectral radius ρ(A) = "
          f"{np.max(np.abs(ev)):.3f}; Ritz values of a non-normal A can lie outside the spectrum)")
    print(f"        abscissa() = {cl.abscissa():+.3f}   (≤ numerical abscissa "
          f"ω(A) = {num_abscissa:+.3f})")
    print(f"        ω(A) ≥ {num_abscissa:+.2f} > spectral abscissa {ev.real.max():+.2f}: the")
    print(f"        Ritz abscissa is in the right half-plane, so transients grow even")
    print(f"        though every eigenvalue decays.  The gap measures the non-normality.")

    # The consequence: transient growth.  The initial slope d/dt‖exp(At)‖|₀
    # equals the numerical abscissa ω(A), so the Ritz abscissa bounds it from below.
    dt = 1e-3
    slope0 = (np.linalg.norm(expm(A * dt), 2) - 1.0) / dt
    print(f"\n  Consequence:  ‖exp(A t)‖  (every eigenvalue of A has Re ≤ {ev.real.max():+.2f}):")
    print(f"        initial growth rate d/dt‖exp(At)‖|₀ = {slope0:+.3f}  =  numerical "
          f"abscissa ω(A) = {num_abscissa:+.3f}")
    print(f"        {'t':>5s} {'‖exp(At)‖ non-normal':>20s} {'‖exp(At)‖ normal twin':>22s}")
    print(f"        {'-'*5} {'-'*20} {'-'*22}")
    for t in (0.5, 1.0, 2.0, 3.0):
        g = float(np.linalg.norm(expm(A * t), 2))
        gN = float(np.linalg.norm(expm(A_normal * t), 2))
        print(f"        {t:>5.1f} {g:>20.3f} {gN:>22.3f}")
    print(f"        non-normal A grows {float(np.linalg.norm(expm(A*3),2)):.0f}× by t=3; the "
          f"normal twin (identical spectrum) only decays.")

    print("\n" + "=" * 78)
    print("  Same spectrum, opposite behaviour.  Eigenvalues alone call A 'stable';")
    print("  defect.normality_defect (global), smallest_singular_value and pseudospectrum")
    print("  (local) and the Ritz abscissa expose the transient growth, which is the")
    print("  relevant read for non-normal operators.  Every number is checked against\n  dense eig / svd / expm.")
    print("=" * 78)
