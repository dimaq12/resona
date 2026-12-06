"""
kepler_spectrum.py: planetary orbital frequencies as the spectrum of an operator.

Each planet orbits the Sun with angular frequency omega_i = 2 pi / T_i, and
Kepler's third law, T^2 = (4 pi^2 / GM) a^3, gives omega_i = sqrt(GM) a_i^(-3/2).
The script builds a diagonal operator A with A_ii = omega_i^2, given only as a
matvec, and reads it with resona:

  - resona.probe (stochastic Lanczos quadrature) gives the support, the
    effective rank and the trace moments with error bars; the exact traces from
    the diagonal and a Rademacher-Hutchinson estimate are printed alongside;
  - s.condition() gives the dynamic range (omega_Mercury / omega_Neptune)^2;
  - resona.apply(matvec, sqrt, 1) returns sqrt(A) 1, the frequency vector itself;
  - dynamics.response_kernel_from_eigenbasis gives the Hellmann-Feynman
    sensitivities d lambda_i / d(GM) = a_i^(-3);
  - dynamics.design_perturbation solves the inverse step: given an eigenvalue
    shift, find the change of GM that produces it.

The exponent -3/2 is recovered by a log-log fit of omega against a.

Limitation.  The operator is diagonal by construction, so its eigenvalues are
known exactly; it does not arise from a nontrivial matrix problem.  The example
shows the reads on a case where every answer can be checked by hand.

Run:  python3 examples/science/kepler_spectrum.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
import resona
from resona import dynamics  # spectral Jacobian: W[i,j] = v_i^T B_j v_i

# Solar system data (IAU 2012 values)
# name, semi-major axis (AU), orbital period (years)
PLANETS = [
    ("Mercury", 0.38710,   0.24085),
    ("Venus",   0.72333,   0.61520),
    ("Earth",   1.00000,   1.00000),
    ("Mars",    1.52368,   1.88082),
    ("Jupiter", 5.20260,  11.86223),
    ("Saturn",  9.53492,  29.44702),
    ("Uranus", 19.19127,  84.01693),
    ("Neptune",30.06896, 164.79132),
]
NAMES = [p[0] for p in PLANETS]
A_AU  = np.array([p[1] for p in PLANETS])   # semi-major axes
T_YR  = np.array([p[2] for p in PLANETS])   # periods

# Derived quantities (natural units: AU, year)
OMEGA = 2 * np.pi / T_YR          # angular frequencies [rad/yr]
GM    = (2 * np.pi)**2             # GM in AU^3/yr^2 (= 4*pi^2 since G=1 in these units)

N     = len(PLANETS)               # 8 planets

# Operator: diagonal A with entries omega_i^2
omega2 = OMEGA**2
def matvec(x):
    return omega2 * x              # diagonal operator, matvec only

# resona probes the spectral density of this 8-dimensional operator
s     = resona.probe(matvec, N, krylov_dim=8, probes=20, seed=42)
lo, hi = s.extreme()
eff_r  = s.effective_rank()

# Tr(A) = sum omega_i^2 and Tr(A^2) = sum omega_i^4 are computed exactly from the
# diagonal (the operator is tiny, N=8).  s.moment(p) also estimates them by
# stochastic Lanczos quadrature (SLQ), with a one-sigma error bar.  Both are
# printed; the SLQ value is an estimate.
tr_A_exact  = float(omega2.sum())          # exact Tr(A)   = sum omega_i^2
tr_A2_exact = float((omega2**2).sum())     # exact Tr(A^2) = sum omega_i^4
tr_A_slq,  tr_A_err  = s.moment(1, with_err=True)   # SLQ estimate ± stderr
tr_A2_slq, tr_A2_err = s.moment(2, with_err=True)

# Rademacher-Hutchinson trace: Tr(A) = E[zᵀAz] and Tr(A²) = E[‖Az‖²] with z a
# ±1 sign vector.  On a diagonal operator z_i² = 1, so a single probe already
# gives Σ A_ii exactly.  Compare the quadrature noise of the SLQ estimate above.
_rh_rng = np.random.default_rng(0)
_RH_PROBES = 64
_rh_tr1, _rh_tr2 = [], []
for _ in range(_RH_PROBES):
    z  = _rh_rng.integers(0, 2, N) * 2.0 - 1.0     # Rademacher ±1
    Az = matvec(z)
    _rh_tr1.append(float(z @ Az))                  # zᵀAz   → Tr(A)
    _rh_tr2.append(float(Az @ Az))                 # ‖Az‖²  → Tr(A²)
tr_A_rh,  tr_A_rh_err  = float(np.mean(_rh_tr1)), float(np.std(_rh_tr1) / np.sqrt(_RH_PROBES))
tr_A2_rh, tr_A2_rh_err = float(np.mean(_rh_tr2)), float(np.std(_rh_tr2) / np.sqrt(_RH_PROBES))

# Kepler's 3rd law: recover exponent from log-log regression
# log(omega) = alpha * log(a) + const  →  expect alpha = -3/2
log_a   = np.log(A_AU)
log_w   = np.log(OMEGA)
# least-squares fit
coeffs  = np.polyfit(log_a, log_w, 1)
alpha   = coeffs[0]               # measured exponent
T2_over_a3 = T_YR**2 / A_AU**3   # Kepler ratio (should be 4*pi^2/GM = 1 in our units)

# Response kernel: dlambda_i/d(GM)
# omega_i^2 = GM * a_i^(-3)  =>  dA/d(GM) = diag(a_i^{-3})  (B matrix).
# Eigenvectors of diagonal A are the standard basis, so eigvecs = identity.
# response_kernel_from_eigenbasis computes W[i,0] = e_i^T B e_i = a_i^{-3} exactly.
_eigvecs_id = np.eye(N)            # standard basis (eigvecs of diagonal A)
_dA_dGM     = A_AU**(-3)           # diagonal of dA/d(GM)
_W_mat = dynamics.response_kernel_from_eigenbasis(_eigvecs_id, [np.diag(_dA_dGM)])  # shape (N, 1)
W_GM = _W_mat[:, 0]               # sensitivity of each eigenvalue to GM

# s.condition(): dynamic range of the solar-system clock
# Positive definite operator: condition number κ = λ_max/λ_min = (ω_Mercury/ω_Neptune)².
kappa       = s.condition()
kappa_exact = float(omega2.max() / omega2.min())
kappa_err   = abs(kappa - kappa_exact) / kappa_exact

# resona.apply: √A·1 is the frequency vector (matrix function, matrix-free)
omega_rec = resona.apply(matvec, np.sqrt, np.ones(N), k=N)
omega_err = float(np.max(np.abs(omega_rec - OMEGA)))

# design_perturbation: the inverse problem, which ΔGM produces a given shift?
# Plant ΔGM = 10% of GM, predict the eigenvalue shift Δλ = W·ΔGM, then hand
# design_perturbation only (W, Δλ) and ask it to recover the parameter step.
dGM_true   = 0.1 * GM
dlam       = _W_mat @ np.array([dGM_true])      # forward: Hellmann-Feynman shift
dGM_rec    = float(dynamics.design_perturbation(_W_mat, dlam)[0])  # inverse: one design step
design_err = abs(dGM_rec - dGM_true)

if __name__ == "__main__":
    print("=" * 68)
    print("  Kepler spectrum: the solar system as a spectral operator")
    print("=" * 68)

    print(f"\n  Operator: diag(omega_i^2), N={N} planets")
    print(f"  resona: support [{lo:.6f}, {hi:.4f}], eff_rank={eff_r:.2f}")
    print(f"  (eff_rank <= N = 8: a discrete measure with 8 atoms)")

    print(f"\n  Eigenfrequencies and Kepler's third law:")
    print(f"  {'Planet':>8}  {'a (AU)':>8}  {'T (yr)':>9}  {'omega':>10}  "
          f"{'T^2/a^3':>9}  {'W_GM':>10}")
    print("  " + "-" * 63)
    for i, (name, a, T) in enumerate(PLANETS):
        print(f"  {name:>8}  {a:>8.4f}  {T:>9.4f}  {OMEGA[i]:>10.5f}  "
              f"{T2_over_a3[i]:>9.4f}  {W_GM[i]:>10.5f}")

    print(f"\n  Kepler power law (log omega vs log a):")
    print(f"    Fitted exponent alpha  = {alpha:.5f}  (theory: -1.5000)")
    print(f"    Deviation from -3/2    = {abs(alpha - (-1.5)):.2e}")
    print(f"    T^2/a^3 (should be 1)  : min={T2_over_a3.min():.5f}, "
          f"max={T2_over_a3.max():.5f}, mean={T2_over_a3.mean():.5f}")

    print(f"\n  Spectral moments (exact from the diagonal; SLQ estimate alongside):")
    print(f"    Tr(A)   = sum omega_i^2 = {tr_A_exact:.4f}   [exact]")
    print(f"      resona SLQ estimate   = {tr_A_slq:.4f} +/- {tr_A_err:.4f}"
          f"  ({'covers' if abs(tr_A_slq - tr_A_exact) <= tr_A_err else 'misses'} exact)")
    print(f"      Rademacher-Hutchinson = {tr_A_rh:.4f} +/- {tr_A_rh_err:.4f}"
          f"  (|err| = {abs(tr_A_rh - tr_A_exact):.2e}, exact on a diagonal operator)")
    print(f"    Tr(A^2) = sum omega_i^4 = {tr_A2_exact:.4f}   [exact]")
    print(f"      resona SLQ estimate   = {tr_A2_slq:.4f} +/- {tr_A2_err:.4f}"
          f"  ({'covers' if abs(tr_A2_slq - tr_A2_exact) <= tr_A2_err else 'misses'} exact)")
    print(f"      Rademacher-Hutchinson = {tr_A2_rh:.4f} +/- {tr_A2_rh_err:.4f}"
          f"  (|err| = {abs(tr_A2_rh - tr_A2_exact):.2e}, exact on a diagonal operator)")
    print(f"    (SLQ with {20} probes is a noisy read of an 8-atom measure; its")
    print(f"     error bar is printed above.  The Rademacher-Hutchinson trace is")
    print(f"     exact here: on a diagonal operator z_i^2 = 1, so z^T A z = sum A_ii.)")
    print(f"    eff_rank                = {eff_r:.4f}")

    print(f"\n  Response kernel dlambda_i/d(GM) = a_i^(-3)  [Hellmann-Feynman]:")
    print(f"    Most sensitive to GM: {NAMES[np.argmax(W_GM)]} (W={W_GM.max():.3f})")
    print(f"    Least sensitive:      {NAMES[np.argmin(W_GM)]} (W={W_GM.min():.5f})")
    print(f"    Ratio inner/outer:    {W_GM.max()/W_GM.min():.1f}x")

    print(f"\n  Inverse step (dynamics.design_perturbation):")
    print(f"    Planted ΔGM = {dGM_true:.6f} AU^3/yr^2 (a 10% heavier Sun)")
    print(f"    Recovered from (W, Δλ) alone: ΔGM = {dGM_rec:.6f}"
          f"  (|error| = {design_err:.2e})")
    print(f"    The spectral Jacobian inverts: spectrum shift => parameter change")

    print(f"\n  Condition number and matrix function (same spectrum object):")
    print(f"    s.condition()  = {kappa:.1f}  (exact ω²_Mercury/ω²_Neptune ="
          f" {kappa_exact:.1f}, rel err {kappa_err:.1e})")
    print(f"    resona.apply(√A)·1 returns (ω_1..ω_8): max |ω_rec − ω| ="
          f" {omega_err:.2e}")

    print(f"\n  Summary:")
    print(f"    Power-law exponent recovered: {alpha:.5f}  (exact -3/2 = -1.5)")
    print(f"    Error in exponent: {abs(alpha+1.5):.2e}  (limited by finite data, not method)")
    print(f"    resona eff_rank: {eff_r:.2f} (structure: 8-atom measure in a {N}-dim space)")
    print()
    print("  Limitation: the operator is diagonal, so its eigenvalues are exact by")
    print("  construction.  The example shows Kepler's third law as a spectral")
    print("  power law (exponent -3/2) and checks each resona read against the")
    print("  known 8-atom measure.")
    print("=" * 68)
