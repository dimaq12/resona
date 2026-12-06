"""
maxwell_4_3.py: the 4/3 problem of electromagnetic mass, read from singular values.

A spherical shell of charge at rest has electromagnetic energy U_em = E_0.  For a
Lorentz-covariant object moving at velocity v the momentum would be
p = (U_em/c^2) v.  The field momentum computed from Maxwell's equations is instead

    p_em = (4/3) (U_em/c^2) v,

the well-known factor 4/3 (Poincare 1906, Rohrlich 1960, Griffiths 2012).  Adding
the Poincare stresses removes it.

The script differentiates (E, p) with respect to v for both models:

    Maxwell:   dP/dv = [gamma^3 v, (4/3)(gamma + gamma^3 v^2)]
    Poincare:  dP/dv = [gamma^3 v,        gamma + gamma^3 v^2 ]

stacks the derivatives at 20 velocities into an N x 2 matrix M, and compares the
singular values of the two matrices.  resona.probe reads the 2 x 2 Gramian M^T M
matrix-free: with krylov_dim=2 the Lanczos nodes are the exact eigenvalues, so
condition() gives kappa(M)^2, effective_rank() the participation ratio, and
moment(1) the stochastic trace Tr(M^T M) = s0^2 + s1^2.

Limitation.  Both matrices have full numerical rank 2.  The 4/3 shows up as a
scaling of the leading singular value, not as a rank deficit.  A rank statement
would need the full stress-energy tensor in four-dimensional Minkowski space,
which this example does not attempt.

Run:  python3 examples/science/maxwell_4_3.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
import resona

# Velocity-momentum Jacobian of the charged shell.
# Natural units: c = E_0 = 1.
# Pure Maxwell:   p_em(v) = (4/3) * gamma(v) * v
# Poincare corrected: p_em(v) = gamma(v) * v       (ratio = 1, covariant)
# Energy component: E(v) = gamma(v)  (same in both cases to leading order)

def dp_dv(v, k=0.0):
    """d/dv of (E, p) for charged shell. k=0: Maxwell, k=-1/3: Poincare."""
    g   = 1.0 / np.sqrt(1 - v**2 + 1e-14)
    dE  = g**3 * v                                          # d(gamma)/dv
    dp  = (4.0/3.0 + k) * (g + g**3 * v**2)               # d[(4/3+k)*gamma*v]/dv
    return np.array([dE, dp])

def stacked_jacobian(k, v_vals):
    """Build Nx2 matrix: each row = dp/dv at velocity v_i."""
    return np.column_stack([dp_dv(v, k) for v in v_vals]).T  # shape (N, 2)

def spectral_probe(M, label):
    """Probe M^T M with resona; the SVD is kept as an exact cross-check."""
    MtM = M.T @ M                            # 2x2 Gramian
    s   = np.linalg.svd(M, compute_uv=False)
    sp   = resona.probe(lambda x: MtM @ x, 2, krylov_dim=2, probes=40, seed=42)
    # Two Lanczos steps on a 2-dimensional operator are exact: the Ritz nodes are
    # the eigenvalues of M^T M, so condition() gives kappa(M)^2.
    cond = np.sqrt(sp.condition())           # = s[0]/s[1]
    eff_r = sp.effective_rank()
    lo, hi = sp.extreme()
    tr    = sp.moment(1)                     # stochastic Tr(M^T M) = s0^2 + s1^2
    return dict(s=s, cond=cond, eff_rank=eff_r, sv_lo=lo, sv_hi=hi,
                s_ratio=s[0]/s[1], tr=tr)

if __name__ == "__main__":
    print("=" * 68)
    print("  Maxwell 4/3 problem: singular values of the velocity Jacobian")
    print("=" * 68)

    # Sample velocities: small v keeps the ratio near the 4/3 limit
    v_vals = np.linspace(0.001, 0.10, 20)
    N      = len(v_vals)

    k_maxwell  = 0.0
    k_poincare = -1.0 / 3.0

    M_mx = stacked_jacobian(k_maxwell,  v_vals)
    M_pc = stacked_jacobian(k_poincare, v_vals)

    res_mx = spectral_probe(M_mx, "Pure Maxwell")
    res_pc = spectral_probe(M_pc, "Poincare")

    ratio_maxwell  = 4.0 / 3.0 + k_maxwell   # = 1.3333
    ratio_poincare = 4.0 / 3.0 + k_poincare  # = 1.0000

    # At low v, dp/dv = (4/3 + k) * dE/dv => s[0]_maxwell / s[0]_poincare ~ 4/3
    sv_ratio = res_mx['s'][0] / res_pc['s'][0]

    print(f"\n  The 4/3 ratio (low-velocity limit):")
    print(f"    p_em/p_correct (Maxwell)  = {ratio_maxwell:.6f}  (= 4/3)")
    print(f"    p_em/p_correct (Poincare) = {ratio_poincare:.6f}  (= 1, covariant)")
    print(f"    Discrepancy               = {ratio_maxwell - ratio_poincare:.6f}  (= 1/3)")
    print(f"    (Both Jacobians have full rank.  The anomaly is a 4/3 scaling of")
    print(f"     the leading singular value, not a rank deficit.)")

    print(f"\n  Stacked Jacobian M = [dp/dv|_v1, dp/dv|_v2, ...], shape ({N}, 2):")
    print(f"  {'Quantity':30}  {'Pure Maxwell':>14}  {'Poincare':>12}")
    print("  " + "-" * 60)
    print(f"  {'Leading singular value s_0':30}  {res_mx['s'][0]:>14.4f}  {res_pc['s'][0]:>12.4f}")
    print(f"  {'Trailing singular value s_1':30}  {res_mx['s'][1]:>14.4f}  {res_pc['s'][1]:>12.4f}")
    print(f"  {'Condition number kappa':30}  {res_mx['cond']:>14.2f}  {res_pc['cond']:>12.2f}")
    print(f"  {'resona eff_rank':30}  {res_mx['eff_rank']:>14.3f}  {res_pc['eff_rank']:>12.3f}")
    print(f"  {'s0_maxwell / s0_poincare':30}  {sv_ratio:>14.4f}  {'(should ~ 4/3)':>12}")

    # The ratio is visible in the trace as well: Tr(M^T M) = s0^2 + s1^2 is
    # dominated by s0^2, so sqrt(Tr_mx/Tr_pc) is close to 4/3.  Both moments use
    # the same seeded probes, so the stochastic factors largely cancel.
    tr_ratio       = np.sqrt(res_mx['tr'] / res_pc['tr'])
    tr_ratio_exact = np.sqrt(np.sum(res_mx['s']**2) / np.sum(res_pc['s']**2))

    print(f"\n  The 4/3 in the spectrum:")
    print(f"    s0(Maxwell) / s0(Poincare) = {sv_ratio:.4f}")
    print(f"    4/3 exact                  = {4.0/3.0:.4f}")
    print(f"    Error                      = {abs(sv_ratio - 4.0/3.0):.4f}  "
          f"(nonzero: ratio varies with v)")
    print(f"    resona moment read sqrt(Tr_Mx/Tr_Pc) = {tr_ratio:.4f}  "
          f"(exact trace ratio: {tr_ratio_exact:.4f})")
    print(f"    The 4/3 is already visible in the first trace moment, the")
    print(f"    cheapest stochastic read.")

    print(f"\n  At v -> 0 (first sample v={v_vals[0]:.2f}):")
    dpdv_mx0 = dp_dv(v_vals[0], k_maxwell)
    dpdv_pc0 = dp_dv(v_vals[0], k_poincare)
    ratio_dp = dpdv_mx0[1] / dpdv_pc0[1]
    print(f"    dp/dv[1] ratio: {ratio_dp:.6f}  (exact 4/3 = {4.0/3.0:.6f})")

    # Verify at v -> 0 exactly
    v_tiny = 1e-3
    dp_mx  = dp_dv(v_tiny, k_maxwell)[1]
    dp_pc  = dp_dv(v_tiny, k_poincare)[1]
    print(f"    At v={v_tiny}: dp/dv ratio = {dp_mx/dp_pc:.8f}  (exact: {4.0/3.0:.8f})")

    print(f"\n  Summary:")
    print(f"    4/3 ratio (Maxwell):             {ratio_maxwell:.6f}")
    print(f"    Ratio with Poincare stress:      {ratio_poincare:.6f}")
    print(f"    Leading SV ratio s0_Mx/s0_Pc:    {sv_ratio:.4f}  (~ 4/3 for low v)")
    print(f"    resona eff_rank Maxwell:         {res_mx['eff_rank']:.3f}")
    print(f"    resona eff_rank Poincare:        {res_pc['eff_rank']:.3f}")
    print(f"    Condition number Maxwell:        {res_mx['cond']:.2f}")
    print(f"    Condition number Poincare:       {res_pc['cond']:.2f}")
    print()
    print("  Limitation: both matrices have full numerical rank (2).  The 4/3")
    print("  appears as a scaling of the leading singular value, not a rank drop.")
    print("  A rank interpretation would need the full stress-energy tensor")
    print("  T^{mu nu} in 4D Minkowski space, which is out of scope here.")
    print("  The dp/dv ratio at v -> 0 recovers 4/3 to eight digits.")
    print("=" * 68)
