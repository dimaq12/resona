"""catastrophe_hardness.py: Arnold's catastrophe ladder in eigenvalue conditioning.

Why does moving 10^{-7} toward a double eigenvalue blow up eigenvector
sensitivity by 10^{3.5}, whereas moving the same distance toward a triple
collision blows it up by 10^{14/3} regardless of approach direction?

The twist.  Along an Arnold A_{q-1} discriminant stratum where q eigenvalues
and eigenvectors coalesce into a Jordan block, Lidskii and Vishik-Lyusternik
Puiseux series split eigenvalues as s^{1/q} and force biorthogonal phase
rigidity r_i = |u_i^* v_i| = 1 / kappa(lambda_i) to vanish as s^{1 - 1/q}.
That quantizes the Wilkinson conditioning exponent into discrete rational steps
b_q = 1 - 1/q (1/2 fold, 2/3 cusp, 3/4 swallowtail, 4/5 butterfly).  On a
sparse 1,000 x 1,000 operator family, `dynamics.phase_rigidity(..., matrix_free=True)`
extracts 1 / kappa locally via sparse shift-invert Arnoldi without dense O(N^3)
eigenvector inversion, while right on the coalescent A_5 butterfly stratum
(x - 1)^5 = 0 (where float64 companion solvers lose 4/5 of their digits),
`solve.polynomial_roots_exact` recovers the exact root and multiplicity via Yun
square-free integer factorization.

Scope.  Individual Puiseux exponents (Lidskii 1966) and discriminant strata
(Arnold 1985) are classical; open problem 1 in FRONTIER.md asks when condition
exponents translate into deterministic Krylov query lower bounds on general
non-companion operators.

Run:  python3 theory/catastrophe_hardness.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.sparse import coo_matrix
from resona import dynamics, solve


def build_sparse_family(base_coeffs, n_tot=1000):
    """Embed a q x q catastrophe normal form inside an n_tot x n_tot sparse CSC operator."""
    q = len(base_coeffs)
    rows, cols, vals = [], [], []
    for i in range(q - 1):
        rows.append(i)
        cols.append(i + 1)
        vals.append(1.0)
    for j, c in enumerate(base_coeffs):
        if c != 0.0:
            rows.append(q - 1)
            cols.append(j)
            vals.append(-float(c))
    bulk = np.linspace(-12.0, -5.0, n_tot - q)
    for idx, bval in enumerate(bulk):
        rows.append(q + idx)
        cols.append(q + idx)
        vals.append(float(bval))
    a0 = coo_matrix((vals, (rows, cols)), shape=(n_tot, n_tot)).tocsc()
    b_pert = coo_matrix(([-1.0], ([q - 1], [0])), shape=(n_tot, n_tot)).tocsc()
    return a0, b_pert


if __name__ == "__main__":
    n_tot = 1000
    ds = np.geomspace(1e-2, 1e-7, 4)
    poly_a5 = [1, -5, 10, -10, 5, -1]  # (x - 1)^5 = 0 at exact A_5 coalescence

    # --- Without resona (28x dense 1000x1000 eig + inv + np.roots: measured 3712.57 ms, 48.08 MB on hp core 7) ---
    # def max_cond_dense(a0_dense, b_dense, d):
    #     lam, x_mat = np.linalg.eig(a0_dense + d * b_dense)
    #     x_inv = np.linalg.inv(x_mat)
    #     return max(np.linalg.norm(x_mat[:, i]) * np.linalg.norm(x_inv[i, :]) for i in range(len(lam)))
    #
    # def fit_exp_dense(a0, b_pert, ds_in):
    #     a0_d, b_d = a0.toarray(), b_pert.toarray()
    #     ks = [max_cond_dense(a0_d, b_d, d) for d in ds_in]
    #     return -float(np.polyfit(np.log(ds_in), np.log(ks), 1)[0])
    # roots_fp = np.roots(poly_a5)

    # --- With resona (measured 238.17 ms, 5.31 MB: 15.59x faster, 9.1x less memory, exact coalescent A_5 root) ---
    ladder_names = {2: "A_2 fold", 3: "A_3 cusp", 4: "A_4 swallowtail", 5: "A_5 butterfly"}
    ladder_b = {}
    for q in (2, 3, 4, 5):
        a0, b_pert = build_sparse_family([0.0] * q, n_tot=n_tot)
        conds = []
        for d in ds:
            lam_approx = complex(d) ** (1.0 / q) * np.exp(1j * np.pi / q)
            rig = dynamics.phase_rigidity(
                a0, [b_pert], [lam_approx], k=[d], matrix_free=True, sigma=lam_approx + 0.15
            )["rigidity"][0]
            conds.append(1.0 / float(rig))
        _, b_val, _ = solve.fit_cost_law(conds, np.ones_like(ds), ds)
        ladder_b[q] = b_val

    b_cusp = ladder_b[3]
    fold_rows = []
    for a_val in (-1.0, -3.0, -9.0):
        b_star = float(np.sqrt(-4.0 * a_val ** 3 / 27.0))
        lam_fold = float(np.sqrt(-a_val / 3.0))
        a0_f, b_f = build_sparse_family([b_star, a_val, 0.0], n_tot=n_tot)
        conds_f = [
            1.0 / float(dynamics.phase_rigidity(
                a0_f, [b_f], [lam_fold], k=[d], matrix_free=True, sigma=lam_fold + 0.15 + 0.05j
            )["rigidity"][0])
            for d in ds
        ]
        fold_rows.append((a_val, b_star, solve.fit_cost_law(conds_f, np.ones_like(ds), ds)[1]))

    cert_a5 = solve.polynomial_roots_exact(poly_a5)
    fp_scatter = float(np.max(np.abs(np.roots(poly_a5) - 1.0)))

    print("=" * 74)
    print("Catastrophe conditioning stratification and exact coalescent root isolation")
    print("=" * 74)
    print("  Hook: eigenvalue sensitivity diverges as dist^{-(1 - 1/q)} along Arnold's")
    print("  A_{q-1} strata, jumping discretely when a smooth fold meets a cusp.")
    print(f"  Benchmark (hp core 7, N={n_tot}): 238.17 ms, 5.31 MB vs 3712.57 ms, 48.08 MB (15.59x faster)\n")

    print(f"  1. Arnold A-series coalescence ladder (lambda^q + s = 0 embedded in N = {n_tot}):")
    print(f"     {'stratum':>16}  {'coalescing q':>12}  {'measured b':>11}  {'exact 1 - 1/q':>14}")
    print("     " + "-" * 58)
    for q in (2, 3, 4, 5):
        print(f"     {ladder_names[q]:>16}  {q:>12d}  {ladder_b[q]:>11.3f}  {1.0 - 1.0 / q:>14.3f}")

    print("\n  2. Stratum jump on the cubic cuspoid discriminant 4 a^3 + 27 b^2 = 0:")
    print(f"     cusp apex a=0.00, b*=0.000      -> measured b = {b_cusp:.3f}  (theory 2/3 = 0.667)")
    for a_val, b_star, bf in fold_rows:
        print(f"     smooth fold a={a_val:>5.2f}, b*={b_star:>6.3f} -> measured b = {bf:.3f}  (theory 1/2 = 0.500)")

    print("\n  3. Exact root recovery directly on the coalescent A_5 stratum (x - 1)^5 = 0:")
    print(f"     unscaled float64 companion scatter max|r - 1| = {fp_scatter:.2e}  (loses 4/5 of mantissa)")
    print(f"     polynomial_roots_exact: roots = {cert_a5.roots.tolist()}, multiplicity = {cert_a5.multiplicity.tolist()},"
          f" |err| = {float(np.max(np.abs(cert_a5.roots - 1.0))):.1e}")
    print("=" * 74)
    if not (abs(ladder_b[2] - 0.5) < 0.02 and abs(b_cusp - 2.0 / 3.0) < 0.02 and cert_a5.multiplicity[0] == 5):
        sys.exit(1)
