"""
universal_solver.py: many shifted solves (A + σI)u = b from one precomputation.

The task is to solve (A + σI)u = b for thousands of right-hand sides b and
shifts σ without refactoring A each time.  Two approaches are compared with a
naive per-problem np.linalg.solve:

  A. Eigendecompose A once (dense, O(N³)); each solve is then two
     matrix-vector products with the stored eigenbasis.  Exact to machine
     precision, but it needs the eigenbasis in memory.
  B. `resona.apply(matvec, lambda lam: 1/(lam + σ), b)`: the resolvent action
     by k Lanczos steps, matrix-free, k matvecs per right-hand side and no
     stored eigenvectors.

`resona.probe(matvec, N)` first reads the spectrum matrix-free (extreme
eigenvalues, trace, effective rank) to confirm the operator is well
conditioned, which is what makes the Krylov path converge quickly.

For this moderate-size, well-conditioned SPD operator both paths reach about
15 digits.  The precomputed eigenbasis is faster per solve; `apply` needs no
O(N²) storage and works for operators too large to factorise.

Run:   python3 examples/spectral_phenomena/universal_solver.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
import time
import resona

rng = np.random.default_rng(42)

# operator: a random well-conditioned SPD matrix (Wishart plus a shift), so the
# Lanczos path of resona.apply converges quickly
N = 256
raw = rng.standard_normal((N, N))
A_dense = raw @ raw.T / N + 0.5 * np.eye(N)   # condition ~ 10

def matvec(v):
    return A_dense @ v

# precompute: full eigendecomposition (approach A)
t_pre = time.perf_counter()
lam_true, V = np.linalg.eigh(A_dense)
t_pre = time.perf_counter() - t_pre


def harvest_solve(b, sigma):
    """Solve from the precomputed eigenbasis (two products with V)."""
    c = V.T @ b
    c /= (lam_true + sigma)
    return V @ c


def naive_solve(b, sigma):
    """Baseline: O(N³) factorisation per problem."""
    return np.linalg.solve(A_dense + sigma * np.eye(N), b)


# matrix-free spectral read
t_probe = time.perf_counter()
s = resona.probe(matvec, N, krylov_dim=64, probes=10)
t_probe = time.perf_counter() - t_probe

lam_min_r, lam_max_r = s.extreme()
er = s.effective_rank()
tr1 = s.moment(1)   # Tr(A)

# test problems
n_harvest = 10_000
sigmas = rng.uniform(0.05, 0.50, n_harvest)   # small positive shifts
bs = rng.standard_normal((n_harvest, N))

# approach A, timed
t_harvest = time.perf_counter()
sols_harvest = np.array([harvest_solve(bs[i], sigmas[i]) for i in range(n_harvest)])
t_harvest = time.perf_counter() - t_harvest

# naive solve on a subsample
n_check = 100
t_naive = time.perf_counter()
sols_naive = np.array([naive_solve(bs[i], sigmas[i]) for i in range(n_check)])
t_naive = time.perf_counter() - t_naive

# errors against the naive solve
rel_errors = np.array([
    np.linalg.norm(sols_harvest[i] - sols_naive[i]) /
    (np.linalg.norm(sols_naive[i]) + 1e-300)
    for i in range(n_check)
])
speedup_harvest = (t_naive / n_check * n_harvest) / max(t_harvest, 1e-15)

# approach B: resona.apply resolvent (matrix-free, no eigenvectors stored)
k_krylov = 80
resona_errs = []
t_resona_start = time.perf_counter()
for i in range(50):
    sig_i = float(sigmas[i])
    r = resona.apply(matvec, lambda lam, s=sig_i: 1.0 / (lam + s),
                     bs[i], k=k_krylov, hermitian=True)
    ref = sols_naive[min(i, n_check - 1)]
    resona_errs.append(
        np.linalg.norm(r - harvest_solve(bs[i], sig_i)) /
        (np.linalg.norm(harvest_solve(bs[i], sig_i)) + 1e-300)
    )
t_resona_50 = time.perf_counter() - t_resona_start

# report
if __name__ == "__main__":
    print("=" * 70)
    print("Many shifted solves from one precomputation")
    print("=" * 70)
    print(f"\n  Operator: random SPD N={N}  λ∈[{lam_true[0]:.3f}, {lam_true[-1]:.3f}]"
          f"  cond≈{lam_true[-1]/lam_true[0]:.1f}")

    print(f"\n  Precomputation (paid once):")
    print(f"    Eigendecomposition:         {t_pre*1000:.1f} ms   (dense, O(N³))")
    print(f"    resona matrix-free probe:   {t_probe*1000:.1f} ms   (O(probes·k·N))")
    print(f"    resona λ range:   [{lam_min_r:.3f}, {lam_max_r:.3f}]  (exact: [{lam_true[0]:.3f}, {lam_true[-1]:.3f}])")
    print(f"    resona Tr(A):     {tr1:.3f}  (exact: {np.trace(A_dense):.3f})")
    print(f"    resona eff.rank:  {er:.1f}  of {N} modes")

    print(f"\n  {n_harvest:,} solves (A+σI)u=b, varying b and σ:")
    print(f"    Eigenbasis ({n_harvest:,} solves): {t_harvest*1000:.1f} ms  "
          f"({t_harvest/n_harvest*1e6:.2f} µs/solve)")
    print(f"    Naive      ({n_check} solves):    {t_naive*1000:.1f} ms  "
          f"({t_naive/n_check*1e3:.2f} ms/solve)")
    print(f"    Projected speedup ({n_harvest:,} solves):  {speedup_harvest:.0f}x")
    print(f"    Eigenbasis rel. error, median: {np.median(rel_errors):.2e}")
    print(f"    Eigenbasis rel. error, max:    {np.max(rel_errors):.2e}")
    frac = np.mean(rel_errors < 1e-10) * 100
    print(f"    Fraction with err < 1e-10:   {frac:.0f}%")

    print(f"\n  resona.apply matrix-free resolvent (50 random pairs, k={k_krylov}):")
    print(f"    Time for 50 solves:          {t_resona_50*1000:.1f} ms  "
          f"({t_resona_50/50*1e3:.2f} ms/solve)")
    print(f"    Relative error, median:      {np.median(resona_errs):.2e}")
    print(f"    Relative error, max:         {np.max(resona_errs):.2e}")

    print("\n" + "=" * 70)
    print(f"  Eigenbasis computed once ({t_pre*1000:.0f} ms).")
    print(f"  {n_harvest:,} resolvent solves run at {t_harvest/n_harvest*1e6:.1f} µs each")
    print(f"  ({speedup_harvest:.0f}x faster than re-solving), relative error {np.median(rel_errors):.1e}.")
    print(f"  resona.apply gives the resolvent action matrix-free, without forming or")
    print(f"  storing eigenvectors: k={k_krylov} matvecs per RHS, error {np.median(resona_errs):.1e}.")
    print(f"  Trade-off: the stored eigenbasis is faster per solve; resona.apply needs no O(N²) storage.")
    print("=" * 70)
