"""
Recover edge weights of a path graph from the low end of its Laplacian spectrum.

Problem: given the graph topology and the first K nonzero eigenvalues of a weighted
Laplacian, find M edge weights that reproduce them. lambda(w) is smooth in w but
not linear, so we iterate.

Method: at each step compute K eigenpairs once and form the exact Jacobian
J[k, e] = d lambda_k / d w_e = v_k^T (dL/dw_e) v_k (Hellmann-Feynman) with
dynamics.response_kernel_from_eigenbasis. The Gauss-Newton step comes from
dynamics.design_perturbation, a regularized SVD inverse of J that never forms the
normal equations J^T J (which would square the condition number).

Baseline: scipy.optimize.least_squares with a two-point finite-difference
Jacobian, which costs about M + 1 eigensolves per step.

What the run shows: the analytical Jacobian drives the K fitted eigenvalues to
rounding level, while the finite-difference baseline stalls at the starting error
(least_squares stops early, so its eigensolve count is far below the theoretical
M + 1 per step). Matching K = 10 of 79 eigenvalues does not determine the 79
weights: both methods end about as far from the true weights as they started,
and the operator.probe fingerprint of the full spectrum (largest eigenvalue,
effective rank) shows that the unfitted part of the spectrum differs from the
truth. The example is about fitting the controlled modes, not identifiability.

Run:  python3 examples/graphs/edge_weight_recovery.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.optimize import least_squares
import resona
from resona import dynamics  # spectral Jacobian W[k,e] = v_k^T B_e v_k and its regularized inverse

rng = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Helpers: path-graph Laplacian, edge Laplacians
# ---------------------------------------------------------------------------

def path_laplacian(N: int, w: np.ndarray) -> sparse.csr_matrix:
    M = N - 1
    assert len(w) == M
    r = list(range(M)) + list(range(1, N))
    c = list(range(1, N)) + list(range(M))
    off = np.concatenate([-w, -w])
    deg = np.zeros(N)
    for i in range(M):
        deg[i] += w[i]; deg[i + 1] += w[i]
    return (sparse.diags(deg) + sparse.csr_matrix((off, (r, c)), shape=(N, N))).tocsr()


def edge_laplacian_matvec(N: int, i: int, v: np.ndarray) -> np.ndarray:
    """(dL/dw_i) @ v: the rank-2 update for edge (i, i+1). No matrix formed."""
    out = np.zeros(N)
    out[i]     += v[i] - v[i + 1]
    out[i + 1] += v[i + 1] - v[i]
    return out


def get_spectrum(N: int, w: np.ndarray, K: int, tol: float = 1e-9):
    L = path_laplacian(N, w)
    vals, vecs = eigsh(L, k=K + 1, which="SM", tol=tol)
    idx = np.argsort(vals)
    return vals[idx][1:K + 1], vecs[:, idx][:, 1:K + 1]


# ---------------------------------------------------------------------------
# HF-Jacobian recovery
# ---------------------------------------------------------------------------

def hf_recovery(N: int, K: int, lam_target: np.ndarray, w_init: np.ndarray,
                steps: int = 40, alpha: float = 0.05):
    M = N - 1
    w = w_init.copy()
    eig_count = 0
    errors = []

    for _ in range(steps):
        lam, phi = get_spectrum(N, w, K)
        eig_count += 1
        res = lam - lam_target
        errors.append(float(np.max(np.abs(res))))

        # Analytical Jacobian: W[k,e] = v_k^T (dL/dw_e) v_k
        J = dynamics.response_kernel_from_eigenbasis(phi, [lambda v, e=e: edge_laplacian_matvec(N, e, v) for e in range(M)])

        # Gauss-Newton step from the regularized inverse of the spectral Jacobian.
        # Its SVD form dw = Σ s/(s²+reg·s²ₘₐₓ)·(uᵀres)·v solves the least-squares
        # step without forming the ill-conditioned normal equations JᵀJ.
        dw = dynamics.design_perturbation(J, res, reg=1e-6)
        w = np.clip(w - dw, 0.05, 5.0)

    return w, eig_count, errors


# ---------------------------------------------------------------------------
# FD baseline via scipy.optimize.least_squares
# ---------------------------------------------------------------------------

def fd_recovery(N: int, K: int, lam_target: np.ndarray, w_init: np.ndarray,
                max_nfev: int = 120):
    eig_count = [0]
    errors = []

    def residual(w):
        lam, _ = get_spectrum(N, w, K, tol=1e-7)
        eig_count[0] += 1
        res = lam - lam_target
        errors.append(float(np.max(np.abs(res))))
        return res

    result = least_squares(
        residual, w_init.copy(),
        method="trf", jac="2-point",
        bounds=(0.05, 5.0),
        max_nfev=max_nfev,
        xtol=1e-8, ftol=1e-8,
    )
    return result.x, eig_count[0], errors


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

N = 80    # path-graph nodes
K = 10    # eigenvalues to match
M = N - 1 # edges

print("=" * 72)
print(f"Edge weight recovery: HF Jacobian vs FD baseline  (N={N}, K={K}, M={M})")
print("=" * 72)

# Ground truth
w_true = 1.0 + 0.3 * rng.standard_normal(M)
w_true = np.clip(w_true, 0.1, 3.0)
lam_target, _ = get_spectrum(N, w_true, K)
print(f"\n  Target spectrum (first {K} non-zero eigs): [{lam_target[0]:.4f}, ..., {lam_target[-1]:.4f}]")

w_init = np.ones(M)
init_param_err = float(np.linalg.norm(w_init - w_true))

# --- HF recovery ---
t0 = time.perf_counter()
w_hf, hf_eigs, hf_errs = hf_recovery(N, K, lam_target, w_init, steps=40, alpha=0.05)
hf_ms = (time.perf_counter() - t0) * 1000

lam_hf, _ = get_spectrum(N, w_hf, K); hf_eigs += 1
hf_spec_err = float(np.max(np.abs(lam_hf - lam_target)))
hf_param_err = float(np.linalg.norm(w_hf - w_true))

# --- FD baseline ---
t0 = time.perf_counter()
w_fd, fd_eigs, fd_errs = fd_recovery(N, K, lam_target, w_init, max_nfev=120)
fd_ms = (time.perf_counter() - t0) * 1000

lam_fd, _ = get_spectrum(N, w_fd, K); fd_eigs += 1
fd_spec_err = float(np.max(np.abs(lam_fd - lam_target)))
fd_param_err = float(np.linalg.norm(w_fd - w_true))

speedup_time = fd_ms / max(hf_ms, 1e-9)
speedup_eigs = fd_eigs / max(hf_eigs, 1)

print(f"\n  {'Method':<28} {'Eigsolves':>10} {'Time ms':>9} {'Spec err':>10} {'Param L2':>10}")
print("  " + "-" * 70)
print(f"  {'HF Jacobian (Gauss-Newton)':<28} {hf_eigs:>10} {hf_ms:>9.1f} {hf_spec_err:>10.3e} {hf_param_err:>10.3e}")
print(f"  {'FD (least_squares 2-point)':<28} {fd_eigs:>10} {fd_ms:>9.1f} {fd_spec_err:>10.3e} {fd_param_err:>10.3e}")
print(f"\n  Eigensolve reduction : {speedup_eigs:.1f}x  ({fd_eigs} vs {hf_eigs})")
print(f"  Wall-time speedup    : {speedup_time:.1f}x  ({fd_ms:.0f}ms vs {hf_ms:.0f}ms)")
print(f"  FD Jacobian cost per step : ~{M}+1 eigsolves (one per edge perturbation)")
print(f"  HF Jacobian cost per step : 1 eigsolve + {K}·{M} cheap dot products")

print(f"\n  Convergence (max |Δλ|):")
print(f"    HF steps 1→{len(hf_errs)}: {hf_errs[0]:.3e} → {hf_errs[-1]:.3e}")
print(f"    FD steps 1→{min(len(fd_errs),10)}: {fd_errs[0]:.3e} → {fd_errs[min(len(fd_errs)-1,9)]:.3e}")

# ---------------------------------------------------------------------------
# spectral fingerprint of the full operator (beyond the K fitted modes)
# ---------------------------------------------------------------------------

print(f"\n  operator.probe fingerprint of the full spectrum (beyond the fitted K modes):")
for label, ww in [("True", w_true), ("HF recovered", w_hf), ("FD recovered", w_fd)]:
    Lw = path_laplacian(N, ww)
    mv = lambda v, L=Lw: L @ v
    s = resona.probe(mv, N, krylov_dim=48, probes=12)
    lo, hi = s.extreme()
    eff_r = s.effective_rank()
    print(f"    {label:<16}: support=[{lo:.4f},{hi:.5f}], eff_rank={eff_r:.1f}")

print()
acc_ratio = fd_spec_err / max(hf_spec_err, 1e-15)
print("=" * 72)
print(f"  HF used {speedup_eigs:.1f}x fewer eigensolves than FD ({fd_eigs} vs {hf_eigs}).")
print(f"  Spectral errors: HF={hf_spec_err:.2e} vs FD={fd_spec_err:.2e} (FD error / HF error = {acc_ratio:.0f}x).")
print(f"  FD terminates early (scipy convergence); theoretical ratio per step = {M}+1 = {M+1}x.")
print(f"  Weight error stays near its start {init_param_err:.2f} (HF {hf_param_err:.2f}, FD {fd_param_err:.2f}): K={K} eigenvalues")
print(f"  do not determine M={M} weights, and the fingerprint shows the unfitted spectrum differs.")
print("=" * 72)
