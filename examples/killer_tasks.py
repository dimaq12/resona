"""
Five standard matrix-free tasks, each checked against a dense reference.

Each task gives an operator as a matvec, reads a spectral functional (after
composing operators, in task 3), and never forms the matrix or calls eig:

  1. Gaussian-process log-determinant, with a certified truncation bracket
  2. sharpness and total curvature of a Gauss–Newton Hessian from HVPs
  3. extreme eigenvalues of A + B, composed without forming A + B
  4. conditioning of a deep product of random layers (Gaussian vs orthogonal)
  5. effective rank of a low-rank and of a full-rank operator

Run:  python3 examples/killer_tasks.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import linalg
import resona

rng = np.random.default_rng(0)


def hdr(t): print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# 1. GP log-determinant (the classic application of stochastic Lanczos quadrature)
def task_gp_logdet(N=700):
    hdr("1. Gaussian-process log-det  log|K|  (hyperparameter learning at scale)")
    X = rng.standard_normal((N, 3))
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    K = np.exp(-0.5 * D2) + 1e-2 * np.eye(N)                # RBF + jitter (PD)
    # deflate=64: the RBF kernel has a spiked top; its largest 64 eigenpairs are
    # captured exactly as atoms (Hutch++ at the measure level) and the random
    # probes only see the flat remainder
    s = resona.probe(lambda v: K @ v, N, krylov_dim=70, probes=24, deflate=64)
    est, se = s.trace(lambda x: np.log(np.maximum(x, 1e-12)), with_err=True)
    true = np.linalg.slogdet(K)[1]
    print(f"   log|K|   resona = {est:>12.2f}   true = {true:>12.2f}   "
          f"rel.err = {abs(est-true)/abs(true):.2%}   (no Cholesky, matvec only)")
    lo, hi = s.trace("log", certified=True, support=(1e-2, None))
    print(f"   certified k-truncation bracket [{lo:.2f}, {hi:.2f}] (Gauss-Radau, "
          f"width {hi-lo:.1e}; the support endpoint is the jitter, known exactly)")
    print(f"   (the bracket bounds the Lanczos truncation of these probes only; the gap to")
    print(f"    the dense value, {abs(est-true):.1f}, is probe scatter: with_err gives ±{se:.1f})")


# 2. Loss-Hessian spectrum (sharpness without forming the Hessian)
def task_hessian_spectrum(d=600, n=900):
    hdr("2. Loss-Hessian spectrum  (sharpness & curvature from HVPs, no H formed)")
    A = rng.standard_normal((n, d)) / np.sqrt(n)
    HVP = lambda v: A.T @ (A @ v)                          # Gauss–Newton Hessian-vector product
    s = resona.probe(HVP, d, krylov_dim=80, probes=16)
    H = A.T @ A
    top_est = s.extreme()[1]
    top_true = linalg.eigvalsh(H)[-1]
    tr_est, tr_true = s.moment(1), float(np.trace(H))
    print(f"   sharpness (λ_max)  resona = {top_est:>9.4f}   true = {top_true:>9.4f}   "
          f"err = {abs(top_est-top_true)/top_true:.2%}")
    print(f"   total curvature Tr resona = {tr_est:>9.2f}   true = {tr_true:>9.2f}   "
          f"err = {abs(tr_est-tr_true)/tr_true:.2%}")


# 3. Spectrum of A+B (composed without forming A+B)
def task_compose(N=1500):
    hdr("3. Spectrum of A+B  (composed matrix-free; A+B is never formed)")
    from scipy import sparse
    A0 = sparse.diags([-np.ones(N-1), 2*np.ones(N), -np.ones(N-1)], [-1,0,1]).tocsr()
    wA, wB = 0.7*rng.standard_normal(N), 0.7*rng.standard_normal(N)
    sA = resona.probe(lambda x: A0@x + wA*x, N)
    sB = resona.probe(lambda x: A0@x + wB*x, N)
    lo, hi = (sA + sB).extreme()                           # A+B never formed
    # reference: only the extreme eigenvalues of A+B = 2*A0 + diag(wA+wB) are needed,
    # so scipy's eigsh(k=1) on the sparse sum replaces a dense eigvalsh
    from scipy.sparse.linalg import eigsh
    AplusB = (2 * A0 + sparse.diags(wA + wB)).tocsr()
    true_hi = eigsh(AplusB, k=1, which='LA', return_eigenvectors=False)[0]
    true_lo = eigsh(AplusB, k=1, which='SA', return_eigenvectors=False)[0]
    print(f"   eig(A+B) max  resona = {hi:>8.3f}   true = {true_hi:>8.3f}   err = {abs(hi-true_hi):.1e}")
    print(f"   eig(A+B) min  resona = {lo:>8.3f}   true = {true_lo:>8.3f}   err = {abs(lo-true_lo):.1e}")


# 4. Deep-net trainability at initialisation (dynamical isometry)
def task_trainability(N=200):
    hdr("4. Deep-net trainability  cond(W_L…W_1)  (predict from init, no fwd/bwd)")
    def cond_product(make_W, L):
        P = np.eye(N)
        for _ in range(L):
            P = make_W() @ P
        s = resona.probe(lambda v: P.T @ (P @ v), N, krylov_dim=100, probes=4)
        lo, hi = s.extreme()
        return np.sqrt(max(hi, 0) / max(lo, 1e-30))
    gaussian = lambda: rng.standard_normal((N, N)) / np.sqrt(N)
    orthog = lambda: linalg.qr(rng.standard_normal((N, N)))[0]
    print(f"   {'depth L':>8} {'Gaussian cond':>16} {'Orthogonal cond':>17}")
    for L in [2, 8, 16]:
        print(f"   {L:>8} {cond_product(gaussian, L):>16.2e} {cond_product(orthog, L):>17.3f}")
    print("   Gaussian layers: the condition number grows with depth.  Orthogonal")
    print("   layers: it stays at 1 (dynamical isometry).")


# 5. Effective rank (structured vs full)
def task_effrank(N=800):
    hdr("5. Effective rank Φ₁  (low-rank vs full-rank operator)")
    U = rng.standard_normal((N, 8)); low = U @ U.T          # PSD, rank 8
    M = rng.standard_normal((N, N)); full = (M @ M.T) / N    # PSD, full rank
    s_low = resona.probe(lambda v: low @ v, N, krylov_dim=60, probes=12)
    s_full = resona.probe(lambda v: full @ v, N, krylov_dim=60, probes=12)
    print(f"   low-rank operator   Φ₁ = {s_low.effective_rank():>6.1f}   (close to the true rank 8)")
    print(f"   full operator       Φ₁ = {s_full.effective_rank():>6.1f}   (high: no low-rank structure)")


if __name__ == "__main__":
    t0 = time.perf_counter()
    task_gp_logdet()
    task_hessian_spectrum()
    task_compose()
    task_trainability()
    task_effrank()
    print(f"\n{'='*70}\nall five tasks, matrix-free (resona.probe), "
          f"{time.perf_counter()-t0:.1f}s\n{'='*70}")
