"""
sculpting_eigenvalues.py: an inverse eigenvalue problem at N = 100 000.

Given a target for m chosen eigenvalues, find parameters k of a large sparse
parametric operator

        A(k) = A0 + Σ_e k_e B_e

so that those m eigenvalues hit the target to high precision.

The tool is the Hellmann–Feynman Jacobian

        W[i,e] = ∂λ_i/∂k_e = v_iᵀ B_e v_i      (dynamics.response_kernel_from_eigenbasis)

and its regularized SVD inverse step

        dk = design_perturbation(W, λ_target − λ_current, reg)   (dynamics.design_perturbation)

The m tracked eigenpairs come from scipy.sparse.linalg.eigsh (shift-invert) on
the sparse A(k), never from a dense O(N³) eigh.  Gauss–Newton recomputes W at
each new k until the m eigenvalues land on the target.

The family is a discrete Schrödinger operator A(k) = T0 + V_harm + diag(k):
fixed hopping, a fixed confining well, and a tunable on-site potential at M
sites.  Each B_e is a single-site projector, so W[i,e] = v_i[e]² > 0 and every
tracked mode is controllable.  A bare graph Laplacian does not work: its zero
eigenvalue has a constant eigenvector with ∂λ/∂k ≡ 0, so that mode cannot be
moved and the inverse step blows up.

Scope.  Only the m tracked eigenvalues are designed, not all N.  There are many
more parameters than targets, so infinitely many k hit the target; the Tikhonov
term in design_perturbation picks the minimum-norm one.  The other N − m
eigenvalues move freely and are not controlled.  Dense numpy is used only for
the ground-truth check at small N.

Run:  python3 examples/wild/sculpting_eigenvalues.py
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from resona.dynamics import response_kernel_from_eigenbasis, design_perturbation


# The sparse parametric family: a 1-D discrete Schrödinger operator with a
# tunable on-site potential (the classic discrete inverse eigenvalue problem).
#
#   A(k) = T0 + V_harm + Σ_i k_i B_i ,   B_i = diag(e_i)  (the i-th site projector)
#
#   T0   : fixed hopping, the discrete Laplacian tridiag(−1, 2, −1).
#   k_i  : the tunable on-site potential at site i.
#
# A graph Laplacian would carry an exact 0 eigenvalue with a constant
# eigenvector, for which every row ∂λ/∂k_e = (v_e − v_{e+1})² vanishes: that
# mode cannot be controlled.  The Schrödinger potential has no such null mode,
# and W[mode, i] = v_mode[i]² > 0 for every site.
#
# A(k) is tridiagonal and assembled in O(N); the B_i are passed unchanged to
# response_kernel_from_eigenbasis.
def site_projector(N, i):
    """Sparse single-site diagonal projector B_i = diag(e_i)."""
    return sp.csr_matrix(([1.0], ([i], [i])), shape=(N, N))


# Fixed harmonic confining potential (a discrete quantum oscillator).  Its low
# modes are nearly equally spaced (≈ Ω(n+½)) and well separated, so eigsh
# resolves the bottom band quickly, and they are localized near the centre
# (oscillator length ℓ = Ω^{-1/2}).
_OMEGA = 0.02


def background_potential(N):
    c = (N - 1) / 2.0
    x = np.arange(N) - c
    return 0.5 * _OMEGA ** 2 * x ** 2


def build(N, sites, k):
    """Assemble A(k) = T0 + V_harm + Σ_i k_i diag(e_{site_i}) as a tridiagonal matrix.

    O(N) per assembly; the M tunable parameters k put on-site potentials at the
    chosen `sites`."""
    diag = 2.0 + background_potential(N)
    diag[sites] += np.asarray(k, float)
    off = -np.ones(N - 1)
    return sp.diags([off, diag, off], [-1, 0, 1], format="csc")


def tracked_modes_matfree(A, m, sigma):
    """The m bottom eigenpairs of sparse A by shift-invert Lanczos (ARPACK).

    Shift-invert at `sigma`, just below the baseline band bottom, converges in a
    few iterations although the band gaps are only about 0.02; plain 'SA'
    Lanczos is slow on this clustered band.  sigma stays valid because the design
    only lifts the tracked modes.  Returns (vals[m], vecs[N,m]) sorted ascending."""
    vals, vecs = eigsh(A.tocsc(), k=m, sigma=sigma, which="LM")
    o = np.argsort(vals)
    return vals[o], vecs[:, o]


# Gauss–Newton inverse eigenvalue solve.
def sculpt(N, sites, Bs, lam_target, k0, sigma, reg=1e-6, iters=40, tol=1e-12):
    """Drive the m bottom eigenvalues of A(k) onto lam_target.

    Each step:
      1. eigsh gives (λ_current, V) for the m tracked modes;
      2. W = response_kernel_from_eigenbasis(V, Bs), the Hellmann–Feynman Jacobian;
      3. dk = design_perturbation(W, λ_target − λ_current, reg), the regularized inverse;
      4. k += step·dk, with a back-tracking line search: W is a first-order
         response and can over-predict on a large first step, so the largest
         fraction of dk that decreases the residual is accepted.
    Returns (k, history, lam) where history[i] = max|λ − λ_target| after step i.
    """
    m = len(lam_target)
    k = np.array(k0, float)
    history = []
    A = build(N, sites, k)
    lam, V = tracked_modes_matfree(A, m, sigma)
    for _ in range(iters):
        resid = lam_target - lam
        rnorm = float(np.max(np.abs(resid)))
        history.append(rnorm)
        if rnorm < tol:
            break
        W = response_kernel_from_eigenbasis(V, Bs)    # (m, M) spectral Jacobian
        dk = design_perturbation(W, resid, reg=reg)   # regularized SVD inverse step
        step = 1.0
        for _bt in range(30):
            A_try = build(N, sites, k + step * dk)
            lam_t, V_t = tracked_modes_matfree(A_try, m, sigma)
            if np.max(np.abs(lam_target - lam_t)) < rnorm:
                break
            step *= 0.5
        k = k + step * dk
        lam, V = lam_t, V_t
    history.append(float(np.max(np.abs(lam_target - lam))))
    return k, np.array(history), lam


def main():
    rc = 0
    print("=" * 74)
    print("Sculpting eigenvalues: an inverse eigenvalue problem at scale")
    print("=" * 74)

    m = 6

    # The sparse parametric family.
    N = 100000                           # full operator dimension
    sigma = -0.05                        # shift just below the baseline band bottom
    # The bottom modes of the confining well live in a window of about 210 sites
    # around the centre (oscillator length ℓ = Ω^{-1/2}).  The tunable potentials
    # must sit where the modes live to control them, so the M parameters are
    # placed in that central window.  Sites elsewhere have almost no overlap with
    # the modes, hence an almost zero Hellmann–Feynman row.
    c = (N - 1) // 2
    half = 130
    sites = np.arange(c - half, c + half + 1)      # central window
    M = len(sites)
    Bs = [site_projector(N, int(i)) for i in sites]
    A0 = build(N, sites, np.zeros(M))   # base discrete Schrödinger operator (k=0)
    print(f"\nFamily  A(k) = T0 + V_harm + Σ k_i diag(e_i)   (sparse discrete")
    print(f"        Schrödinger; T0 = tridiag(−1,2,−1), V_harm = ½Ω²(i−c)² confines)")
    print(f"   N = {N}   parameters M = {M} on-site potentials in the central window")
    print(f"   (where the bottom modes live); under-determined: M ≫ m={m}")
    print(f"   A(k) nnz = {A0.nnz} (tridiagonal)   each B_i nnz = 1")

    # The target: a chosen non-uniform ladder for the m bottom eigenvalues.  The
    # bare well gives a nearly uniform ladder; the target gaps are deliberately
    # uneven.
    lam0, _ = tracked_modes_matfree(A0, m, sigma)
    lam_target = lam0[0] + np.cumsum([0.0, 0.030, 0.060, 0.045, 0.090, 0.075])
    print(f"\nTarget spectrum (m={m} chosen bottom eigenvalues):")
    print("   ", np.array2string(lam_target, precision=6))
    print(f"\nBaseline (k=0) bottom-{m} eigenvalues:")
    print("   ", np.array2string(lam0, precision=6))
    print(f"   start residual max|λ0 − target| = {np.max(np.abs(lam0 - lam_target)):.4e}")

    print("\nGauss–Newton  (shift-invert eigsh + dynamics.response_kernel_from_eigenbasis / design_perturbation):")
    t0 = time.time()
    k, hist, lam_final = sculpt(N, sites, Bs, lam_target, np.zeros(M), sigma,
                                reg=1e-8, iters=60, tol=1e-13)
    t1 = time.time()
    for i, h in enumerate(hist):
        print(f"   step {i:2d}:  max|λ − target| = {h:.3e}")
    print(f"   ({t1 - t0:.1f}s wall, N={N}, M={M})")

    final_resid = float(np.max(np.abs(lam_final - lam_target)))
    print(f"\nAchieved bottom-{m} eigenvalues (eigsh on A(k)):")
    print("   ", np.array2string(lam_final, precision=8))
    print(f"Final residual  max|λ_achieved − λ_target| = {final_resid:.3e}")

    # Ground truth: tracked eigenvalues against a dense eigvalsh at small N,
    # with the same family, target construction and solver.
    print("\n" + "-" * 74)
    print("Cross-check at small N: tracked modes against dense eigvalsh")
    Ns = 400
    cs = (Ns - 1) // 2
    sites_s = np.arange(cs - half, cs + half + 1)   # same central window
    Ms = len(sites_s)
    Bss = [site_projector(Ns, int(i)) for i in sites_s]
    A0s = build(Ns, sites_s, np.zeros(Ms))
    lam0s, _ = tracked_modes_matfree(A0s, m, sigma)
    lam_target_s = lam0s[0] + np.cumsum([0.0, 0.030, 0.060, 0.045, 0.090, 0.075])
    ks, hists, lam_s = sculpt(Ns, sites_s, Bss, lam_target_s, np.zeros(Ms), sigma,
                              reg=1e-8, iters=60, tol=1e-13)
    As = build(Ns, sites_s, ks).toarray()        # dense, ground truth only
    lam_dense_all = np.linalg.eigvalsh(As)        # O(Ns³) reference
    lam_dense = np.sort(lam_dense_all)[:m]
    matfree_vs_dense = float(np.max(np.abs(lam_s - lam_dense)))
    resid_small = float(np.max(np.abs(lam_s - lam_target_s)))
    print(f"   N = {Ns}  (dense eigvalsh affordable here)")
    print(f"   tracked (eigsh)     : {np.array2string(lam_s, precision=8)}")
    print(f"   dense eigvalsh      : {np.array2string(lam_dense, precision=8)}")
    print(f"   max|tracked − dense| = {matfree_vs_dense:.3e}")
    print(f"   small-N final residual max|λ − target| = {resid_small:.3e}")

    # Scope: what is and is not controlled.
    print("\n" + "-" * 74)
    print("Scope:")
    n_untracked_moved = int(np.sum(lam_dense_all[m:] >
                                   np.sort(np.linalg.eigvalsh(A0s.toarray()))[m:] + 1e-9))
    print(f"   Only the {m} tracked eigenvalues were designed, not all {Ns}.")
    print(f"   M={Ms} parameters ≫ m={m} targets, so the inverse is under-determined;")
    print(f"   the Tikhonov term returns the minimum-norm k.  The other")
    print(f"   {Ns - m} eigenvalues move freely ({n_untracked_moved} of them shifted up).")

    print("\n" + "=" * 74)
    hit_large = final_resid < 1e-9
    agree = matfree_vs_dense < 1e-7
    if hit_large and agree:
        verdict = "target hit and verified"
    elif final_resid < 1e-5 and matfree_vs_dense < 1e-4:
        verdict = "target hit to moderate accuracy"
    else:
        verdict = "failed"
        rc = 1
    print(f"Verdict: {verdict}")
    print(f"   target hit at N={N}: max|λ_achieved − λ_target| = {final_resid:.3e}")
    print(f"   tracked vs dense (N={Ns})                      = {matfree_vs_dense:.3e}")
    print(f"   steps to converge (large N)                   = {len(hist) - 1}")
    print(f"   a dense full eigh at N={N} would cost O(N³) ≈ {N**3:.1e} flops")
    print("=" * 74)
    return rc


if __name__ == "__main__":
    import sys
    sys.exit(main())
