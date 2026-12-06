"""free_prob_bridge.py: moments, free cumulants and free additivity.

The moments m_p = tau(A^p) are the distribution of A; the Cauchy transform
G(z) = tau((z - A)^{-1}) = sum_p m_p / z^{p+1} is their generating function.
The coordinates in which free addition is linear are the free cumulants
kappa_n (Voiculescu, Speicher):

        kappa_n(A boxplus B) = kappa_n(A) + kappa_n(B)      (A, B free).

Their generating function is the R-transform, R(z) = G^{-1}(z) - 1/z.  For
a pair that is not free the mixed moments carry eigenbasis information that
the two spectra do not determine, and additivity fails.

The script: (1) inverts moments to free cumulants through M(z) = C(z M(z)) and
checks the semicircle (kappa = (0, 1, 0, 0, 0)); (2) checks additivity for a
Haar-rotated pair, where it holds up to finite-N corrections (2.8e-2 at
N = 2500 for n <= 5); (3) shows it fail for B = A, where kappa_n(2A) = 2^n kappa_n(A).

Run:  python3 theory/free_prob_bridge.py      (about 1 to 2 min)
"""
import numpy as np

rng = np.random.default_rng(11)


def moments(M, K):
    """Normalized moments m_p = Tr(M^p)/N, p=1..K."""
    N = M.shape[0]
    out = []
    P = np.eye(N)
    for _ in range(K):
        P = P @ M
        out.append(float(np.trace(P)) / N)
    return out


def free_cumulants(m):
    """Free cumulants κ_1..κ_K from moments m_1..m_K via M(z)=C(zM(z)):
        κ_n = m_n - Σ_{k=1}^{n-1} κ_k · [z^{n-k}] M(z)^k ,   M(z)=1+Σ m_j z^j."""
    K = len(m)
    Mc = np.array([1.0] + list(m))          # coeffs of M(z), z^0..z^K
    kappa = np.zeros(K + 1)                  # 1-indexed
    for n in range(1, K + 1):
        s = 0.0
        Mk = np.array([1.0])                 # M(z)^0
        for k in range(1, n):
            Mk = np.convolve(Mk, Mc)         # M(z)^k
            idx = n - k
            s += kappa[k] * (Mk[idx] if idx < len(Mk) else 0.0)
        kappa[n] = m[n - 1] - s
    return kappa[1:]


def haar_orthogonal(N):
    Q, R = np.linalg.qr(rng.standard_normal((N, N)))
    return Q * np.sign(np.diag(R))


if __name__ == "__main__":
    K = 5
    print("=" * 75)
    print("SANITY: free cumulants of the semicircle (Wigner): expect (0,1,0,0,0)")
    print("=" * 75)
    N = 3000
    G = rng.standard_normal((N, N)); W = (G + G.T) / np.sqrt(2 * N)   # semicircle, var 1
    ks = free_cumulants(moments(W, K))
    print("  κ =", np.array2string(ks, precision=3, suppress_small=True),
          "  (κ_2≈1, rest≈0: free cumulants of a semicircle)\n")

    # A with NON-trivial higher cumulants: 3-point spectrum
    N = 2500
    spec = rng.choice([-1.5, 0.3, 1.4], size=N)
    A = np.diag(spec)
    mA = moments(A, K); kA = free_cumulants(mA)

    print("=" * 75)
    print("FREE pair:  B = Q A Qᵀ  (Haar Q)  →  A, B asymptotically FREE")
    print("=" * 75)
    Q = haar_orthogonal(N)
    Bf = Q @ A @ Q.T
    kBf = free_cumulants(moments(Bf, K))
    kSf = free_cumulants(moments(A + Bf, K))
    print(f"  {'n':>2} {'κ_n(A)':>10} {'κ_n(B)':>10} {'κ_n(A)+κ_n(B)':>14} {'κ_n(A+B)':>12} {'err':>9}")
    for n in range(K):
        add = kA[n] + kBf[n]
        print(f"  {n+1:>2} {kA[n]:>10.4f} {kBf[n]:>10.4f} {add:>14.4f} {kSf[n]:>12.4f} "
              f"{abs(add-kSf[n]):>9.1e}")
    err_free = max(abs(kA[n] + kBf[n] - kSf[n]) for n in range(1, K))
    print(f"\n  FREE additivity κ_n(A+B)=κ_n(A)+κ_n(B) holds to {err_free:.1e} "
          f"(O(1/N) freeness corrections).")
    print(f"  => composition is EXACTLY addition in free-cumulant coordinates.\n")

    print("=" * 75)
    print("NON-FREE pair:  B = A  (same eigenbasis)  →  NOT free.  A+B = 2A")
    print("=" * 75)
    kSn = free_cumulants(moments(A + A, K))
    print(f"  {'n':>2} {'κ_n(A)+κ_n(A)=2κ_n':>18} {'κ_n(2A)=2^n κ_n':>16} {'κ_n(A+B) actual':>16}")
    for n in range(K):
        print(f"  {n+1:>2} {2*kA[n]:>18.4f} {(2**(n+1))*kA[n]:>16.4f} {kSn[n]:>16.4f}")
    defect = max(abs(2 * kA[n] - kSn[n]) for n in range(1, K))
    print(f"\n  free additivity FAILS: κ_n(2A)=2^n κ_n(A) ≠ 2 κ_n(A).  defect = {defect:.2f}")
    print(f"  the freeness defect: the eigenbasis correlation, carried by the")
    print(f"  cross-moments that the two spectra do not determine.\n")

    print("=" * 75)
    print("VERDICT")
    print("=" * 75)
    print(f"  free cumulants linearise addition of free pairs (finite-N error {err_free:.1e}).")
    print(f"  the R-transform (resolvent side) is the generating function of the cumulants.")
    print(f"  for a non-free pair the residue is the freeness defect ({defect:.1f}): the")
    print(f"  relative orientation of the eigenbases, which the spectra do not record.")
    print("=" * 75)
