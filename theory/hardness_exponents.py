"""hardness_exponents.py: cost exponents at two kinds of singularity.

Working hypothesis (FRONTIER.md, Section 4): the cost of computing a quantity
near the non-removable singular set scales as dist^{-b}, with b fixed by the
analytic type of the singularity.  Two measurements:

  (A) Non-Hermitian, exceptional point of order q.  The eigenvalue condition
      number (an algorithm-independent lower bound on the cost) diverges as
      dist^{-(1 - 1/q)}.  The companion family lambda^q = s has an exact order-q
      exceptional point at s = 0; the splitting s^{1/q} confirms the order.

  (B) Hermitian, continuum edge.  The number of Lanczos iterations needed to
      resolve an eigenvalue a gap g above a dense bulk; the square-root edge
      predicts g^{-1/2}.  This is an iteration count, not a conditioning bound.

Result: b_q = 1 - 1/q for the conditioning at an order-q exceptional point,
and about 1/2 (measured 0.434) for the Lanczos count at the edge.

Status.  Neither exponent is new: the splitting s^{1/q} and the conditioning
s^{-(1-1/q)} are classical perturbation theory (Vishik and Lyusternik,
Lidskii), and the Krylov rate at an edge follows from Kaniel, Paige and Saad.
What is measured here is that one exponent, set by the singularity type,
appears in both a conditioning bound and an iteration count.  The two-parameter
stratification is measured in catastrophe_hardness.py; a rigorous lower bound
is open.

Run:  python3 theory/hardness_exponents.py      (a few seconds)
"""
import numpy as np

rng = np.random.default_rng(0)


# ── (A) exceptional point of order q: conditioning exponent ──
def companion_EP(q, s):
    """q×q: superdiagonal ones + s in the corner → char. poly λ^q = s (order-q EP)."""
    H = np.diag(np.ones(q - 1), 1).astype(complex)
    H[q - 1, 0] = s
    return H


def eig_conditioning(H):
    lam, X = np.linalg.eig(H)
    Xi = np.linalg.inv(X)
    kappa = np.array([np.linalg.norm(X[:, i]) * np.linalg.norm(Xi[i, :])
                      for i in range(len(lam))])      # Wilkinson cond. (y_i^H x_i = 1)
    return lam, kappa


# ── (B) Hermitian continuum edge: Lanczos iterations to resolve the edge eigenvalue ──
def lanczos_iters(d, target, eps=1e-8, kmax=6000):
    N = len(d); v = rng.standard_normal(N); v /= np.linalg.norm(v)
    V = np.zeros((N, kmax)); al = np.zeros(kmax); be = np.zeros(kmax)
    q = v.copy(); V[:, 0] = q; qp = np.zeros(N); b = 0.0
    for j in range(kmax):
        w = d * q - b * qp; al[j] = q @ w; w = w - al[j] * q
        w -= V[:, :j + 1] @ (V[:, :j + 1].T @ w)
        m = j + 1
        T = np.diag(al[:m]) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1)
        if abs(np.linalg.eigvalsh(T)[-1] - target) < eps:
            return m
        if j < kmax - 1:
            b = np.linalg.norm(w)
            if b < 1e-13:
                return m
            be[j] = b; qp, q = q, w / b; V[:, j + 1] = q
    return kmax


if __name__ == "__main__":
    print("=" * 72)
    print("HARDNESS EXPONENTS: is the cost of an answer quantized by singularity type?")
    print("=" * 72)

    print("\n  (A) order-q exceptional point: eigenvalue conditioning (algorithm-free):")
    print(f"      {'q':>3} {'splitting exp':>14} {'(1/q)':>7} {'cond. exp b':>13} {'(1−1/q)':>9}")
    ss = np.geomspace(1e-3, 1e-9, 13)
    for q in (2, 3, 4, 5):
        sp = [np.max(np.abs((l := eig_conditioning(companion_EP(q, s)))[0] - l[0].mean()))
              for s in ss]
        cd = [eig_conditioning(companion_EP(q, s))[1].max() for s in ss]
        a = np.polyfit(np.log(ss), np.log(sp), 1)[0]
        b = -np.polyfit(np.log(ss), np.log(cd), 1)[0]
        print(f"      {q:>3} {a:>14.4f} {1/q:>7.4f} {b:>13.4f} {1-1/q:>9.4f}")

    print("\n  (B) Hermitian continuum edge: actual Lanczos iterations vs gap g:")
    N = 3000
    gaps = np.geomspace(0.2, 2e-3, 8)
    its = np.array([lanczos_iters(np.concatenate([np.linspace(0, 1 - g, N - 1), [1.0]]), 1.0)
                    for g in gaps], float)
    bedge = -np.polyfit(np.log(gaps), np.log(its), 1)[0]
    for g, n in zip(gaps, its):
        print(f"      gap={g:.1e}  iters={int(n)}")
    print(f"      → iters ~ gap^(−{bedge:.3f})   (square-root edge: 1/2)")

    print("\n" + "=" * 72)
    print("  b_q = 1 − 1/q for EP conditioning; about 1/2 for the Krylov edge (the q=2")
    print("  class): one exponent set by the singularity type, two mechanisms.  The")
    print("  exponents are classical; the common law is the hypothesis.  Not done")
    print("  here: multi-parameter strata (catastrophe_hardness.py), a lower bound.")
    print("=" * 72)
