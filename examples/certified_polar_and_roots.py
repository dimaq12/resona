"""
Certified results: a batched polar decomposition and exact polynomial roots.

Part 1, polar decomposition with a Freivalds certificate.  `algebra.polar`
factors X = Q·P with Q orthonormal and P = V diag(s) Vᴴ positive semidefinite.
It accepts a stack (..., m, n) and returns the eigen-witness (V, s) together
with a certificate that the caller can recompute: with k = 30 Gaussian
probes r it checks s ≥ −τ, Vᴴ(V r) = r and X(V r) = Q(V(s ∘ r)), each
against a rounding bound taken from the operands' precision.  The cost is
O(k·(m + n)·r), much less than refactoring X.

Why the witness matters.  Flip the sign of one singular pair: Qf = Q − 2·u_j v_jᵀ
is still orthogonal, and with Pf = Qfᵀ X the product Qf·Pf reproduces X to
rounding.  A residual check ‖X − Qf Pf‖ cannot see the error.  But Pf is
indefinite, so the honest witness fails the s ≥ 0 test, and a forged witness
(replacing s by |s|) fails the identity test.  `_core.freivalds` runs the same
three checks on any (X, factor, V, s).

Part 2, polynomial roots in exact arithmetic.  `solve.polynomial_roots_exact`
takes integer or rational coefficients exactly, computes the square-free
(Yun) factorisation with exact multiplicities, isolates real roots by Sturm
sequences and certifies each with a Krawczyk interval test.
`RootsResult.certifies(claimed, multiplicity)` checks a claimed root list.
Wilkinson's polynomial ∏(x − i), i = 1..20, is the classic case where float64
roots from the expanded coefficients lose digits; a triple root at 1/3 next to
a pair separated by 2e-8 is a clustered case.

Run:  python3 examples/certified_polar_and_roots.py        (a few seconds)
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fractions import Fraction as Fr
import numpy as np
from resona import algebra, solve
from resona._core import freivalds

rng = np.random.default_rng(0)


def graded(m, n, cond, rng):
    """An m×n matrix with singular values spread geometrically over [1/cond, 1]."""
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (U * np.geomspace(1, 1 / cond, n)) @ V.T


if __name__ == "__main__":
    print("=" * 74)
    print("Part 1: batched polar decomposition with a Freivalds certificate")
    print("=" * 74)
    B, m, n = 8, 300, 120
    X = np.stack([graded(m, n, 1e6, rng) for _ in range(B)])
    t0 = time.perf_counter()
    r = algebra.polar(X)
    t_pol = time.perf_counter() - t0
    cert = r.certificate
    errs = []
    for b in range(B):
        U, s, Vt = np.linalg.svd(X[b], full_matrices=False)
        errs.append(np.linalg.norm(r.factor[b] - U @ Vt, 2))
    print(f"  stack of {B} matrices {m}×{n}, condition number 1e6 each, {t_pol:.2f} s")
    print(f"  certificate accept = {cert.accept}; worst ratios over the batch "
          f"(≤ 1 passes): " + ", ".join(f"{k} {v:.1e}" for k, v in cert.ratios.items()))
    print(f"  max ‖Q − U Vᵀ‖₂ against numpy's SVD: {max(errs):.1e}  (κ·ε ≈ 2e-10)")
    single = algebra.polar(X[3])
    print(f"  batch member 3 vs the unbatched call: max |ΔQ| = {np.abs(single.factor - r.factor[3]).max():.1e}")

    print("\n  A forged factor: flip the sign of singular pair j = 40 of X[0]")
    X1 = X[0]
    r1 = algebra.polar(X1)
    U, s, Vt = np.linalg.svd(X1, full_matrices=False)
    j = 40
    Qf = r1.factor - 2.0 * np.outer(U[:, j], Vt[j])
    Pf = Qf.T @ X1
    ev, Vw = np.linalg.eigh(0.5 * (Pf + Pf.T))
    print(f"    ‖QfᵀQf − I‖_F = {np.linalg.norm(Qf.T @ Qf - np.eye(n)):.1e}   "
          f"‖X − Qf·Pf‖/‖X‖ = {np.linalg.norm(X1 - Qf @ Pf) / np.linalg.norm(X1):.1e}"
          f"   (the residual cannot tell)")
    print(f"    smallest eigenvalue of Pf: {ev.min():+.2e}  (indefinite)")
    rows = (("true factor, its witness", freivalds(X1, r1.factor, r1.V, r1.s)),
            ("forged factor, honest witness s", freivalds(X1, Qf, Vw, ev)),
            ("forged factor, forged witness |s|", freivalds(X1, Qf, Vw, np.abs(ev))))
    print(f"    {'case':<36} {'accept':>6} {'psd':>9} {'orthog.':>9} {'identity':>9}")
    for name, c in rows:
        q = c.ratios
        print(f"    {name:<36} {str(c.accept):>6} {q['psd']:>9.1e} {q['orthogonality']:>9.1e} "
              f"{q['identity']:>9.1e}")

    print("\n  Denoised polar factor of a rank-5 signal in noise (400×200):")
    S = rng.standard_normal((400, 5)) @ rng.standard_normal((5, 200)) * 0.2
    Y = S + rng.standard_normal((400, 200)) / np.sqrt(400)
    for solver in ("svd", "randomized"):
        ro = algebra.polar(Y, denoise="optshrink", solver=solver)
        print(f"    denoise='optshrink', solver='{solver}': rank {ro.rank}, "
              f"certificate accept = {ro.certificate.accept}")

    print("\n" + "=" * 74)
    print("Part 2: polynomial roots in exact arithmetic")
    print("=" * 74)
    W = solve.exact_polynomial(list(range(1, 21)))                 # Wilkinson's polynomial
    t0 = time.perf_counter()
    rw = solve.polynomial_roots_exact(W)
    t_w = time.perf_counter() - t0
    nr = np.sort(np.roots([float(c) for c in W]).real)
    print(f"  Wilkinson ∏(x − i), i = 1..20 (coefficients up to 20! ≈ 2.4e18):")
    print(f"    np.roots on float64 coefficients: max error {np.max(np.abs(nr - np.arange(1, 21))):.1e}")
    print(f"    polynomial_roots_exact:           max error {np.max(np.abs(rw.roots - np.arange(1, 21))):.1e}"
          f"   ({t_w:.2f} s, {rw.dps} digits)")
    print(f"    certifies(1..20) = {rw.certifies(list(range(1, 21)))};"
          f"  with 20 moved to 20.000001: {rw.certifies(list(range(1, 20)) + [20.000001])}")

    roots_c = [Fr(1, 3)] * 3 + [Fr(2) + Fr(1, 10 ** 8), Fr(2) - Fr(1, 10 ** 8), -1]
    c = solve.exact_polynomial(roots_c)
    rc = solve.polynomial_roots_exact(c)
    naive = np.roots([float(x) for x in c])
    print(f"\n  clustered case: (x − 1/3)³ (x − 2 − 1e-8)(x − 2 + 1e-8)(x + 1)")
    print("    np.roots: " + ", ".join(f"{z.real:.8f}{z.imag:+.1e}j" for z in np.sort_complex(naive)))
    print(f"    exact:    roots {np.array2string(rc.roots, precision=10)}, multiplicities {rc.multiplicity.tolist()}")
    print(f"    cluster order q = {rc.q}, working precision {rc.dps} digits")
    claimed = [1 / 3, 2 + 1e-8, 2 - 1e-8, -1]
    print(f"    certifies(claimed, multiplicity=[3,1,1,1]) = {rc.certifies(claimed, [3, 1, 1, 1])};"
          f"  with [2,1,1,1]: {rc.certifies(claimed, [2, 1, 1, 1])}")
    print("    isolating intervals:")
    for (lo, hi), mult in zip(rc.isolating_intervals, rc.multiplicity):
        print(f"      [{lo!r}, {hi!r}]  multiplicity {mult}")
    print("\n  float64 splits the triple root into a complex pair and a real root;")
    print("  the exact solver returns it once, with multiplicity 3, and rejects a")
    print("  claim with the wrong multiplicity.")
    print("=" * 74)
