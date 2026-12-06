"""
quantum/shor_wall.py
==============================================================================
Where the classical shortcut ends: period finding and the effective rank.

Context.  dequantize.py shows a classical method matching a quantum one when
the effective rank Phi_1 is low.  This script looks at a case where that
argument gives nothing: Shor's factoring algorithm.  A classical method that
matched Shor would factor RSA moduli in polynomial time, and no such method is
known.

The reduction.  Factoring N reduces to period finding: find the order r of
a^x mod N, the smallest r with a^r = 1 (mod N).  If r is even,
gcd(a^(r/2) +- 1, N) usually splits N.
  * For small r, classical order finding costs O(r) and factors N (part A).
  * For large r (r ~ N in the RSA regime), O(r) is exponential in log N, and the
    sequence a^x mod N has no low-rank structure that sampling could exploit.

The test.  solve.lift_rank computes the participation ratio
Phi_1 = (sum s^2)^2 / sum s^4 of the singular values s of the Hankel
(trajectory) matrix of a sequence.  A periodic sequence gives a small Phi_1;
a^x mod N gives a large one (part B).  solve.is_extractable asks whether this
rank saturates as the window grows (a finite linear lift exists) or keeps
growing (part C).

Interpretation.  Shor's quantum Fourier transform finds r without generating r
terms of the sequence.  The high and growing rank measured here is consistent
with the absence of a classical low-rank shortcut; it is evidence, not a proof.

Run:  python3 examples/quantum/shor_wall.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from math import gcd
from resona import solve


def order(a, N, cap=10 ** 7):
    """Classical order finding: smallest r with a^r = 1 (mod N), or None.  O(r)."""
    x, r = a % N, 1
    while x != 1 and r <= cap:
        x = (x * a) % N; r += 1
    return r if x == 1 else None


def factor_via_order(N):
    """Factor N classically through period finding; cheap only when the order is small."""
    for a in range(2, N):
        if gcd(a, N) != 1:
            return gcd(a, N), N // gcd(a, N), a, 0                  # lucky gcd
        r = order(a, N)
        if r and r % 2 == 0:
            f = gcd(pow(a, r // 2, N) - 1, N)
            if 1 < f < N:
                return f, N // f, a, r
    return None


if __name__ == "__main__":
    print("=" * 70)
    print("Period finding and the effective rank of a^x mod N")
    print("=" * 70)

    print("\n  (A) with a small order r, classical period finding factors N:")
    for N in [15, 21, 323, 3127]:
        res = factor_via_order(N)
        if res:
            p, q, a, r = res
            print(f"      N={N:>5} = {p} x {q}   (a={a}, order r={r}, O(r) work)")
    print("      Small r is cheap.  For RSA moduli r ~ N, and O(r) is exponential in log N.")

    print("\n  (B) Phi_1 of a^x mod N (large order) and of a periodic sequence:")
    N = 100003 * 100019                                            # ~10^10, large order
    k = 60
    seq_shor = [pow(3, x, N) for x in range(130)]
    seq_struct = [np.sin(2 * np.pi * x / 7) for x in range(130)]
    phi_shor = solve.lift_rank(seq_shor, k)
    phi_struct = solve.lift_rank(seq_struct, k)
    print(f"      {'sequence':>26} {('Phi_1 (max=%d)' % k):>20}")
    print(f"      {'a^x mod N (Shor target)':>26} {phi_shor:>20.1f}")
    print(f"      {'periodic (period 7)':>26} {phi_struct:>20.1f}")
    print(f"      ratio: {phi_shor / phi_struct:.1f}")

    print("\n  (C) solve.is_extractable: does the rank saturate as the window grows?")
    print("      Saturation means a finite linear lift describes the sequence;")
    print("      growth means no fixed finite lift does.")
    windows = (20, 40, 80, 120)
    # Longer trajectories keep enough Hankel rows at the largest window, so the
    # rank curve reflects growth with the window rather than a short signal.
    long_shor = [pow(3, x, N) for x in range(400)]
    long_struct = [np.sin(2 * np.pi * x / 7) for x in range(400)]
    ex_shor, ranks_shor = solve.is_extractable(long_shor, windows=windows)
    ex_struct, ranks_struct = solve.is_extractable(long_struct, windows=windows)
    fmt = lambda rs: "  ".join(f"{r:5.1f}" for r in rs)
    print(f"      {'window':>26}   {'  '.join(f'{w:>5d}' for w in windows)}   extractable")
    print(f"      {'a^x mod N (Shor target)':>26}   {fmt(ranks_shor)}   {ex_shor}")
    print(f"      {'periodic (period 7)':>26}   {fmt(ranks_struct)}   {ex_struct}")

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print("  a^x mod N has a high effective rank that keeps growing with the window, so")
    print("  there is no low-rank or sampling structure to exploit.  The periodic sequence")
    print("  saturates at rank 2.  The measure that supports dequantization in")
    print("  dequantize.py gives no classical shortcut here, as expected: a classical")
    print("  match for Shor would mean polynomial-time factoring, which is not known.")
    print("=" * 70)
