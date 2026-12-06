"""
Ternary functions as exact linear combinations of monomials over GF(3).

Over the field GF(3) = {0, 1, 2}, every function f : {0,1,2}^N -> {0,1,2} is a
polynomial in which each exponent is 0, 1 or 2, because x^3 = x (Fermat's little
theorem for p = 3). In the monomial basis {x0^e0 * x1^e1 * ... | ei in {0,1,2}},
which has 3^N elements, evaluating f is one dot product: f(x) = sum_k c_k phi_k(x).

The Vandermonde matrix of the monomials over all 3^N inputs is square and
invertible over GF(3), so the interpolation problem has a unique solution for
every function. dynamics.carleman_generating_function(3, N, f) builds and solves
it.

This is the finite-field case of the Carleman lift: a nonlinear map becomes
exactly linear in monomial coordinates. Over the reals the lift is a truncated
series and only approximate; here the field is finite and the basis complete, so
there is no truncation error.

Limitation: the basis has 3^N elements, so the method is exponential in N and is
useful for small N or as an exact algebraic reference. The script checks five
functions of two variables on all 9 inputs.

Run:  python3 examples/logic/ternary_carleman.py
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from itertools import product as iproduct
from resona import dynamics  # carleman_generating_function: exact GF(p) lift of a logic map


# ---------------------------------------------------------------------------
# 1.  Monomial basis (all exponent tuples in {0,1,2}^N)
# ---------------------------------------------------------------------------

def build_basis(N, p=3):
    """Return list of all exponent tuples; length = p^N."""
    return list(iproduct(range(p), repeat=N))


# ---------------------------------------------------------------------------
# 2.  Polynomial coefficients and evaluator
# ---------------------------------------------------------------------------

def function_to_polynomial(fn_tuple, N, p=3):
    """Solve GF(p) Vandermonde for fn_tuple: {0..p-1}^N→{0..p-1} (accepts tuple).
    Returns (coeffs, evaluate) where evaluate(x_tuple) reproduces fn on all inputs
    (the same call as in boolean_carleman.py, with p = 3)."""
    return dynamics.carleman_generating_function(p, N, fn_tuple)


# ---------------------------------------------------------------------------
# 3.  Demo
# ---------------------------------------------------------------------------

def verify_all(evaluate, truth_table, inputs):
    """Return n_errors over all inputs, using the library evaluate() closure."""
    return sum(1 for x, t in zip(inputs, truth_table) if evaluate(x) != t)


if __name__ == "__main__":
    p = 3
    N = 2    # two ternary variables -> 3^2 = 9 monomials; verification exhaustive

    basis  = build_basis(N, p)
    M      = len(basis)
    inputs = list(iproduct(range(p), repeat=N))

    print("=" * 72)
    print("Ternary Carleman lift over GF(3): exact polynomial representation")
    print("=" * 72)
    print(f"  N={N} ternary variables  |  {M} monomials (3^N)  |  {len(inputs)} inputs (3^N)")
    print(f"  Key identity: x^3 = x mod 3  (Fermat's little theorem for p=3)")
    print(f"  Lift: f: {{0,1,2}}^N -> {{0,1,2}}  becomes  f(x) = c . phi(x)  exactly")
    print()

    # Five ternary functions to demonstrate
    # The lambdas take a tuple x = (a, b), as the lift expects
    funcs = {
        "min(a,b)            ": lambda x: min(x),
        "max(a,b)            ": lambda x: max(x),
        "not a  (2-a mod 3)  ": lambda x: (2 - x[0]) % 3,
        "half-sum  (a+b)*2%3 ": lambda x: ((x[0] + x[1]) * 2) % 3,
        "a*b mod 3 (GF3 mult)": lambda x: (x[0] * x[1]) % 3,
    }

    t_pre = 0.0
    t_query_total = 0.0
    print(f"  {'Function':40s}  {'poly terms':>10}  {'errors':>7}  verified")
    print("  " + "-" * 68)
    for name, fn in funcs.items():
        truth = np.array([fn(x) for x in inputs], dtype=np.int64)

        t0 = time.perf_counter()
        coeffs, evaluate = function_to_polynomial(fn, N, p)
        t_pre += time.perf_counter() - t0

        t0 = time.perf_counter()
        errs = verify_all(evaluate, truth, inputs)
        t_query_total += time.perf_counter() - t0

        n_terms = int(np.sum(coeffs != 0))
        ok = "yes, 0 errors" if errs == 0 else f"no, {errs} errors"
        print(f"  {name:40s}  {n_terms:>10}  {errs:>7}  {ok}")

    print()
    print(f"  Verification: all {len(funcs)} functions checked on all 3^{N}={3**N} inputs.")
    print(f"  Lift cost (Vandermonde solve, GF(3)):  {t_pre*1e3:.2f} ms total for {len(funcs)} functions")
    print(f"  Query cost (dot-product evaluation):   {t_query_total*1e6/len(funcs):.1f} us per full truth-table scan")
    print()
    print("  The Carleman lift over GF(3) is exact. Over the reals the same lift is")
    print("  truncated and approximate; a finite field and a complete basis leave")
    print("  no truncation error.")
    print()

    # Show basis growth: GF(2) vs GF(3)
    print("  Basis size scaling (Boolean vs Ternary):")
    print(f"  {'N':>4}  {'GF(2) 2^N':>10}  {'GF(3) 3^N':>10}  {'ratio':>7}")
    for n in range(1, 8):
        b2, b3 = 2**n, 3**n
        print(f"  {n:>4}  {b2:>10}  {b3:>10}  {b3/b2:>7.1f}x")
    print()
    print("  Limitation: the 3^N basis grows fast; practical for N<=6 without sparsity.")
    print("=" * 72)
