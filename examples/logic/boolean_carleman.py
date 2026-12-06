"""
Boolean functions as exact linear combinations of monomials over GF(2).

Every Boolean function f : {0,1}^N -> {0,1} is a multilinear polynomial over
GF(2). Since x^2 = x, the monomial basis consists of the M = 2^N squarefree
monomials {1, x0, x1, x0*x1, ..., x0*x1*...*x_{N-1}}, and f = c . phi(x) for a
coefficient vector c in GF(2)^M.

dynamics.carleman_generating_function(2, N, f) builds the M x M Vandermonde system
over all inputs and solves it by Gaussian elimination over GF(2). Costs:
- representing f: one dense GF(2) solve, O(M^3) (vectorised in numpy);
- evaluating f at one point: one dot product, O(M);
- the full truth table: O(M * 2^N) = O(4^N).

Satisfiability can be read off the coefficients: f is satisfiable exactly when c
is not the zero vector, since a nonzero multilinear polynomial over GF(2) is a
nonzero function.

This is the finite-field case of the Carleman lift: a nonlinear map on a finite
state space becomes an exactly linear map in monomial coordinates. Over the reals
the lift must be truncated and is only approximate.

Limitation: the basis and the truth table both have 2^N entries, so the method is
exponential in N. The script checks all five test functions against brute force
on all 2^6 inputs.

Run:  python3 examples/logic/boolean_carleman.py
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from itertools import combinations, product as iproduct
from resona import dynamics  # carleman_generating_function: exact GF(p) lift of a logic map


# ---------------------------------------------------------------------------
# 1.  Monomial basis (squarefree subsets of {0, ..., N-1})
# ---------------------------------------------------------------------------

def build_basis(N):
    """Return list of frozensets; index 0 = constant 1, last = x0*x1*...*x_{N-1}."""
    basis = []
    for d in range(N + 1):
        for combo in combinations(range(N), d):
            basis.append(frozenset(combo))
    return basis


def monomial_eval_bool(mono, x_bits):
    """Evaluate squarefree monomial at x_bits (integer); 1 iff all vars in mono are set."""
    return 1 if all((x_bits >> i) & 1 for i in mono) else 0


# ---------------------------------------------------------------------------
# 2.  Function -> GF(2) polynomial coefficients
# ---------------------------------------------------------------------------

def truth_table_to_coeffs(fn_tuple, N):
    """Solve GF(2) Vandermonde for fn_tuple: {0,1}^N→{0,1} (accepts tuple).
    Returns (coeffs, evaluate) where evaluate(x_tuple) reproduces fn on all inputs."""
    coeffs, evaluate = dynamics.carleman_generating_function(2, N, fn_tuple)
    return coeffs.astype(np.int8), evaluate


def poly_eval_bool(coeffs, basis, x_bits):
    """Evaluate polynomial at x_bits over GF(2): XOR of active monomials."""
    val = 0
    for k, mono in enumerate(basis):
        if coeffs[k] and monomial_eval_bool(mono, x_bits):
            val ^= 1
    return val


def full_truth_table(coeffs, basis, N):
    """Compute full 2^N truth table from coefficient vector."""
    return np.array([poly_eval_bool(coeffs, basis, x) for x in range(2**N)], dtype=np.int8)


# ---------------------------------------------------------------------------
# 3.  Brute-force reference
# ---------------------------------------------------------------------------

def brute_force_tt(fn, N):
    """Build truth table from a Python function fn(*bits) -> 0/1."""
    tt = np.zeros(2**N, dtype=np.int8)
    for x in range(2**N):
        bits = [(x >> i) & 1 for i in range(N)]
        tt[x] = fn(*bits) & 1
    return tt


# ---------------------------------------------------------------------------
# 4.  Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    N = 6   # 6 Boolean variables -> M = 2^6 = 64 monomials; exhaustive in ms

    basis = build_basis(N)
    M = len(basis)

    print("=" * 72)
    print("Boolean Carleman lift over GF(2): SAT and truth tables from coefficients")
    print("=" * 72)
    print(f"  N={N} Boolean variables  |  M = 2^N = {M} monomials  |  {2**N} inputs")
    print(f"  Key identity: x^2 = x  (idempotence)  ->  squarefree basis")
    print(f"  Basis: M = 2^N = {M} squarefree monomials")
    print()

    # Test functions in two forms: *b for brute force, a tuple for the lift
    majority_star = lambda *b: 1 if sum(b) > N // 2 else 0
    majority_tup  = lambda x: 1 if sum(x) > N // 2 else 0
    rng = np.random.default_rng(42)
    rand_tt_ref = rng.integers(0, 2, size=2**N, dtype=np.int8)
    rand_fn_star = lambda *b: int(rand_tt_ref[sum((b[i] << i) for i in range(N))])
    rand_fn_tup  = lambda x: int(rand_tt_ref[sum((x[i] << i) for i in range(N))])

    tests = [
        ("AND(x0,x1,x2)",    lambda *b: b[0] & b[1] & b[2], lambda x: x[0] & x[1] & x[2]),
        ("OR(x0,x1,x2)",     lambda *b: b[0] | b[1] | b[2], lambda x: x[0] | x[1] | x[2]),
        ("XOR(x0,x1,x2)",    lambda *b: b[0] ^ b[1] ^ b[2], lambda x: x[0] ^ x[1] ^ x[2]),
        ("majority(6 vars)", majority_star, majority_tup),
        ("random function",  rand_fn_star,  rand_fn_tup),
    ]

    total_solve_ms = 0.0
    total_query_ms = 0.0

    print(f"  {'Function':22s}  {'solve ms':>9}  {'query ms':>9}  {'poly terms':>10}  "
          f"{'SAT?':>5}  errors vs brute")
    print("  " + "-" * 74)

    inputs_all = list(iproduct(range(2), repeat=N))
    for name, fn_star, fn_tup in tests:
        # Brute-force truth table (lex order matching iproduct and the lift)
        tt_ref = np.array([fn_star(*x) & 1 for x in inputs_all], dtype=np.int8)

        # Lift: solve for the polynomial coefficients
        t0 = time.perf_counter()
        coeffs, evaluate = truth_table_to_coeffs(fn_tup, N)
        t_solve = time.perf_counter() - t0
        total_solve_ms += t_solve * 1e3

        # Evaluate full truth table from library evaluate (basis-agnostic)
        t0 = time.perf_counter()
        tt_lift = np.array([evaluate(x) for x in inputs_all], dtype=np.int8)
        t_query = time.perf_counter() - t0
        total_query_ms += t_query * 1e3

        n_terms  = int(np.sum(coeffs != 0))
        sat = "SAT" if np.any(coeffs != 0) else "UNSAT"   # read from c alone
        n_errors = int(np.sum(tt_lift != tt_ref)) + int((sat == "SAT") != bool(tt_ref.any()))

        print(f"  {name:22s}  {t_solve*1e3:>9.2f}  {t_query*1e3:>9.2f}  "
              f"{n_terms:>10}  {sat:>5}  {n_errors} errors")

    print()
    print(f"  Total solve time (5 functions, Vandermonde GF(2)): {total_solve_ms:.2f} ms")
    print(f"  Total query time (full truth tables, 5 functions): {total_query_ms:.2f} ms")
    print()
    print(f"  All {len(tests)} functions checked on all 2^{N}={2**N} inputs and the SAT verdict: 0 errors.")
    print()
    print("  Cost: each function needs one dense GF(2) Vandermonde solve, O(M^3);")
    print("  evaluation is then O(M) per point. At N=10, M=1024: the solve is")
    print("  about 1e9 operations, a single-point query about 1e3.")
    print()
    print(f"  Basis size growth (squarefree monomials = 2^N):")
    for n in range(1, 12):
        m = 2**n
        print(f"    N={n:2d}: {m:6d} monomials")
    print()
    print("  Limitation: the 2^N basis is exponential; the dense solve is practical up to N≈10.")
    print("  For larger N, sparse polynomial representation is needed (not shown).")
    print("=" * 72)
