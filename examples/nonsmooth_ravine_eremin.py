"""
Nonsmooth minimisation along a ravine: an exact L1 penalty and a Clarke point.

Part 1, an ill-conditioned exact penalty.  Minimise

    f(x) = ½‖P⊥(x − x*)‖²  +  κ‖A(x − x*)‖₁ ,    κ = 1e5,

where A has r = 25 orthonormal rows in dimension d = 2000 (a random rotation)
and P⊥ projects onto the complement of the row space.  This is the exact
(Eremin–Zangwill) L1 penalty form of "minimise ½‖P⊥(x − x*)‖² subject to
A(x − x*) = 0"; f* = 0 at x*.  The penalty term forms 25 steep kink walls, and
the minimiser lies at the bottom of the ravine they bound.  A subgradient step
that crosses a wall overshoots by an amount set by κ, so gradient-type methods
that assume smoothness stop early.  `solve.nonsmooth_ravine` (Shor's
r-algorithm with space dilation, limited memory) learns a metric that
stretches the space across the walls and moves along the ravine floor.

The baselines are scipy's L-BFGS-B (given f and a subgradient) and the
subgradient method with the Polyak step (which is told f* = 0), each with the
same budget of oracle calls.

Part 2, a Clarke point that is not a minimum.  For
f(x) = |u1ᵀx| − |u2ᵀx| + ½‖x‖², the origin has 0 in the Clarke subdifferential,
so a subgradient method can stop there, although f decreases along ±u2 to the
minimum −½.  With `verify_quasidiff=True` the result is checked against the
Demyanov–Rubinov condition −∂̄f ⊆ ∂̲f: a refuted point is left along the
witness direction and the minimisation continues.  An oracle with an exact DC
structure (a `quasidiff` method) gets a certificate; a plain (f, g) oracle can
only be refuted.

Limits.  The r-algorithm has no global convergence theory for nonconvex f;
stopping on stagnation is a diagnostic, not a certificate (`converged` stays
False).  The memory is O(memory_rank·d), not O(d²).

Run:  python3 examples/nonsmooth_ravine_eremin.py        (about 15 s)
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.optimize import minimize
from resona import solve


class ExactPenalty:
    """½‖P⊥(x − x*)‖² + κ‖A(x − x*)‖₁ with orthonormal rows A; f* = 0."""

    lower_bound = 0.0                      # used by the stagnation test of nonsmooth_ravine

    def __init__(self, d, r=25, kappa=1e5, seed=0):
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
        self.A = np.ascontiguousarray(Q.T)
        self.xs = rng.standard_normal(d)
        self.kappa = kappa
        self.calls = 0

    def parts(self, x):
        e = x - self.xs
        Ae = self.A @ e
        pe = e - self.A.T @ Ae
        return 0.5 * float(pe @ pe), self.kappa * float(np.abs(Ae).sum()), pe, Ae

    def __call__(self, x):
        self.calls += 1
        smooth, pen, pe, Ae = self.parts(x)
        return smooth + pen, pe + self.kappa * (self.A.T @ np.sign(Ae))


class ClarkeExample:
    """f(x) = |u1ᵀx| − |u2ᵀx| + ½‖x‖², with its exact DC structure; min f = −½ at ±u2."""

    def __init__(self, u1, u2):
        self.u1, self.u2 = u1, u2

    def __call__(self, x):
        a, b = self.u1 @ x, self.u2 @ x
        return float(abs(a) - abs(b) + 0.5 * x @ x), np.sign(a) * self.u1 - np.sign(b) * self.u2 + x

    def quasidiff(self, x, kink_tol):
        """Zonotopes (c, G) of the sub- and superdifferential at x."""
        a, b = self.u1 @ x, self.u2 @ x
        tol = kink_tol * max(1.0, float(np.linalg.norm(x)))
        cl = x + (np.sign(a) * self.u1 if abs(a) > tol else 0.0)
        Gl = self.u1[:, None] if abs(a) <= tol else np.zeros((len(x), 0))
        cu = -np.sign(b) * self.u2 if abs(b) > tol else np.zeros(len(x))
        Gu = self.u2[:, None] if abs(b) <= tol else np.zeros((len(x), 0))
        return cl, Gl, cu, Gu


if __name__ == "__main__":
    print("=" * 74)
    print("Part 1: exact L1 penalty, d = 2000, 25 kink walls, κ = 1e5")
    print("=" * 74)
    d = 2000
    P = ExactPenalty(d)
    x0 = np.zeros(d)
    f0 = P(x0)[0]
    print(f"  f(x0) = {f0:.4e},  f* = 0\n")

    t0 = time.perf_counter()
    res = solve.nonsmooth_ravine(P, x0)
    t_rav = time.perf_counter() - t0
    budget = res.calls

    P.calls = 0
    lb = minimize(lambda x: P(x), x0, jac=True, method="L-BFGS-B",
                  options=dict(maxiter=budget, maxfun=budget))
    lb_calls = P.calls

    x, best_x, best_f = x0.copy(), x0.copy(), f0          # subgradient method, Polyak step
    for _ in range(budget):
        f, g = P(x)
        if f < best_f:
            best_f, best_x = f, x.copy()
        x = x - (f - 0.0) / (g @ g) * g

    print(f"  {'method':<30} {'calls':>6} {'f':>11} {'smooth part':>12} {'max|A(x−x*)|':>14}")
    for name, xx, calls in (("nonsmooth_ravine", res.x, res.calls),
                            ("L-BFGS-B", lb.x, lb_calls),
                            ("subgradient, Polyak step", best_x, budget)):
        sm, pen, _, Ae = P.parts(xx)
        print(f"  {name:<30} {calls:>6} {sm + pen:>11.3e} {sm:>12.3e} {np.max(np.abs(Ae)):>14.1e}")
    print(f"\n  nonsmooth_ravine: {res.iterations} iterations, stop = '{res.stop_reason}', "
          f"converged = {res.converged}, {t_rav:.1f} s")
    print(f"  metric memory: {res.memory_floats} floats (a dense d×d metric would be {d * d})")
    sm0 = P.parts(x0)[0]
    print(f"  At x0 the smooth part is {sm0:.3e}.  L-BFGS-B reaches the kink walls (the")
    print("  penalty term vanishes) and stops there without reducing the smooth part.")
    print("  The subgradient method keeps crossing the walls (its penalty part stays near")
    print("  1e3) and does not reduce the smooth part either.  The r-algorithm moves along")
    print(f"  the ravine floor to f = {res.f:.1e}.  It stops on stagnation, which is")
    print("  reported as such and not as convergence.")

    print("\n" + "=" * 74)
    print("Part 2: leaving a Clarke point that is not a minimum")
    print("=" * 74)
    Qs, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((30, 2)))
    model = ClarkeExample(Qs[:, 0], Qs[:, 1])
    z = np.zeros(30)
    plain = solve.nonsmooth_ravine(model, z)
    dc = solve.nonsmooth_ravine(model, z, verify_quasidiff=True)
    pair = solve.nonsmooth_ravine(lambda x: model(x), z, verify_quasidiff=True)
    print(f"  start at x = 0, where 0 is a Clarke subgradient; min f = −0.5 at ±u2\n")
    print(f"  {'run':<38} {'f':>15} {'|u2ᵀx|':>9}  check")
    print(f"  {'plain r-algorithm':<38} {plain.f:>+15.10f} {abs(plain.x @ model.u2):>9.6f}"
          f"  stop = {plain.stop_reason}")
    for name, r in (("verify_quasidiff, exact DC oracle", dc),
                    ("verify_quasidiff, plain (f, g) oracle", pair)):
        q = r.quasidiff
        print(f"  {name:<38} {r.f:>+15.10f} {abs(r.x @ model.u2):>9.6f}"
              f"  level = {q['cert_level']}, refuted = {q['refuted']}")
    print("\n  The plain run stops at the Clarke point (f = 0).  With the Demyanov–Rubinov")
    print("  check the point is refuted, left along the descent direction, and the run")
    print("  reaches the minimum.  The DC oracle certifies the final point ('dc'); the")
    print("  plain oracle supports refutation only ('refute_only').")
    print("=" * 74)
