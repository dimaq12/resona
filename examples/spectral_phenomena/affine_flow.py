"""
affine_flow.py: an exponential integrator built on resona.apply.

The affine exponential integrator for u_t = F(u) is

    u_{n+1} = exp(dt·J)·u_n + φ₁(dt·J)·g(u_n),

where J = ∂F/∂u is the Jacobian frozen at u_n, g(u) = F(u) − J·u is the
nonlinear remainder and φ₁(z) = (exp(z) − 1)/z.  Both exp(dt·J)·v and
φ₁(dt·J)·g are computed with `resona.apply(matvec, f, v, hermitian=False)`,
a k-step Arnoldi approximation of f(J)·v.  No matrix exponential is formed and
no eigenvectors are stored; each step costs two `apply` calls.  The Jacobians
in this script happen to be symmetric; the Arnoldi path is used so that the
same code also handles non-symmetric Jacobians.

Backward Euler (BE) is first order: (I − dt·J)⁻¹ matches exp(dt·J) only to
O(dt²) per step, which is poor for stiff problems (large |λ|·dt).  The affine
integrator is exact for linear systems and accurate for mildly nonlinear ones
without shrinking dt.  Both are compared against an RK45 reference
(rtol 1e-10), whose own error sets the 1e-10 floor seen in the stiff case.

Limitation: the accuracy gain is large (38 to 141 times on the
reaction-diffusion problem below), but there is no wall-clock gain with dense
NumPy operators.  Each Arnoldi step is a dense O(N²) matvec, while BE needs one
LAPACK solve that is very fast at N = 32.  A speed advantage requires a sparse
or matrix-free J, where matvecs are cheap and factorisations are not.

Run:   python3 examples/spectral_phenomena/affine_flow.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
import time
import resona
from scipy.integrate import solve_ivp

# ── 1-D domain ───────────────────────────────────────────────────────────────
N = 32
dx = 1.0 / (N + 1)
x = np.linspace(0, 1, N + 2)[1:-1]   # interior points

D2 = (np.diag(np.full(N, -2.0)) + np.diag(np.full(N - 1, 1.0), 1)
      + np.diag(np.full(N - 1, 1.0), -1)) / dx**2

# ── equations ────────────────────────────────────────────────────────────────
nu = 0.01   # small diffusion → stiff spectrum

def F_rd(u):
    """Reaction-diffusion: u_t = ν·u_xx + sin(u)"""
    return nu * (D2 @ u) + np.sin(u)

def J_rd(u):
    """Jacobian ∂F/∂u = ν·D2 + diag(cos u) (symmetric here)."""
    return nu * D2 + np.diag(np.cos(u))

def F_stiff(u):
    """Linear stiff decay + periodic forcing: u_t = −50u + 0.1 sin(3πx)"""
    return -50.0 * u + 0.1 * np.sin(3 * np.pi * x)

def J_stiff(u):
    return -50.0 * np.eye(N)


# ── integrators ───────────────────────────────────────────────────────────────

def step_BE(u, dt, F, J):
    """Backward Euler (linearised, frozen Jacobian)."""
    Ju  = J(u)
    rhs = u + dt * (F(u) - Ju @ u)
    return np.linalg.solve(np.eye(N) - dt * Ju, rhs)


def step_affine(u, dt, F, J, k=24):
    """
    Affine exponential integrator via resona.apply (Arnoldi):
    u_new = exp(dt·J)·u + φ₁(dt·J)·g,   g = F(u) − J(u)·u
    """
    Ju  = J(u)
    g   = F(u) - Ju @ u

    def mv(v):
        return Ju @ v

    exp_u  = resona.apply(mv, lambda z: np.exp(dt * z),
                          u, k=k, hermitian=False)
    phi1_g = resona.apply(mv,
                          lambda z: np.where(np.abs(z) > 1e-10,
                                             (np.exp(dt * z) - 1.0) / z,
                                             dt * np.ones_like(z)),
                          g, k=k, hermitian=False)
    return np.real(exp_u + phi1_g)


def run(u0, n_steps, dt, step_fn):
    u = u0.copy()
    for _ in range(n_steps):
        u = step_fn(u, dt)
    return u


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 72)
    print("  Affine flow: exponential integrator via resona.apply vs backward Euler")
    print("=" * 72)

    cases = [
        ("Reaction-diffusion  u_t = ν·u_xx + sin(u)", F_rd,    J_rd,
         np.sin(np.pi * x), 0.3),
        ("Stiff linear decay  u_t = −50u + forcing  ", F_stiff, J_stiff,
         0.1 * np.sin(np.pi * x), 0.1),
    ]

    for case_name, F, J, u0, t_final in cases:
        print(f"\n  {case_name}")
        print(f"  N={N}, ν={nu}, t_final={t_final}")

        # Reference: RK45 with tight tolerances
        sol = solve_ivp(lambda t, u: F(u), [0, t_final], u0,
                        method='RK45', rtol=1e-10, atol=1e-12)
        u_ref = sol.y[:, -1]

        print(f"\n  {'n_steps':>8s}  {'dt':>7s}  {'err_BE':>12s}  {'err_affine':>12s}  {'gain':>8s}")
        print(f"  {'-'*8}  {'-'*7}  {'-'*12}  {'-'*12}  {'-'*8}")

        for n_steps in [4, 8, 16]:
            dt = t_final / n_steps

            u_be  = run(u0, n_steps, dt, lambda u, d: step_BE(u, d, F, J))
            u_aff = run(u0, n_steps, dt, lambda u, d: step_affine(u, d, F, J, k=24))

            e_be  = np.linalg.norm(u_be  - u_ref) / np.linalg.norm(u_ref)
            e_aff = np.linalg.norm(u_aff - u_ref) / np.linalg.norm(u_ref)
            gain  = e_be / max(e_aff, 1e-16)

            print(f"  {n_steps:>8d}  {dt:>7.4f}  {e_be:>12.3e}  {e_aff:>12.3e}  {gain:>8.1f}x")

    # ── timing ─────────────────────────────────────────────────────────────────
    print(f"\n  Timing (reaction-diffusion, n_steps=8, t_final=0.3, k=24):")
    u0_rd = np.sin(np.pi * x)
    dt_rd = 0.3 / 8

    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        run(u0_rd, 8, dt_rd, lambda u, d: step_BE(u, d, F_rd, J_rd))
    t_be = (time.perf_counter() - t0) / reps

    t0 = time.perf_counter()
    for _ in range(reps):
        run(u0_rd, 8, dt_rd, lambda u, d: step_affine(u, d, F_rd, J_rd, k=24))
    t_aff = (time.perf_counter() - t0) / reps

    print(f"    Backward Euler:       {t_be*1000:.1f} ms")
    print(f"    Affine (resona.apply):{t_aff*1000:.1f} ms  "
          f"({t_aff/t_be:.1f}x {'slower' if t_aff > t_be else 'faster'} wall-clock)")

    print("\n" + "=" * 72)
    print("  At an equal number of time steps the affine integrator is 38-141x more")
    print("  accurate than BE on reaction-diffusion and ~1e9x on the stiff linear case")
    print("  (errors against an RK45 reference).")
    print("  resona.apply(hermitian=False) evaluates exp(dt·J)·v and φ₁(dt·J)·g")
    print("  matrix-free by Arnoldi; no matrix exponential is formed.")
    print("  Wall-clock: the affine step is slower than BE here, because with a dense")
    print("  Jacobian Arnoldi costs O(N²·k) against one fast LAPACK solve for BE.")
    print("  A speed advantage needs a sparse or matvec-only J (large PDE grids).")
    print("=" * 72)
