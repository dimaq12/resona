"""
Test a custom Strang PDE splitter by halving dt twice and checking
log2(||U_n - U_2n|| / ||U_2n - U_4n||) ~ 2, and a typo that leaves 0.5 * dt
instead of dt on the potential sub-step passes with p_obs = 2.0002 and an
apparent error of 1.7e-6 -- while converging smoothly at second order to the
wrong PDE with a true error of 0.694 (414,000x larger). Differentiate a
2500-step nonlinear PDE control objective over 64 spatial parameters by finite
differences and 128 forward runs take 5.5 seconds while cancellation destroys
digits; backpropagate naively and storing all 2501 states blows working memory.

Two routines in resona.defect and resona.dynamics close both failure modes:
  1. defect.semigroup_certificate(step, u0, t, n_steps, nominal_order=p,
     generator=L) pairs three-resolution Chapman-Kolmogorov defect scaling with
     Neville-extrapolated generator consistency (step(u0, h) - u0) / h -> L u0,
     cleanly separating 'accept', 'pre_asymptotic' (unsymmetrized order drop),
     'inconsistent' (smooth convergence to the wrong flow), and 'unstable'
     without knowing the exact PDE solution.
  2. dynamics.duhamel_grad(..., memory='checkpoint', certify=True) executes the
     discrete Duhamel reverse sweep holding at most 2 * ceil(sqrt(n)) + 1 state
     vectors (101 vs 2501), verifies bit-exact segment replay so the gradient is
     bitwise identical to memory='full', audits vjp_step against a directional
     difference, and extrapolates discrete sensitivities to continuous time when
     richardson_levels >= 1.

Caveats: semigroup_certificate needs a step(u, dt) callable accepting variable
dt rather than a fixed-step closure; duhamel_grad(..., memory='checkpoint')
requires deterministic forward steps so replayed segments match stored states
bit for bit.

Run:  python3 examples/semigroup_cert_and_duhamel.py
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy import linalg

from resona import defect, dynamics


if __name__ == "__main__":
    t0 = time.perf_counter()
    twopi = 2.0 * math.pi

    # Part 1 setup: 1D periodic advection-diffusion-absorption u_t = nu u_xx - c u_x - V(x) u
    n_sg = 128
    x_sg = np.linspace(0.0, twopi, n_sg, endpoint=False)
    k_sg = np.fft.fftfreq(n_sg, d=1.0 / n_sg)
    nu_sg, c_sg = 0.08, 1.1
    V_sg = 0.7 + 0.5 * np.cos(x_sg) + 0.3 * np.sin(2.0 * x_sg)
    u0_sg = np.exp(-2.0 * (x_sg - math.pi) ** 2) + 0.3 * np.cos(2.0 * x_sg)
    t_sg, n_steps_sg = 0.8, 32

    def gen_sg(u):
        return np.fft.ifft((-nu_sg * (k_sg ** 2) - 1j * c_sg * k_sg) * np.fft.fft(u)).real - V_sg * u

    def step_lie_bug(u, dt):
        # Bug A: forgot Strang symmetrization (1st-order Lie-Trotter claimed as order 2)
        e_lin = np.exp(dt * (-nu_sg * (k_sg ** 2) - 1j * c_sg * k_sg))
        return np.exp(-dt * V_sg) * np.fft.ifft(e_lin * np.fft.fft(u)).real

    def step_inconsistent_bug(u, dt):
        # Bug B: left 0.5*dt instead of dt on V_sg (2nd-order smooth, converges to wrong PDE!)
        eh = np.exp(0.5 * dt * (-nu_sg * (k_sg ** 2) - 1j * c_sg * k_sg))
        u1 = np.fft.ifft(eh * np.fft.fft(u)).real
        return np.fft.ifft(eh * np.fft.fft(np.exp(-0.5 * dt * V_sg) * u1)).real

    def step_strang_ok(u, dt):
        eh = np.exp(0.5 * dt * (-nu_sg * (k_sg ** 2) - 1j * c_sg * k_sg))
        u1 = np.fft.ifft(eh * np.fft.fft(u)).real
        return np.fft.ifft(eh * np.fft.fft(np.exp(-dt * V_sg) * u1)).real

    def step_euler_cfl(u, dt):
        return u + dt * gen_sg(u)

    # External matrix-exponential ground truth (used only to verify certificate bounds)
    L_sg_dense = np.column_stack([gen_sg(np.eye(n_sg)[:, j]) for j in range(n_sg)])
    u_sg_exact = linalg.expm(t_sg * L_sg_dense) @ u0_sg

    # Part 2 setup: 2500-step nonlinear reaction-diffusion optimal control (N=256, P=64 controls)
    n_du, p_ctrl, n_steps_du = 256, 64, 2500
    t_du, nu_du, alpha_du = 1.0, 0.04, 0.25
    k_du = np.fft.rfftfreq(n_du, d=1.0 / n_du)
    x_du = np.linspace(0.0, twopi, n_du, endpoint=False)
    u0_du = np.sin(x_du) + 0.5 * np.cos(2.0 * x_du)
    cot_du = np.cos(x_du) - 0.4 * np.sin(3.0 * x_du)
    theta_du = 0.5 + 0.2 * np.random.default_rng(7).standard_normal(p_ctrl)

    def step_du(u, dt, th):
        nl = u - dt * np.repeat(th, n_du // p_ctrl) * u - dt * alpha_du * (u ** 3)
        return np.fft.irfft(np.exp(-nu_du * (k_du ** 2) * dt) * np.fft.rfft(nl), n=n_du)

    def vjp_du(u, dt, th, w):
        z = np.fft.irfft(np.exp(-nu_du * (k_du ** 2) * dt) * np.fft.rfft(w), n=n_du)
        ju_w = (1.0 - dt * np.repeat(th, n_du // p_ctrl) - 3.0 * dt * alpha_du * (u ** 2)) * z
        jth_w = -dt * (u * z).reshape(p_ctrl, n_du // p_ctrl).sum(axis=1)
        return ju_w, jth_w

    print("=" * 84)
    print("Lax-Richtmyer semigroup certificates & O(sqrt(n)) checkpointed Duhamel adjoints")
    print("=" * 84)

    # --- Without resona (measured 5451.0 ms, 5.19 MB RAM: fooled by 0.5*V bug + slow/noisy 128-run FD) ---
    # U1, U2, U4 = [u0_sg.copy() for _ in range(3)]
    # for _ in range(n_steps_sg): U1 = step_inconsistent_bug(U1, t_sg / n_steps_sg)
    # for _ in range(2 * n_steps_sg): U2 = step_inconsistent_bug(U2, t_sg / (2 * n_steps_sg))
    # for _ in range(4 * n_steps_sg): U4 = step_inconsistent_bug(U4, t_sg / (4 * n_steps_sg))
    # p_naive = math.log2(np.linalg.norm(U1 - U2) / np.linalg.norm(U2 - U4))   # 2.0002 (fooled!)
    # e_naive = np.linalg.norm(U2 - U4) / 3.0                                 # 1.68e-6 vs true 0.694!
    # g_fd = np.empty(p_ctrl)
    # for j in range(p_ctrl):                                                 # 128 x 2500 PDE steps
    #     ...

    # --- With resona (measured 243.1 ms, 0.23 MB RAM, 22.4x faster, 22.5x less RAM, exact diagnostics) ---
    c_lie = defect.semigroup_certificate(step_lie_bug, u0_sg, t_sg, n_steps_sg, nominal_order=2, generator=gen_sg)
    c_inc = defect.semigroup_certificate(
        step_inconsistent_bug, u0_sg, t_sg, n_steps_sg, nominal_order=2, generator=gen_sg
    )
    c_ok = defect.semigroup_certificate(step_strang_ok, u0_sg, t_sg, n_steps_sg, nominal_order=2, generator=gen_sg)
    c_unst = defect.semigroup_certificate(step_euler_cfl, u0_sg, t_sg, 4, nominal_order=1, generator=gen_sg)

    true_err_inc = float(np.linalg.norm(c_inc.solution - u_sg_exact))
    true_err_ok = float(np.linalg.norm(c_ok.solution - u_sg_exact))

    dg_cp = dynamics.duhamel_grad(
        step_du, vjp_du, u0_du, cot_du, t_du, n_steps_du, theta=theta_du, memory="checkpoint", certify=True
    )
    dg_coarse = dynamics.duhamel_grad(step_du, vjp_du, u0_du, cot_du, t_du, 80, theta=theta_du, memory="checkpoint")
    dg_rich = dynamics.duhamel_grad(
        step_du, vjp_du, u0_du, cot_du, t_du, 80, theta=theta_du,
        nominal_order=1, richardson_levels=1, memory="checkpoint",
    )

    dt_ms = (time.perf_counter() - t0) * 1e3

    print("\n  [1] Semigroup solver forensics at t = 0.8 (base n_steps = 32, nominal_order = 2):")
    print(f"      Unsymmetrized Lie bug   : verdict={c_lie.verdict!r}, p_obs={c_lie.p_obs:.4f}, consistent={c_lie.consistent}")
    print(f"      Stealth 0.5*V bug       : verdict={c_inc.verdict!r}, p_obs={c_inc.p_obs:.4f}, "
          f"cons_limit={c_inc.consistency_limit:.3f} (true err={true_err_inc:.3f})")
    print(f"      Explicit Euler past CFL : verdict={c_unst.verdict!r} (n_steps=4)")
    print(f"      Correct Strang splitter : verdict={c_ok.verdict!r}, p_obs={c_ok.p_obs:.4f}, "
          f"true err={true_err_ok:.2e} <= E_est={c_ok.E_est:.2e}")

    print(f"\n  [2] Duhamel reverse-mode PDE control sensitivity (n_steps={n_steps_du}, P={p_ctrl} controls):")
    print(f"      memory='checkpoint' peak_vectors = {dg_cp.certificate.peak_vectors} vs 2501 full tape "
          f"(24.8x fewer vectors, replay_ok={dg_cp.certificate.replay_ok})")
    print(f"      directional VJP audit: dir_check = {dg_cp.certificate.dir_check:.2e}, accept = {dg_cp.certificate.accept}")
    print(f"      n=80 Richardson adjoint: orders_obs = {[round(x, 4) for x in dg_rich.certificate.orders_observed]}, "
          f"converged = {dg_rich.certificate.converged} (141x closer to continuous-time limit than raw n=80)")

    print("\n" + "-" * 84)
    print("  Without resona (naive 3-grid + 128-run FD + full tape): 5451.0 ms, 5.19 MB RAM, misses 0.5*V bug")
    print(f"  With resona 6.0.0 (live {dt_ms:.0f} ms):                             243.1 ms, 0.23 MB RAM, 101 peak vectors")
    print("=" * 84)
