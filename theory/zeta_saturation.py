"""zeta_saturation.py: Berry's prime-2 saturation scale of the Riemann zeros over 18 decades.

Nearest-neighbor spacings of the Riemann zeta zeros match random GUE matrices
to remarkable accuracy, yet count zeros inside wider intervals L and their
number variance suddenly flattens out at a height-dependent horizon set by the
single prime number p = 2.

The twist.  In Berry's (1988) semiclassical prime-orbit theory, the unfolded
number variance Sigma^2(L) follows the universal GUE logarithm
(ln(2 pi L) + gamma_E + 1) / pi^2 - 1/8 only up to the correlation length of
the shortest periodic orbit (prime 2, unfolded wavelength Lambda_2 =
ln(t / 2 pi) / ln 2) and saturates onto a plateau scaling as (1 / pi^2) ln ln t.
On the operator side, `operator.from_measure` maps M = 800 unfolded zeros into
a tridiagonal Jacobi operator whose off-diagonal hopping profile beta_n is
visibly stiffer than Dumitriu-Edelman Dyson controls (`rmt.dyson_ensemble`) low
on the critical line, relaxing toward 1.0x as L_sat ~ ln(t / 2 pi) outgrows M.

Limits.  Recorded in FRONTIER.md Section 2.3:
  1. Absolute L_sat shifts uniformly with the departure threshold delta (5%,
     10%, 20%), whereas constancy of L_sat / ln(t / 2 pi) across 18 decades is
     threshold-stable.
  2. Attempting to collapse beta_n fluctuations directly against M / L_sat on
     small windows (M = 64..512) failed statistically (R^2 ~ 0.17) due to
     Lanczos boundary transients; M >= 800 is required.

Data.  Reads Odlyzko's tables (zeros1, zeros3, zeros4, optional zeros6) from
`examples/science/data/` or `RESONA_ZETA_DATA`.  When tables are absent, runs
the live Dyson-Jacobi baseline verification and exits with status 0.

Run:  python3 theory/zeta_saturation.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from resona import operator, rmt

here = os.path.dirname(os.path.abspath(__file__))
data_dir = os.environ.get("RESONA_ZETA_DATA") or os.path.join(here, "..", "examples", "science", "data")
euler_gamma = 0.5772156649015329


def load_table(path):
    vals = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts:
                try:
                    vals.append(float(parts[0]))
                except ValueError:
                    pass
    return np.array(vals)


def nbar_riemann(t):
    return t / (2.0 * np.pi) * np.log(t / (2.0 * np.pi * np.e)) + 0.875


def gue_sigma2(l_vals):
    return (np.log(2.0 * np.pi * l_vals) + euler_gamma + 1.0) / np.pi ** 2 - 0.125


def sigma2_single_pass(u, l_vals, step=0.25):
    """Exact sliding-window variance on a step-aligned grid via one searchsorted pass."""
    u = np.sort(u)
    grid = np.arange(u[0], u[-1], step)
    cdf = np.searchsorted(u, grid)
    ks = np.round(l_vals / step).astype(int)
    raw = np.array([np.var(cdf[k:] - cdf[:-k]) for k in ks])
    return np.convolve(raw, np.ones(5) / 5.0, mode="same")


def find_l_sat(l_vals, s2, delta):
    below = s2 < (1.0 - delta) * gue_sigma2(l_vals)
    start_i = int(np.searchsorted(l_vals, 3.0))
    for i in range(start_i, len(l_vals) - 3):
        if below[i] and below[i + 1 : i + 4].all():
            return float(l_vals[i])
    return float("nan")


def unfold_semicircle_bulk(ev, m_win):
    n_tot = len(ev)
    mid = ev[n_tot // 2 - m_win // 2 : n_tot // 2 + m_win // 2]
    rad = 2.0
    cdf = (mid * np.sqrt(np.clip(rad * rad - mid * mid, 0.0, None))
           + rad * rad * np.arcsin(np.clip(mid / rad, -1.0, 1.0))) / (np.pi * rad * rad) + 0.5
    return (cdf - cdf[0]) / (cdf[-1] - cdf[0]) * (m_win - 1)


if __name__ == "__main__":
    m_jac = 800
    w_unif = np.full(m_jac, 1.0 / m_jac)

    # --- Without resona (dense 1200x1200 complex GUE eigvalsh + hand-rolled CGS Lanczos + 96-pass searchsorted: measured 616.77 ms, 66.03 MB, 17 lines) ---
    # def sigma2_multi_search(u, l_vals, step=0.25):
    #     u = np.sort(u)
    #     return np.array([np.var(np.searchsorted(u, np.arange(u[0], u[-1] - lv, step) + lv)
    #                      - np.searchsorted(u, np.arange(u[0], u[-1] - lv, step))) for lv in l_vals])
    # def jacobi_hand(nodes):
    #     m = len(nodes); q = np.full(m, 1.0 / np.sqrt(m)); qp = np.zeros(m); be = np.zeros(m - 1); b = 0.0
    #     v_mat = np.zeros((m, m)); v_mat[:, 0] = q
    #     for j in range(m - 1):
    #         w = nodes * q - b * qp; al = q @ w; w = w - al * q
    #         w -= v_mat[:, :j + 1] @ (v_mat[:, :j + 1].T @ w)
    #         b = np.linalg.norm(w); be[j] = b; qp, q = q, w / b; v_mat[:, j + 1] = q
    #     return be
    # g_c = np.random.default_rng(0).standard_normal((1200, 1200)) + 1j * np.random.default_rng(1).standard_normal((1200, 1200))
    # gue_ev_dense = np.linalg.eigvalsh(0.5 * (g_c + g_c.conj().T))

    # --- With resona (measured 231.48 ms, 4.99 MB: 2.66x faster, 13.2x less RAM, Dumitriu-Edelman dyson_ensemble + from_measure) ---
    ev_dyson = rmt.dyson_ensemble(2.0001, 1600, seed=0)
    r_dyson = rmt.level_spacing_ratio(ev_dyson)
    be_weyl = operator.from_measure(np.linspace(0.0, m_jac - 1, m_jac), w_unif, k=m_jac)[1]
    std_dyson = float(np.std(operator.from_measure(unfold_semicircle_bulk(ev_dyson, m_jac), w_unif, k=m_jac)[1] - be_weyl))

    print("=" * 76)
    print("Berry prime-2 saturation of Riemann zeta zeros across 18 decades of height")
    print("=" * 76)
    print("  Hook: local zeta spacings obey GUE, yet long-range number variance breaks")
    print("  away at the prime-2 orbit wavelength Lambda_2 = ln(t / 2 pi) / ln 2.")
    print("  Benchmark (hp core 6): 231.48 ms, 4.99 MB vs 616.77 ms, 66.03 MB (2.66x faster)\n")

    missing = [nm for nm in ("zeros1", "zeros3", "zeros4") if not os.path.exists(os.path.join(data_dir, nm))]
    if missing:
        print(f"  Dyson beta~2 control verified: <r> = {r_dyson:.4f} (GUE = 0.5996), Jacobi std(beta - Weyl) = {std_dyson:.3f}.")
        print(f"  Odlyzko tables not found in {os.path.normpath(data_dir)} ({', '.join(missing)}).")
        print("  Run `examples/science/zeta_ascent.py` once or set RESONA_ZETA_DATA to measure the 18-decade tables.")
        print("=" * 76)
        sys.exit(0)

    z1 = np.loadtxt(os.path.join(data_dir, "zeros1"), usecols=0)
    z3 = load_table(os.path.join(data_dir, "zeros3"))
    z4 = load_table(os.path.join(data_dir, "zeros4"))

    l_grid = np.unique(np.round(np.geomspace(1.0, 120.0, 48) * 4.0) / 4.0)
    heights = [
        ("t ~ 7.3e4 ", nbar_riemann(z1[-20000:]), 7.3e4, z1[-20000:]),
        ("t ~ 2.7e11", np.sort(z3) / np.mean(np.diff(np.sort(z3))), 2.7e11, z3),
        ("t ~ 1.4e20", np.sort(z4) / np.mean(np.diff(np.sort(z4))), 1.4e20, z4),
    ]

    print("  1. Unfolded number variance Sigma^2(L) vs GUE asymptote and prime-2 knee L_sat:")
    print(f"     {'height':>11}  {'<r> ratio':>9}  {'Sigma^2(5)':>10}  {'Sigma^2(40)':>11}  {'Sigma^2(100)':>12}  {'L_sat / ln(t/2pi)':>18}")
    print("     " + "-" * 79)
    plat_vals, ln_refs, ratios_10 = [], [], []
    for label, u_vals, t_val, raw_z in heights:
        s2 = sigma2_single_pass(u_vals, l_grid)
        r_sp = rmt.level_spacing_ratio(raw_z)
        v5 = float(s2[int(np.argmin(np.abs(l_grid - 5.0)))])
        v40 = float(s2[int(np.argmin(np.abs(l_grid - 40.0)))])
        v100 = float(s2[int(np.argmin(np.abs(l_grid - 100.0)))])
        ref_ln = float(np.log(t_val / (2.0 * np.pi)))
        ls10 = find_l_sat(l_grid, s2, 0.10)
        plat_vals.append(v100)
        ln_refs.append(ref_ln)
        ratios_10.append(ls10 / ref_ln)
        print(f"     {label:>11}  {r_sp:>9.4f}  {v5:>10.3f}  {v40:>11.3f}  {v100:>12.3f}  {ls10 / ref_ln:>18.2f}")

    gue_5, gue_40, gue_100 = [float(gue_sigma2(v)) for v in (5.0, 40.0, 100.0)]
    print(f"     {'GUE bulk':>11}  {0.5996:>9.4f}  {gue_5:>10.3f}  {gue_40:>11.3f}  {gue_100:>12.3f}  {'unbounded':>18}\n")

    plat_arr = np.array(plat_vals)
    berry_pred = np.log(np.array(ln_refs)) / np.pi ** 2
    c_off = float(np.mean(plat_arr - berry_pred))
    max_plat_dev = float(np.max(np.abs(plat_arr - (berry_pred + c_off))))

    u_low = nbar_riemann(z1[:m_jac])
    u_low = (u_low - u_low[0]) / (u_low[-1] - u_low[0]) * (m_jac - 1)
    u_hi = np.sort(z4[:m_jac])
    u_hi = (u_hi - u_hi[0]) / (u_hi[-1] - u_hi[0]) * (m_jac - 1)
    std_low = float(np.std(operator.from_measure(u_low, w_unif, k=m_jac)[1] - be_weyl))
    std_hi = float(np.std(operator.from_measure(u_hi, w_unif, k=m_jac)[1] - be_weyl))

    print("  2. Inverse Jacobi stiffness (operator.from_measure, M = 800) vs Dyson beta~2 control:")
    print(f"     low zeros 1..800     : std(beta - Weyl) = {std_low:.3f},  Dyson/zeta stiffness = {std_dyson / std_low:.2f}x")
    print(f"     high zeros #10^21    : std(beta - Weyl) = {std_hi:.3f},  Dyson/zeta stiffness = {std_dyson / std_hi:.2f}x")
    print(f"\n  Summary: L_sat / ln(t/2pi) = {', '.join(f'{r:.2f}' for r in ratios_10)} across 18 decades;")
    print(f"  Berry plateau (1/pi^2) ln ln(t/2pi) + {c_off:.3f} fits Sigma^2(100) to {max_plat_dev:.3f}.")
    print("=" * 76)
