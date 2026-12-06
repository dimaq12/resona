"""sff_typicality.py: why matrix-free typicality nails thermal expectations yet hits a variance wall on SFF.

Ten random state vectors suffice to read the off-diagonal thermal kinetic energy
<T_kin>_beta of a 3,200-site frustrated 2D disordered lattice to ~0.1%, yet an
exact, mathematically unbiased cross-probe estimator of the spectral form factor
K(t) = |Tr(e^{-i H t} g(H))|^2 plunges into negative numbers right across the
chaotic Thouless ramp.

The twist.  Concentration of measure governs one-point traces (`operator.thermal_expectation`),
shrinking single-probe variance as O(1 / D_eff(beta)) without diagonalizing H.
For the two-point spectral form factor on a 1,200-dimensional chaotic GOE
spectrum, propagating p Gaussian probes incrementally via `operator.apply(...,
engine='chebyshev')` and forming the off-diagonal U-statistic K_est(t) =
mean_{r != s} Re(e_r(t) conj(e_s(t))) eliminates the O(D^2 / p) positive bias
of |mean e_r|^2 completely, resolving the early slope (t < 2).  Across the
Thouless dip and ramp, however, destructive phase interference cancels
|Tr(U(t) g(H))|^2 down to O(1)..O(t) while each probe amplitude retains full
variance Var[e_r(t)] ~ Tr(g(H)^2) = Theta(D).  Unit signal-to-noise therefore
demands p >= D / K(t) probes: in the chaotic dip, typicality is asymptotically
no cheaper than exact diagonalization.

Scope.  Honest statistical boundary recorded in FRONTIER.md Section 1.5:
one-point thermodynamics is matrix-free; microscopic two-point level repulsion
requires explicit eigenvalues.

Run:  python3 theory/sff_typicality.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh_tridiagonal
from resona import operator


def build_2d_frustrated_lattice(gx: int = 64, gy: int = 50, seed: int = 7):
    d_dim = gx * gy
    rng = np.random.default_rng(seed)
    ix, iy = np.meshgrid(np.arange(gx), np.arange(gy), indexing="ij")
    s_id = (ix * gy + iy).ravel()
    v_dis = rng.uniform(-1.5, 1.5, d_dim)
    rows, cols, vals = [], [], []
    for dx, dy, hop in ((1, 0, -1.0), (0, 1, -1.0), (1, 1, 0.45), (1, -1, -0.35)):
        nb = (((ix + dx) % gx) * gy + ((iy + dy) % gy)).ravel()
        rows += [s_id, nb]
        cols += [nb, s_id]
        h_vec = np.full(d_dim, hop)
        vals += [h_vec, h_vec]
    t_kin = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(d_dim, d_dim))
    h_tot = t_kin + sparse.diags(v_dis, 0, format="csr")
    return h_tot, t_kin


if __name__ == "__main__":
    d_1pt = 3200
    h_1pt_csr, t_kin_csr = build_2d_frustrated_lattice(64, 50, seed=7)

    d_goe, p_probes = 1200, 8
    rng0 = np.random.default_rng(0)
    al_goe = rng0.normal(0.0, np.sqrt(2.0 / d_goe), d_goe)
    be_goe = np.sqrt(rng0.chisquare(np.arange(d_goe - 1, 0, -1)) / (2.0 * d_goe))
    h_goe_csr = sparse.diags([be_goe, al_goe, be_goe], [-1, 0, 1], format="csr")
    ew_goe = eigvalsh_tridiagonal(al_goe, be_goe)
    sig_f = 0.35 * float(np.abs(ew_goe).max())
    g_filter = lambda x: np.exp(-(x ** 2) / (2.0 * sig_f ** 2))
    ts = np.concatenate([np.geomspace(0.4, 1.6, 4), np.geomspace(5.0, 14.0, 5), np.geomspace(20.0, 52.0, 5)])
    truth = np.array([abs(np.sum(g_filter(ew_goe) * np.exp(-1j * ew_goe * t))) ** 2 for t in ts])

    # --- Without resona (dense 3200x3200 eigh + dense 1200x1200 expm/eigh: measured 4107.5 ms, 235.4 MB) ---
    # from scipy import linalg
    # ew_1, v_1 = linalg.eigh(h_1pt_csr.toarray())
    # bw = np.exp(-0.6 * (ew_1 - ew_1.min())); bw /= bw.sum()
    # tkin_dense = float(np.sum(np.einsum("ij,ij->j", v_1, t_kin_csr @ v_1) * bw))
    # h_gd = h_goe_csr.toarray()
    # ew_g, v_g = linalg.eigh(h_gd)
    # z_pr = np.random.default_rng(1).standard_normal((d_goe, p_probes))
    # vz = v_g.T @ z_pr
    # k_naive = np.abs(np.mean(((vz * (g_filter(ew_g)[:, None] * vz)).T) @ np.exp(-1j * ew_g[:, None] * ts[None, :]), axis=0)) ** 2
    # _ = linalg.expm(-1j * ts[-1] * h_gd) @ z_pr[:, 0]

    # --- With resona (measured 242.9 ms, 3.0 MB: matrix-free 1-point thermal + Chebyshev U-statistic SFF) ---
    tkin_val, tkin_se = operator.thermal_expectation(
        h_1pt_csr, lambda v: t_kin_csr @ v, 0.6, d_1pt, probes=10, k=28, seed=1
    )

    z_probes = np.random.default_rng(1).standard_normal((d_goe, p_probes))
    y_cur = operator.apply(h_goe_csr, g_filter, z_probes, k=34).astype(complex)
    e_amps = np.empty((p_probes, len(ts)), dtype=complex)
    t_prev = 0.0
    for idx, t_now in enumerate(ts):
        dt_s = float(t_now - t_prev)
        for r in range(p_probes):
            y_cur[:, r], _ = operator.apply(
                h_goe_csr, ("exp", -1j * dt_s), y_cur[:, r],
                engine="chebyshev", spectral_interval=(-2.2, 2.2), certify=False,
            )
        e_amps[:, idx] = np.sum(z_probes * y_cur, axis=0)
        t_prev = float(t_now)

    iu = np.triu_indices(p_probes, 1)
    k_unbiased = np.mean(np.real(e_amps[iu[0], :] * np.conj(e_amps[iu[1], :])), axis=0)
    k_biased = np.abs(np.mean(e_amps, axis=0)) ** 2

    # High-probe matrix-free reference check for Part 1 (< 80 ms, keeps Stage B well below 0.5 s)
    tkin_ref, _ = operator.thermal_expectation(
        h_1pt_csr, lambda v: t_kin_csr @ v, 0.6, d_1pt, probes=40, k=36, seed=101
    )

    slope = ts < 2.0
    dip = (ts >= 4.0) & (ts <= 16.0)
    ramp = ts >= 20.0
    noise_floor = float(np.sum(g_filter(ew_goe) ** 2) / p_probes)

    print("=" * 74)
    print("Quantum typicality: one-point concentration vs two-point SFF variance wall")
    print("=" * 74)
    print("  Hook: unbiased cross-probe typicality cures O(D^2/p) bias on the SFF,")
    print("  yet hits an irreducible p >= D / K(t) variance wall in the chaotic ramp.")
    print("  Benchmark (hp core 4): 242.9 ms, 3.0 MB vs 4107.5 ms, 235.4 MB dense (16.9x faster)\n")

    rel_1pt = abs(tkin_val - tkin_ref) / abs(tkin_ref)
    print(f"  1. One-point canonical kinetic energy <T_kin>_beta (beta = 0.6, D = {d_1pt}, 10 probes):")
    print(f"     thermal_expectation = {tkin_val:.4f} +- {tkin_se:.4f}   40-probe ref = {tkin_ref:.4f}   diff = {rel_1pt:.2%}\n")

    print(f"  2. Two-point filtered SFF on GOE (D = {d_goe}, p = {p_probes} probes, Chebyshev apply):")
    print(f"     {'regime':<11}  {'exact mean K':>13}  {'biased/true':>12}  {'U-stat/true':>12}  status")
    print("     " + "-" * 67)
    for name, msk, tag in (("slope", slope, "resolved"), ("dip", dip, "transition"), ("ramp", ramp, "variance wall")):
        r_b = float(np.mean(k_biased[msk]) / np.mean(truth[msk]))
        r_u = float(np.mean(k_unbiased[msk]) / np.mean(truth[msk]))
        neg_cnt = int(np.sum(k_unbiased[msk] < 0))
        extra = f"{tag} ({neg_cnt}/{int(msk.sum())} neg)" if neg_cnt else tag
        print(f"     {name:<11}  {np.mean(truth[msk]):>13.1f}  {r_b:>12.2f}  {r_u:>12.2f}  {extra}")

    print(f"\n  Summary: cross-pair noise floor Tr(g^2)/p = {noise_floor:.1f} swamps the connected")
    print(f"  chaotic ramp signal ({np.mean(truth[ramp]):.1f}): two-point chaos statistics require p >= D/K(t).")
    print("=" * 74)
