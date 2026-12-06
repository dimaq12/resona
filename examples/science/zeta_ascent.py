"""
zeta_ascent.py: spacing statistics of the Riemann zeros at three heights.

Odlyzko's computations showed that the local statistics of the Riemann zeros
approach those of GUE random matrices as one moves up the critical line.  This
script repeats the comparison on his published tables: the first 100,000 zeros,
and 10^4 zeros starting at zero number 10^12 + 1 and at 10^21 + 1 (stored as
offsets, so the local precision is kept).  Three reads are used.

  1. The mean spacing ratio <r> (rmt.level_spacing_ratio) over whole tables.
     It decreases from about 0.611 for the first 100,000 zeros towards the GUE
     bulk value 0.5996.  Each high table holds only 10^4 zeros, so there <r> is
     known to about +-0.002 (one sigma), i.e. two digits; the script prints the
     error bar with each value.

  2. rmt.classify_ensemble, averaged over 20 windows of 2000 zeros, separates
     GUE from GOE, which <r> alone cannot do (both lie near 0.53-0.60).

  3. A rigidity read through the Jacobi matrix.  A window of M zeros is turned
     into a Jacobi matrix with operator.from_measure, and the fluctuation of its
     off-diagonal profile beta about a rigid (Weyl) reference is compared with
     density-matched GUE controls.  Low on the line the zeros are more rigid
     than GUE (Berry's saturation of the number variance at the scale
     L* ~ ln t); higher up, the saturation scale exceeds the window and the
     ratio GUE/zeta should approach 1.  The script prints this ratio for each
     window.

Notes.  Odlyzko's tables are accurate to about 3e-9.  Windows are unfolded with
the Riemann-von Mangoldt law (absolute zeros) or the local mean spacing (offset
tables, where the density is constant to about 1e-7).  The controls are GUE bulk
spectra carried to the same density (4 per height).  The result is an
observation with controls and error bars, not a theorem.

Data: downloaded once from https://www-users.cse.umn.edu/~odlyzko/zeta_tables/
into examples/science/data/ (about 2 MB, cached and not tracked).  If the tables
cannot be downloaded, the script says so and exits with status 0.

Run:  python3 examples/science/zeta_ascent.py
"""
import sys, os
# Cap BLAS threads before numpy is imported: oversubscription on many-core or
# shared machines can turn the n=2400 eigvalsh controls from seconds into
# minutes.  Four threads are enough for these dense solves.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from resona import operator, rmt
from resona.rmt import level_spacing_ratio

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BASE = "https://www-users.cse.umn.edu/~odlyzko/zeta_tables/"
TABLES = {"zeros1": "first 100,000 zeros",
          "zeros3": "zeros #10^12+1…+10^4 (offsets from 267653395647)",
          "zeros4": "zeros #10^21+1…+10^4 (offsets from 144176897509546973000)"}
M = 800                      # window turned into a Jacobi matrix
N_GUE = 4
rng = np.random.default_rng(0)


def fetch(name):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        print(f"  downloading {name} ({TABLES[name]}) …")
        urllib.request.urlretrieve(BASE + name, path)
    vals = []
    for line in open(path):
        try:
            vals.append(float(line.split()[0]))
        except (ValueError, IndexError):
            pass                                   # header lines in zeros3/4
    return np.array(vals)


def nbar(t):
    return t / (2 * np.pi) * np.log(t / (2 * np.pi * np.e)) + 7.0 / 8.0


def unfold(levels, absolute):
    """→ unit-mean-spacing coordinates, affinely mapped to [0, M−1]."""
    lv = np.sort(levels)
    u = nbar(lv) if absolute else lv / np.mean(np.diff(lv))
    return (u - u[0]) / (u[-1] - u[0]) * (M - 1)


def jacobi_beta(u):
    return operator.from_measure(u, np.full(M, 1.0 / M), k=M)[1]


def r_values(levels, eps=1e-9):
    """The per-pair min/max spacing ratios whose mean is level_spacing_ratio."""
    s = np.diff(np.sort(np.asarray(levels, float)))
    s = s[s > eps]
    return np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])


def r_mean_err(levels):
    """⟨r⟩ and its 1σ sampling error (SE = std/√n).  The ratios are weakly
    correlated, so this slightly underestimates the error; it is enough to show
    that 10^4 zeros fix ⟨r⟩ to about ±0.002, i.e. about two digits."""
    r = r_values(levels)
    return float(r.mean()), float(r.std(ddof=1) / np.sqrt(len(r)))


if __name__ == "__main__":
    print("=" * 76)
    print("Up the critical line: Odlyzko's zero tables read with resona")
    print("=" * 76)
    try:
        z1 = fetch("zeros1")
        z12 = fetch("zeros3")
        z21 = fetch("zeros4")
    except Exception as e:
        print(f"\n  Odlyzko tables unreachable ({e}).")
        print(f"  Nothing was computed.  Connect to the network (or place the files")
        print(f"  zeros1, zeros3, zeros4 in {DATA}) and re-run.")
        sys.exit(0)

    # Read 1: ⟨r⟩ over whole tables
    print(f"\n  Read 1: ⟨r⟩ over whole tables (ref GUE bulk 0.5996, Poisson 0.386):", flush=True)
    for name, z in [("first 100,000 zeros (t ≤ 74 921)", z1),
                    ("10⁴ zeros at #10^12  (t ≈ 2.7·10¹¹)", z12),
                    ("10⁴ zeros at #10^21  (t ≈ 1.4·10²⁰)", z21)]:
        m, se = r_mean_err(z)
        print(f"    {name:>38}:  ⟨r⟩ = {m:.4f} ± {se:.4f}", flush=True)
    print(f"    ⟨r⟩ approaches the GUE value 0.5996 as t grows.  With only 10⁴ zeros")
    print(f"    per high table each value is known to about ±0.002 (1σ), so agreement")
    print(f"    holds to two digits.  (Odlyzko used about 10⁸ zeros for more digits.)")

    # Read 2: classify_ensemble separates GUE from GOE, which ⟨r⟩ cannot.
    # ⟨r⟩ ≈ 0.60 says "chaotic, not Poisson" but GUE and GOE both sit near
    # 0.53-0.60.  The rigidity statistic R4 is ordered GOE (+0.05) > GUE (-0.05),
    # so it names the Dyson class.  One window is noisy (about 2σ between GOE and
    # GUE), so R4 is averaged over 20 disjoint windows of 2000 absolute zeros each
    # (Riemann-von Mangoldt unfolding), as the function's documentation advises.
    import warnings
    W_RMT, N_WIN = 2000, 20
    r4s, classes = [], []
    for i in range(N_WIN):
        seg = z1[i * W_RMT:(i + 1) * W_RMT]
        if len(seg) < W_RMT:
            break
        u = nbar(np.sort(seg))                         # unfold (absolute table)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.exceptions.RankWarning)
            cls, r4 = rmt.classify_ensemble(u)
        r4s.append(r4); classes.append(cls)
    r4s = np.array(r4s)
    gue_frac = sum(c == "GUE" for c in classes)
    print(f"\n  Read 2: classify_ensemble R4 over {len(r4s)} windows of {W_RMT} absolute zeros each:")
    print(f"    mean R4 = {r4s.mean():+.4f} ± {r4s.std(ddof=1) / np.sqrt(len(r4s)):.4f}"
          f"   (GOE ≈ +0.05, GUE ≈ −0.05)")
    print(f"    GUE in {gue_frac}/{len(r4s)} windows.  ⟨r⟩ alone (0.53-0.60 for both GOE")
    print(f"    and GUE) cannot make this distinction.")

    # Read 3: Jacobi β-rigidity against height, shared controls
    print(f"\n  Read 3: building {N_GUE} GUE controls (n={3 * M} dense eigvalsh) …",
          flush=True)
    weyl = np.linspace(0, M - 1, M)
    be_weyl = jacobi_beta(weyl)
    s_gue = []
    for _ in range(N_GUE):
        n3 = 3 * M
        G = rng.standard_normal((n3, n3)) + 1j * rng.standard_normal((n3, n3))
        ev = np.linalg.eigvalsh((G + G.conj().T) / 2)
        mid = ev[n3 // 2 - M // 2: n3 // 2 + M // 2]
        R = np.sqrt(2 * n3)
        cdf = (mid * np.sqrt(np.clip(R * R - mid * mid, 0, None))
               + R * R * np.arcsin(np.clip(mid / R, -1, 1))) / (np.pi * R * R) + 0.5
        s_gue.append(float((jacobi_beta(unfold(cdf, absolute=False)) - be_weyl).std()))
    g_mean, g_err = float(np.mean(s_gue)), float(np.std(s_gue))

    windows = [("t ≈ 10²–10³   (zeros 1…800)", z1[:M], True),
               ("t ≈ 7.5·10⁴  (zeros 99 200…100 000)", z1[-M:], True),
               ("zero #10^12  (t ≈ 2.7·10¹¹)", z12[:M], False),
               ("zero #10^21  (t ≈ 1.4·10²⁰)", z21[:M], False)]
    print(f"\n  Read 3: fluctuation of the off-diagonal profile of the Jacobi matrix")
    print(f"  (window M={M}; GUE controls: {g_mean:.2f} ± {g_err:.2f}, n={N_GUE}; "
          f"Weyl reference = rigid lattice)\n")
    print(f"    {'window':>38} {'std(β−Weyl)':>12} {'GUE/zeta':>9}")
    for name, z, absolute in windows:
        s_z = float((jacobi_beta(unfold(z, absolute)) - be_weyl).std())
        print(f"    {name:>38} {s_z:12.3f} {g_mean / s_z:8.2f}x", flush=True)
    print(f"\n    A ratio above 1 means the zeros are more rigid than GUE (Berry")
    print(f"    saturation).  The excess is expected to decay towards 1 as the")
    print(f"    saturation scale L* ~ ln t outgrows the window.")

    print("\n" + "=" * 76)
    print("  Three heights on the critical line: ⟨r⟩ approaches the GUE value")
    print("  0.5996 (to about ±0.002 with 10⁴ zeros), and the Jacobi rigidity read")
    print("  compares the extra stiffness of the zeros with GUE at each height.")
    print("=" * 76)
