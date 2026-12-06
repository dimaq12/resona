"""
A graph with three-valued edge labels, read through its Laplacian spectrum.

Edges carry labels from {0, 1, 2}: 0 = absent, 1 = weak link, 2 = strong link.
The labels become real Laplacian weights (weak 0.5, strong 2.0, a 4x contrast),
plus a +0.01 diagonal shift that makes L positive definite. operator.probe then
reads a spectral fingerprint by stochastic Lanczos quadrature, without calling
eig:
- the effective rank (participation ratio Tr(L)^2 / Tr(L^2)), the mean
  eigenvalue and the spread;
- the first four free cumulants (free.cumulants), which scale as
  kappa_n -> c^n kappa_n when all weights are multiplied by c;
- the condition number s.condition(), meaningful because L is positive definite;
- the Beta-closure spectrum rmt.levels(s, n), compared with dense eigvalsh.

Three graphs share one stochastic block model topology (8 cliques of 10 nodes,
5% inter-cluster edges): all weak, all strong, and mixed (40% strong).

What the run shows: multiplying every weight by 4 multiplies the mean eigenvalue
by 4 and kappa_n by about 4^n, and leaves the participation ratio unchanged, since
that ratio is scale invariant (only the small shift breaks the invariance). Mixing
weak and strong edges does lower it, from 70.6 to 66.4 of 80. The Beta closure
assumes a smooth spectrum, and its 12% residual on the mixed graph reflects the
block structure that a smooth shape cannot represent.

Limitation: the Laplacian is real. The GF(3) labels are used only as weights; a
genuine GF(3) operator would need cube roots of unity and complex spectral
analysis, which this example does not attempt.

Run:  python3 examples/logic/ternary_graph.py
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import sparse
import resona
from resona import free, rmt


# ---------------------------------------------------------------------------
# 1.  Graph construction
# ---------------------------------------------------------------------------

WEIGHT_MAP = {1: 0.5, 2: 2.0}   # GF(3) label -> real weight; 4x contrast


def clustered_ternary_graph(n_clusters, cluster_size, inter_prob,
                            strong_fraction, seed=0):
    """
    Stochastic block model: k clusters of size m each.
    Intra-cluster edges: all present (probability 1.0).
    Inter-cluster edges: present with probability inter_prob.
    Labels assigned by strong_fraction (fraction of edges that get label=2).

    The result is a structured graph: tight cliques joined by a few sparse links.
    """
    rng = np.random.default_rng(seed)
    n = n_clusters * cluster_size
    edges = []

    def make_label():
        return 2 if rng.random() < strong_fraction else 1

    # Intra-cluster (all present)
    for c in range(n_clusters):
        base = c * cluster_size
        for i in range(cluster_size):
            for j in range(i + 1, cluster_size):
                edges.append((base + i, base + j, make_label()))

    # Inter-cluster (sparse)
    for c1 in range(n_clusters):
        for c2 in range(c1 + 1, n_clusters):
            for i in range(cluster_size):
                for j in range(cluster_size):
                    if rng.random() < inter_prob:
                        u = c1 * cluster_size + i
                        v = c2 * cluster_size + j
                        edges.append((u, v, make_label()))

    return n, edges


def build_ternary_laplacian(n, edge_list):
    """
    L_T = D - A, where A[u,v] = WEIGHT_MAP[label].
    Tiny diagonal shift (+0.01) makes L strictly positive definite (no zero mode).
    """
    rows, cols, vals = [], [], []
    deg = np.zeros(n)
    for u, v, label in edge_list:
        r = WEIGHT_MAP.get(label, 0.0)
        rows += [u, v]; cols += [v, u]; vals += [-r, -r]
        deg[u] += r; deg[v] += r
    for i in range(n):
        rows.append(i); cols.append(i); vals.append(deg[i] + 0.01)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))


# ---------------------------------------------------------------------------
# 2.  Spectral fingerprint via operator.probe
# ---------------------------------------------------------------------------

def spectral_fingerprint(L):
    """Probe L and return a dict with key spectral metrics.

    s.moment(p) returns Tr(L^p).  Mean eigenvalue = Tr(L)/n.
    Variance = Tr(L^2)/n - (Tr(L)/n)^2.
    """
    n = L.shape[0]
    matvec = lambda x: L @ x
    sp = resona.probe(matvec, n, krylov_dim=min(48, n - 1), probes=16, seed=7)
    r_eff    = sp.effective_rank()
    trace1   = sp.moment(1)          # Tr(L)
    trace2   = sp.moment(2)          # Tr(L^2)
    mean_lam = trace1 / n            # mean eigenvalue
    spread   = np.sqrt(max(trace2 / n - mean_lam**2, 0.0))  # std of eigenvalues
    xs       = np.linspace(0.01, mean_lam + 4 * spread + 0.1, 300)
    rho      = sp.density(xs)
    peak     = float(xs[np.argmax(rho)])
    # Further reads from the same spectrum (no extra matvecs):
    kappa    = tuple(free.cumulants(sp, 4, on="probe"))   # free cumulants, additive coordinates
    cond     = sp.condition()           # κ = λ_max/λ_min (valid: L is PD, +0.01 shift)
    return dict(n=n, r_eff=r_eff, mu1=mean_lam, spread=spread, peak=peak,
                kappa=kappa, cond=cond), sp


# ---------------------------------------------------------------------------
# 3.  GF(3) label arithmetic (as in ternary_carleman.py)
# ---------------------------------------------------------------------------

def ternary_product(a, b):
    """Multiplication in GF(3): {0,1,2} x {0,1,2} -> {0,1,2}."""
    return (a * b) % 3


def edge_product_spectrum(edge_list):
    """
    Compute the distribution of ternary_product(label_i, label_j) over all
    edge pairs.  Illustrates the GF(3) multiplicative structure on the edge set.
    """
    labels = [w for _, _, w in edge_list]
    counts = {0: 0, 1: 0, 2: 0}
    for a in labels:
        for b in labels:
            counts[ternary_product(a, b)] += 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


# ---------------------------------------------------------------------------
# 4.  Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Stochastic block model: 8 clusters of 10 nodes each = 80 total
    # Intra-cluster: all connected (dense cliques).
    # Inter-cluster: sparse (5% probability).
    K = 8; M = 10   # 8 clusters x 10 nodes = 80 nodes

    print("=" * 72)
    print("Ternary graph: 3-valued edge weights, spectral fingerprint via operator.probe")
    print("=" * 72)
    print(f"  Stochastic block model: {K} clusters x {M} nodes = {K*M} nodes total")
    print(f"  Intra-cluster: all edges present.  Inter-cluster: ~5% sparsity.")
    print(f"  Edge labels in GF(3): 0=absent  1=weak  2=strong")
    print(f"  Real weights: 1 -> {WEIGHT_MAP[1]}  (weak)   2 -> {WEIGHT_MAP[2]}  (strong, 4x contrast)")
    print()

    configs = [
        ("all-weak  (label=1)", 0.00),   # strong_fraction=0 -> all label 1
        ("all-strong(label=2)", 1.00),   # strong_fraction=1 -> all label 2
        ("mixed (40% strong) ", 0.40),   # 60% weak, 40% strong
    ]

    results = []
    spectra = []   # (spectrum, Laplacian) per config, for the reads below
    for label, s_frac in configs:
        n, edges = clustered_ternary_graph(K, M, inter_prob=0.05,
                                           strong_fraction=s_frac, seed=42)
        n_weak   = sum(1 for _, _, w in edges if w == 1)
        n_strong = sum(1 for _, _, w in edges if w == 2)
        L = build_ternary_laplacian(n, edges)

        t0 = time.perf_counter()
        fp, sp = spectral_fingerprint(L)
        t_spec = time.perf_counter() - t0

        ep = edge_product_spectrum(edges)
        results.append((label, n_weak, n_strong, fp, t_spec, ep))
        spectra.append((sp, L))

    # Print results table
    print(f"  {'Graph':24s}  {'E':>4}  {'w':>4}  {'s':>4}  "
          f"{'r_eff':>7}  {'r_eff/n':>7}  {'mean_lam':>9}  {'spread':>7}  time")
    print("  " + "-" * 78)
    for lbl, nw, ns, fp, t, ep in results:
        n_nodes = fp['n']
        print(f"  {lbl:24s}  {nw+ns:>4}  {nw:>4}  {ns:>4}  "
              f"{fp['r_eff']:>7.2f}  {fp['r_eff']/n_nodes:>7.3f}  "
              f"{fp['mu1']:>9.3f}  {fp['spread']:>7.3f}  {t*1e3:.0f}ms")

    print()
    r_weak   = results[0][3]['r_eff']
    r_strong = results[1][3]['r_eff']
    r_mixed  = results[2][3]['r_eff']
    n_nodes  = results[0][3]['n']
    print(f"  Spectral effective rank (out of n={n_nodes}):")
    print(f"    all-weak   r_eff = {r_weak:.2f}  (r_eff/n = {r_weak/n_nodes:.3f})")
    print(f"    all-strong r_eff = {r_strong:.2f}  (r_eff/n = {r_strong/n_nodes:.3f})  "
          f"ratio = {r_strong/r_weak:.3f}x")
    print(f"    mixed      r_eff = {r_mixed:.2f}  (r_eff/n = {r_mixed/n_nodes:.3f})")
    print()

    if abs(r_strong - r_weak) / r_weak < 0.02:
        print(f"  r_eff(weak) and r_eff(strong) differ by less than 2%. The participation")
        print(f"  ratio Tr(L)²/Tr(L²) is invariant under a uniform weight scaling, so the")
        print(f"  4x contrast moves mean_lam by 4x and leaves r_eff unchanged (up to the")
        print(f"  +0.01 shift). Mixing weak and strong edges changes the shape and lowers r_eff.")
    else:
        delta = (r_weak - r_strong) / r_weak * 100
        print(f"  r_eff drops by {delta:.1f}% going from all-weak to all-strong.")
        print(f"  Strong-edge cliques are spectrally tighter: fewer modes carry the energy.")

    print()
    print(f"  Mean eigenvalue ratio (strong/weak): "
          f"{results[1][3]['mu1']/results[0][3]['mu1']:.2f}x  (= weight ratio 2.0/0.5 = 4x, as expected)")

    # Further reads from the same spectra (no extra matvecs)
    print()
    print(f"  Free-cumulant fingerprint κ₁..κ₄ (free.cumulants: the coordinates that")
    print(f"  add under free convolution; weight scaling w → c·w sends κ_n → cⁿ·κ_n):")
    for lbl, _, _, fp, _, _ in results:
        k1, k2, k3, k4 = fp['kappa']
        print(f"    {lbl:24s}  κ₁={k1:7.3f}  κ₂={k2:8.2f}  κ₃={k3:9.1f}  κ₄={k4:11.1f}")
    kw, ks = results[0][3]['kappa'], results[1][3]['kappa']
    print(f"    scaling check (strong/weak): κ₁ ratio = {ks[0]/kw[0]:.2f} (≈ 4¹)   "
          f"κ₂ ratio = {ks[1]/kw[1]:.2f} (≈ 4² = 16)")
    print()
    print(f"  Condition number s.condition() (valid: the +0.01 shift makes L positive definite;")
    print(f"  κ here reads λ_max in units of the regularised zero mode):")
    for (lbl, _, _, fp, _, _) in results:
        print(f"    {lbl:24s}  κ = {fp['cond']:10.1f}")
    print()
    sp_mix, L_mix = spectra[2]
    lam_dense = np.sort(np.linalg.eigvalsh(L_mix.toarray()))
    lam_beta = rmt.levels(sp_mix, len(lam_dense))
    lvl_err = np.abs(lam_beta - lam_dense)
    rel = lvl_err.mean() / max(lam_dense.std(), 1e-12)
    print(f"  Beta-closure spectrum (mixed graph): rmt.levels(s, {len(lam_dense)}) vs dense eigvalsh")
    print(f"    mean |Δλ| = {lvl_err.mean():.3f}  ({rel*100:.1f}% of the spectral spread)")
    print(f"    The Beta closure assumes a smooth spectrum; the residual reflects the")
    print(f"    block structure of the graph, which a smooth shape cannot represent.")

    print()
    print(f"  GF(3) edge label product distribution:")
    for lbl, nw, ns, _, _, ep in results:
        dist = "  ".join(f"p({k})={v:.2f}" for k, v in sorted(ep.items()))
        print(f"    {lbl:24s}  {dist}")

    print()
    print(f"  The fingerprint is computed matrix-free by operator.probe (stochastic")
    print(f"  Lanczos quadrature on the L_T matvec, n={n_nodes}). The one dense eigvalsh")
    print(f"  above serves only as ground truth for the Beta-closure check.")
    print(f"  r_eff = Tr(L)²/Tr(L²) is the participation ratio: roughly how many")
    print(f"  eigenvalues carry the spectral weight.")
    print()
    print(f"  Limitation: this Laplacian is real-valued. A GF(3) Laplacian would use")
    print(f"  cube-root-of-unity eigenvalues; that requires complex-valued spectral analysis")
    print(f"  and is outside the scope of this demo.")
    print("=" * 72)
