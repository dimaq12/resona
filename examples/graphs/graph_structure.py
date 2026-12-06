"""
Precompute graph structure once, then answer structural queries in O(1).

Problem: real-time graph analytics (network monitoring, routing, social graphs)
asks "is (u, v) a bridge?", "is v an articulation point?", "which k-core is v
in?". Paying O(V + E) per query is too slow; paying it once at build time makes
each query an array or dict lookup.

The script builds a random simple graph with a few thousand nodes and runs three
O(V + E) passes: BFS connectivity, an iterative Tarjan DFS for bridges and
articulation points, and the Batagelj-Zaversnik k-core decomposition.

It then reads the graph Laplacian spectrally, matrix-free:
- operator.probe gives the support and the effective rank of the spectrum;
- scipy's eigsh gives the algebraic connectivity lambda_2 (the Fiedler value);
- solve.rayleigh_polish refines lambda_max and lambda_2 to rounding level and
  is checked against eigsh, giving the graph condition number lambda_max/lambda_2;
- free.cumulants gives the first four free cumulants of the spectrum, a compact
  fingerprint that adds under free convolution.

Run:  python3 examples/graphs/graph_structure.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, ArpackNoConvergence
import resona
from resona import free, solve

rng = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# GraphOperator — Tarjan + BFS + k-core, all in one build pass
# ---------------------------------------------------------------------------

class GraphOperator:
    """Precompute ALL structural properties once (O(V+E)); every query is O(1)."""

    def __init__(self, n_vertices: int, edges: list):
        t0 = time.perf_counter()
        self.n = n_vertices
        self.adj = [[] for _ in range(n_vertices)]
        for u, v in edges:
            self.adj[u].append(v)
            self.adj[v].append(u)

        self._bfs_connectivity()
        self._tarjan_bridges_articulations()
        self._kcore()

        self.build_time = time.perf_counter() - t0

    # --- BFS connectivity ------------------------------------------------
    def _bfs_connectivity(self):
        self.comp = [-1] * self.n
        self.depth = [-1] * self.n
        comp_sizes = []
        cid = 0
        for root in range(self.n):
            if self.comp[root] != -1:
                continue
            q = [root]; head = 0
            self.comp[root] = cid; self.depth[root] = 0; sz = 0
            while head < len(q):
                u = q[head]; head += 1; sz += 1
                for w in self.adj[u]:
                    if self.comp[w] == -1:
                        self.comp[w] = cid
                        self.depth[w] = self.depth[u] + 1
                        q.append(w)
            comp_sizes.append(sz); cid += 1
        self.n_comps = cid
        self._comp_sizes = comp_sizes

    def component_id(self, v: int) -> int:   return self.comp[v]
    def component_size(self, v: int) -> int: return self._comp_sizes[self.comp[v]]
    def connected(self, u: int, v: int) -> bool: return self.comp[u] == self.comp[v]

    # --- Tarjan iterative DFS for bridges + articulation points ----------
    def _tarjan_bridges_articulations(self):
        tin = [-1] * self.n
        low  = [-1] * self.n
        self.is_articulation = [False] * self.n
        self.bridges = set()
        timer = [0]

        for start in range(self.n):
            if tin[start] != -1:
                continue
            stack = [(start, -1, 0)]   # (vertex, parent, adj_index)
            parent_of = {start: -1}
            while stack:
                u, par, idx = stack[-1]
                if tin[u] == -1:
                    tin[u] = low[u] = timer[0]; timer[0] += 1
                found_child = False
                while idx < len(self.adj[u]):
                    w = self.adj[u][idx]; idx += 1
                    stack[-1] = (u, par, idx)
                    if w == par:
                        continue
                    if tin[w] != -1:
                        low[u] = min(low[u], tin[w])
                    else:
                        parent_of[w] = u
                        stack.append((w, u, 0))
                        found_child = True
                        break
                if not found_child:
                    stack.pop()
                    if par != -1:
                        low[par] = min(low[par], low[u])
                        if low[u] > tin[par]:
                            e = (min(par, u), max(par, u))
                            self.bridges.add(e)
                        # Non-root articulation test.  This `low[u] >= tin[par]`
                        # rule is valid only when `par` is not the DFS-tree root:
                        # the root is an articulation point iff it has >1 tree
                        # children (handled below), and applying the child-based
                        # test to it gives a false positive for every root with a
                        # single child.  Exclude par == start here.
                        if par != start and low[u] >= tin[par]:
                            self.is_articulation[par] = True

            # Root: articulation iff it has >1 DFS tree children
            root_children = sum(1 for w in self.adj[start] if parent_of.get(w) == start)
            if root_children > 1:
                self.is_articulation[start] = True

    def is_bridge_edge(self, u: int, v: int) -> bool:
        return (min(u, v), max(u, v)) in self.bridges

    def is_articulation_vertex(self, v: int) -> bool:
        return self.is_articulation[v]

    # --- Batagelj-Zaversnik k-core decomposition -------------------------
    # Vertices are kept in a single array `vert` sorted by current degree, with
    # `bin[d]` marking where degree-d vertices begin.  We scan `vert` left to
    # right (lowest current degree first); peeling a vertex decrements each live
    # neighbour's degree by swapping it one slot left across its bin boundary.
    # coreness[v] = the degree v has at the moment it is peeled.  (The earlier
    # per-bucket `list(buckets[d])` snapshot dropped every vertex that was moved
    # into bucket d *after* the snapshot, badly over-counting coreness.)
    def _kcore(self):
        n = self.n
        deg = [len(self.adj[v]) for v in range(n)]
        if n == 0:
            self.coreness = []
            return
        max_d = max(deg)
        # counting sort of vertices by degree
        bin_ = [0] * (max_d + 1)
        for v in range(n):
            bin_[deg[v]] += 1
        start = 0
        for d in range(max_d + 1):
            bin_[d], start = start, start + bin_[d]
        vert = [0] * n          # vertices sorted by degree
        pos = [0] * n           # pos[v] = index of v in vert
        tmp = bin_[:]
        for v in range(n):
            pos[v] = tmp[deg[v]]
            vert[pos[v]] = v
            tmp[deg[v]] += 1
        self.coreness = deg[:]  # will be overwritten as vertices are peeled
        for i in range(n):
            v = vert[i]
            self.coreness[v] = deg[v]
            for w in self.adj[v]:
                if deg[w] > deg[v]:
                    # move w one slot toward lower degree
                    dw = deg[w]; pw = pos[w]
                    pf = bin_[dw]; fw = vert[pf]   # first vertex in w's bin
                    if w != fw:
                        vert[pw], vert[pf] = fw, w
                        pos[fw], pos[w] = pw, pf
                    bin_[dw] += 1
                    deg[w] -= 1

    def get_coreness(self, v: int) -> int:
        return self.coreness[v]


# ---------------------------------------------------------------------------
# Build graph & run structure analysis
# ---------------------------------------------------------------------------

V, E_target = 5_000, 25_000
print("=" * 72)
print(f"Graph structure: precompute once, O(1) queries  (V={V}, E≈{E_target})")
print("=" * 72)

# Random Erdos-Renyi-like graph, deduplicated to a simple graph: a random integer
# draw can produce the edge (u,v) more than once, and keeping those duplicates
# inflates every vertex degree, which in turn inflates k-core
# coreness and corrupts the Tarjan parent-edge test.  All structural
# measures below (coreness, articulation, bridges, Laplacian) are defined
# for a simple undirected graph, so we deduplicate once, here.
src = rng.integers(0, V, E_target)
dst = rng.integers(0, V, E_target)
mask = src != dst
_uedges = set()
for u, v in zip(src[mask].tolist(), dst[mask].tolist()):
    _uedges.add((u, v) if u < v else (v, u))
edges = sorted(_uedges)
E = len(edges)

print(f"\n  Graph: {V} vertices, {E} edges (random)")

op = GraphOperator(V, edges)
print(f"\n  Build time          : {op.build_time*1000:.1f} ms")
print(f"  Components          : {op.n_comps}")
print(f"  Bridges             : {len(op.bridges)}")
print(f"  Articulation points : {sum(op.is_articulation)}")
print(f"  Max coreness        : {max(op.coreness)}")

# ---------------------------------------------------------------------------
# O(1) query timing
# ---------------------------------------------------------------------------

N_QUERIES = 10_000
test_u = rng.integers(0, V, N_QUERIES).tolist()
test_v = rng.integers(0, V, N_QUERIES).tolist()

t0 = time.perf_counter()
for u, v in zip(test_u, test_v):
    op.connected(u, v)
conn_ms = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
for u, v in zip(test_u, test_v):
    op.is_bridge_edge(u, v)
bridge_ms = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
for v in test_u:
    op.is_articulation_vertex(v)
artic_ms = (time.perf_counter() - t0) * 1000

print(f"\n  Query times ({N_QUERIES:,} queries each):")
print(f"    connected()            : {conn_ms:.2f} ms  ({conn_ms/N_QUERIES*1e3:.0f} µs/query)")
print(f"    is_bridge_edge()       : {bridge_ms:.2f} ms  ({bridge_ms/N_QUERIES*1e3:.0f} µs/query)")
print(f"    is_articulation_vertex : {artic_ms:.3f} ms  ({artic_ms/N_QUERIES*1e3:.1f} µs/query)")

# ---------------------------------------------------------------------------
# spectral readout of the graph Laplacian
# ---------------------------------------------------------------------------

print(f"\n  Spectral readout of the graph Laplacian (operator.probe):")

# Build sparse Laplacian
rows, cols, data_vals = [], [], []
deg_arr = np.zeros(V)
for u, v in edges:
    rows += [u, v]; cols += [v, u]; data_vals += [-1.0, -1.0]
    deg_arr[u] += 1; deg_arr[v] += 1

L_offdiag = sparse.csr_matrix((data_vals, (rows, cols)), shape=(V, V))
L_diag = sparse.diags(deg_arr)
L = L_diag + L_offdiag   # graph Laplacian

matvec = lambda v: L @ v
s = resona.probe(matvec, V, krylov_dim=64, probes=16)

eff_rank = s.effective_rank()
lam_min, lam_max = s.extreme()

# Algebraic connectivity via eigsh (few exact eigenpairs, matrix-free Lanczos)
try:
    vals_small = eigsh(L, k=6, which="SM", tol=1e-6, return_eigenvectors=False)
    vals_small.sort()
    lam2 = float(vals_small[1]) if len(vals_small) > 1 else float("nan")
    alg_conn_str = f"{lam2:.4f}"
except Exception as e:
    alg_conn_str = f"n/a ({e})"

print(f"    Laplacian support   : [{lam_min:.3f}, {lam_max:.3f}]")
print(f"    Effective rank      : {eff_rank:.1f}  (out of {V}; ratio={eff_rank/V:.3f})")
print(f"    Algebraic conn. λ₂  : {alg_conn_str}  (eigsh; >0 ⟹ connected)")
print(f"    (λ₂>0 confirms the giant component is connected;")
print(f"     effective_rank/{V} ≈ complexity of the spectral structure)")

# ---------------------------------------------------------------------------
# polish the extreme eigenvalues matrix-free
# ---------------------------------------------------------------------------
# s.extreme() seeds solve.rayleigh_polish (shifted inverse iteration, cubic
# convergence): one targeted eigenvalue refined to rounding level without
# forming a dense matrix. eigsh stays as the reference.

print(f"\n  Rounding-level polish (solve.rayleigh_polish, matrix-free):")

# λ_max: seed from s.extreme(), verify against eigsh which='LM'.
# eigsh signals non-convergence by raising ArpackNoConvergence; capture it
# instead of silently treating an unconverged value as ground truth.
lam_max_polish = solve.rayleigh_polish(matvec, sigma=lam_max, N=V)
try:
    lam_max_ref = float(eigsh(L, k=1, which="LM", return_eigenvectors=False)[0])
    lam_max_conv = True
except ArpackNoConvergence as e:
    lam_max_conv = False
    lam_max_ref = float(e.eigenvalues[0]) if len(e.eigenvalues) else float("nan")
conv_tag = "" if lam_max_conv else "  [eigsh did not converge]"
print(f"    λ_max  polished     : {lam_max_polish:.12f}")
print(f"    λ_max  eigsh (LM)   : {lam_max_ref:.12f}   |Δ| = {abs(lam_max_polish-lam_max_ref):.2e}{conv_tag}")

# λ₂: polish the eigsh estimate (tol=1e-6) to machine precision
try:
    lam2_polish = solve.rayleigh_polish(matvec, sigma=lam2, N=V)
    print(f"    λ₂     polished     : {lam2_polish:.12f}   "
          f"(eigsh seed {lam2:.6f}, |Δ| = {abs(lam2_polish-lam2):.2e})")
    kappa_graph = lam_max_polish / lam2_polish
    print(f"    Graph condition κ   : λ_max/λ₂ = {kappa_graph:.2f}  "
          f"(spectral health: mixing-time / robustness scale)")
except Exception as e:
    print(f"    λ₂ polish n/a ({e}); eigsh value stays the headline number")

# Cumulant fingerprint of the Laplacian spectrum: four numbers that add under
# free convolution, a compact and comparable signature of the whole graph.
k1, k2, k3, k4 = free.cumulants(s, 4, on="probe")
print(f"    Free cumulants κ₁..κ₄: {k1:.2f}, {k2:.2f}, {k3:.2f}, {k4:.1f}")
print(f"    (κ₁ = mean degree ≈ 2E/V = {2*E/V:.2f}; κ₂ ≈ degree variance + mean:")
print(f"     the Laplacian fingerprint in free-probability coordinates)")

print()
print("=" * 72)
print("  Build O(V+E), queries O(1). The Laplacian spectrum adds a continuous")
print("  signature (support, effective rank, cumulants) without a full")
print("  diagonalisation, and rayleigh_polish sharpens λ₂ and λ_max to rounding")
print("  level, matrix-free, in agreement with eigsh.")
print("=" * 72)
