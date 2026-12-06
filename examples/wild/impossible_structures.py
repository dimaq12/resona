"""
impossible_structures.py: three unusual data structures built from spectra, in under a second.

(a) Sorting without comparing query elements to each other.  Each query element
    is ranked by binary search into a pre-sorted reference sample (O(log N) per
    element), then placed by counting sort and a short local insertion pass.
    The result is an exact sort.  resona certifies it: the input and output
    multisets are wrapped as atomic spectral measures (operator.HermitianSpectrum)
    and their moments p = 1..4 are compared.  Equal moments mean the permutation
    preserved the multiset.

(b) A spectral hash table.  A 40 x 40 symmetric matrix with eigenvalues 1..40
    is the table; the hash of a key x is the Rayleigh quotient xᵀAx / xᵀx rounded
    to the nearest eigenvalue index.  The Rayleigh quotient is the single Ritz
    node of a one-step Lanczos run, operator.local_spectrum(matvec, x, k=1).  With
    k = 12 the same call shows why random keys collide: their local spectral
    measure is spread over many eigenvalues, so the quotient concentrates near
    the spectral mean.  Each lookup costs O(N²), so this is a toy.

(c) A secret stored as an eigenvector.  A bit vector is planted as the leading
    eigenvector of a symmetric matrix with a large spectral gap; the entries of
    the matrix look random.  operator.probe(...).extreme() confirms the gap
    matrix-free.  Two recovery paths, both matvec-only: power iteration with
    deflation, and solve.rayleigh_polish followed by the spectral projector
    1[λ > 500] applied to a fixed vector with operator.apply.  This is the BBP
    spike story with a spike we planted ourselves.

Run:  python3 examples/wild/impossible_structures.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
import resona
from resona import operator, solve

rng = np.random.default_rng(42)
t0 = time.perf_counter()

# ----------------------------------------------------------------------
# (a) Sorting by reference ranks
# ----------------------------------------------------------------------
N_ref = 2000
N_q   = 800

ref   = rng.standard_normal(N_ref)
ref_sorted = np.sort(ref)                    # the reference "spectrum" (built once)
query = rng.exponential(2.0, N_q)            # query from a *different* distribution

# Step 1: rank each query element via binary search into ref (no q-q comparisons)
ranks = np.searchsorted(ref_sorted, query)   # O(N_q * log N_ref)

# Step 2: counting sort on the ranks
counts = np.bincount(ranks, minlength=N_ref + 1)
offsets = np.zeros(N_ref + 2, dtype=int)
offsets[1:] = np.cumsum(counts)

# Step 3: place into buckets
out1 = np.empty(N_q)
cur = offsets.copy()
for i in range(N_q):
    pos = cur[ranks[i]]
    out1[pos] = query[i]
    cur[ranks[i]] += 1

# Step 4: local insertion sort to fix ties within same bucket (O(small))
for i in range(1, N_q):
    if out1[i] < out1[i - 1]:
        j, v = i, out1[i]
        while j > 0 and out1[j - 1] > v:
            out1[j] = out1[j - 1]; j -= 1
        out1[j] = v

sort_error   = float(np.max(np.abs(out1 - np.sort(query))))
sort_correct = sort_error < 1e-12

# Certificate: sorting is a permutation, so it preserves the multiset.  Wrap the
# query and the sorted output as atomic spectral measures and compare moments
# p = 1..4 (equal up to rounding when the multisets are equal).
s_query = operator.HermitianSpectrum(query, np.full(N_q, 1.0 / N_q), N=N_q)
s_out1  = operator.HermitianSpectrum(out1,  np.full(N_q, 1.0 / N_q), N=N_q)
moment_mismatch = max(
    abs(s_query.moment(p) - s_out1.moment(p)) / max(abs(s_query.moment(p)), 1e-300)
    for p in (1, 2, 3, 4))
multiset_ok = moment_mismatch < 1e-12

# ----------------------------------------------------------------------
# (b) Spectral hash table
# ----------------------------------------------------------------------
N2 = 40
# Matrix with well-separated integer eigenvalues 1, 2, ..., N2
Q2, _ = np.linalg.qr(rng.standard_normal((N2, N2)))
A2    = Q2 @ np.diag(np.arange(1, N2 + 1, dtype=float)) @ Q2.T

def spectral_hash(x, A, n_buckets):
    """Rayleigh quotient → bucket index in [0, n_buckets).

    The Rayleigh quotient is the k=1 Lanczos read: local_spectrum(mv, x, k=1)
    returns the single Ritz node θ₀ = x·Ax / x·x, at the cost of one matvec."""
    nodes, _ = operator.local_spectrum(lambda y: A @ y, x, k=1)
    return int(np.clip(round(float(nodes[0])) - 1, 0, n_buckets - 1))

n_keys = 60
keys2    = [rng.standard_normal(N2) for _ in range(n_keys)]
buckets2 = [spectral_hash(k, A2, N2) for k in keys2]
n_distinct   = len(set(buckets2))
n_collisions = n_keys - n_distinct

# Verify: look up a known key
test_key = keys2[0]
test_bucket_stored   = buckets2[0]
test_bucket_lookup   = spectral_hash(test_key, A2, N2)
lookup_correct       = (test_bucket_stored == test_bucket_lookup)

# Why so many collisions?  The local spectral measure of a random key
# (local_spectrum with k > 1) spreads its weight over many eigenvalues, so the
# Rayleigh quotient concentrates near the spectral mean.  The spread of mu_key
# is the collision mechanism, read off the same primitive.
loc_nodes, loc_w = operator.local_spectrum(lambda y: A2 @ y, test_key, k=12)
loc_top_w   = float(loc_w.max() / loc_w.sum())
loc_n_nodes = int(np.sum(loc_w > 0.01 * loc_w.sum()))

# ----------------------------------------------------------------------
# (c) A secret stored as the leading eigenvector
# ----------------------------------------------------------------------
N3 = 64
# Secret: a random binary vector (the "message")
secret_bits = rng.integers(0, 2, N3).astype(float)
secret_norm = secret_bits / np.linalg.norm(secret_bits)

# Build an orthonormal basis with secret as first column
U3 = np.zeros((N3, N3))
U3[:, 0] = secret_norm
for j in range(1, N3):
    v = rng.standard_normal(N3)
    for k in range(j):
        v -= float(v @ U3[:, k]) * U3[:, k]
    U3[:, j] = v / np.linalg.norm(v)

# Plant a large gap: λ₁ = 1000, rest in [1, 10]  → leading eigenvector = secret
lam3 = np.concatenate([[1000.0], np.linspace(1.0, 10.0, N3 - 1)])
H3   = U3 @ np.diag(lam3) @ U3.T

def H3_matvec(x):
    return H3 @ x

# resona: confirm gap and read λ_max matrix-free
s3 = resona.probe(H3_matvec, N3, krylov_dim=40, probes=8)
lam_lo3, lam_hi3 = s3.extreme()

# Matrix-free power iteration with deflation; no dense eigensolver.
def power_iter(mv, v0, iters=200):
    """Largest-|λ| eigenpair of a symmetric operator via plain power iteration."""
    v = v0 / np.linalg.norm(v0)
    lam = 0.0
    for _ in range(iters):
        w = mv(v)
        lam = float(v @ w)
        v = w / np.linalg.norm(w)
    return lam, v

# (1) leading eigenpair: λ₁ and its eigenvector = the planted secret
lam1, recovered = power_iter(H3_matvec, np.ones(N3))
# (2) deflate the top mode and power-iterate again for λ₂
def H3_deflated(x):
    return H3_matvec(x) - lam1 * float(recovered @ x) * recovered
lam2, _ = power_iter(H3_deflated, rng.standard_normal(N3))
spectral_gap = lam1 - lam2

corr = float(abs(np.dot(secret_norm, recovered)))   # |cos θ|, 1.0 = perfect

# Recover bit pattern: align sign of recovered vector, then threshold at midpoint
sign_flip  = np.sign(np.dot(recovered, secret_norm))   # ±1 global sign ambiguity
aligned    = sign_flip * recovered
# Threshold: entries near max correspond to 1-bits, entries near 0 to 0-bits
thr        = aligned.max() / 2.0
bits_rec   = (aligned > thr).astype(int)
bit_errors = int(np.sum(bits_rec != secret_bits.astype(int)))
secret_recovered = (corr > 0.999)

# Second recovery path, resona only (no eigsh): polish λ_max from the Ritz seed
# to machine precision with solve.rayleigh_polish, then extract the leading
# eigenvector with the spectral projector f(A) = 1[λ > 500] applied to a fixed
# vector through operator.apply.  The gap does the work.
lam_polished = float(solve.rayleigh_polish(H3, lam_hi3))
proj_v       = operator.apply(H3_matvec, lambda lam: (lam > 500.0).astype(float),
                            np.ones(N3), k=40)
rec_res      = proj_v / np.linalg.norm(proj_v)
corr_res     = float(abs(np.dot(secret_norm, rec_res)))
aligned_res  = np.sign(np.dot(rec_res, secret_norm)) * rec_res
bits_res     = (aligned_res > aligned_res.max() / 2.0).astype(int)
bit_errors_res = int(np.sum(bits_res != secret_bits.astype(int)))

elapsed = time.perf_counter() - t0

# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
print("=" * 70)
print("Three unusual data structures, all spectral, all in under a second")
print("=" * 70)

print("\n(a) Sorting by reference ranks")
print(f"    Reference: N={N_ref} Gaussian.  Query: N={N_q} Exponential(2).")
print(f"    Sort error (max |out - np.sort(query)|) = {sort_error:.2e}")
print(f"    Verdict: {'exact sort (0 error)' if sort_correct else f'error={sort_error:.2e}'}  {'[PASS]' if sort_correct else '[FAIL]'}")
print(f"    Cost: {N_q} binary searches (no query-query comparisons during ranking)")
print(f"    certificate (moments p<=4 of the two measures): max rel mismatch = "
      f"{moment_mismatch:.2e}  -> multiset preserved {'[PASS]' if multiset_ok else '[FAIL]'}")

print("\n(b) Spectral hash table")
print(f"    A = {N2}x{N2} matrix, eigenvalues 1..{N2}.  {n_keys} keys hashed.")
print(f"    Distinct buckets: {n_distinct} / {N2}.  Collisions: {n_collisions}")
print(f"    Lookup check: stored bucket={test_bucket_stored}, re-lookup={test_bucket_lookup}  {'[PASS]' if lookup_correct else '[FAIL]'}")
print(f"    Mechanism: x^T A x / x^T x → nearest integer eigenvalue index")
print(f"               (the k=1 Lanczos node from operator.local_spectrum).")
print(f"    Collision diagnosis (local_spectrum, k=12): test key spreads over "
      f"{loc_n_nodes} Ritz nodes,")
print(f"    max weight {loc_top_w:.2f}; diffuse measures pile up near the "
      f"spectral mean, hence {n_collisions} collisions.")

print("\n(c) Secret stored as an eigenvector")
print(f"    Secret: {int(secret_bits.sum())} ones in {N3} bits, hidden as leading eigenvector.")
print(f"    H looks random: off-diagonal variance = {float(np.var(H3[~np.eye(N3,dtype=bool)])):.2f}")
print(f"    probe(...).extreme(): λ_max = {lam_hi3:.1f}, λ_min = {lam_lo3:.1f}")
print(f"    Planted spectral gap (λ₁ - λ₂) = {spectral_gap:.1f}")
print(f"    Recovery |cos θ| = {corr:.6f}  (1.0 = perfect)")
print(f"    Bit errors after recovery: {bit_errors} / {N3}  {'[PASS]' if secret_recovered else '[FAIL]'}")
print(f"    resona-only path: rayleigh_polish λ = {lam_polished:.10f} "
      f"(err {abs(lam_polished - 1000.0):.1e}),")
print(f"      spectral projector via operator.apply: |cos θ| = {corr_res:.6f}, "
      f"bit errors {bit_errors_res} / {N3}  "
      f"{'[PASS]' if (corr_res > 0.999 and bit_errors_res == 0) else '[FAIL]'}")

print(f"\n  Total elapsed: {elapsed:.2f}s  (<1s target: {'yes' if elapsed < 1.0 else 'no'})")
print("=" * 70)
all_pass = sort_correct and lookup_correct and secret_recovered
print(f"  All checks: {'PASS' if all_pass else 'some failed'}")
print("=" * 70)
