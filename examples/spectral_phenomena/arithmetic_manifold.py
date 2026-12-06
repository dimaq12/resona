"""
arithmetic_manifold.py: do spectral invariants group elementary operations into families?

Twelve elementary bit and arithmetic operations (+, min, max, &, |, ^, ~&,
parity, <<1, >>1, >, =) on 3-bit integers are each written as an operator
matrix A (rows: output states, columns: input states |a⟩⊗|b⟩, a, b ∈ {0..7}).
`resona.probe` reads the spectrum of the Gram matrix AᵀA (symmetric, so
non-square operators are handled) and six numbers form each operation's
fingerprint: effective rank, extreme eigenvalues and the first three moments.
k-means (k = 4) and pairwise distances then test whether the operations fall
into the families Boolean / Arithmetic / Shift / Relational without labels.

Part 2 adds the free cumulants κ₁..κ₄ of the same probed spectra
(`free.cumulants(s, 4, on='probe')`, no extra matvecs) and clusters again.

Result and limitation: this is an exploratory experiment with 12 points.  The
clusters are compact (silhouette 0.40, and 0.61 with the cumulants), but they
match the expected families only 50% of the time.  The spectral invariants
capture part of the structure, not the family labels.

Run:   python3 examples/spectral_phenomena/arithmetic_manifold.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
import resona
from resona import free

# build the 12 elementary operation matrices
# 3-bit integers: a, b ∈ {0..7}.  Input state: index a*M + b (M=8).
# Output state: index = f(a,b) % M (or clamped to output dimension).

M = 8   # 3-bit integers


def bitop(func, out_dim=M):
    """Operator matrix for a bitwise function f(a,b)."""
    A = np.zeros((out_dim, M * M))
    for a in range(M):
        for b in range(M):
            A[func(a, b) % out_dim, a * M + b] = 1.0
    return A


ops = {}

# arithmetic
A_add = np.zeros((2 * M - 1, M * M))   # sum can be 0..14
for a in range(M):
    for b in range(M):
        A_add[a + b, a * M + b] = 1.0
ops['+'] = A_add

A_min = np.zeros((M, M * M))
for a in range(M):
    for b in range(M):
        A_min[min(a, b), a * M + b] = 1.0
ops['min'] = A_min

A_max = np.zeros((M, M * M))
for a in range(M):
    for b in range(M):
        A_max[max(a, b), a * M + b] = 1.0
ops['max'] = A_max

# Boolean
ops['&']  = bitop(lambda a, b: a & b)
ops['|']  = bitop(lambda a, b: a | b)
ops['^']  = bitop(lambda a, b: a ^ b)
ops['~&'] = bitop(lambda a, b: (~a) & b)
ops['xp1'] = bitop(lambda a, b: (a ^ b) & 1)   # parity

# shifts
ops['<<1'] = bitop(lambda a, b: (a << 1) & 7)
ops['>>1'] = bitop(lambda a, b: a >> 1)

# relational
A_gt = np.zeros((2, M * M))
for a in range(M):
    for b in range(M):
        A_gt[1 if a > b else 0, a * M + b] = 1.0
ops['>'] = A_gt

A_eq = np.zeros((2, M * M))
for a in range(M):
    for b in range(M):
        A_eq[1 if a == b else 0, a * M + b] = 1.0
ops['='] = A_eq


# spectral fingerprint

def spectral_fingerprint(A, k=20, probes=12):
    """
    Spectral invariants of A from resona.probe on the Gram matrix AᵀA.
    Returns (base, kappa):
      base   6 features [eff_rank, lam_min, lam_max, m1, m2, m3];
      kappa  4 free cumulants κ₁..κ₄ of the same probed spectrum
             (read from the same object, no extra matvecs).
    A can be non-square.
    """
    n = A.shape[1]   # input dimension
    ATA = A.T @ A   # n×n, symmetric PSD

    def mv(v):
        return ATA @ v

    s = resona.probe(mv, n, krylov_dim=min(k, n - 1), probes=probes)
    lam_min, lam_max = s.extreme()
    er = s.effective_rank()
    m1 = s.moment(1)
    m2 = s.moment(2)
    m3 = s.moment(3)
    base = np.array([er, lam_min, lam_max, m1, m2, m3])
    kappa = np.asarray(free.cumulants(s, 4, on="probe"))
    return base, kappa


names = sorted(ops.keys())
fingerprints = {}
cumulant_fp = {}
for name in names:
    fingerprints[name], cumulant_fp[name] = spectral_fingerprint(ops[name])

# ── build feature matrix and normalise ───────────────────────────────────────
X = np.array([fingerprints[n] for n in names])   # 12 × 6
X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)   # z-score


# ── pairwise distances ────────────────────────────────────────────────────────
n_ops = len(names)
D = np.zeros((n_ops, n_ops))
for i in range(n_ops):
    for j in range(n_ops):
        D[i, j] = np.linalg.norm(X_norm[i] - X_norm[j])


# ── k-means clustering (k=4, expected families) ──────────────────────────────

def kmeans(X, k, n_init=20, max_iter=200, seed=7):
    rng = np.random.default_rng(seed)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        idx = rng.choice(len(X), k, replace=False)
        centers = X[idx].copy()
        labels = np.zeros(len(X), dtype=int)
        for _ in range(max_iter):
            dists = np.array([[np.linalg.norm(x - c) for c in centers] for x in X])
            new_labels = dists.argmin(axis=1)
            if np.all(new_labels == labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if mask.any():
                    centers[c] = X[mask].mean(axis=0)
        inertia = sum(np.linalg.norm(X[i] - centers[labels[i]])**2 for i in range(len(X)))
        if inertia < best_inertia:
            best_inertia, best_labels = inertia, labels.copy()
    return best_labels


def silhouette(X, labels):
    n = len(X)
    scores = []
    for i in range(n):
        same = labels == labels[i]
        others = ~same
        if same.sum() > 1:
            a = np.mean([np.linalg.norm(X[i] - X[j]) for j in range(n) if j != i and same[j]])
        else:
            a = 0.0
        cluster_ids = set(labels[others])
        if cluster_ids:
            b = min(
                np.mean([np.linalg.norm(X[i] - X[j]) for j in range(n) if labels[j] == c])
                for c in cluster_ids
            )
        else:
            b = 0.0
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)
    return np.mean(scores)


labels_k4 = kmeans(X_norm, k=4)
sil_k4 = silhouette(X_norm, labels_k4)


# expected grouping
EXPECTED = {
    'Boolean':    {'&', '|', '^', '~&', 'xp1'},
    'Arithmetic': {'+', 'min', 'max'},
    'Shift':      {'<<1', '>>1'},
    'Relational': {'>', '='},
}

expected_labels = np.zeros(len(names), dtype=int)
family_names = ['Boolean', 'Arithmetic', 'Shift', 'Relational']
for i, name in enumerate(names):
    for fi, (fam, members) in enumerate(EXPECTED.items()):
        if name in members:
            expected_labels[i] = fi


def label_accuracy(pred, true):
    """Best permutation accuracy."""
    from itertools import permutations
    k = max(pred.max(), true.max()) + 1
    best = 0
    for perm in permutations(range(k)):
        mapped = np.array([perm[p] for p in pred])
        acc = np.mean(mapped == true)
        best = max(best, acc)
    return best


acc = label_accuracy(labels_k4, expected_labels)


# Part 2: enriched fingerprint with the free cumulants κ₁..κ₄ (the coordinates
# in which spectra add under free convolution).  Same probed spectra, 4 extra
# numbers per operator, no extra matvecs.
X_rich = np.array([np.concatenate([fingerprints[n], cumulant_fp[n]]) for n in names])  # 12 × 10
X_rich_norm = (X_rich - X_rich.mean(axis=0)) / (X_rich.std(axis=0) + 1e-12)

labels_rich = kmeans(X_rich_norm, k=4)
sil_rich = silhouette(X_rich_norm, labels_rich)
acc_rich = label_accuracy(labels_rich, expected_labels)

D_rich = np.zeros((n_ops, n_ops))
for i in range(n_ops):
    for j in range(n_ops):
        D_rich[i, j] = np.linalg.norm(X_rich_norm[i] - X_rich_norm[j])


# report
if __name__ == "__main__":
    print("=" * 72)
    print("  Arithmetic manifold: do spectral invariants group elementary operations?")
    print("=" * 72)
    print(f"\n  {n_ops} operators  (M=8 → input dim {M*M}, spectral fingerprint dim 6)")
    print(f"  Features: effective_rank, λ_min, λ_max, Tr(AᵀA), Tr((AᵀA)²), Tr((AᵀA)³)")
    print(f"  Clustering: k-means k=4, {20} random initialisations\n")

    print(f"  {'Op':>6s}  {'eff.rank':>9s}  {'λ_min':>8s}  {'λ_max':>8s}  {'cluster':>8s}  {'expected':>10s}")
    print(f"  {'-'*6}  {'-'*9}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*10}")
    for i, name in enumerate(names):
        fp = fingerprints[name]
        cl = labels_k4[i]
        exp_fam = next(fam for fam, mems in EXPECTED.items() if name in mems)
        print(f"  {name:>6s}  {fp[0]:>9.2f}  {fp[1]:>8.3f}  {fp[2]:>8.3f}  "
              f"{'k'+str(cl):>8s}  {exp_fam:>10s}")

    print(f"\n  k-means clusters (k=4):")
    for c in range(4):
        members = [names[i] for i in range(n_ops) if labels_k4[i] == c]
        print(f"    cluster {c}: {members}")

    print(f"\n  Expected families:")
    for fam, members in EXPECTED.items():
        print(f"    {fam:<12s}: {sorted(members)}")

    print(f"\n  Silhouette score  (k=4): {sil_k4:.3f}   (1=perfect, 0=overlap, <0=wrong)")
    print(f"  Best-perm accuracy vs expected families: {acc*100:.0f}%")

    # Show pairwise distance summary: intra-family vs inter-family
    intra, inter = [], []
    for i in range(n_ops):
        for j in range(i + 1, n_ops):
            if expected_labels[i] == expected_labels[j]:
                intra.append(D[i, j])
            else:
                inter.append(D[i, j])
    print(f"\n  Pairwise spectral distances (z-scored features):")
    print(f"    Intra-family (same expected group): mean={np.mean(intra):.2f}  max={np.max(intra):.2f}")
    print(f"    Inter-family (diff expected group): mean={np.mean(inter):.2f}  min={np.min(inter):.2f}")
    sep = np.mean(inter) / max(np.mean(intra), 1e-12)
    print(f"    Separation ratio (inter/intra mean): {sep:.2f}x")

    # Part 2 report
    print(f"\n  Part 2. Enriched fingerprint: the 6 base features plus free cumulants κ₁..κ₄")
    print(f"  (free.cumulants(s, 4, on='probe'): the coordinates in which spectra add under ⊞)")
    print(f"\n  {'Op':>6s}  {'κ₁':>9s}  {'κ₂':>10s}  {'κ₃':>11s}  {'κ₄':>12s}  {'cluster':>8s}")
    print(f"  {'-'*6}  {'-'*9}  {'-'*10}  {'-'*11}  {'-'*12}  {'-'*8}")
    for i, name in enumerate(names):
        kp = cumulant_fp[name]
        print(f"  {name:>6s}  {kp[0]:>9.3f}  {kp[1]:>10.2f}  {kp[2]:>11.1f}  {kp[3]:>12.0f}  "
              f"{'k'+str(labels_rich[i]):>8s}")

    print(f"\n  k-means clusters on the enriched (10-feature) fingerprint:")
    for c in range(4):
        members = [names[i] for i in range(n_ops) if labels_rich[i] == c]
        print(f"    cluster {c}: {members}")

    intra_r, inter_r = [], []
    for i in range(n_ops):
        for j in range(i + 1, n_ops):
            if expected_labels[i] == expected_labels[j]:
                intra_r.append(D_rich[i, j])
            else:
                inter_r.append(D_rich[i, j])
    sep_rich = np.mean(inter_r) / max(np.mean(intra_r), 1e-12)
    print(f"\n  Silhouette (enriched): {sil_rich:.3f}   vs base {sil_k4:.3f}")
    print(f"  Best-perm accuracy (enriched): {acc_rich*100:.0f}%   vs base {acc*100:.0f}%")
    print(f"  Separation ratio (enriched): {sep_rich:.2f}x   vs base {sep:.2f}x")

    print("\n" + "=" * 72)
    print(f"  Silhouette {sil_k4:.2f}, best-perm accuracy {acc*100:.0f}%.")
    print(f"  Spectral invariants from resona.probe (no training, no labels)")
    print(f"  separate the 12 operations with inter/intra distance ratio {sep:.1f}x.")
    if sil_k4 > 0.3:
        print(f"  The clusters are compact (silhouette > 0.3), but they match the expected")
        print(f"  families only {acc*100:.0f}% of the time.")
    elif sil_k4 > 0.0:
        print(f"  The clustering is weak (silhouette 0 to 0.3): partial structure only.")
    else:
        print(f"  The clustering is poor (silhouette ≤ 0): spectral moments alone")
        print(f"  do not separate these operators; richer features are needed.")
    print(f"  Adding the free cumulants κ₁..κ₄ makes the clusters tighter:")
    print(f"  silhouette {sil_k4:.2f} → {sil_rich:.2f}, separation {sep:.2f}x → {sep_rich:.2f}x,")
    print(f"  but the accuracy against the families stays at {acc_rich*100:.0f}%.")
    print("=" * 72)
