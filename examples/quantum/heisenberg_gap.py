"""
quantum/heisenberg_gap.py
==============================================================================
A gap indicator for the Heisenberg chain from Z(beta) = Tr exp(-beta H).

The problem.  The antiferromagnetic Heisenberg chain

    H = sum_i S_i . S_{i+1}      (open boundaries)

has a singlet ground state and a triplet first excitation separated by a gap
Delta = E_1 - E_0.  Thermodynamics carries a trace of the gap: the specific heat
Cv(beta) = beta^2 * Var_beta(H) has a maximum at an inverse temperature beta*
set by the low-energy scale.

What we compute.  From one HermitianSpectrum s = resona.probe(H, D):
  Z(beta)     = s.trace(exp(-beta l))                partition function
  <H>(beta)   = s.trace(l exp(-beta l)) / Z          internal energy
  Cv(beta)    = beta^2 * (<H^2> - <H>^2)             specific heat
s.trace(f) = D * sum_k w_k f(node_k) evaluates Tr f(H) from the stochastic
Lanczos nodes and weights, matrix-free, at cost O(probes * k * D).  All three
traces reuse the same Lanczos run.

Limits.  The stochastic estimate of Z(beta) is accurate at small beta and
degrades at large beta, where the exponential amplifies errors in the spectral
tails.  1/beta* is an indicator of the gap scale, not a gap calculation: below
it agrees with the exact gap to within a factor of about 1.3 for L = 6, 8, 10,
and the 60-point logarithmic beta grid puts all three peaks on the same grid
point.  For an accurate gap use Lanczos within a fixed symmetry sector.

Run:  python3 examples/quantum/heisenberg_gap.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import sparse as sp
import resona


def build_heisenberg(L):
    """Sparse Heisenberg H = sum S_i . S_{i+1} (open boundaries)."""
    D = 1 << L
    states = np.arange(D, dtype=np.int64)
    diag = np.zeros(D)
    rows, cols = [], []
    for i in range(L - 1):
        j = i + 1
        zi = 1 - 2 * ((states >> i) & 1).astype(float)
        zj = 1 - 2 * ((states >> j) & 1).astype(float)
        diag += 0.25 * zi * zj
        diff = ((states >> i) & 1) != ((states >> j) & 1)
        s_diff = states[diff]
        flipped = s_diff ^ ((1 << i) | (1 << j))
        rows.append(s_diff)
        cols.append(flipped)
    row = np.concatenate(rows)
    col = np.concatenate(cols)
    val = np.full(len(row), 0.5)
    Hoff = sp.coo_matrix((val, (row, col)), shape=(D, D)).tocsr()
    return (sp.diags(diag) + Hoff).tocsr()


def cv_from_resona(s, betas):
    """Specific heat Cv(beta) = beta^2 (<H^2> - <H>^2) from HermitianSpectrum.trace."""
    Z   = np.array([s.trace(lambda l, b=b: np.exp(-b * l))       for b in betas])
    EZ  = np.array([s.trace(lambda l, b=b: l * np.exp(-b * l))   for b in betas])
    E2Z = np.array([s.trace(lambda l, b=b: l**2 * np.exp(-b * l)) for b in betas])
    E_mean  = EZ  / Z
    E2_mean = E2Z / Z
    return (E2_mean - E_mean**2) * betas**2, Z, E_mean


def cv_exact(evals, betas):
    """Exact Cv(beta) from the full spectrum."""
    Cv = []
    for b in betas:
        w = np.exp(-b * evals)
        Z = np.sum(w)
        e1 = np.sum(evals * w) / Z
        e2 = np.sum(evals**2 * w) / Z
        Cv.append((e2 - e1**2) * b**2)
    return np.array(Cv)


if __name__ == "__main__":
    betas = np.logspace(-1, 2, 60)

    print("=" * 72)
    print("Heisenberg gap indicator from Cv(beta) = beta^2 Var_beta(H), no symmetry sectors")
    print("=" * 72)
    print("  Z(beta) = s.trace(exp(-beta l)),  Cv(beta) = beta^2 (<H^2> - <H>^2).")
    print("  The Cv maximum at beta* indicates the gap scale; it does not compute the gap.")
    print()

    print(f"  {'L':>3}  {'D':>5}  {'E0 exact':>10}  {'E0 resona':>10}  "
          f"{'gap exact':>10}  {'1/beta*':>10}  {'ratio':>7}  {'note':>12}")
    print("  " + "-" * 82)

    for L in [6, 8, 10]:
        H = build_heisenberg(L)
        D = H.shape[0]
        matvec = lambda v, H=H: H @ v

        evals = np.sort(np.linalg.eigvalsh(H.toarray()))
        E0_ex, E1_ex = evals[0], evals[1]
        gap_ex = E1_ex - E0_ex

        t0 = time.perf_counter()
        s = resona.probe(matvec, D, krylov_dim=80, probes=20)
        E0_res = s.extreme()[0]

        Cv_slq, Z_slq, _ = cv_from_resona(s, betas)
        Cv_ex = cv_exact(evals, betas)

        beta_peak_slq = betas[np.argmax(Cv_slq)]
        beta_peak_ex  = betas[np.argmax(Cv_ex)]
        gap_scale = 1.0 / beta_peak_slq
        ratio = gap_scale / gap_ex         # how close to the true gap

        note = "good" if 0.6 <= ratio <= 1.6 else "scale only"
        dt = time.perf_counter() - t0
        print(f"  {L:>3}  {D:>5}  {E0_ex:>10.5f}  {E0_res:>10.5f}  "
              f"{gap_ex:>10.5f}  {gap_scale:>10.5f}  {ratio:>6.2f}x  {note:>12}")

    print()
    print("  Cv(beta) for L=8, exact and from resona:")
    H8 = build_heisenberg(8)
    D8 = H8.shape[0]
    evals8 = np.sort(np.linalg.eigvalsh(H8.toarray()))
    s8 = resona.probe(lambda v: H8 @ v, D8, krylov_dim=80, probes=20)
    Cv8_slq, _, E8_slq = cv_from_resona(s8, betas)
    Cv8_ex  = cv_exact(evals8, betas)

    print(f"  {'beta':>6}  {'T':>6}  {'Cv exact':>10}  {'Cv resona':>10}")
    print("  " + "-" * 40)
    for i in range(0, len(betas), 8):
        print(f"  {betas[i]:>6.3f}  {1/betas[i]:>6.3f}  {Cv8_ex[i]:>10.4f}  {Cv8_slq[i]:>10.4f}")

    print()
    print("  Summary:")
    print("  Z(beta) and Cv(beta) are computed matrix-free with HermitianSpectrum.trace.")
    print("  1/beta* gives the gap scale (ratio column above); it is an indicator only.")
    print("  The stochastic estimate follows the exact Cv at moderate beta and is noisier")
    print("  at large beta.  For an accurate gap, use Lanczos in a fixed symmetry sector.")
    print("=" * 72)
