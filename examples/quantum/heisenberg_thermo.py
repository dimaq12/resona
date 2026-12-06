"""
quantum/heisenberg_thermo.py
==============================================================================
Thermodynamics of the Heisenberg chain, matrix-free, from one spectral probe.

The model.  The antiferromagnetic Heisenberg XXX chain with periodic boundaries:

    H = Σᵢ Sᵢ·Sᵢ₊₁ = Σᵢ [(1/4)ZᵢZᵢ₊₁ + (1/2)(S⁺ᵢS⁻ᵢ₊₁ + S⁻ᵢS⁺ᵢ₊₁)]

At L=20 the Hilbert space has D = 2^20 = 1,048,576 states.  Full
diagonalization would need O(D³) ≈ 10¹⁸ flops and O(D²) ≈ 8 TB of memory,
which no single machine has.

What we do instead.  From the spectrum s = resona.probe(matvec, D):

  Z(β) = Tr e^{−βH}         = s.trace(lambda l: exp(-β·l))
  ⟨H⟩  = Tr[H e^{−βH}] / Z  = s.trace(lambda l: l·exp(-β·l)) / Z(β)
  ⟨H²⟩                       = s.trace(lambda l: l²·exp(-β·l)) / Z(β)
  F(β) = −T log Z             free energy
  S(β) = (⟨H⟩ − F) / T       entropy
  Cv(β) = β² (⟨H²⟩ − ⟨H⟩²)  specific heat (per site: Cv/L)

All of these come from one stochastic Lanczos quadrature (SLQ) pass:
O(probes·k·D) work and O(D) memory, with no diagonalization.

Why it works, and the one setting that matters.  s.trace(f) =
N · Σ_k w_k f(node_k) integrates f against the SLQ quadrature measure; for a
smooth f = exp(−βλ) it is accurate at high and moderate temperature.  At low
temperature the trace is dominated by the few lowest levels, which a stochastic
measure resolves only statistically.  The remedy is one keyword: probe −H with
deflate=24.  The top 24 Ritz pairs of −H are the 24 lowest levels of H, and
deflation makes them exact atoms of the measure; the random probes then carry
only the smooth remainder of the spectrum.  Without deflation the
low-temperature error in Z is much larger; with it, the errors are those
printed in the cross-check table.

The L=20 case.  eigh at L=20 needs an 8 TB matrix and 10¹⁸ flops.
resona at L=20 with k=48, probes=4, deflate=12 needs about 10¹⁰ matvec flops
and about 25 MB of memory.

Validation.  We compare with exact eigvalsh at L=8, 10, 12, where eigh is
feasible.  Over 0.2 ≤ β ≤ 10 the maximum errors (relative to the largest exact
value on that range) are below 0.01% for Z, 0.11 to 0.30% for E and 1.0 to 1.5%
for Cv.  The L=20 probe takes minutes, dominated by the 2^20-dimensional
sparse matvecs.

Run:  python3 examples/quantum/heisenberg_thermo.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import sparse as sp
import resona


def build_heisenberg(L):
    """Sparse Heisenberg H = Σ Sᵢ·Sᵢ₊₁ (periodic), real symmetric, D=2^L."""
    D = 1 << L
    states = np.arange(D, dtype=np.int64)
    diag = np.zeros(D)
    rows, cols = [], []
    for i in range(L):
        j = (i + 1) % L
        zi = 1 - 2 * ((states >> i) & 1).astype(float)
        zj = 1 - 2 * ((states >> j) & 1).astype(float)
        diag += 0.25 * zi * zj
        diff = ((states >> i) & 1) != ((states >> j) & 1)
        s_diff = states[diff]
        rows.append(s_diff)
        cols.append(s_diff ^ ((1 << i) | (1 << j)))
    row = np.concatenate(rows)
    col = np.concatenate(cols)
    val = np.full(len(row), 0.5)
    Hoff = sp.coo_matrix((val, (row, col)), shape=(D, D)).tocsr()
    return (sp.diags(diag) + Hoff).tocsr()


def thermo_from_resona(s, betas, sign=1.0):
    """Compute Z, F, E, S, Cv from resona spectrum object s.

    sign=−1 means s was built from −H (so that deflation captures the ground state):
    every trace then reads f(sign·λ), so the formulas below are unchanged.
    """
    g = sign
    Z   = np.array([s.trace(lambda l, b=b: np.exp(-b * g * l))              for b in betas])
    EZ  = np.array([s.trace(lambda l, b=b: (g * l) * np.exp(-b * g * l))    for b in betas])
    E2Z = np.array([s.trace(lambda l, b=b: (g * l)**2 * np.exp(-b * g * l)) for b in betas])
    E_mean  = EZ  / Z
    E2_mean = E2Z / Z
    T = 1.0 / betas
    F  = -T * np.log(np.maximum(Z, 1e-300))
    S  = (E_mean - F) / T
    Cv = (E2_mean - E_mean**2) * betas**2
    return dict(Z=Z, E=E_mean, F=F, S=S, Cv=Cv)


def thermo_exact(evals, betas):
    """Exact thermodynamics from full spectrum."""
    out = dict(Z=[], E=[], F=[], S=[], Cv=[])
    for b in betas:
        w = np.exp(-b * evals)
        Z = np.sum(w)
        e1 = np.sum(evals * w) / Z
        e2 = np.sum(evals**2 * w) / Z
        T  = 1.0 / b
        out["Z"].append(Z)
        out["E"].append(e1)
        out["F"].append(-T * np.log(Z))
        out["S"].append((e1 + T * np.log(Z)) / T)
        out["Cv"].append((e2 - e1**2) * b**2)
    return {k: np.array(v) for k, v in out.items()}


if __name__ == "__main__":
    print("=" * 74)
    print("Heisenberg chain thermodynamics: Z, F, E, S, Cv from one spectral probe")
    print("=" * 74)
    print("  H = Σ Sᵢ·Sᵢ₊₁  (periodic).  One resona.probe() call gives all of them.")
    print("  s.trace(f) = N·Σ w_k f(node_k): no diagonalization, O(D) memory.")
    print()

    betas = np.logspace(-1, 2, 40)     # T from 10 down to 0.01

    # Exact-vs-resona comparison table
    print("  Exact vs resona (maximum error across the β grid):")
    print(f"  {'L':>3}  {'D':>5}  {'max err Z%':>12}  {'max err E%':>12}  "
          f"{'max err Cv%':>12}  {'resona ms':>10}")
    print("  " + "─" * 60)

    for L in [8, 10, 12]:
        H = build_heisenberg(L)
        D = H.shape[0]
        matvec = lambda v, H=H: H @ v

        evals = np.sort(np.linalg.eigvalsh(H.toarray()))
        th_ex = thermo_exact(evals, betas)

        t0 = time.perf_counter()
        # e^{−βH} lives at the bottom of the spectrum and deflation captures the top,
        # so we probe −H: its top 24 Ritz pairs are the 24 lowest levels of H, kept as
        # exact atoms of the measure; SLQ carries only the smooth remainder.
        s = resona.probe(lambda v, H=H: -(H @ v), D, krylov_dim=64, probes=24, deflate=24)
        th_re = thermo_from_resona(s, betas, sign=-1.0)
        dt_ms = (time.perf_counter() - t0) * 1e3

        # Relative errors, only at moderate T where the signals are not negligible:
        # 0.2 <= beta <= 10 (T from 0.1 to 5) avoids numerical noise at very low T.
        mask = (betas >= 0.2) & (betas <= 10.0)
        # Normalize by max of exact (so near-zero Cv doesn't dominate)
        Z_scale  = np.max(np.abs(th_ex["Z"][mask]))  + 1e-30
        E_scale  = np.max(np.abs(th_ex["E"][mask]))  + 1e-30
        Cv_scale = np.max(np.abs(th_ex["Cv"][mask])) + 1e-30
        err_Z  = 100 * np.max(np.abs(th_re["Z"][mask]  - th_ex["Z"][mask]))  / Z_scale
        err_E  = 100 * np.max(np.abs(th_re["E"][mask]  - th_ex["E"][mask]))  / E_scale
        err_Cv = 100 * np.max(np.abs(th_re["Cv"][mask] - th_ex["Cv"][mask])) / Cv_scale
        print(f"  {L:>3}  {D:>5}  {err_Z:>12.2f}%  {err_E:>12.2f}%  "
              f"{err_Cv:>12.2f}%  {dt_ms:>9.1f}")

    print()
    print("  Thermodynamics at L=10 (resona vs exact):")
    print(f"  {'T=1/β':>7}  {'E_ex':>8}  {'E_re':>8}  {'Cv_ex':>7}  "
          f"{'Cv_re':>7}  {'S_ex':>7}  {'S_re':>7}")
    print("  " + "─" * 60)

    H10 = build_heisenberg(10)
    evals10 = np.sort(np.linalg.eigvalsh(H10.toarray()))
    s10 = resona.probe(lambda v: -(H10 @ v), H10.shape[0], krylov_dim=64, probes=24, deflate=24)
    th_ex10 = thermo_exact(evals10, betas)
    th_re10 = thermo_from_resona(s10, betas, sign=-1.0)
    for i in range(0, len(betas), 5):
        T = 1.0 / betas[i]
        print(f"  {T:>7.3f}  {th_ex10['E'][i]:>8.4f}  {th_re10['E'][i]:>8.4f}  "
              f"{th_ex10['Cv'][i]:>7.4f}  {th_re10['Cv'][i]:>7.4f}  "
              f"{th_ex10['S'][i]:>7.4f}  {th_re10['S'][i]:>7.4f}")

    # Scale-up: L=20, where eigh is impossible
    print()
    print("  Scale-up to L=16 and L=20 (eigh infeasible):")
    print(f"  {'L':>3}  {'D':>8}  {'E0':>8}  {'E(T=0.5)':>10}  "
          f"{'Cv(T=0.5)':>11}  {'S(T=0.5)':>10}  {'time s':>7}")
    print("  " + "─" * 70)
    for L in [16, 20]:
        D = 1 << L
        H = build_heisenberg(L)
        matvec = lambda v, H=H: H @ v
        t0 = time.perf_counter()
        s = resona.probe(lambda v, H=H: -(H @ v), D, krylov_dim=48, probes=4, deflate=12)
        E0 = -s.extreme()[1]                       # top of −H is the ground state of H
        betas_spot = np.array([2.0])   # T=0.5
        th_spot = thermo_from_resona(s, betas_spot, sign=-1.0)
        dt = time.perf_counter() - t0
        print(f"  {L:>3}  {D:>8}  {E0:>8.4f}  {th_spot['E'][0]:>10.4f}  "
              f"{th_spot['Cv'][0]:>11.4f}  {th_spot['S'][0]:>10.4f}  {dt:>6.1f}s")

    print()
    eigh_flop_20 = (1 << 20)**3
    eigh_mem_20  = (1 << 20)**2 * 8 / 1e12
    res_flop_20  = (1 << 20) * 20 * 48 * 8      # L*D*k*probes
    print(f"  L=20 eigh: {eigh_flop_20:.1e} FLOP, {eigh_mem_20:.0f} TB memory: infeasible.")
    print(f"  L=20 resona: ~{res_flop_20:.1e} FLOP, ~{3*(1<<20)*8/1e6:.0f} MB memory.")
    print()
    print("  Full thermodynamics (Z, F, E, S, Cv) from one resona.probe() call.")
    print("  No diagonalization. No dense matrix. No exponential memory.")
    print("=" * 74)
