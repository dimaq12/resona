"""sff_typicality.py: the spectral form factor by filtered typicality.

Background.  A first attempt read the spectral form factor
K(t) = |Tr e^{-iHt}|^2 from the stochastic Lanczos quadrature measure.  It
failed (correlation 0.45 with the dense result), because a quadrature measure
does not carry the pair correlations of eigenvalues.  The note that recorded
the failure named the next candidate: filtered-typicality estimators.  This
script is the record of that second attempt, which was registered in advance
as possibly failing again.

Estimator.  For each Gaussian probe z_r,

    e_r(t) = <z_r| e^{-iHt} g(H) |z_r>,     E[e_r] = Tr(e^{-iHt} g(H)),

with g a bulk filter (a Gaussian in H here).  The naive |mean e_r|^2 carries a
bias of order D^2/p.  The cross-pair estimator

    K_est(t) = mean over r != s of Re( e_r(t) conj(e_s(t)) )

is unbiased for |Tr U g|^2, because independence removes the diagonal terms
exactly.  Time evolution is incremental Lanczos stepping with
`resona.operator.apply` (about t ||H|| matvecs in total), so the estimator is
matrix-free.

Verdict of the large run (GOE, D = 512, p = 32 probes, dense eigh as ground
truth, 79 minutes; the numbers are recorded here, and the script below reruns
a smaller instance):

    slope    (t <~ 2)         tracks the truth to about 1 %         works
    plateau  (t > 1.5 D)      est/true = 1.049                      works
    dip and ramp (t ~ 4..600) estimates go negative (-15 where the
                              truth is 12); median est/true on the
                              ramp 0.73, log-log correlation 0.66    fails

Why.  Var[e_r] is about Tr(g^2) = O(D) at every t, so the cross-pair mean over
p probes carries noise of order Tr(g^2)/p ~ D/p, independent of the signal.
The connected dip and ramp signal is K(t) = O(1) to O(t/t_H D).  Resolving it
needs p >~ D/K(t) probes; at the bottom of the dip (K ~ 1) that is p ~ D, which
is no cheaper than exact diagonalisation.  Typicality removes the bias of the
quadrature attempt, but the variance at the connected scale remains, and it
is a limit of statistics, not of estimator design.

Status: parked a second time, now with the price p >~ D/K(t).  What remains
matrix-free: the slope, the plateau, and the one-point spectral quantities
(dynamic structure factor, correlators).  Two-point spectral statistics at the
fluctuation scale need the exact spectrum.

Run:  python3 theory/sff_typicality.py    (D = 192 miniature, 4 to 8 min on a
      laptop; the same three-regime verdict at small scale: slope 1.138,
      dip and ramp 0.760 with 6/19 negative points, plateau 1.444.  With
      p = 24 probes even the plateau is noisy, which is the point.)
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from resona import operator

D, P, DT = 192, 24, 1.0

if __name__ == "__main__":
    print("=" * 74)
    print("SFF BY FILTERED TYPICALITY: the pre-registered retry, measured")
    print("=" * 74)
    rng = np.random.default_rng(0)
    G = rng.standard_normal((D, D))
    H = (G + G.T) / np.sqrt(2 * D)
    ew = np.linalg.eigvalsh(H)
    lam_max = float(np.abs(ew).max())
    g = lambda x: np.exp(-x ** 2 / (2 * (0.4 * lam_max) ** 2))

    ts = np.unique(np.geomspace(0.5, 3.0 * D, 60))
    truth = np.array([abs(np.sum(g(ew) * np.exp(-1j * ew * t))) ** 2 for t in ts])

    mv = lambda v: H @ v
    E = np.zeros((P, len(ts)), complex)
    t0 = time.perf_counter()
    for r in range(P):
        z = rng.standard_normal(D)
        y = operator.apply(mv, g, z, k=64).astype(complex)
        t_cur, it = 0.0, 0
        while it < len(ts):
            if ts[it] <= t_cur + 1e-9:
                E[r, it] = z @ y
                it += 1
                continue
            step = min(DT, ts[it] - t_cur)
            y = operator.apply(mv, lambda l: np.exp(-1j * step * l), y, k=24)
            t_cur += step
    print(f"\n  evolution: {time.perf_counter()-t0:.0f}s "
          f"({P} probes, ~{int(ts[-1]/DT)} steps, matrix-free)")

    iu = np.triu_indices(P, 1)
    K_est = np.array([float(np.mean(np.real(E[iu[0], j] * np.conj(E[iu[1], j]))))
                      for j in range(len(ts))])

    plateau = ts > 1.5 * D
    ramp = (ts > 15) & (ts < 0.8 * D)
    slope = ts < 2
    print(f"\n  {'regime':>10} {'truth scale':>12} {'est/true':>9}")
    print(f"  {'slope':>10} {np.mean(truth[slope]):12.1f} "
          f"{np.mean(K_est[slope])/np.mean(truth[slope]):9.3f}")
    print(f"  {'dip+ramp':>10} {np.mean(truth[ramp]):12.1f} "
          f"{np.mean(K_est[ramp])/np.mean(truth[ramp]):9.3f}   "
          f"(negative excursions: {int(np.sum(K_est[ramp] < 0))}/{int(ramp.sum())} points)")
    print(f"  {'plateau':>10} {np.mean(truth[plateau]):12.1f} "
          f"{np.mean(K_est[plateau])/np.mean(truth[plateau]):9.3f}")
    print(f"\n  noise floor ~ Tr(g²)/p = {np.sum(g(ew)**2)/P:.1f}  vs ramp signal "
          f"{np.mean(truth[ramp]):.1f}: the wall is p ≳ D/K(t), statistics not bias.")
    print("\n" + "=" * 74)
    print("  Verdict (second attempt): slope and plateau are read matrix-free;")
    print("  the connected dip and ramp need p ~ D/K(t) probes, which at the dip")
    print("  is p ~ D, no cheaper than eigh.  The bias is removed; the variance is")
    print("  the limit.  Two-point fluctuation statistics need the exact spectrum.")
    print("=" * 74)
