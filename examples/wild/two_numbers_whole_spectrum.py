"""
two_numbers_whole_spectrum.py: all N eigenvalues of a smooth-band operator from
its support and two moments, plus a certified matrix-free log-determinant.

Reconstruction.  resona is given a large structured SPD operator only through a
matvec; the matrix is never stored.  From its support (two extreme eigenvalues,
from Lanczos) and two scalar moments

        μ1 = Tr(A)/N           μ2 = Tr(A²)/N

read by a Rademacher–Hutchinson trace, the maximum-entropy closure on a bounded
support (a Beta law, the generic shape of a smooth spectral band) rebuilds all
N eigenvalues to within 2% of the spectral span (rmt.fit_beta_levels).

Determinant.  Tr log(A) (the log-determinant) is bracketed by Gauss–Radau
quadrature (Golub–Meurant): the bracket on the Krylov truncation error is a
theorem.  The Monte Carlo probe scatter is a separate error source and is
reported separately; the claim that the interval contains the dense value is
made for the bracket widened by 3 standard errors.

Limits, stated up front:
  - the Beta closure needs a single smooth band.  The operator is chosen to have
    one, and a spiked two-band spectrum is shown failing the same test;
  - s.trace(f, certified=True) certifies only the Krylov truncation of the given
    probes, not the probe scatter;
  - dense numpy ground truth (eigvalsh, slogdet) is used only at N ≤ 4000.  The
    large-N runs are matrix-free and cannot be checked densely.

Run:  python3 examples/wild/two_numbers_whole_spectrum.py
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import resona
from resona import rmt


# ──────────────────────────────────────────────────────────────────────────────
# A large structured SPD operator with a single smooth spectral band.
#
# Banded symmetric Toeplitz with Gaussian-decay coefficients c_k = exp(-(k/3)²),
# plus a positive SHIFT.  Its eigenvalues sample the symbol
#       g(θ) = SHIFT + c_0 + 2 Σ_{k≥1} c_k cos(kθ),   θ ∈ [0, π],
# a smooth, strictly positive curve with no van Hove or hard-edge singularity,
# so its eigenvalue density is a single smooth band: the maximum-entropy (Beta)
# regime.  SHIFT > 0 is a known structural lower bound on
# λ_min (g(θ) ≥ SHIFT), required for the log/inv Gauss–Radau certificates.
# Matrix-free: the matvec is a B-banded shift-and-add; the matrix is never formed.
# ──────────────────────────────────────────────────────────────────────────────
SHIFT = 0.5                       # known structural lower bound on λ_min (> 0)
BAND  = 8                         # bandwidth (half); symbol decays Gaussian-fast
COEF  = np.exp(-(np.arange(BAND + 1) / 3.0) ** 2)   # c_0..c_B, smooth symbol


def banded_matvec(N):
    """Return (matvec, N, lambda_min_lower_bound) for the banded Toeplitz operator.

    Handles both a single vector and an (N, m) block (column-wise) so resona's
    BLAS-3 probe path engages.
    """
    c = COEF

    def matvec(v):
        v = np.asarray(v, float)
        out = (SHIFT + c[0]) * v
        for k in range(1, BAND + 1):
            out[k:] += c[k] * v[:-k]     # super-diagonal band  (works for 1-D and 2-D)
            out[:-k] += c[k] * v[k:]     # sub-diagonal band
        return out

    return matvec, N, SHIFT


def dense_banded(N):
    """Dense ground-truth matrix for the same operator.  N ≤ 4000 only."""
    diags = [np.full(N - k, COEF[k]) for k in range(BAND + 1)]
    offs = list(range(BAND + 1))
    A = sp.diags(diags, offs, shape=(N, N))
    A = A + A.T - sp.diags([np.full(N, COEF[0])], [0], shape=(N, N))  # un-double diag
    A = A + SHIFT * sp.eye(N)
    return np.asarray(A.todense())


def grid_for_N(N_target):
    """Exact N (1-D operator, so just the integer)."""
    return int(N_target)


# ──────────────────────────────────────────────────────────────────────────────
def reconstruct_and_score(N, dense_truth=True, seed=0):
    """Beta reconstruction from support + 2 moments.  Returns a result dict."""
    matvec, N, a_lb = banded_matvec(N)
    s = resona.probe(matvec, N, krylov_dim=48, probes=16, seed=seed)

    E0, Emax = s.extreme()
    # the literal two numbers (robust Rademacher–Hutchinson), per-dimension moments
    rng = np.random.default_rng(seed + 1)
    P = 64
    t1 = np.empty(P); t2 = np.empty(P)
    for p in range(P):
        z = rng.integers(0, 2, N).astype(float) * 2.0 - 1.0
        Az = np.asarray(matvec(z))
        t1[p] = float(z @ Az)
        t2[p] = float(Az @ Az)
    mu1 = t1.mean() / N
    mu2 = t2.mean() / N

    rec = rmt.fit_beta_levels(s, N, robust=True, probes=P, seed=seed + 1)
    rec = np.sort(rec)

    out = dict(N=N, mu1=mu1, mu2=mu2, E0=E0, Emax=Emax, a_lb=a_lb, rec=rec)

    if dense_truth:
        A = dense_banded(N)
        true = np.sort(np.linalg.eigvalsh(A))
        span = true.max() - true.min()
        err = np.abs(rec - true)
        out.update(true=true, span=span,
                   mae=err.mean(), mae_pct=100 * err.mean() / span,
                   maxerr=err.max(), maxerr_pct=100 * err.max() / span)
    return out


def certified_trace(N, fam, support, seed=0, k=40, probes=24):
    """Certified bracket on Tr f(A), the Monte Carlo scatter, and the combined interval."""
    matvec, N, _ = banded_matvec(N)
    s = resona.probe(matvec, N, krylov_dim=k, probes=probes, seed=seed)
    lo, hi = s.trace(fam, certified=True, support=support)
    func = {"log": np.log, "inv": lambda x: 1.0 / x}.get(fam, None)
    val, se = s.trace(func, with_err=True)
    # combined interval: the truncation bracket widened by the 3σ Monte Carlo band.
    return dict(N=N, lo=lo, hi=hi, val=val, se=se,
                hon_lo=lo - 3 * se, hon_hi=hi + 3 * se)


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    print("=" * 78)
    print("Two numbers, the whole spectrum   (maximum-entropy Beta closure)")
    print("=" * 78)
    print("Operator: shifted banded SPD Toeplitz, Gaussian-decay symbol (single")
    print(f"          smooth band).  Matrix-free band matvec, never stored.")
    print(f"          λ_min lower bound = {SHIFT} (structural, for the log-det cert)")

    verdict_flags = []

    # ── Part 1: reconstruct at growing N, score against dense truth (< 2% target)
    print("\n" + "-" * 78)
    print("Part 1  Reconstruct the full spectrum from the support and 2 moments")
    print("-" * 78)
    print(f"{'N':>6} {'mu1=Tr(A)/N':>13} {'mu2=Tr(A2)/N':>13} "
          f"{'MAE %span':>10} {'max %span':>10} {'<2%?':>6}")
    recon_ok = True
    for N_t in (512, 2000, 4000):
        N = grid_for_N(N_t)
        r = reconstruct_and_score(N, dense_truth=True, seed=0)
        ok = r["maxerr_pct"] < 2.0
        recon_ok &= ok
        print(f"{r['N']:>6} {r['mu1']:>13.6f} {r['mu2']:>13.6f} "
              f"{r['mae_pct']:>10.4f} {r['maxerr_pct']:>10.4f} {'yes' if ok else 'no':>6}")
    print(f"\n  The two numbers (N={r['N']}): mu1 = {r['mu1']:.6f}, mu2 = {r['mu2']:.6f}")
    print(f"  support [E0, Emax] = [{r['E0']:.4f}, {r['Emax']:.4f}] (Lanczos extreme)")
    print("  -> from {E0,Emax,mu1,mu2} the Beta inverse-CDF unfolds all N levels.")
    verdict_flags.append(("reconstruction <2%", recon_ok))

    # ── Part 2: certified log-det and trace, with both error sources reported ──
    print("\n" + "-" * 78)
    print("Part 2  Certified matrix-free determinant  (Gauss-Radau bracket)")
    print("-" * 78)
    N = grid_for_N(4000)
    A = dense_banded(N)
    true_logdet = float(np.linalg.slogdet(A)[1])
    true_trace = float(np.trace(A))

    # 200 probes: the Gauss-Radau truncation bracket is already very tight
    # (width ~1e-12), so the only material error is the Monte Carlo scatter, and
    # the claim "the interval contains the truth" needs enough probes for the ±3σ
    # band to be reliable.  With 24 probes the band misses; with 200 it does not.
    CERT_PROBES = 200
    cert_ld = certified_trace(N, "log", support=(SHIFT, None), seed=1,
                              k=40, probes=CERT_PROBES)
    # Tr(A) is a polynomial moment (no truncation bias, probe scatter only): the
    # log-det is certified, and Tr A is given with its scatter.
    matvec, _, _ = banded_matvec(N)
    s_tr = resona.probe(matvec, N, krylov_dim=40, probes=CERT_PROBES, seed=1)
    tra, tra_se = s_tr.trace(lambda x: x, with_err=True)

    print("\n  Log-det  Tr log(A) = sum log λ_i   (a determinant too large to store)")
    print(f"    dense truth (slogdet)      : {true_logdet:.6f}")
    print(f"    Gauss-Radau bracket [lo,hi]: [{cert_ld['lo']:.6f}, {cert_ld['hi']:.6f}]"
          f"   (width {cert_ld['hi']-cert_ld['lo']:.2e}, truncation certified)")
    print(f"    MC probe scatter (stderr)  : +/- {cert_ld['se']:.6f}   (separate source)")
    print(f"    combined interval (+/-3σ)  : [{cert_ld['hon_lo']:.6f}, {cert_ld['hon_hi']:.6f}]")
    ld_in = cert_ld["hon_lo"] <= true_logdet <= cert_ld["hon_hi"]
    print(f"    truth inside the interval  : {'yes' if ld_in else 'no'}")

    print("\n  Trace  Tr(A) = sum λ_i   (polynomial moment: no truncation bias,")
    print("                            only probe scatter, reported as +/-)")
    print(f"    dense truth                : {true_trace:.6f}")
    print(f"    matrix-free Tr(A)          : {tra:.6f}  +/- {tra_se:.6f}")
    tr_in = abs(tra - true_trace) <= 3 * tra_se + 1e-9
    print(f"    truth within 3σ            : {'yes' if tr_in else 'no'}")
    verdict_flags.append(("log-det interval contains truth", ld_in))
    verdict_flags.append(("trace within 3sigma", tr_in))

    # ── Part 3: the limit; the Beta closure fails on a spiked, two-band spectrum
    print("\n" + "-" * 78)
    print("Part 3  Limit: the Beta closure needs one smooth band")
    print("-" * 78)
    rng = np.random.default_rng(3)
    Nb = 1500
    # a spiked spectrum: a dense smooth bulk and a far-separated cluster of spikes.
    bulk = np.sort(rng.beta(2, 5, Nb - 30) * 4.0 + 0.5)
    spikes = np.linspace(40.0, 42.0, 30)
    eig = np.sort(np.concatenate([bulk, spikes]))
    Q, _ = np.linalg.qr(rng.standard_normal((Nb, Nb)))
    Asp = (Q * eig) @ Q.T
    Asp = 0.5 * (Asp + Asp.T)
    mv_sp = lambda v: Asp @ v
    ssp = resona.probe(mv_sp, Nb, krylov_dim=48, probes=16, seed=3)
    rec_sp = np.sort(rmt.fit_beta_levels(ssp, Nb, robust=True, seed=3))
    span_sp = eig.max() - eig.min()
    maxerr_sp = np.abs(rec_sp - eig).max()
    print(f"  spiked spectrum: smooth bulk [0.5,4.5] + 30 spikes near 41 (N={Nb})")
    print(f"  Beta-law max error: {maxerr_sp:.4f}  =  {100*maxerr_sp/span_sp:.2f}% of span"
          f"  -> {'fails (>2%, as expected)' if maxerr_sp/span_sp > 0.02 else 'unexpectedly within 2%'}")
    print("  This is the failure mode: the closure models one band only.")
    verdict_flags.append(("limit demonstrated (spiked fails)", maxerr_sp/span_sp > 0.02))

    # ── Part 4: scale; matrix-free reconstruction and certified log-det at large N
    print("\n" + "-" * 78)
    print("Part 4  Scale: matrix-free at the largest N the hardware allows")
    print("-" * 78)
    # Lanczos full-reorthogonalization stores ~k·probes vectors of length N, so
    # memory ~ k·probes·N.  On a 30 GB machine that caps N, so (k, probes) are
    # reduced as N grows; the reconstruction needs only the support and 2 moments,
    # both robust at modest k.  Larger machines go further with no code change.
    max_N = None; scale_t = None
    SCHEDULE = [
        (1_000_000,  30, 8),
        (5_000_000,  24, 4),
        (10_000_000, 16, 3),
    ]
    for N, k, pr in SCHEDULE:
        try:
            t0 = time.time()
            matvec, _, a_lb = banded_matvec(N)
            s = resona.probe(matvec, N, krylov_dim=k, probes=pr, seed=0)
            E0, Emax = s.extreme()
            rec = rmt.fit_beta_levels(s, N, robust=True, probes=24, seed=1)  # full spectrum
            lo, hi = s.trace("log", certified=True, support=(SHIFT, None))
            _, se = s.trace(np.log, with_err=True)
            dt = time.time() - t0
            ld_mid = 0.5 * (lo + hi)
            print(f"  N={N:>10,} (k={k:>2},pr={pr})  time={dt:6.2f}s  "
                  f"span=[{E0:.3f},{Emax:.3f}]  rec[{rec.min():.3f},{rec.max():.3f}]  "
                  f"logdet~={ld_mid:.3e} (w={hi-lo:.1e}, +/-{3*se:.1e} MC)")
            max_N = N; scale_t = dt
        except MemoryError:
            print(f"  N={N:>10,}  out of memory; stopping")
            break
        except Exception as e:
            print(f"  N={N:>10,}  failed: {type(e).__name__}: {e}")
            break
    if max_N:
        print(f"\n  Largest N reached: {max_N:,}  in {scale_t:.2f}s "
              f"(pure matrix-free; no dense check possible here).")

    # ── Verdict ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    all_ok = all(ok for _, ok in verdict_flags)
    for name, ok in verdict_flags:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    sym = "all checks pass" if all_ok else "a check failed"
    print("-" * 78)
    print(f"  Verdict: {sym}.  Two numbers (mu1, mu2) give the whole spectrum within")
    print(f"           2% of the span, plus a certified matrix-free log-det; the spiked")
    print(f"           spectrum shows where the closure stops working.")
    print("=" * 78)
    raise SystemExit(0 if all_ok else 1)
