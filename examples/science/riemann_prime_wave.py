"""
riemann_prime_wave.py: locating Riemann zeta zeros from a sum over primes.

The explicit formula of prime number theory gives

    F(omega) = sum_p  log(p)/sqrt(p) * cos(omega * log(p))
             ~ -Re[ zeta'(1/2 + i omega) / zeta(1/2 + i omega) ]

up to smooth terms and the truncation of the prime sum.  At a nontrivial zero
rho = 1/2 + i gamma the logarithmic derivative zeta'/zeta has a pole, so F(omega)
has a peak near omega = gamma.  Each prime contributes a cosine of frequency
log(p), and the cosines add up near the ordinates of the zeros.

The prime sum is a trace.  The primes define an atomic spectral measure
mu = sum_p (log p / sqrt p) delta(log p), built here as a
resona.operator.HermitianSpectrum, and F(omega) = Tr cos(omega A) is evaluated
from its nodes and weights.  resona.rmt.level_spacing_ratio then compares the
spacing statistics of the true zeros and of the detected peaks with the GUE value
(Montgomery-Odlyzko).

Limitation.  With the 303 primes below 2000 the low zeros (gamma < 60) are found
reliably; higher zeros are found less reliably because the truncated sum is
noisier there.  The script prints the correlation it actually measures.  This is
an illustration of a classical identity, not a new result.

Run:  python3 examples/science/riemann_prime_wave.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
from resona import operator, rmt

# Ordinates of the first 30 nontrivial zeros of the Riemann zeta function.
ZETA_ZEROS = np.array([
    14.1347,  21.0220,  25.0109,  30.4249,  32.9351,
    37.5862,  40.9187,  43.3271,  48.0052,  49.7738,
    52.9703,  56.4462,  59.3470,  60.8318,  65.1125,
    67.0798,  69.5464,  72.0672,  75.7047,  77.1448,
    79.3374,  82.9104,  84.7355,  87.4253,  88.8091,
    92.4919,  94.6513,  95.8706,  98.8312, 101.3179,
])

def sieve(n):
    """Primes up to n via sieve of Eratosthenes."""
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, int(n**0.5) + 1):
        if s[i]: s[i*i::i] = False
    return np.where(s)[0]

def prime_measure(p_max=2000):
    """The von Mangoldt prime measure  mu = sum_p (log p/sqrt p) * delta(log p),
    as a HermitianSpectrum (atoms = log p, weights = log p/sqrt p).
    With N=1 the trace read is the plain weighted sum over the atoms."""
    primes = sieve(p_max).astype(float)
    lp = np.log(primes)
    w  = lp / np.sqrt(primes)           # weights log(p)/sqrt(p)
    return operator.HermitianSpectrum(lp, w, N=1)

def prime_wave(omega_vals, p_max=2000):
    """F(omega) = sum_p log(p)/sqrt(p) * cos(omega * log(p))
                = Tr cos(omega*A)  for  A = diag(log p) with von Mangoldt weights.
    The atoms (lp) and weights (w) are read off mu, and the trace
    Tr cos(omega*A) = w · cos(omega ⊗ lp) is evaluated as one matrix product
    over the whole omega grid (the same numbers as a per-omega mu.trace loop)."""
    mu = prime_measure(p_max)
    lp, w = mu.nodes, mu.weights
    omega_vals = np.asarray(omega_vals)
    return np.cos(np.outer(omega_vals, lp)) @ w

def find_peaks(y, x, min_gap=1.0, rel_thresh=0.08):
    """Local maxima of |y| above threshold, separated by min_gap."""
    power = y**2
    thr   = rel_thresh * power.max()
    peaks = []
    for i in range(2, len(power) - 2):
        if power[i] > thr and power[i] >= power[i-1] and power[i] >= power[i+1] \
                           and power[i] >= power[i-2] and power[i] >= power[i+2]:
            peaks.append((x[i], power[i]))
    merged = []
    for pk in peaks:
        if not merged or pk[0] - merged[-1][0] > min_gap:
            merged.append(pk)
        elif pk[1] > merged[-1][1]:
            merged[-1] = pk
    return merged

if __name__ == "__main__":
    print("=" * 68)
    print("  Riemann zeta zeros from a sum over primes")
    print("=" * 68)

    P_MAX   = 2000
    primes  = sieve(P_MAX)
    print(f"  Primes <= {P_MAX}: {len(primes)}")

    # F(omega) on a dense grid
    omega = np.arange(10.0, 105.0, 0.02)
    F     = prime_wave(omega, P_MAX)

    # peaks
    peaks = find_peaks(F, omega, min_gap=1.5, rel_thresh=0.04)
    peak_omegas = np.array([p[0] for p in peaks])

    # compare the peaks with the known zeros
    n_zeros = len(ZETA_ZEROS)
    n_peaks = len(peaks)

    print(f"\n  Peaks against zeta zeros (first {min(n_peaks, n_zeros)} each):")
    print(f"  {'peak omega':>11}  {'nearest zero':>13}  {'|delta|':>8}  {'match?':>6}")
    print("  " + "-" * 44)
    matches, deltas = 0, []
    for i, (pk, pw) in enumerate(peaks[:n_zeros]):
        idx     = np.argmin(np.abs(ZETA_ZEROS - pk))
        nearest = ZETA_ZEROS[idx]
        d       = abs(pk - nearest)
        m       = d < 2.0
        if m: matches += 1; deltas.append(d)
        flag = "yes" if m else "no"
        print(f"  {pk:>11.3f}  {nearest:>13.4f}  {d:>8.3f}  {flag:>6}")

    # correlation
    common = min(len(peak_omegas), n_zeros)
    r = np.corrcoef(ZETA_ZEROS[:common], peak_omegas[:common])[0, 1]
    mean_d = np.mean(deltas) if deltas else float("nan")

    # Spacing statistics (Montgomery-Odlyzko): the zeta zeros repel like GUE
    # eigenvalues.  The mean consecutive spacing ratio <r> is read on one
    # sequence, i.e. one symmetry sector, as the statistic requires.
    r_zeros = rmt.level_spacing_ratio(ZETA_ZEROS)
    r_peaks = rmt.level_spacing_ratio(peak_omegas)

    print(f"\n  Results:")
    print(f"    Primes used          : {len(primes)}")
    print(f"    Peaks found          : {n_peaks}")
    print(f"    Matched (|d|<2.0)    : {matches} / {min(n_peaks, n_zeros)}")
    print(f"    Mean |delta| matched : {mean_d:.3f}")
    print(f"    Pearson r (zeros vs peaks, n={common}): {r:.4f}")
    print(f"    <r> spacing ratio (resona.rmt): zeros = {r_zeros:.3f}, "
          f"detected peaks = {r_peaks:.3f}")
    print(f"    (GUE 0.600, Poisson 0.386; n=30 is a small sample, so this is"
          f" indicative only)")
    print()
    print("  Limitation: with the 303 primes up to 2000 the lower zeros match")
    print("  well and the higher zeros less so.  The explicit formula is exact;")
    print("  the accuracy of the peak positions is limited by the prime cutoff.")
    print("=" * 68)
