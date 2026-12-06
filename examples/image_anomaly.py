"""
A geometry descriptor for image regions: effective rank of the patch covariance.

For each image region we form the covariance of its small patches and read
its effective rank Φ₁ (participation ratio of the spectrum).  Φ₁ measures
spatial structure rather than brightness: a structured region has a few
dominant patch modes (low Φ₁), pure noise spreads energy over all of them
(high Φ₁).  The covariance is applied matrix-free, and a shuffle control is
built in: shuffling the pixels keeps the histogram but destroys geometry, so
Φ₁ jumps up.

This is the companion of signals.py: the same covariance recipe and the same
reads, s.effective_rank(), s.condition() (dynamic range), and the top-mode
energy share λ_max/Tr from s.extreme().

Run:  python3 examples/image_anomaly.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import resona

rng = np.random.default_rng(0)


def region_patches(region, patch=8, stride=3):
    """The centred patch matrix P (n_patches × patch²) of the region."""
    H, W = region.shape
    rows = []
    for i in range(0, H - patch + 1, stride):
        for j in range(0, W - patch + 1, stride):
            rows.append(region[i:i+patch, j:j+patch].ravel())
    P = np.asarray(rows, float)                       # (n_patches, patch²)
    return P - P.mean(0)


def region_spectral(region, patch=8, stride=3):
    """Spectral read of the region's patch covariance PᵀP, applied matrix-free."""
    P = region_patches(region, patch, stride)
    d = P.shape[1]
    return resona.probe(lambda v: P.T @ (P @ v), d, krylov_dim=40, probes=10)


def region_phi1(region, patch=8, stride=3):
    """Φ₁ of the region's patch covariance: the number of structural components."""
    return region_spectral(region, patch, stride).effective_rank()


def structured_patch(n):
    """A smooth, spatially correlated feature (edge- or galaxy-like)."""
    y, x = np.mgrid[0:n, 0:n] / n
    return (np.sin(6 * x) * np.cos(5 * y) + 2 * np.exp(-((x-.5)**2+(y-.5)**2)/0.05))


if __name__ == "__main__":
    n = 64
    noise = rng.standard_normal((n, n))
    struct = structured_patch(n) + 0.3 * rng.standard_normal((n, n))

    print("=" * 64)
    print("Image regions: geometry descriptor Φ₁ (low = structured, high = noise)")
    print("=" * 64)
    phi_noise = region_phi1(noise)
    phi_struct = region_phi1(struct)
    print(f"   noise region        Φ₁ = {phi_noise:>6.1f}   (high: no structure)")
    print(f"   structured region   Φ₁ = {phi_struct:>6.1f}   (low: spatial structure)")

    # shuffle control: destroys geometry, keeps the histogram
    flat = struct.ravel().copy(); rng.shuffle(flat)
    phi_struct_shuf = region_phi1(flat.reshape(n, n))
    print(f"\n   structured, shuffled Φ₁ = {phi_struct_shuf:>6.1f}   "
          f"(moves toward noise: Φ₁ measures geometry, not the histogram)")
    print(f"   structured {phi_struct:.1f} vs shuffled {phi_struct_shuf:.1f} "
          f"(Δ = {phi_struct_shuf-phi_struct:+.1f})")

    # further reads on the same operators: κ = s.condition() (dynamic range) and
    # the top-mode energy share λ_max/Tr.  λ_max is captured accurately by
    # Lanczos (s.extreme()), but on a spiked operator the stochastic trace
    # s.moment(1) is biased low (about 25% scatter here, because a few probe
    # directions dominate), which would inflate the ratio.  For this covariance
    # Tr(PᵀP) = ‖P‖_F² is exact and free, so we use it.
    print(f"\n   reads on the same patch-covariance operators:")
    print(f"   {'region':<12} {'Φ₁':>6}  {'κ = λmax/λmin':>14}  {'top-mode share':>15}")
    for tag, region in [("noise", noise), ("structured", struct),
                        ("shuffled", flat.reshape(n, n))]:
        s = region_spectral(region)
        P = region_patches(region)
        tr_exact = float(np.sum(P * P))            # Tr(PᵀP) = ‖P‖_F², exact
        share = s.extreme()[1] / tr_exact
        print(f"   {tag:<12} {s.effective_rank():>6.1f}  {s.condition():>14.1f}  "
              f"{share:>14.1%}")
    print(f"   (structured: one mode carries most of the energy, so Φ₁ is small and")
    print(f"    κ large; noise and shuffled: energy spreads over nearly all 64 modes)")

    print("\n   An anomaly map is region_phi1 evaluated over a sliding grid.")
    print("=" * 64)
