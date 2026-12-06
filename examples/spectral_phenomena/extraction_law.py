"""
extraction_law.py: removable versus genuine walls, read by lift-rank saturation.
==============================================================================
A model of solver cost: extracting an answer to accuracy ε at a point z costs
roughly  Cost(ε, z) ~ ε^{-a} · dist(z, Σ*)^{-b},  where Σ* is the set of
non-removable singularities (band edges, branch points, shocks; isolated poles
are removable).

Whether an apparent wall is removable (a finite lift linearises it) or genuine
(no finite chart exists) can be tested on the signal itself.  Embed the signal
in its trajectory (Hankel) operator at a growing window and watch the effective
rank (`solve.lift_rank`, wrapped by `solve.is_extractable`):

   * the rank saturates     -> a finite lift exists -> the answer is extractable;
   * the rank keeps growing -> no finite lift was found (for example aˣ mod N,
                               the sequence behind Shor's algorithm).

The second part fits the cost law to synthetic costs with `solve.fit_cost_law`.
That fit is a consistency check of the fitting routine, not a measurement.

Run:  python3 examples/spectral_phenomena/extraction_law.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from resona import solve

rng = np.random.default_rng(0)
x = np.arange(300)


if __name__ == "__main__":
    print("=" * 72)
    print("Extraction law: removable vs genuine walls, by lift-rank saturation")
    print("=" * 72)
    signals = {
        "periodic (period 7)":      np.sin(2 * np.pi * x / 7),
        "3 cosines (low-rank)":     np.cos(x / 5) + 0.6 * np.cos(x / 11) + 0.3 * np.cos(x / 23),
        "decaying mix":             np.exp(-x / 200) * np.sin(x / 4),
        "random noise":             rng.standard_normal(300),
        "aˣ mod N  (Shor target)":  np.array([pow(3, int(i), 100003 * 100019) for i in x], float),
    }
    print(f"\n  {'signal':>26}  {'lift-rank vs window 20→120':>30}  verdict")
    print("  " + "─" * 70)
    for name, sig in signals.items():
        ok, ranks = solve.is_extractable(sig)
        curve = " ".join(f"{r:5.1f}" for r in ranks)
        print(f"  {name:>26}  {curve:>30}  {'extractable' if ok else 'genuine wall'}")

    # the law itself: fit Cost ~ ε^{-a} dist^{-b} to costs generated from known a, b
    eps = np.array([1e-2, 1e-3, 1e-4] * 3); dist = np.repeat([0.1, 0.3, 1.0], 3)
    costs = solve.extraction_cost(eps, dist, a=1.5, b=0.8, c=2.0)   # synthetic truth
    a, b, c = solve.fit_cost_law(costs, eps, dist)
    print(f"\n  cost-law fit on synthetic costs:  a={a:.2f} (true 1.5),  b={b:.2f} (true 0.8)")
    print("\n" + "=" * 72)
    print("  A saturating lift rank means a finite chart linearises the signal, so")
    print("  the answer is extractable.  A rank that grows with the window marks a")
    print("  genuine wall for this test.  s.effective_rank() on a probed spectrum is")
    print("  the one-number global version of the same measurement.")
    print("=" * 72)
