"""Free heat flow — the exact caustic (Biane) gap-closing time."""
import numpy as np
import resona
from resona import flow
from resona.spectral import Spectral


def test_caustic_returns_the_earliest_closing_gap_not_the_widest():
    # two heavy bands with a NARROW gap 0.4 and a far, tiny spike: the first merger
    # is the narrow gap (4.0.1 took argmax(diff) → the spike gap → None).
    s = Spectral([-0.2, 0.2, 5.2], [0.495, 0.495, 0.01])
    tc = flow.shock_time(s, t_max=4.0, caustic=True)
    assert tc is not None and abs(tc - 0.0404) < 1e-3


def test_caustic_gapless_band_is_none_and_two_band_is_found():
    rng = np.random.default_rng(0); N = 600
    G = rng.standard_normal((N, N)); H = (G + G.T) / np.sqrt(2 * N)       # semicircle: no gap
    assert flow.shock_time(resona.of(H, k=60, probes=8, seed=0), caustic=True) is None
    D = np.diag(np.r_[rng.uniform(-1.5, -0.5, 300), rng.uniform(0.5, 1.5, 300)])
    O, _ = np.linalg.qr(rng.standard_normal((N, N)))
    tc = flow.shock_time(resona.of(O @ D @ O.T, k=60, probes=8, seed=0), caustic=True)
    assert tc is not None and 0.5 < tc < 1.2


def test_caustic_probes_broken_down_on_single_atoms():
    """Each probe exhausted a 1-D invariant subspace (one node each): no intra-band
    spacing exists, every gap between atoms is genuine (4.1 crashed on an empty concatenate)."""
    s = Spectral([-1.0, 1.0], [0.5, 0.5], probe_sizes=[1, 1])
    tc = flow.shock_time(s, caustic=True)
    assert tc is not None and abs(tc - 1.0) < 1e-12
