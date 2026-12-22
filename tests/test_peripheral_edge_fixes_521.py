"""Peripheral edge cases fixed in 5.2.1, one file per release.

Part A — cost / flow / lift / beta:

Peripheral edge cases of cost / flow / lift / beta (5.2.1).

• cost.mp_shrink / cost.mp_spikes: non-finite input is rejected BEFORE any
  factorization with a clear message; mp_shrink(sigma=None) on a single
  row / column (no bulk to read σ from) raises instead of zeroing the signal.
• cost.level_spacing_ratio: the degeneracy cut is relative to the spectrum,
  so ⟨r⟩ is invariant under λ → c·λ (an absolute 1e-9 erased every spacing
  at c = 1e-13 and returned NaN).
• flow.shock_time: t is a variance, t_c(c·A) = c²·t_c(A) exactly — caustic
  read as is, grid read with t_max → c²·t_max, eta → c·eta.
• lift.r_transform: R_{cA}(w) = c·R_A(c·w) and R_{A+b}(w) = R_A(w) + b.
• beta.beta_spectrum: (E0, Emax, μ1, μ2) → (cE0, cEmax, cμ1, c²μ2) gives
  c·levels, and the support-consistency tolerance scales with it.

Part B — defect / Krylov / spectral entry:

Scale covariance of the defect instruments, relative thresholds and a
verified residual in the Krylov kernels, and entry validation of operator
shapes in Spectral.of / cloud.
"""
import warnings

import numpy as np
import pytest

from resona import cost, flow, lift, beta
from resona.spectral import Spectral
import resona
from resona import _krylov as K
from resona import defect


# ═══ Part A: cost / flow / lift / beta ═══

SCALES = [1e-12, 1e-9, 1e9, 1e12]
MODES = ("optshrink", "gavish_donoho", "hard", "soft")


# ── cost.mp_shrink / mp_spikes: non-finite entries ─────────────────────────

def _bad_inputs():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((12, 7))
    out = []
    for val in (np.nan, np.inf, -np.inf):
        Y = X.copy(); Y[3, 2] = val
        out.append(Y)
    Z = X.astype(np.complex128); Z[0, 0] = complex(1.0, np.nan)
    out.append(Z)
    out.append(out[0].astype(np.float32))
    return out


@pytest.mark.parametrize("X", _bad_inputs())
def test_mp_shrink_non_finite_message(X):
    for mode in MODES:
        with pytest.raises(ValueError, match=r"^mp_shrink: X contains non-finite entries$"):
            cost.mp_shrink(X, mode)
        with pytest.raises(ValueError, match="non-finite"):
            cost.mp_shrink(X, mode, sigma=1.0)
        with pytest.raises(ValueError, match="non-finite"):
            cost.mp_shrink(X, mode, center=True)


@pytest.mark.parametrize("X", _bad_inputs())
def test_mp_spikes_non_finite_message(X):
    with pytest.raises(ValueError, match=r"^mp_spikes: X contains non-finite entries$"):
        cost.mp_spikes(X)
    with pytest.raises(ValueError, match=r"^mp_spikes: X contains non-finite entries$"):
        cost.mp_spikes(X, center=True)


def test_mp_shrink_batch_non_finite_in_one_matrix():
    X = np.random.default_rng(1).standard_normal((4, 10, 6))
    X[2, 5, 1] = np.nan
    with pytest.raises(ValueError, match=r"^mp_shrink: X contains non-finite entries$"):
        cost.mp_shrink(X)


def test_non_finite_is_caught_before_factorization(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("factorization reached with non-finite input")
    monkeypatch.setattr(np.linalg, "svd", boom)
    monkeypatch.setattr(np.linalg, "eigvalsh", boom)
    X = np.ones((8, 5)); X[1, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        cost.mp_shrink(X)
    with pytest.raises(ValueError, match="non-finite"):
        cost.mp_spikes(X)


def test_huge_finite_entries_are_not_mistaken_for_non_finite():
    # finite entries whose SUM overflows: the exact entrywise test decides
    from resona.cost import _all_finite
    big = np.full((200, 120), 1e306)                            # > 16384 entries: sum path
    assert _all_finite(big, None) and _all_finite(big.astype(np.complex128), None)
    big[7, 7] = np.nan
    assert not _all_finite(big, None)
    X32 = np.full((200, 120), 1e35, dtype=np.float32)          # sum overflows float32
    X32[::2] = 3e35
    assert cost.mp_spikes(X32).spikes >= 1
    assert np.all(np.isfinite(cost.mp_shrink(X32)))


def test_finite_inputs_unchanged_by_the_check():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((60, 3)) @ rng.standard_normal((3, 40)) + rng.standard_normal((60, 40))
    Xi = (np.arange(60 * 40).reshape(60, 40) % 7)               # integer input
    assert np.all(np.isfinite(cost.mp_shrink(X))) and cost.mp_spikes(X).spikes == 3
    assert cost.mp_shrink(Xi).dtype == np.float64
    assert cost.mp_spikes(Xi).spikes >= 1


# ── cost.mp_shrink: sigma=None needs a bulk ────────────────────────────────

MSG_ONE = (r"^mp_shrink\(\.\.\., sigma=None\) needs min\(m, n\) >= 2 to estimate noise "
           r"from the bulk; pass sigma explicitly$")


@pytest.mark.parametrize("shape", [(1, 1), (1, 40), (40, 1), (3, 1, 20), (2, 20, 1), (2, 3, 1, 1)])
def test_mp_shrink_single_row_or_column_needs_sigma(shape):
    X = np.random.default_rng(3).standard_normal(shape) + 2.0
    for mode in MODES:
        with pytest.raises(ValueError, match=MSG_ONE):
            cost.mp_shrink(X, mode)
        with pytest.raises(ValueError, match=MSG_ONE):
            cost.mp_shrink(X, mode, center=True)
        out = cost.mp_shrink(X, mode, sigma=0.5)                 # explicit σ: well defined
        assert out.shape == shape and np.all(np.isfinite(out))


def test_mp_shrink_scalar_matrix():
    with pytest.raises(ValueError, match=MSG_ONE):
        cost.mp_shrink([[2.0]])
    # the lone singular value 2 is above the σ = 0.1 edge 0.1·√1·(1+1) = 0.2: kept
    assert cost.mp_shrink([[2.0]], "hard", sigma=0.1)[0, 0] == pytest.approx(2.0)
    assert cost.mp_shrink([[2.0]], "soft", sigma=0.1)[0, 0] == pytest.approx(1.8)
    assert cost.mp_shrink([[2.0]], sigma=0.0)[0, 0] == pytest.approx(2.0)
    assert cost.mp_shrink([[0.1]], "hard", sigma=1.0)[0, 0] == 0.0


def test_mp_shrink_two_rows_still_estimates_sigma():
    X = np.random.default_rng(4).standard_normal((2, 300))
    for mode in MODES:
        assert np.all(np.isfinite(cost.mp_shrink(X, mode)))


# ── cost.level_spacing_ratio: relative degeneracy cut ──────────────────────

def _goe(n=300, seed=5):
    H = np.random.default_rng(seed).standard_normal((n, n))
    return np.linalg.eigvalsh((H + H.T) / 2)


@pytest.mark.parametrize("c", [1e-13] + SCALES)
def test_level_spacing_ratio_scale_invariant(c):
    ev = _goe()
    r0 = cost.level_spacing_ratio(ev)
    assert 0.45 < r0 < 0.62
    assert cost.level_spacing_ratio(c * ev) == pytest.approx(r0, rel=1e-12, abs=0)
    assert cost.level_spacing_ratio(c * (ev + 3.0)) == pytest.approx(
        cost.level_spacing_ratio(ev + 3.0), rel=1e-12, abs=0)


@pytest.mark.parametrize("c", [1e-13, 1.0, 1e12])
def test_level_spacing_ratio_still_drops_degenerate_levels(c):
    ev = np.arange(1.0, 41.0)                                     # picket fence ⟨r⟩ = 1
    ev2 = np.sort(np.r_[ev, ev[::3] * (1 + 1e-14)])               # near-exact doubles
    assert cost.level_spacing_ratio(c * ev2) == pytest.approx(1.0, abs=1e-12)
    assert cost.level_spacing_ratio(c * np.r_[ev, ev]) == pytest.approx(1.0, abs=1e-12)


def test_level_spacing_ratio_default_scale_value_unchanged():
    ev = _goe()
    s = np.diff(np.sort(ev)); s = s[s > 1e-9]                     # the absolute 5.2.0 cut
    old = float(np.mean(np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])))
    assert cost.level_spacing_ratio(ev) == old
    for ev in ([1.0, 1.0, 1.0], [0.0, 0.0], [], [-2.0, -1.0, 1.0, 4.0]):
        r = cost.level_spacing_ratio(np.array(ev))
        assert np.isnan(r) if len(set(ev)) < 3 else 0.0 < r <= 1.0


# ── flow.shock_time: t_c(c·A) = c²·t_c(A) ──────────────────────────────────

LAM3, W3 = np.array([-0.7, 0.1, 1.3]), np.array([0.3, 0.3, 0.4])


@pytest.mark.parametrize("c", [1e-12, 1e-9, 1e-8, 1e-3, 7.3, 1e8, 1e9, 1e12])
def test_caustic_time_scales_as_c_squared(c):
    for lam, w in ((LAM3, W3), (np.array([-0.2, 0.2, 5.2]), np.array([0.495, 0.495, 0.01])),
                   (np.array([-1.0, 1.0]), np.array([0.2, 0.8]))):
        t0 = flow.shock_time(Spectral(lam, w), caustic=True)
        tc = flow.shock_time(Spectral(c * lam, w), t_max=4.0 * c * c, caustic=True)
        assert t0 is not None and tc is not None
        assert tc / (c * c) == pytest.approx(t0, rel=1e-10, abs=0)


@pytest.mark.parametrize("c", SCALES)
def test_caustic_time_scales_with_probe_sizes(c):
    rng = np.random.default_rng(3)
    nodes = np.concatenate([np.sort(rng.uniform(lo, lo + 1.0, 10))       # two probes, two
                            for lo in (-1.5, 0.5, -1.5, 0.5)])             # bands, distinct nodes
    w = np.full(40, 1 / 40)
    t0 = flow.shock_time(Spectral(nodes, w, probe_sizes=[20, 20]), caustic=True)
    tc = flow.shock_time(Spectral(c * nodes, w, probe_sizes=[20, 20]), t_max=4.0 * c * c, caustic=True)
    assert t0 is not None and tc / (c * c) == pytest.approx(t0, rel=1e-10, abs=0)
    atoms = np.array([-1.0, -1.0, 1.0, 1.0])                     # every probe the same atoms
    ta = flow.shock_time(Spectral(c * atoms, [0.25] * 4, probe_sizes=[2, 2]),
                         t_max=4.0 * c * c, caustic=True)
    assert ta / (c * c) == pytest.approx(1.0, rel=1e-12)


def test_caustic_respects_scaled_t_max():
    c = 1e-6
    assert flow.shock_time(Spectral(3 * c * np.array([-1.0, 1.0]), [0.5, 0.5]),
                           t_max=4.0 * c * c, caustic=True) is None   # t_c = 9c² > 4c²


@pytest.mark.parametrize("c", [1e-12, 1e-8, 1e8, 1e12])
def test_grid_shock_time_scales_as_c_squared(c):
    t0 = flow.shock_time(Spectral(LAM3, W3))
    tg = flow.shock_time(Spectral(c * LAM3, W3), t_max=4.0 * c * c, eta=2e-3 * c)
    assert t0 is not None and tg is not None
    assert tg / (c * c) == pytest.approx(t0, rel=1e-10, abs=0)


def test_grid_shock_time_unit_scale_unchanged():
    # unit-width supports at the default t_max keep their 5.2.0 values bit for bit
    assert flow.shock_time(Spectral(LAM3, W3)) == 0.07189158821105956
    assert flow.shock_time(Spectral([-1.0, 1.0], [0.5, 0.5], probe_sizes=[1, 1])) == \
        flow.shock_time(Spectral([-1.0, 1.0], [0.5, 0.5]))
    assert flow.shock_time(Spectral([0.5, 0.5], [0.5, 0.5])) is None     # one atom: no gap


# ── lift.r_transform: R_{cA}(w) = c·R_A(c·w) ───────────────────────────────

def _spectrum(seed=1, n=50):
    rng = np.random.default_rng(seed)
    return np.sort(rng.uniform(-1.0, 2.0, n)), np.full(n, 1.0 / n)


@pytest.mark.parametrize("c", SCALES)
def test_r_transform_scale_law(c):
    nodes, w = _spectrum()
    wq = np.array([0.01, 0.1, 0.5, 2.0, 10.0])
    R0 = lift.r_transform(Spectral(nodes, w), wq)
    Rc = lift.r_transform(Spectral(c * nodes, w), wq / c)
    np.testing.assert_allclose(Rc / c, R0, rtol=1e-11, atol=0)
    assert lift.r_transform(Spectral(c * nodes, w), 0.3 / c) / c == pytest.approx(
        lift.r_transform(Spectral(nodes, w), 0.3), rel=1e-11)
    assert lift.r_transform(Spectral(c * nodes, w), 0.0) == pytest.approx(c * nodes.mean(), rel=1e-12)


@pytest.mark.parametrize("c", SCALES)
def test_r_transform_scale_law_single_atom_and_positive_spectrum(c):
    # one atom at a: G = 1/(z − a), R(w) = a exactly
    assert lift.r_transform(Spectral([c * 2.0], [1.0]), np.array([0.1, 1.0, 10.0]) / c) / c == \
        pytest.approx(np.full(3, 2.0), rel=1e-10)
    nodes = np.linspace(1.0, 3.0, 30)
    w = np.full(30, 1 / 30)
    R0 = lift.r_transform(Spectral(nodes, w), np.array([0.05, 0.5, 5.0]))
    Rc = lift.r_transform(Spectral(c * nodes, w), np.array([0.05, 0.5, 5.0]) / c)
    np.testing.assert_allclose(Rc / c, R0, rtol=1e-11, atol=0)


def test_r_transform_translation_law():
    nodes, w = _spectrum(2)
    wq = np.array([0.05, 0.5, 3.0])
    R0 = lift.r_transform(Spectral(nodes, w), wq)
    for b in (-7.5, 0.25, 40.0):
        np.testing.assert_allclose(lift.r_transform(Spectral(nodes + b, w), wq), R0 + b,
                                   rtol=0, atol=1e-11 * (1 + abs(b)))


def test_r_transform_small_w_reads_the_variance_at_every_scale():
    # R(w) = κ₁ + κ₂·w + O(w²): the slope at small w is the variance (scales as c²)
    nodes, w = _spectrum(4, 400)
    var = float(np.sum(w * (nodes - np.sum(w * nodes)) ** 2))
    for c in (1e-9, 1.0, 1e9):
        Rs = lift.r_transform(Spectral(c * nodes, w), 1e-4 / c)
        assert (Rs - c * np.sum(w * nodes)) / (1e-4 * c) == pytest.approx(var, rel=1e-3)


# ── beta.beta_spectrum: covariant tolerance ────────────────────────────────

@pytest.mark.parametrize("c", SCALES)
def test_beta_spectrum_scale_covariant(c):
    args = (1.0, 3.0, 1.6, 2.75)
    lv0, ab0 = beta.beta_spectrum(*args, 64, return_params=True)
    lvc, abc = beta.beta_spectrum(c * 1.0, c * 3.0, c * 1.6, c * c * 2.75, 64, return_params=True)
    np.testing.assert_allclose(lvc / c, lv0, rtol=1e-13, atol=0)
    np.testing.assert_allclose(abc, ab0, rtol=1e-12)


@pytest.mark.parametrize("c", SCALES + [1.0])
def test_beta_spectrum_support_tolerance_is_relative(c):
    E0, Emax = c * 1.0, c * 3.0
    span = Emax - E0
    with pytest.raises(ValueError, match="outside support"):
        beta.beta_spectrum(E0, Emax, Emax + 1e-6 * span, Emax ** 2, 16)   # inconsistent at every c
    lv = beta.beta_spectrum(E0, Emax, Emax + 1e-12 * span, Emax ** 2, 16)  # round-off: accepted
    assert np.all((lv >= E0) & (lv <= Emax))


def test_beta_spectrum_default_scale_tolerance_unchanged():
    # on [0, 1] the support tolerance is the 5.2.0 value 1e-9 (+ round-off of |Emax|)
    beta.beta_spectrum(0.0, 1.0, 1.0 + 5e-10, 1.0, 8)
    with pytest.raises(ValueError):
        beta.beta_spectrum(0.0, 1.0, 1.0 + 2e-9, 1.0, 8)


# ── device namespaces (torch CPU / CUDA when available) ────────────────────

def test_non_finite_on_torch():
    torch = pytest.importorskip("torch")
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devs:
        for dt in (torch.float64, torch.float32):
            X = torch.randn(30, 12, dtype=dt, device=dev)
            assert torch.isfinite(cost.mp_shrink(X)).all()
            X[4, 3] = float("nan")
            with pytest.raises(ValueError, match=r"^mp_shrink: X contains non-finite entries$"):
                cost.mp_shrink(X)
            with pytest.raises(ValueError, match=r"^mp_spikes: X contains non-finite entries$"):
                cost.mp_spikes(X)
            X[4, 3] = float("inf")
            with pytest.raises(ValueError, match="non-finite"):
                cost.mp_shrink(X, sigma=1.0)
            with pytest.raises(ValueError, match=MSG_ONE):
                cost.mp_shrink(torch.randn(3, 1, 8, dtype=dt, device=dev))


# ═══ Part B: defect / Krylov / spectral entry ═══



def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _nonnormal(n=30, seed=1):
    return np.random.default_rng(seed).standard_normal((n, n)) / np.sqrt(n)


# ── defect: sigma_min / pseudospectrum_radius / normality are covariant ─────

@pytest.mark.parametrize("c", SCALES)
def test_sigma_min_dense_homogeneous(c):
    A, z = _nonnormal(), 0.3 + 0.2j
    assert _rel(defect.sigma_min(c * A, c * z), c * defect.sigma_min(A, z)) < 1e-10


@pytest.mark.parametrize("c", SCALES)
def test_sigma_min_matrix_free_homogeneous(c):
    A, z = _nonnormal(), 0.3 + 0.2j
    s0 = defect.sigma_min(lambda x: A @ x, z, N=30, rmatvec=lambda x: A.T @ x)
    s1 = defect.sigma_min(lambda x: c * (A @ x), c * z, N=30, rmatvec=lambda x: c * (A.T @ x))
    assert _rel(s1, c * s0) < 1e-10
    assert _rel(s0, defect.sigma_min(A, z)) < 1e-8


@pytest.mark.parametrize("c", SCALES)
@pytest.mark.parametrize("eps", [1e-6, 1e-3])
def test_pseudospectrum_radius_homogeneous_jordan(c, eps):
    J = np.diag(np.ones(7), 1)                        # order-8 defect: radius ≈ eps^{1/8}
    r0 = defect.pseudospectrum_radius(J, eps)
    r1 = defect.pseudospectrum_radius(c * J, c * eps, z0=0.0)
    assert 0.5 * eps ** 0.125 < r0 < 2.0 * eps ** 0.125
    assert _rel(r1, c * r0) < 1e-10


@pytest.mark.parametrize("c", SCALES)
def test_pseudospectrum_radius_homogeneous_shifted(c):
    A = _nonnormal(20, seed=3)
    z0 = complex(np.linalg.eigvals(A)[0])
    r0 = defect.pseudospectrum_radius(A, 1e-2, z0=z0, direction=1j)
    r1 = defect.pseudospectrum_radius(c * A, c * 1e-2, z0=c * z0, direction=1j)
    assert r0 > 0
    assert _rel(r1, c * r0) < 1e-10


@pytest.mark.parametrize("c", [1e-9, 1e9])
def test_pseudospectrum_radius_homogeneous_matrix_free(c):
    J = np.diag(np.ones(5), 1)
    kw = dict(N=6, iters=40)
    r0 = defect.pseudospectrum_radius(lambda x: J @ x, 1e-4, rmatvec=lambda x: J.T @ x, **kw)
    r1 = defect.pseudospectrum_radius(lambda x: c * (J @ x), c * 1e-4,
                                      rmatvec=lambda x: c * (J.T @ x), **kw)
    assert _rel(r1, c * r0) < 1e-8
    assert _rel(r0, defect.pseudospectrum_radius(J, 1e-4, iters=40)) < 1e-6


def test_pseudospectrum_radius_large_scale_not_capped():
    """The search box follows the operator's size: a bloom of radius ~1e8 is
    found, not clipped at an absolute 4^k box."""
    J = np.diag(np.ones(7), 1)
    r0 = defect.pseudospectrum_radius(J, 1e-6)
    r = defect.pseudospectrum_radius(1e9 * J, 1e3)
    assert _rel(r, 1e9 * r0) < 1e-10 and r > 1e7


def test_pseudospectrum_radius_unit_operator_box_unchanged():
    J = np.diag(np.ones(7), 1)
    assert defect._box_unit(J, None, 0.0, 1e-6) == 1.0
    assert defect._box_unit(np.zeros((3, 3)), None, 0.0, 1e-6) == 2.0 ** np.round(np.log2(1e-6))
    assert defect._box_unit(1e-9 * J, None, 0.0, 1e-6) == 2.0 ** np.round(np.log2(1e-9 * np.sqrt(7 / 8)))


@pytest.mark.parametrize("c", SCALES)
def test_normality_scale_free_index(c):
    """‖[A, A*]‖²_F scales as c⁴: the dimensionless index ‖[A,A*]‖²_F / ‖A‖⁴_F
    is the same for A and c·A."""
    A = _nonnormal()
    idx = lambda M: defect.normality(M)[0] / np.linalg.norm(M) ** 4
    assert abs(idx(c * A) / idx(A) - 1.0) < 1e-10
    assert _rel(defect.normality(c * A)[0], c ** 4 * defect.normality(A)[0]) < 1e-10


@pytest.mark.parametrize("c", SCALES)
def test_normality_matrix_free_scale_free_index(c):
    A = _nonnormal()
    v0, _ = defect.normality(lambda x: A @ x, N=30, rmatvec=lambda x: A.T @ x)
    v1, _ = defect.normality(lambda x: c * (A @ x), N=30, rmatvec=lambda x: c * (A.T @ x))
    assert abs(v1 / (c ** 4 * v0) - 1.0) < 1e-10


@pytest.mark.parametrize("c", [1e-13, 1e-9, 1e9, 1e13])
def test_adjoint_test_is_relative(c):
    """The self-adjointness probe for a bare callable has no absolute floor:
    a tiny non-Hermitian operator is still refused, a tiny Hermitian one accepted."""
    A = _nonnormal()
    with pytest.raises(ValueError, match="rmatvec"):
        defect.normality(lambda x: c * (A @ x), N=30)
    S = A + A.T
    assert defect.normality(lambda x: c * (S @ x), N=30)[0] == 0.0


# ── _krylov.eigs_shift_invert: relative thresholds ──────────────────────────

@pytest.mark.parametrize("c", [1e-13, 1e-9, 1.0, 1e9, 1e13])
def test_eigs_shift_invert_homogeneous(c):
    N = 300
    B = np.random.default_rng(1).standard_normal((N, N)) / np.sqrt(N)
    sig = 0.05 + 0.02j
    ev = np.linalg.eigvals(B)
    ev = ev[np.argsort(np.abs(ev - sig))][:4]
    Bc = c * B
    inv = np.linalg.inv(Bc - c * sig * np.eye(N))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # converges: no warning at any scale
        lam, X = K.eigs_shift_invert(lambda x: inv @ x, lambda x: Bc @ x, N, c * sig, 4)
    o = np.argsort(np.abs(lam / c - sig))
    assert np.max(np.abs(lam[o] / c - ev)) < 1e-10
    res = np.linalg.norm(Bc @ X - X * lam, axis=0) / c
    assert res.max() < 1e-10


def test_eigs_shift_invert_tiny_scale_not_falsely_converged():
    """At c = 1e-13 an absolute residual floor would declare convergence after
    the first window; the relative test keeps the accuracy of c = 1."""
    N = 300
    B = np.random.default_rng(1).standard_normal((N, N)) / np.sqrt(N)
    sig = 0.05 + 0.02j
    ev = np.linalg.eigvals(B)
    ev = ev[np.argsort(np.abs(ev - sig))][:4]
    errs = []
    for c in (1.0, 1e-13):
        inv = np.linalg.inv(c * B - c * sig * np.eye(N))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lam, _ = K.eigs_shift_invert(lambda x: inv @ x, lambda x: c * (B @ x), N, c * sig, 4,
                                         ncv=20, maxiter=200)
        o = np.argsort(np.abs(lam / c - sig))
        errs.append(np.max(np.abs(lam[o] / c - ev)))
    assert errs[1] < 1e-9
    assert errs[1] < 100 * errs[0] + 1e-12


# ── _krylov.minres: info = 0 means the TRUE residual meets the tolerance ────

def _stiff_indefinite(n=300, seed=9):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    d = np.concatenate([np.logspace(0, 8, 20) * np.where(np.arange(20) % 2, 1, -1),
                        1 + 0.01 * rng.standard_normal(n - 20)])
    M = (Q * d) @ Q.T
    return (M + M.T) / 2, rng.standard_normal(n)


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8, 1e-10, 1e-12])
def test_minres_info_zero_is_verified_on_kappa_1e8(rtol):
    M, b = _stiff_indefinite()
    x, info = K.minres(lambda v: M @ v, b, rtol=rtol)
    rel = np.linalg.norm(b - M @ x) / np.linalg.norm(b)
    if info == 0:
        assert rel <= rtol
    else:
        assert info > 0 and rel > rtol               # honest: the tolerance was not met
    assert np.all(np.isfinite(x))


def test_minres_refines_a_lying_recurrence():
    """κ = 1e8: the recurrence claims rtol=1e-6 while the true residual is
    ~1e-5; one refinement round on the true residual meets it."""
    M, b = _stiff_indefinite()
    x, info = K.minres(lambda v: M @ v, b, rtol=1e-6)
    assert info == 0
    assert np.linalg.norm(b - M @ x) <= 1e-6 * np.linalg.norm(b)


def test_minres_unattainable_tolerance_reports_stagnation():
    M, b = _stiff_indefinite()
    x, info = K.minres(lambda v: M @ v, b, rtol=1e-12)
    assert info == 2
    assert np.linalg.norm(b - M @ x) / np.linalg.norm(b) < 1e-6   # still the best iterate


def test_minres_atol():
    M, b = _stiff_indefinite()
    x, info = K.minres(lambda v: M @ v, b, rtol=1e-14, atol=1e-3 * np.linalg.norm(b))
    assert info == 0
    assert np.linalg.norm(b - M @ x) <= 1e-3 * np.linalg.norm(b)


def test_minres_well_conditioned_unchanged_and_one_extra_product():
    G = np.random.default_rng(2).standard_normal((80, 80))
    A = (G + G.T) / np.sqrt(160) + 3 * np.eye(80)
    b = np.random.default_rng(3).standard_normal(80)
    calls = [0]

    def op(v):
        calls[0] += 1
        return A @ v
    x, info = K.minres(op, b, rtol=1e-12)
    assert info == 0
    assert np.linalg.norm(b - A @ x) <= 1e-12 * np.linalg.norm(b)
    x2, _ = K.minres(lambda v: A @ v, b, rtol=1e-12)
    assert np.allclose(x, x2, rtol=1e-13, atol=1e-14)
    assert calls[0] <= 80 + 1


def test_minres_singular_shift_is_finite():
    A = np.diag(np.r_[0.0, np.linspace(1, 2, 49)])
    b = np.ones(50)
    x, info = K.minres(lambda v: A @ v, b, rtol=1e-10)
    assert np.all(np.isfinite(x))
    assert info in (1, 2)                             # b ∉ range(A): never a false 0


def test_minres_zero_rhs():
    x, info = K.minres(lambda v: v, np.zeros(5))
    assert info == 0 and not np.any(x)


# ── shape validation in of / cloud ──────────────────────────────────────────

BAD = [np.zeros((2, 3, 3)), np.zeros(4), np.zeros((3, 4)), np.zeros((1, 2, 2, 2))]


@pytest.mark.parametrize("bad", BAD, ids=lambda a: str(a.shape))
@pytest.mark.parametrize("entry", ["of", "cloud", "Spectral.of"])
def test_non_square_array_refused(entry, bad):
    f = {"of": resona.of, "cloud": resona.cloud, "Spectral.of": resona.Spectral.of}[entry]
    with pytest.raises(ValueError, match=r"expected a 2-D square matrix, got shape "
                                         + r"\(" + ", ".join(map(str, bad.shape)) + r",?\)"):
        f(bad)


def test_square_array_and_callable_still_accepted():
    A = np.diag(np.linspace(-1, 1, 20))
    assert len(resona.of(A, k=8).nodes) > 0
    assert len(resona.cloud(A, k=8).nodes) > 0
    assert len(resona.of(lambda x: A @ x, N=20, k=8).nodes) > 0


def test_non_square_torch_tensor_refused():
    torch = pytest.importorskip("torch")
    for shape in [(2, 3, 3), (4,), (3, 4)]:
        t = torch.zeros(shape, dtype=torch.float64)
        for f in (resona.of, resona.cloud):
            with pytest.raises(ValueError, match=r"expected a 2-D square matrix"):
                f(t)


def test_non_square_cupy_array_refused():
    cp = pytest.importorskip("cupy")
    try:
        t = cp.zeros((2, 3, 3))
    except Exception:
        pytest.skip("no CUDA device")
    for f in (resona.of, resona.cloud):
        with pytest.raises(ValueError, match=r"expected a 2-D square matrix"):
            f(t)


# ── Spectral.density: scale covariance ──────────────────────────────────────

def _sym(n=200, seed=4):
    G = np.random.default_rng(seed).standard_normal((n, n))
    return (G + G.T) / np.sqrt(2 * n)


@pytest.mark.parametrize("c", SCALES)
def test_density_auto_eta_scale_covariant(c):
    A = _sym()
    xs = np.linspace(-2.5, 2.5, 21)
    s, sc = resona.of(A, k=30), resona.of(c * A, k=30)
    rho, rhoc = s.density(xs, eta=None), sc.density(c * xs, eta=None)
    assert _rel(rhoc * c, rho) < 1e-10
    r1, e1 = s.density(xs, eta=None, with_err=True)
    r2, e2 = sc.density(c * xs, eta=None, with_err=True)
    assert _rel(r2 * c, r1) < 1e-10 and _rel(e2 * c, e1) < 1e-9


@pytest.mark.parametrize("c", SCALES)
def test_density_explicit_eta_scale_covariant(c):
    A = _sym()
    xs = np.linspace(-2.5, 2.5, 21)
    s, sc = resona.of(A, k=30), resona.of(c * A, k=30)
    assert _rel(sc.density(c * xs, eta=0.1 * c) * c, s.density(xs, eta=0.1)) < 1e-10


def test_density_auto_eta_unit_variance_is_default_width():
    """eta=None is 0.1 × the measure's standard deviation; the numeric default
    stays the absolute 0.1."""
    s = resona.of(_sym(400), k=40)
    w = s.weights / s.weights.sum()
    sd = np.sqrt(w @ s.nodes ** 2 - (w @ s.nodes) ** 2)
    xs = np.linspace(-2, 2, 9)
    assert _rel(s.density(xs, eta=None), s.density(xs, eta=0.1 * sd)) < 1e-12
    assert np.array_equal(s.density(xs), s.density(xs, eta=0.1))
    assert abs(sd - 1.0) < 0.1


def test_density_auto_eta_degenerate_measure():
    s = resona.of(3.0 * np.eye(10), k=4)
    rho = s.density([3.0], eta=None)
    assert np.isfinite(rho).all() and rho[0] > 0
