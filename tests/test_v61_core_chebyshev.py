"""Chebyshev propagation kernel (resona._core._chebyshev): Bessel coefficients by
Miller recurrence, term selection, the propagator, its self-certificate,
planted faults and the invariance laws."""
import math
import pathlib

import numpy as np
import pytest

from resona._core import _chebyshev as CH
from resona._core.errors import (DemandViolated, DomainError, InvalidArgument, NonFiniteInput,
                                 NotHermitian, PrecisionLoss, ResonaError, ShapeError)

SEED = 20261206


def herm(n, lo, hi, seed, cplx=False):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    Q, _ = np.linalg.qr(M)
    lam = np.linspace(lo, hi, n)
    A = (Q * lam) @ Q.conj().T
    return 0.5 * (A + A.conj().T), Q, lam


def expm_ref(Q, lam, s, v):
    return Q @ (np.exp(s * lam)[:, None] * (Q.conj().T @ v) if np.ndim(v) == 2
                else np.exp(s * lam) * (Q.conj().T @ v))


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture(scope="module")
def sys120():
    A, Q, lam = herm(120, -3.0, 5.0, 1)
    v = np.random.default_rng(2).standard_normal(120)
    return A, Q, lam, v


# ----------------------------------------------------------------- Bessel (NumPy only)
@pytest.mark.parametrize("x", [3.0, -50.0, -20j, 100j, 5 - 30j, -7 + 2j, 0.0])
@pytest.mark.parametrize("kind", ["I", "J"])
def test_bessel_matches_reference(x, kind):
    sp = pytest.importorskip("scipy.special")
    b = CH.bessel(60, x, kind)
    r = (sp.iv if kind == "I" else sp.jv)(np.arange(61), x)
    assert np.max(np.abs(b - r)) <= 5e-14 * max(np.abs(r).max(), 1.0)


@pytest.mark.parametrize("w", [0.3, 7.0, -12.0, 40j, -300j, 2.5 - 9j])
def test_bessel_scaled_generating_identity_and_bound(w):
    """Σ ε_k g_k (±1)^k = 1 (the scaled generating identity) and |g_k| ≤ (|w|/2)^k/k!."""
    g, shift = CH.bessel_scaled(w, int(1.4 * abs(w) + 60))
    k = np.arange(len(g))
    sign = (-1.0) ** k if complex(w).real < 0 else np.ones(len(g))
    assert abs(g[0] * sign[0] + 2 * np.sum(g[1:] * sign[1:]) - 1.0) <= 1e-13
    bound = np.exp(k * np.log(abs(w) / 2) - np.array([math.lgamma(j + 1) for j in k]))
    assert np.all(np.abs(g) <= bound * (1 + 1e-10) + 1e-300)


def test_bessel_real_argument_stays_real():
    g, shift = CH.bessel_scaled(4.0, 30)
    assert g.dtype == float and isinstance(shift, float)
    with pytest.raises(InvalidArgument):
        CH.bessel(5, 1.0, kind="K")


def test_core_is_numpy_only():
    src = pathlib.Path(CH.__file__).read_text(encoding="utf-8")
    assert "scipy" not in src


# ----------------------------------------------------------------- term selection
@pytest.mark.parametrize("z", [5, 10, 30, 100, 300, 1000])
@pytest.mark.parametrize("rt", [1e-6, 1e-12])
def test_term_count_tracks_airy_and_beats_factorial_bound(z, rt):
    K, g, shift, tail, kmax = CH.chebyshev_terms(-1j * z, rt)
    kf = next(k for k in range(int(z), 20000) if CH.factorial_tail(z, k) <= rt)
    assert tail <= rt
    assert K <= kf
    assert abs(K - CH.airy_terms(z, rt)) <= 0.02 * z + 6


def test_factorial_tail_monotone():
    vals = [CH.factorial_tail(50.0, K) for K in (50, 80, 120, 200)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert CH.factorial_tail(0.0, 3) == 0.0


# ----------------------------------------------------------------- propagation
@pytest.mark.parametrize("s", [-10j, -300j, 2.0, -5.0, 0.5 - 4j])
def test_propagate_accuracy_within_error_bound(sys120, s):
    A, Q, lam, v = sys120
    y, c = CH.chebyshev_propagate(A, s, v)
    e = rel(y, expm_ref(Q, lam, s, v))
    noise = 10 * 120 * np.finfo(float).eps
    # error_bound is relative to max|e^{sλ}|·‖v‖ on the interval
    a, b = c.spectral_interval
    scale = math.exp(max(s.real * a, s.real * b) if isinstance(s, complex) else max(s * a, s * b))
    ref = np.linalg.norm(expm_ref(Q, lam, s, v))
    assert e * ref <= (c.error_bound + noise) * scale * np.linalg.norm(v)
    assert e < 1e-11
    assert c.accept and c.interval_ok and c.tail_bound <= c.rtol
    assert c.inner_products == 0 and c.final_norms == 2
    assert c.matvecs == c.K


def test_real_exponent_on_real_data_is_real(sys120):
    A, Q, lam, v = sys120
    y, _ = CH.chebyshev_propagate(A, -0.7, v, spectral_interval=(-3.01, 5.01))
    assert not np.iscomplexobj(y)
    y2, _ = CH.chebyshev_propagate(A, -0.7j, v, spectral_interval=(-3.01, 5.01))
    assert np.iscomplexobj(y2)


def test_zero_inner_products_and_reductions(sys120):
    A, Q, lam, v = sys120
    _, c0 = CH.chebyshev_propagate(A, -30j, v, spectral_interval=(-3.0001, 5.0001), certify=False)
    assert c0.inner_products + c0.setup_inner_products + c0.final_norms == 0
    assert c0.setup_matvecs == 0 and c0.interval_ok is None
    _, c1 = CH.chebyshev_propagate(A, -30j, v, spectral_interval=(-3.0001, 5.0001), certify=True)
    assert c1.final_norms == 2 and c1.setup_inner_products == 0      # dense: no probe


def test_default_interval_encloses_spectrum(sys120):
    A, Q, lam, v = sys120
    a, b, nmv = CH.default_spectral_interval(lambda x: A @ x, 120)
    assert a < lam[0] and b > lam[-1]
    assert (b - a) < 1.05 * (lam[-1] - lam[0])
    assert nmv > 0
    _, c = CH.chebyshev_propagate(lambda x: A @ x, -1j, v)
    assert c.setup_inner_products >= 2 + 2 * 1 and c.setup_matvecs > 2


def test_interval_from_spectrum_record(sys120):
    from resona.operator import probe
    A, Q, lam, v = sys120
    spec = probe(A, krylov_dim=60)
    y, c = CH.chebyshev_propagate(A, -2j, v, spectral_interval=spec)
    assert rel(y, expm_ref(Q, lam, -2j, v)) < 1e-11
    a, b = c.spectral_interval
    assert a <= float(np.min(spec.nodes)) and b >= float(np.max(spec.nodes))


def test_block_and_complex_hermitian():
    A, Q, lam = herm(50, -1.0, 2.0, 7, cplx=True)
    V = np.random.default_rng(3).standard_normal((50, 3))
    y, c = CH.chebyshev_propagate(A, -4j, V)
    assert y.shape == (50, 3) and rel(y, expm_ref(Q, lam, -4j, V)) < 1e-11 and c.accept


def test_edge_cases_1x1_rank_deficient_clustered_scales():
    v1 = np.array([2.0])
    y, c = CH.chebyshev_propagate(np.array([[3.0]]), -0.5, v1)
    assert abs(y[0] - 2 * math.exp(-1.5)) < 1e-14
    # rank deficient / clustered
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    lam = np.r_[np.zeros(10), np.full(20, 1.0), np.linspace(1, 2, 10)]
    A = (Q * lam) @ Q.T
    A = 0.5 * (A + A.T)
    v = rng.standard_normal(40)
    for scale in (1e-30, 1.0, 1e30):
        s = -3j / scale
        y, c = CH.chebyshev_propagate(scale * A, s, v)
        assert rel(y, expm_ref(Q, scale * lam, s, v)) < 1e-11, scale
    y, c = CH.chebyshev_propagate(np.zeros((5, 5)), -1j, np.ones(5))
    assert np.allclose(y, np.ones(5))


def test_guards_typed():
    A, Q, lam = herm(20, 0.0, 4.0, 3)
    v = np.ones(20)
    with pytest.raises(InvalidArgument):
        CH.chebyshev_propagate(A, -1j, v, rtol=0.0)
    with pytest.raises(InvalidArgument):
        CH.chebyshev_propagate(A, -1j, v, spectral_interval=(2.0, 1.0))
    with pytest.raises(InvalidArgument):
        CH.chebyshev_propagate(A, -1j, v, certify="yes")
    with pytest.raises(NonFiniteInput):
        CH.chebyshev_propagate(A, -1j, np.r_[np.nan, np.ones(19)])
    with pytest.raises(NonFiniteInput):
        CH.chebyshev_propagate(A, complex("nan"), v)
    with pytest.raises(ShapeError):
        CH.chebyshev_propagate(np.stack([A, A]), -1j, v)          # batched stack: one operator per call
    with pytest.raises(ShapeError):
        CH.chebyshev_propagate(A, -1j, np.ones(21))
    with pytest.raises(NotHermitian):                              # Jordan block
        CH.chebyshev_propagate(np.array([[1.0, 1.0], [0.0, 1.0]]), -1j, np.ones(2))


# ----------------------------------------------------------------- planted faults
def _faults(A, v):
    N = A + 1e-3 * np.triu(np.ones_like(A), 1)
    out = {}

    def raised(fn):
        try:
            fn()
        except ResonaError as e:
            return type(e).__name__
        return None

    out["narrow_interval"] = raised(lambda: CH.chebyshev_propagate(A, -30j, v, spectral_interval=(-2.0, 4.0)))
    _, ck = CH.chebyshev_propagate(A, -300j, v, kmax=200, rtol=1e-12)
    out["too_few_terms_accepted"] = ck.accept
    out["nonhermitian_dense"] = raised(lambda: CH.chebyshev_propagate(N, -1j, v))
    out["nonhermitian_callable"] = raised(lambda: CH.chebyshev_propagate(lambda x: N @ x, -1j, v))
    out["overflow"] = raised(lambda: CH.chebyshev_propagate(A, 800.0, v, spectral_interval=(-3.0001, 5.0001)))
    return out


def test_planted_faults_all_caught_and_no_false_rejects(sys120):
    A, Q, lam, v = sys120
    f = _faults(A, v)
    assert f["narrow_interval"] == "DomainError"
    assert f["too_few_terms_accepted"] is False
    assert f["nonhermitian_dense"] == "NotHermitian"
    assert f["nonhermitian_callable"] == "DemandViolated"
    assert f["overflow"] == "PrecisionLoss"
    miss = sum(f[k] is None for k in ("narrow_interval", "nonhermitian_dense", "nonhermitian_callable",
                                       "overflow")) + int(bool(f["too_few_terms_accepted"]))
    assert miss == 0
    false_rejects = 0
    for s in (-10j, -300j, 2.0, -5.0, 0.5 - 4j):
        for op in (A, lambda x: A @ x):
            _, c = CH.chebyshev_propagate(op, s, v)
            false_rejects += int(not c.accept)
    assert false_rejects == 0


def test_narrow_interval_silent_without_certify_is_documented(sys120):
    """certify=False trusts the interval: a narrow one returns garbage, the documented demand."""
    A, Q, lam, v = sys120
    y, c = CH.chebyshev_propagate(A, -30j, v, spectral_interval=(-2.0, 4.0), certify=False)
    assert c.interval_ok is None
    assert not np.all(np.isfinite(y)) or rel(y, expm_ref(Q, lam, -30j, v)) > 1.0


# ----------------------------------------------------------------- laws
def test_laws_scale_shift_unitary_conjugate(sys120):
    A, Q, lam, v = sys120
    iv = (-3.0001, 5.0001)
    al, cc = 2.5, 0.7
    y1, _ = CH.chebyshev_propagate(A, -7j, v, spectral_interval=iv)
    y2, _ = CH.chebyshev_propagate(al * A, -7j / al, v, spectral_interval=(iv[0] * al, iv[1] * al))
    y3, _ = CH.chebyshev_propagate(A + cc * np.eye(120), -7j, v, spectral_interval=(iv[0] + cc, iv[1] + cc))
    R, _ = np.linalg.qr(np.random.default_rng(9).standard_normal((120, 120)))
    y4, _ = CH.chebyshev_propagate(R @ A @ R.T, -7j, R @ v, spectral_interval=iv)
    assert rel(y2, y1) < 1e-12
    assert rel(y3, np.exp(-7j * cc) * y1) < 1e-12
    assert rel(y4, R @ y1) < 1e-12
    vc = v + 1j * np.random.default_rng(4).standard_normal(120)
    s = 0.3 - 2j
    ya, _ = CH.chebyshev_propagate(A, s, np.conj(vc), spectral_interval=iv)
    yb, _ = CH.chebyshev_propagate(A, np.conj(s), vc, spectral_interval=iv)
    assert rel(ya, np.conj(yb)) < 1e-12


def test_complex_probe_keeps_complex_hermitian_callables():
    A, Q, lam = herm(40, -1.0, 2.0, 11, cplx=True)
    vc = np.random.default_rng(12).standard_normal(40) + 1j * np.random.default_rng(13).standard_normal(40)
    y, c = CH.chebyshev_propagate(lambda x: A @ x, -3j, vc)
    assert c.accept and rel(y, expm_ref(Q, lam, -3j, vc)) < 1e-11


def test_certified_record_uses_its_hull_and_uncertified_record_reads_the_edges():
    from resona.operator import probe
    A, Q, lam = herm(80, -1.0, 2.0, 14)
    v = np.random.default_rng(15).standard_normal(80)
    full = probe(A, krylov_dim=79)
    short = probe(A, krylov_dim=6)
    _, cf = CH.chebyshev_propagate(A, -2j, v, spectral_interval=full)
    ys, cs = CH.chebyshev_propagate(A, -2j, v, spectral_interval=short)
    assert full.krylov_cert.certified and not full.krylov_cert.hidden_spike_alert
    assert cf.setup_matvecs == 0                        # the certified hull, no edge runs
    assert not short.krylov_cert.certified or short.krylov_cert.hidden_spike_alert
    assert cs.setup_matvecs > 0                         # interior nodes: edges bounded from A
    assert cs.spectral_interval[0] <= lam[0] and cs.spectral_interval[1] >= lam[-1]
    assert rel(ys, expm_ref(Q, lam, -2j, v)) < 1e-11
