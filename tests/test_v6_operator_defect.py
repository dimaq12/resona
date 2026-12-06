"""resona 6.0 defect subsystem: the exact-penalty spectral mismatch and the MECE codes."""
import numpy as np
import pytest

from resona import defect
from resona._core import Spectrum, errors as E


def test_spectral_mismatch_max_is_the_sorted_matching_gap():
    a = np.array([3.0, 1.0, 2.0])
    b = np.array([1.1, 2.0, 2.5])
    assert defect.spectral_mismatch(a, b) == pytest.approx(0.5)
    assert defect.spectral_mismatch(a, b, norm="l1") == pytest.approx(0.6 / 3)
    assert defect.spectral_mismatch(a, b, norm="l2") == pytest.approx(np.sqrt((0.01 + 0.25) / 3))


def test_spectral_mismatch_on_weighted_measures_is_wasserstein():
    x = Spectrum([0.0, 1.0], [0.5, 0.5])
    y = Spectrum([0.0, 1.0], [0.25, 0.75])
    assert defect.spectral_mismatch(x, y, norm="l1") == pytest.approx(0.25)
    assert defect.spectral_mismatch(x, y) == pytest.approx(1.0)
    assert defect.spectral_mismatch(([0.0, 1.0], [2.0, 2.0]), x) == 0.0     # mass is normalised


def test_spectral_mismatch_laws():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(30), rng.standard_normal(30)
    for norm in ("max", "l1", "l2"):
        d = defect.spectral_mismatch(a, b, norm=norm)
        assert defect.spectral_mismatch(b, a, norm=norm) == pytest.approx(d)
        assert defect.spectral_mismatch(-3 * a + 1, -3 * b + 1, norm=norm) == pytest.approx(3 * d)
        assert defect.spectral_mismatch(a, rng.permutation(a), norm=norm) == 0.0
    # the max norm is the exact (non-smooth) penalty: it dominates the mean gap
    assert defect.spectral_mismatch(a, b) >= defect.spectral_mismatch(a, b, norm="l2") \
        >= defect.spectral_mismatch(a, b, norm="l1")


def test_spectral_mismatch_accepts_a_probed_spectrum():
    from resona import operator as op
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    lam = np.linspace(-1, 1, 40)
    s = op.probe(Q @ np.diag(lam) @ Q.T, krylov_dim=40, probes=1)
    assert defect.spectral_mismatch(s, lam, norm="l1") < 0.2


def test_spectral_mismatch_errors():
    with pytest.raises(E.InvalidArgument):
        defect.spectral_mismatch([1.0], [1.0], norm="fro")
    with pytest.raises(E.DomainError):
        defect.spectral_mismatch([1.0 + 1j], [1.0])
    with pytest.raises(E.ShapeError):
        defect.spectral_mismatch([], [1.0])
    with pytest.raises(E.ShapeError):
        defect.spectral_mismatch(np.ones((2, 2)), [1.0])
    with pytest.raises(E.NonFiniteInput):
        defect.spectral_mismatch([np.nan], [1.0])
    with pytest.raises(E.InvalidArgument):
        defect.spectral_mismatch(([0.0, 1.0], [1.0, -1.0]), [1.0])


def test_defect_raise_sites_carry_mece_codes():
    with pytest.raises(E.OperatorAccessError):
        defect.smallest_singular_value(lambda v: v, 0.0)
    with pytest.raises(E.InvalidArgument):
        defect.richardson_extrapolate(np.ones(3), np.ones(3), p=0)
    with pytest.raises(E.InvalidArgument):
        defect.discretization_defect(np.ones(3), np.ones(4))
    with pytest.raises(E.InvalidArgument):
        defect.generator_symbol(1.0, 1.0, 1.0, 4, converged=True)
