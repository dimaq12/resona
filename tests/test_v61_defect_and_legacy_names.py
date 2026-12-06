"""Facade exports of the new dynamics/defect verbs and the NonHermitianSpectrum record name."""
from __future__ import annotations

import warnings

import numpy as np

import resona
from resona import _legacy, defect, dynamics, operator
from resona.operator import _cloud


def test_record_is_named_nonhermitian_spectrum():
    cls = operator.NonHermitianSpectrum
    assert cls.__name__ == "NonHermitianSpectrum" and cls is _cloud.NonHermitianSpectrum
    assert not hasattr(_cloud, "Cloud")
    rng = np.random.default_rng(0)
    A = rng.standard_normal((30, 30))
    s = operator.probe(A, hermitian=False, krylov_dim=10, probes=1)
    assert isinstance(s, cls) and repr(s).startswith("NonHermitianSpectrum(")


def test_cloud_alias_lives_in_legacy():
    assert _legacy.Cloud is operator.NonHermitianSpectrum
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _legacy.reset_warnings()
        assert resona.Cloud is operator.NonHermitianSpectrum
        assert resona.cloud.Cloud is operator.NonHermitianSpectrum
    msgs = [str(x.message) for x in w if issubclass(x.category, DeprecationWarning)]
    assert any("resona.Cloud" in m and "NonHermitianSpectrum" in m for m in msgs)
    # the 5.x constructor and methods keep working
    c = resona.Cloud(np.array([1.0 + 1j, -2.0]))
    assert c.radius() == np.abs(-2.0) and c.abscissa() == 1.0


def test_facades_export_the_new_verbs_and_records():
    for name in ("birkhoff_probe", "BirkhoffResult", "duhamel_grad", "DuhamelGradResult"):
        assert name in dynamics.__all__ and hasattr(dynamics, name)
    # the certificate record is reached through DuhamelGradResult.certificate, not exported on its own
    assert "DuhamelCertificate" not in dynamics.__all__
    for name in ("semigroup_certificate", "SemigroupCertificate"):
        assert name in defect.__all__ and hasattr(defect, name)
    assert defect.richardson_extrapolate(1.0, 0.5, 1) == 0.0
