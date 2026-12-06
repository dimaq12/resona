"""The operator facade after the additions: exports, frozen records, source hygiene."""
import codecs
import dataclasses
import pathlib
import re

import numpy as np
import pytest

import resona
from resona import operator as op

ROOT = pathlib.Path(resona.__file__).resolve().parent
SOURCES = [ROOT / "_core" / "_chebyshev.py", ROOT / "operator" / "_fractional.py",
           ROOT / "operator" / "_records.py", ROOT / "operator" / "__init__.py"]


def test_new_names_exported():
    for name in ("fractional_power", "z_resolvent", "FractionalPowerResult", "ZResolventResult", "apply"):
        assert name in op.__all__ and hasattr(op, name)
    assert op.fractional_power.__module__ == "resona.operator._fractional"
    assert op.FractionalPowerResult.__module__ == "resona.operator._records"


def test_records_are_frozen():
    r = op.fractional_power(np.diag([1.0, 4.0]), 0.5, np.ones(2))
    assert isinstance(r, op.FractionalPowerResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.y = None
    z = op.z_resolvent(lambda u, dt: np.exp(-dt) * u, 1.0, np.ones(2), 0.05, rtol=1e-6)
    assert isinstance(z, op.ZResolventResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        z.accept = False
    assert abs(z.y[0] - 0.5) < 1e-9


def test_operator_and_core_star_imports():
    """The Chebyshev kernel lives in _core and never imports a subsystem."""
    src = (ROOT / "_core" / "_chebyshev.py").read_text(encoding="utf-8")
    assert not re.search(r"from \.\.(operator|free|dynamics|defect|rmt|algebra|solve)", src)
    assert "scipy" not in src
    fsrc = (ROOT / "operator" / "_fractional.py").read_text(encoding="utf-8")
    assert not re.search(r"from \.\.(free|dynamics|defect|rmt|algebra|solve)\b", fsrc)


def test_sources_carry_no_internal_code_words():
    # banned words are kept ROT13-encoded so this file does not match its own scan
    words = [codecs.decode(w, "rot13") for w in ['Theivpu', 'Xhyntvan', 'Fuhoavxbi', 'Ohpxvatunz', 'Ibvfuivyyb', 'Chmvxbin', 'Sbngn', 'Pynhqr', 'Naguebcvp']]
    banned = re.compile(r"\b" + codecs.decode("FCRP", "rot13") + r"_\d+|\bPass [123]\b|\bW[12]-\d+|\b(?:"
                        + "|".join(words) + r")\b|\bAI\b")
    bad = []
    for p in SOURCES:
        for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if banned.search(line):
                bad.append(f"{p.name}:{ln}: {line.strip()}")
    assert not bad, bad
