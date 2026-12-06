"""Former location of the Krylov helpers; the module now lives at ``resona._core._krylov``."""
import sys as _sys

from ._core import _krylov as _impl

_sys.modules[__name__] = _impl
