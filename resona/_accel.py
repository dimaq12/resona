"""Former location of the optional C99 kernels; the extension now lives at ``resona._core._accel``."""
import sys as _sys

try:
    from ._core import _accel as _impl
except ImportError as exc:              # extension not built: report it as a missing module,
    raise ModuleNotFoundError(          # which is what optional-import guards test for
        "resona._accel: the optional C extension resona._core._accel is not built",
        name=__name__) from exc

_sys.modules[__name__] = _impl
