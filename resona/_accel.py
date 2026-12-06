"""Former location of the optional C99 kernels; the extension now lives at ``resona._core._accel``."""
import sys as _sys

from ._core import _accel as _impl      # ImportError when the extension is not built

_sys.modules[__name__] = _impl
