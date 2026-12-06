"""Optional C99 accelerator: resona._core._accel.  A missing/broken compiler never fails the
install — resona falls back to its pure-numpy paths (same API, same results).

On CPython >= 3.11 (GIL build) the extension is compiled against the stable ABI, so
one wheel (cp311-abi3) serves every later CPython."""
import sys
import sysconfig

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext

ABI3 = sys.version_info >= (3, 11) and not sysconfig.get_config_var("Py_GIL_DISABLED")


class OptionalBuildExt(build_ext):
    def run(self):
        try:
            super().run()
        except Exception as e:                      # no compiler / headers
            print(f"WARNING: resona._core._accel not built ({e}); using the pure-numpy fallback")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as e:
            print(f"WARNING: resona._core._accel not built ({e}); using the pure-numpy fallback")


accel = Extension(
    "resona._core._accel", ["resona/_core/_accel.c"],
    extra_compile_args=[] if sys.platform == "win32" else ["-O3", "-std=c99"],
    define_macros=[("Py_LIMITED_API", "0x030B0000")] if ABI3 else [],
    py_limited_api=ABI3, optional=True)

setup(ext_modules=[accel], cmdclass={"build_ext": OptionalBuildExt},
      options={"bdist_wheel": {"py_limited_api": "cp311"}} if ABI3 else {})
