"""Optional C99 accelerator: resona._accel.  A missing/broken compiler never fails the
install — resona falls back to its pure-numpy paths (same API, same results)."""
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    def run(self):
        try:
            super().run()
        except Exception as e:                      # no compiler / headers
            print(f"WARNING: resona._accel not built ({e}); using the pure-numpy fallback")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as e:
            print(f"WARNING: resona._accel not built ({e}); using the pure-numpy fallback")


setup(ext_modules=[Extension("resona._accel", ["resona/_accel.c"], extra_compile_args=["-O3", "-std=c99"],
                             optional=True)],
      cmdclass={"build_ext": OptionalBuildExt})
