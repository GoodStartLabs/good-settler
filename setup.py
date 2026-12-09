"""Builds the engine as a small native library (loaded with ctypes by goodsettler.engine)."""
import sys

from setuptools import Extension, setup

if sys.platform == "win32":
    cxx_args = ["/std:c++20", "/O2"]
else:
    # Plain -O2, no fast-math: observations must stay bit-identical across builds.
    cxx_args = ["-std=c++20", "-O2", "-fvisibility=default"]

setup(
    ext_modules=[
        Extension(
            "goodsettler._engine",
            sources=["csrc/engine_capi.cpp"],
            include_dirs=["csrc"],
            depends=[f"csrc/core/{n}" for n in (
                "catan_core.hpp", "mask.hpp", "obs.hpp", "obs.inl", "rng.hpp",
                "rules.hpp", "rules.inl", "state.hpp", "topology.hpp")],
            extra_compile_args=cxx_args,
            language="c++",
        )
    ],
)
