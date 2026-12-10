# SPDX-License-Identifier: Apache-2.0
"""Builds ``lmcache_layerwise._C`` and ``lmcache_layerwise._dsa``.

pip install --no-build-isolation -e .
"""

# Standard
import os

# Third Party
from setuptools import Extension, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import lmcache
import torch

torch_include_dir = os.path.join(os.path.dirname(torch.__file__), "include")

dsa_extension = Extension(
    "lmcache_layerwise._dsa",
    sources=["csrc/dsa_xproc_ops.cpp"],
    include_dirs=[torch_include_dir, "csrc"],
    language="c++",
    extra_compile_args=["-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror"],
)

ext_modules = []
if os.environ.get("LMCACHE_LAYERWISE_BUILD_DSA_ONLY", "0") != "1":
    ext_modules.append(
        CUDAExtension(
            "lmcache_layerwise._C",
            sources=["csrc/layerwise_ops.cu"],
            include_dirs=[lmcache.get_include()],
        )
    )
ext_modules.append(dsa_extension)

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
