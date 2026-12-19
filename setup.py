# SpargeAttention-Mars build script.
#
# HPCC/Mars port: under HPCC_PATH the build goes through cu-bridge
# (nvcc -> cucc -> htcc, targeting htcore1000/1500). htcc rejects the NVIDIA-only
# nvcc options (-gencode / --expt-relaxed-constexpr / --expt-extended-lambda /
# --use_fast_math / --threads), so they are dropped; the SDK's hctlass/cute
# (/opt/hpcc/include) provides the MMA atoms — no bundled CUTLASS is needed.

import ast
import os
import re
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
)

this_dir = Path(__file__).parent.resolve()

name = "spargeattention"


def get_package_version():
    with open(this_dir / "spargeattention" / "__init__.py", "r") as f:
        version_match = re.search(r"^__version__\s*=\s*(.*)$", f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))
    local_version = os.environ.get("SPARGE_LOCAL_VERSION")
    if local_version:
        return f"{public_version}+{local_version}"
    # Default local version line: the mars version identifier
    # (<framework name><framework version>-hpcc<SDK version>).
    return f"{public_version}+spargeattention{public_version}-hpcc3.10.2.6"


ext_modules = []

nvcc_flags = [
    "-O3",
    "-std=c++17",
    "-w",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]
cxx_flags = ["-O3", "-std=c++17", "-w"]

ext_modules.append(
    CUDAExtension(
        name="sparge_attn_cuda",
        sources=[
            "csrc/sparge_attn_binding.cpp",
            "csrc/inst/sparge_fwd_int8_fp16.cu",
        ],
        extra_compile_args={
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
        include_dirs=[
            this_dir / "csrc",
        ],
    )
)

setup(
    name=name,
    version=get_package_version(),
    packages=["spargeattention", "spargeattention.triton"],
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
    install_requires=["torch", "einops", "packaging", "ninja"],
    python_requires=">=3.10",
    author="SpargeAttention team (Mars HTHPCC port)",
    description="SpargeAttention block-sparse quantized attention kernels for Mars HTHPCC (hpcc)",
    license="Apache-2.0",
)