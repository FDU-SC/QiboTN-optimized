import os

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


conda_prefix = os.environ.get("CONDA_PREFIX", "")
include_dirs = ["src"]
if conda_prefix:
    include_dirs.append(os.path.join(conda_prefix, "include", "eigen3"))

compile_args = ["-O3", "-march=native", "-DNDEBUG"]
link_args = []
if os.environ.get("QIBOTN_CPP_OPENMP", "1") != "0":
    compile_args.append("-fopenmp")
    link_args.append("-fopenmp")

ext_modules = [
    Pybind11Extension(
        "qibotn_cpp",
        ["src/mps_simulator.cpp", "src/bindings.cpp"],
        include_dirs=include_dirs,
        cxx_std=17,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    ),
]

setup(
    name="qibotn_cpp",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
