"""Package the prebuilt Linux extensions. No native toolchain is required."""

from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from runpy import run_path

from setuptools import Distribution, find_packages, setup


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


ROOT = Path(__file__).parent
PACKAGE = ROOT / "src/mblt_exporter"
SUFFIX = EXTENSION_SUFFIXES[0]
MODULES = ["_native", "_builder", "_fold"]
EXTENSIONS = [name + SUFFIX for name in MODULES]
TORCH = [name + SUFFIX for name in ["_torch_builder", "_torch_graph"]]
CORE = ["_core" + SUFFIX, "_passes" + SUFFIX, "libmblt_core_native.so"]
TENSORFLOW = "tensorflow>=2.16"
for directory, files in [(PACKAGE, EXTENSIONS), (PACKAGE / "providers", TORCH), (PACKAGE / "_mblt", CORE)]:
    for name in files:
        if not (directory / name).is_file():
            raise RuntimeError(f"Missing {name}. Use the complete CPython 3.10 Linux x86-64 package.")

setup(
    name="mblt-exporter",
    version=run_path(str(PACKAGE / "_version.py"))["__version__"],
    description="Export deep learning models to Mobilint .mblt files",
    long_description="Parse PyTorch, TensorFlow, Keras, ONNX, and TFLite models and save them as .mblt files.",
    long_description_content_type="text/markdown",
    license="LicenseRef-Proprietary",
    python_requires="==3.10.*",
    distclass=NativeDistribution,
    package_dir={"": "src"},
    packages=find_packages("src", include=["mblt_exporter", "mblt_exporter.*"]),
    package_data={
        "mblt_exporter": EXTENSIONS,
        "mblt_exporter.providers": TORCH,
        "mblt_exporter._mblt": [*CORE, "DLPACK-LICENSE", "PYBIND11-LICENSE", "NOTICE.md"],
    },
    install_requires=["numpy>=1.23"],
    extras_require={
        "torch": ["torch>=2.1", "torchvision>=0.16"],
        "onnx": ["onnx>=1.16.2"],
        "tensorflow": [TENSORFLOW],
        "tflite": ["tflite>=2.10"],
        "test": ["pytest>=7"],
    },
)
