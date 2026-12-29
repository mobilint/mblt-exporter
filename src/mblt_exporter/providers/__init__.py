"""Select a frontend without importing unrelated framework packages."""

import sys
from importlib import import_module
from importlib.util import find_spec
from os import PathLike
from pathlib import Path

_PROVIDER_BY_SUFFIX = {
    ".onnx": "onnx",
    ".pt": "torch",
    ".pth": "torch",
    ".tflite": "tflite",
    ".keras": "keras",
    ".h5": "keras",
    ".hdf5": "keras",
    ".pb": "tensorflow",
}

# What each provider needs, in the versions tested in the README.
_INSTALL = {
    "torch": "torch==2.7.1 torchvision==0.22.1",
    "keras": "tensorflow==2.17.0",
    "tensorflow": "tensorflow==2.17.0",
    "onnx": "onnx==1.16.2",
    "tflite": "tflite==2.18.0",
}


def _file_provider_name(path):
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        if not (path / "saved_model.pb").is_file():
            raise ValueError(f"Expected a TensorFlow SavedModel directory, got {path}")
        return "tensorflow"
    name = _PROVIDER_BY_SUFFIX.get(path.suffix.lower())
    if name is None:
        raise ValueError(f"Unsupported model file {path}. Pass PyTorch models as nn.Module objects.")
    return name


def _object_provider_name(model):
    # A Keras model can itself be a torch.nn.Module. Check its owner first.
    keras = sys.modules.get("keras")
    if keras is not None and isinstance(model, keras.Model):
        return "keras"
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(model, torch.nn.Module):
        return "torch"
    tf = sys.modules.get("tensorflow")
    if tf is not None:
        if isinstance(model, tf.types.experimental.ConcreteFunction):
            return "tensorflow"
        if isinstance(model, tf.keras.Model):
            return "keras"
    raise TypeError("Expected a PyTorch or Keras model, TensorFlow function, or model path")


def load_provider(model):
    """Load just the provider for this path or framework object."""
    name = (
        _file_provider_name(Path(model))
        if isinstance(model, (str, PathLike))
        else _object_provider_name(model)
    )
    install = _INSTALL[name]
    package = install.split("==")[0]
    if find_spec(package) is None:
        raise ModuleNotFoundError(f"{package} is not installed. Run: pip install {install}", name=package)
    return import_module(f".{name}", __name__)
