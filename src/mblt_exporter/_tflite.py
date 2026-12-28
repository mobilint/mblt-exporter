"""Descriptors and schema access used by the native TFLite file reader."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy

from . import _native

Shape = tuple[int | None, ...] | None


class TfliteError(ValueError):
    """Base error for reading a TFLite graph."""


class TfliteInputError(TfliteError):
    """Malformed FlatBuffer or incompatible input."""


class TfliteUnsupportedError(TfliteError):
    def __init__(self, message, nodes=()):
        super().__init__(message)
        self.nodes = tuple(nodes)


@dataclass(frozen=True)
class TfliteSignature:
    key: str
    subgraph_index: int
    inputs: tuple[tuple[str, int], ...]
    outputs: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class TfliteQuantization:
    scales: tuple[float, ...]
    zero_points: tuple[int, ...]
    dimension: int
    details_type: int
    minimum: tuple[float, ...]
    maximum: tuple[float, ...]

    @property
    def is_quantized(self):
        return bool(self.scales or self.zero_points or self.details_type)


@dataclass(frozen=True)
class TfliteTensor:
    index: int
    name: str
    original_name: str
    dtype: str
    shape: Shape
    declared_shape: Shape
    shape_signature: Shape
    buffer_index: int
    is_variable: bool
    quantization: TfliteQuantization | None
    is_sparse: bool


@dataclass(frozen=True)
class TfliteNode:
    index: int
    op_type: str
    version: int
    custom_code: str | None
    inputs: tuple[int | None, ...]
    outputs: tuple[int, ...]
    attributes: dict

    def describe(self):
        kind = f"{self.op_type} ({self.custom_code})" if self.custom_code else self.op_type
        return f"node #{self.index} {kind} v{self.version}"


def _read_schema():
    """Adapt the standalone tflite schema without loading TensorFlow."""
    import tflite

    if hasattr(tflite, "BuiltinOptionsCreator"):
        return tflite

    options = {value: key for key, value in vars(tflite.BuiltinOptions).items() if not key.startswith("_")}

    def empty_options(tag, table):
        # The native reader decodes populated tables. Never discard unknown fields.
        name = options.get(tag)
        if name and hasattr(tflite, name):
            helpers = {"Init", "GetRootAs", f"GetRootAs{name}", f"{name}BufferHasIdentifier"}
            fields = {key for key in vars(getattr(tflite, name)) if not key.startswith("_")}
            if fields <= helpers:
                return SimpleNamespace()
        raise TfliteUnsupportedError(f"Unsupported TFLite options {name or tag}")

    return SimpleNamespace(**vars(tflite), BuiltinOptionsCreator=empty_options)


class TfliteModel:
    def __init__(self, path, data, schema_version, schema, signature_key, feed_dict, input_shapes):
        _native._initialize_tflite_model(
            self, path, data, schema_version, schema, signature_key, feed_dict, input_shapes
        )

    def custom_options(self, index):
        return _native._read_tflite_custom_options(self, index, TfliteInputError)

    def constant_bytes(self, index):
        return _native._read_tflite_constant_bytes(self, index, TfliteInputError)

    def constant(self, index) -> numpy.ndarray | None:
        return _native._resolve_tflite_constant(self, index, TfliteInputError, TfliteUnsupportedError)
