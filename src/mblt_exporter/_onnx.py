"""Python value objects constructed by the native ONNX file reader.

The extension looks up these types and numpy_helper by name in this module.
Graph construction lives in providers.onnx.
"""

from dataclasses import dataclass, field

import onnx
from onnx import numpy_helper  # noqa: F401 - accessed by the native shape reader

from . import _native


class OnnxProviderError(Exception):
    """Base error for the native reader and graph builder."""


class OnnxInputError(OnnxProviderError, ValueError):
    """Invalid ONNX input."""


class OnnxShapeError(OnnxProviderError, ValueError):
    """Inconsistent or unresolved dimensions."""


class OnnxUnsupportedError(OnnxProviderError, NotImplementedError):
    def __init__(self, message, nodes=()):
        super().__init__(message)
        self.nodes = tuple(nodes)


# Plain numeric types accepted by the constant reader. Model inputs are FP32.
NUMPY_DTYPES = frozenset(
    {
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    }
)


@dataclass(frozen=True)
class TensorType:
    dtype: str | None
    shape: tuple[int | None, ...] | None
    symbols: tuple[str | None, ...] = ()
    kind: str = "tensor"

    @property
    def rank(self):
        return _native._onnx_tensor_type_rank(self)

    @property
    def is_static(self):
        return _native._onnx_tensor_type_is_static(self)


@dataclass(frozen=True)
class GraphValue:
    name: str
    declared: TensorType


@dataclass(frozen=True)
class ExternalData:
    location: str
    path: str
    offset: int
    length: int | None
    checksum: str | None = None


@dataclass(slots=True, eq=False)
class Initializer:
    """Keep large or external weights lazy until the graph needs them."""

    name: str
    dtype: str | None
    shape: tuple[int, ...]
    external: ExternalData | None
    _tensor: onnx.TensorProto | None = field(default=None, repr=False)
    _sparse: onnx.SparseTensorProto | None = field(default=None, repr=False)
    _in_place: ExternalData | None = None
    _value: object = field(init=False, default=None, repr=False)

    @property
    def elem_type(self):
        return _native._onnx_initializer_elem_type(self)

    @property
    def sparse(self):
        return _native._onnx_initializer_is_sparse(self)

    @property
    def size(self):
        return _native._onnx_initializer_size(self.shape)

    @property
    def nbytes(self):
        return _native._onnx_initializer_nbytes(self.dtype, self.shape)

    def array(self):
        return _native._resolve_onnx_initializer_array(self)


@dataclass(frozen=True)
class OnnxNode:
    index: int
    name: str
    op_type: str
    domain: str
    opset: int | None
    since_version: int | None
    function: bool
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    proto: onnx.NodeProto = field(repr=False, compare=False)

    def input(self, slot):
        if slot < len(self.inputs):
            return self.inputs[slot] or None
        return None

    def attrs(self):
        return _native._decode_onnx_node_attributes(self.proto)

    def describe(self):
        label = self.name or "<unnamed>"
        version = self.since_version or self.opset
        return f"node #{self.index} {label!r} {self.domain or 'ai.onnx'}::{self.op_type} (opset {version})"


class OnnxModel:
    """Typed graph with specialized image dimensions and lazy constants."""

    def __init__(self, path, proto, *, input_shapes):
        _native._initialize_onnx_model(self, str(path), proto, None, input_shapes, None, None)

    def type_of(self, name):
        return _native._lookup_onnx_value_type(self, name)

    def declared_type(self, name):
        return _native._lookup_onnx_declared_value_type(self, name)

    def is_graph_input(self, name):
        return _native._onnx_is_runtime_graph_input(self, name)

    def tensor_names(self):
        return _native._onnx_tensor_names(self)

    def constant(self, name):
        return _native._resolve_onnx_constant(self, name)
