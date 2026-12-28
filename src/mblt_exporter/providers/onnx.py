"""Prepare an ONNX model and connect its live graph to the native builder."""

from pathlib import Path

import numpy as np
import onnx

from .. import _native
from .._builder import ActivationSpec, ArrayWrapper, MbltSubGraphBuilder, ModelDict
from .._onnx import OnnxInputError, OnnxModel, OnnxProviderError, OnnxUnsupportedError
from ._common import resolve_image_shape

_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32", "float64"})
# The first policy in the native API rejects unsupported live nodes.
_RAISE_ON_UNSUPPORTED = 0


def prepare(path, *, input_shape=None):
    """Resolve the runtime input separately from any initializer-backed inputs."""
    path = Path(path).resolve()
    proto = _native._load_onnx_model_file(path)
    graph = proto.graph
    weights = {tensor.name for tensor in graph.initializer}
    inputs = [value for value in graph.input if value.name not in weights]
    if len(inputs) != 1 or len(graph.output) != 1:
        raise NotImplementedError("Expected one ONNX image input and one output")

    (image,) = inputs
    tensor = image.type.tensor_type
    if tensor.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError("Expected a float32 ONNX image input")
    declared = tuple(d.dim_value if d.HasField("dim_value") else None for d in tensor.shape.dim)
    shape = resolve_image_shape(declared, input_shape)
    shapes = {image.name: shape}
    return OnnxModel(path, proto, input_shapes=shapes)


def _invalid(node, reason):
    return OnnxInputError(f"{node.describe()}: {reason}")


def _unsupported(node, reason):
    return OnnxUnsupportedError(f"{node.describe()}: {reason}", (node,))


class _Ingress:
    """Callbacks used by the C++ reader to resolve names, activations and constants."""

    def fresh(self, base):
        return _native._reserve_onnx_activation_name(self._reserved, self.builder, base)

    def operand(self, node, slot, as_produced=False):
        return _native._onnx_operand(self, node, slot, as_produced, _invalid)

    def float_operand(self, node, slot, as_produced=False):
        return _native._onnx_float_operand(
            self, node, slot, as_produced, _FLOAT_DTYPES, _unsupported, _invalid
        )

    def constant_input(self, node, slot):
        return _native._onnx_constant_input(self, node, slot, _native._onnx_value_dtype, _unsupported)

    def constant_ints(self, node, slot, ranks=(1,)):
        return _native._onnx_constant_ints(self, node, slot, ranks, np, _invalid)


def to_model_dict(model: OnnxModel) -> ModelDict:
    """Convert a prepared model without writing a file."""
    return _native._build_onnx_file_graph(
        model,
        _Ingress,
        (MbltSubGraphBuilder, ModelDict, ArrayWrapper),
        (OnnxProviderError, OnnxUnsupportedError, OnnxInputError),
        (_invalid, _unsupported, ActivationSpec, _native._onnx_value_dtype, _FLOAT_DTYPES),
        "",
        _RAISE_ON_UNSUPPORTED,
    )


def parse(path, *, input_shape=None) -> ModelDict:
    """Read an ONNX file and build the image classifier graph."""
    try:
        model = prepare(path, input_shape=input_shape)
        return to_model_dict(model)
    except OnnxUnsupportedError as exc:
        details = ", ".join(f"{n.op_type} ({', '.join(n.outputs)})" for n in exc.nodes)
        raise NotImplementedError(f"Unsupported ONNX graph {details}: {exc}") from exc
    except OnnxProviderError as exc:
        raise RuntimeError(f"ONNX conversion failed: {exc}") from exc
