"""Native graph representation and lowering shared by the Keras and TensorFlow providers."""

from collections.abc import Mapping
from dataclasses import dataclass

from .. import _native
from .._builder import MbltSubGraphBuilder, ModelDict
from .._fold import fold_tensorflow_constants
from ._common import EXTRA_MATH_OPS, unsupported_detail


class TensorFlowInputError(ValueError):
    """Malformed model or incompatible input."""


class TensorFlowUnsupportedError(ValueError):
    def __init__(self, message, nodes=()):
        super().__init__(message)
        self.nodes = tuple(nodes)


@dataclass(frozen=True)
class TensorFlowTensor:
    name: str
    dtype: str
    shape: tuple[int | None, ...] | None


@dataclass(frozen=True)
class TensorFlowNode:
    name: str
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    control_inputs: tuple[str, ...]
    is_stateful: bool
    attributes: Mapping[str, object]

    def describe(self):
        return f"{self.name!r} ({self.op_type})"


class TensorFlowModel:
    def __init__(self, framework, path, kind, key, graph, inputs, outputs, input_names, output_names):
        graph = fold_tensorflow_constants(framework, graph, outputs)
        _native._initialize_tensorflow_model(
            self,
            framework,
            path,
            kind,
            key,
            graph,
            inputs,
            outputs,
            input_names,
            output_names,
            TensorFlowNode,
            TensorFlowTensor,
        )

    def constant(self, name):
        return _native._resolve_tensorflow_constant(self, name)


READER_TYPES = (TensorFlowModel, TensorFlowNode, TensorFlowInputError, TensorFlowUnsupportedError)


def _unsupported(node, reason):
    return TensorFlowUnsupportedError(f"{node.describe()}: {reason}", (node,))


class _Graph:
    _result_errors = (TensorFlowInputError, TensorFlowUnsupportedError)

    def unique(self, requested):
        return _native._reserve_file_activation_name(self.used, requested)

    def act(self, tensor):
        return _native._lookup_file_graph_activation("tensorflow", self, tensor, TensorFlowUnsupportedError)

    def _emit_node(self, node, needed, *, defer_indices=True):
        return _native._emit_tensorflow_node(self, node, needed, defer_indices)

    def lower(self, node, output, name):
        raise _unsupported(node, "no native lowering")

    @staticmethod
    def float32(node, *values):
        if any(value.dtype != "float32" for value in values):
            raise _unsupported(node, "requires float32 arithmetic")


class _Builder(MbltSubGraphBuilder):
    """Preserve grouped convolution until the compiler folds bias and batch normalization."""

    def make_depthwise_conv2d(self, x, in_channels, out_channels, *, group_number=None, **kwargs):
        return self.make_conv2d(x, in_channels, out_channels, group_number=int(in_channels), **kwargs)


def to_model_dict(model: TensorFlowModel) -> ModelDict:
    return _native._build_tensorflow_file_graph(
        model,
        _Graph,
        _Builder,
        EXTRA_MATH_OPS,
        ModelDict,
        TensorFlowInputError,
        TensorFlowUnsupportedError,
        unsupported_detail,
    )
