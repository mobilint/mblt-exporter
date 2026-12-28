"""Read a standalone TFLite file and pass its graph to the native frontend."""

from pathlib import Path

from .. import _native
from .._builder import MbltSubGraphBuilder, ModelDict
from .._tflite import TfliteInputError, TfliteModel, TfliteUnsupportedError
from ._common import EXTRA_MATH_OPS, input_shape_resolver, unsupported_detail


def prepare(path, *, input_shape=None) -> TfliteModel:
    return _native._prepare_tflite_model(Path(path), None, None, input_shape_resolver(input_shape))


def _location(node):
    return f"TFLite operator #{node.index} {node.op_type} v{node.version}"


def _unsupported(node, reason):
    return TfliteUnsupportedError(f"{_location(node)}: {reason}", (node,))


class _Graph:
    """Expose input and constant access to the registered native operations."""

    _constant_rules = ((bool(EXTRA_MATH_OPS),), (_location, TfliteInputError, TfliteUnsupportedError))

    def unique(self, requested):
        return _native._reserve_file_activation_name(self.used_names, requested)

    def constant(self, index, *, small=False):
        return _native._resolve_file_graph_constant("tflite", self, index, small, *self._constant_rules)

    def act(self, index):
        return _native._lookup_file_graph_activation("tflite", self, index, TfliteUnsupportedError)

    def input(self, node, slot):
        return _native._tflite_graph_input(
            self, node, slot, _location, TfliteInputError, TfliteUnsupportedError
        )

    def parameter(self, node, slot, *, integer=False):
        return _native._tflite_graph_parameter(
            self, node, slot, integer, _location, TfliteInputError, TfliteUnsupportedError
        )

    def lower(self, node, index, name):
        raise _unsupported(node, "no native lowering")

    @staticmethod
    def require_float(node, *activations):
        if any(act.dtype != "float32" for act in activations):
            raise _unsupported(node, "requires float32 arithmetic")


def to_model_dict(model: TfliteModel) -> ModelDict:
    return _native._build_tflite_file_graph(
        _Graph(),
        model,
        MbltSubGraphBuilder,
        bool(EXTRA_MATH_OPS),
        ModelDict,
        TfliteInputError,
        TfliteUnsupportedError,
        _location,
        _unsupported,
        unsupported_detail,
    )


def parse(path, *, input_shape=None) -> ModelDict:
    try:
        return to_model_dict(prepare(path, input_shape=input_shape))
    except TfliteUnsupportedError as exc:
        raise NotImplementedError(f"Unsupported TFLite graph: {exc}") from exc
