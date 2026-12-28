"""Load Keras models and trace their inference call with the TensorFlow backend."""

from os import PathLike
from pathlib import Path

import keras
import numpy as np

from .. import _native
from .._builder import ModelDict
from . import _tensorflow_graph as tf_graph
from ._common import input_shape_resolver


def _trace_inference(tf, model, template, specs):
    @tf.function(autograph=False)
    def forward(*args):
        return model(tf.nest.pack_sequence_as(template, args), training=False)

    return forward.get_concrete_function(*specs)


def _input_port_name(tensor, default):
    # Keras persists the InputLayer name. A live symbolic tensor can instead
    # carry a process-local name, even when both represent the same input.
    history = getattr(tensor, "_keras_history", None)
    layer = getattr(history, "operation", None)
    return layer.name if isinstance(layer, keras.layers.InputLayer) else default


def prepare(source, *, input_shape=None) -> tf_graph.TensorFlowModel:
    """Read an authored Keras model and retain its input structure and port names."""
    backend = keras.backend.backend()
    if backend != "tensorflow":
        raise NotImplementedError(f"Keras conversion requires the TensorFlow backend, got {backend!r}")

    import tensorflow as tf

    path = Path(source) if isinstance(source, (str, PathLike)) else None
    model = source
    if path is not None:
        try:
            model = keras.models.load_model(path, compile=False)
        except (ValueError, TypeError, OSError) as exc:
            raise ValueError(
                f"Cannot load Keras model {path}. Pass the original keras.Model "
                f"or a complete .keras file. {exc}"
            ) from exc
    if not isinstance(model, (keras.Model, tf.keras.Model)):
        raise TypeError("Expected a Keras model or a complete .keras, .h5 or .hdf5 model file")

    graph = _native._prepare_tensorflow_keras(
        tf, model, None, input_shape_resolver(input_shape), np, _trace_inference, *tf_graph.READER_TYPES
    )
    graph.input_names = tuple(
        _input_port_name(tensor, name) for tensor, name in zip(model.inputs, graph.input_names, strict=True)
    )
    graph.path = path
    return graph


def to_model_dict(model: tf_graph.TensorFlowModel) -> ModelDict:
    graph = tf_graph.to_model_dict(model)
    graph.metadata["model_backend"] = "keras"
    return graph


def parse(source, *, input_shape=None) -> ModelDict:
    try:
        return to_model_dict(prepare(source, input_shape=input_shape))
    except tf_graph.TensorFlowUnsupportedError as exc:
        raise NotImplementedError(f"Unsupported Keras graph: {exc}") from exc
