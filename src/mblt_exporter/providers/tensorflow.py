"""Prepare TensorFlow SavedModels, frozen GraphDefs and concrete functions."""

from os import PathLike
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from .. import _native
from .._builder import ModelDict
from ._common import input_shape_resolver
from ._tensorflow_graph import READER_TYPES, TensorFlowModel, TensorFlowUnsupportedError, to_model_dict


def prepare(source, *, input_shape=None) -> TensorFlowModel:
    """Bind a TensorFlow signature or read a frozen GraphDef."""
    shapes = input_shape_resolver(input_shape)
    if isinstance(source, (str, PathLike)):
        path = Path(source)
        if path.name == "saved_model.pb":
            path = path.parent
        if not path.is_dir() and path.suffix.lower() != ".pb":
            raise ValueError("Expected a SavedModel directory or a TensorFlow .pb file")
        return _native._prepare_tensorflow_model(
            tf, path, None, shapes, None, None, None, np, None, *READER_TYPES
        )
    if isinstance(source, tf.types.experimental.ConcreteFunction):
        # Bind the same signature as a SavedModel without a temporary export.
        key = tf.saved_model.DEFAULT_SERVING_SIGNATURE_DEF_KEY
        archive = SimpleNamespace(signatures={key: source})
        return _native._prepare_tensorflow_saved_model(tf, archive, key, None, shapes, np, *READER_TYPES)
    raise TypeError("Expected a TensorFlow ConcreteFunction, SavedModel directory or .pb file")


def parse(source, *, input_shape=None) -> ModelDict:
    try:
        return to_model_dict(prepare(source, input_shape=input_shape))
    except TensorFlowUnsupportedError as exc:
        raise NotImplementedError(f"Unsupported TensorFlow graph: {exc}") from exc
