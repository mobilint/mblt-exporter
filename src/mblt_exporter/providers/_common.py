"""Shared input and native operator settings for the vision providers."""

from operator import index


def resolve_image_shape(declared, requested):
    """Bind an image input without guessing channels or spatial dimensions."""
    if declared is None:
        declared = (None,) * 4
    if len(declared) != 4:
        raise ValueError(f"Expected a rank-4 image input, got {declared}")
    if requested is None:
        batch, *image = declared
        if None in image:
            raise ValueError(f"Specify input_shape including the batch dimension for input {declared}")
        requested = (1 if batch is None else batch, *image)
    try:
        shape = tuple(index(d) for d in requested)
    except TypeError as exc:
        raise ValueError(f"Expected four integer dimensions for input_shape, got {requested!r}") from exc
    if len(shape) != 4 or min(shape) < 1 or any(d is not None and d != v for d, v in zip(declared, shape)):
        raise ValueError(f"input_shape {shape} is incompatible with {declared}")
    return shape


def input_shape_resolver(requested):
    """Bind a TF or TFLite input once the reader knows its name and dimensions."""

    def bind(name, declared):
        return {name: resolve_image_shape(declared, requested)}

    return bind


# The main frontend accepts a separate registry of optional math operations.
# This distribution only enables the operators in the bundled native build.
EXTRA_MATH_OPS = ()


def unsupported_detail():
    return " (outside the supported vision operator set)"
