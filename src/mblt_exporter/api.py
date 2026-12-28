"""Export an image classifier from Python or the command line."""

from os import PathLike
from pathlib import Path

from . import providers
from ._targets import DEFAULT_TARGET_DEVICE, resolve_target


def export_mblt(
    model, output_path=None, *, input_shape=None, target_device: str = DEFAULT_TARGET_DEVICE
) -> Path:
    """Export the largest subgraph supported by the target device and return the .mblt path.

    Pass a framework object or model path. Supply input_shape in the source
    layout, including batch, when the image dimensions are unknown. Choose a
    target_device from SUPPORTED_TARGET_DEVICES (default: aries-rb). The saved
    region can have different input and output ports from the source. If no
    supported region exists, the existing destination is preserved.
    """
    device = resolve_target(target_device)
    if isinstance(model, (str, PathLike)):
        model = Path(model)
        default_path = model.with_suffix(".mblt") if model.name else Path("model.mblt")
    else:
        default_path = Path(type(model).__name__ + ".mblt")
    destination = Path(output_path) if output_path is not None else default_path
    if destination.suffix.lower() != ".mblt" or (
        isinstance(model, Path) and destination.resolve() == model.resolve()
    ):
        raise ValueError("Choose a distinct output path ending in .mblt")

    provider = providers.load_provider(model)
    try:
        model_dict = provider.parse(model, input_shape=input_shape)
    except ValueError as exc:
        # Native readers may attach the node location by wrapping a builder error.
        if isinstance(exc.__cause__, NotImplementedError):
            raise NotImplementedError(str(exc)) from exc
        raise
    model_dict.save(destination, target_device=device.value)
    return destination


# Keep existing callers on the same implementation and signature.
convert = export_mblt
