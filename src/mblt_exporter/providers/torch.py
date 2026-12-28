"""Capture the evaluation forward as a single-input FX graph of functional ATen operations."""

import inspect
import re
import sys
from os import PathLike
from pathlib import Path

import torch
from torch import fx
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorMode,
)
from torch.fx.experimental.proxy_tensor import make_fx

from ._common import resolve_image_shape
from ._torch_graph import to_model_dict


def _registered_weights(models, builder):
    try:
        return models.get_model_weights(builder)
    except ValueError:
        # A registered builder may have no weights enum.
        return ()


def _checkpoint_architecture(models, path):
    names = models.list_models(module=models)
    stem = re.sub(r"-[0-9a-fA-F]{8,64}$", "", path.stem).lower()
    if stem in names:
        return stem

    # Cache filenames are published alongside the weights, and can differ
    # from the builder name even after the hash is removed.
    matches = [
        name
        for name in names
        if any(Path(w.url).name == path.name for w in _registered_weights(models, name))
    ]
    if len(matches) != 1:
        raise NotImplementedError(f"Cannot restore {path.name}. Specify arch or pass the loaded nn.Module.")
    return matches[0]


def load_checkpoint(path):
    """Restore a torchvision state dict, including weights cache filenames."""
    from torchvision import models

    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise NotImplementedError("Expected a state_dict or a checkpoint containing arch and state_dict")
    arch = data["arch"] if "arch" in data else _checkpoint_architecture(models, path)
    if not isinstance(arch, str):
        raise NotImplementedError("Expected a torchvision model name in the checkpoint's arch field")
    try:
        model = models.get_model(arch, weights=None)
        model.load_state_dict(data.get("state_dict", data))
    except (ValueError, RuntimeError) as exc:
        raise NotImplementedError(
            f"Cannot restore {arch!r} from {path}. Pass the loaded nn.Module instead."
        ) from exc
    if hasattr(model, "transform_input"):
        raise NotImplementedError(
            "A state_dict does not specify transform_input. Pass the loaded nn.Module "
            "to preserve the original preprocessing."
        )
    return model


def _torchvision_input_shape(model):
    """Use the registered preprocessing only if every matching builder agrees."""
    models = sys.modules.get("torchvision.models")
    if models is None:
        return None
    cls = type(model)
    shapes = set()
    for name in models.list_models(module=models):
        factory = models.get_model_builder(name)
        if factory.__module__ != cls.__module__ or inspect.signature(factory).return_annotation is not cls:
            continue
        weights = getattr(_registered_weights(models, factory), "DEFAULT", None)
        preset = weights.transforms() if weights is not None else None
        crop = getattr(preset, "crop_size", None)
        mean = getattr(preset, "mean", None)
        if not mean or not crop or len(crop) > 2:
            return None
        shapes.add((None, len(mean), crop[0], crop[-1]))
    return shapes.pop() if len(shapes) == 1 else None


def _bind_state(traced, state, input_name):
    """Keep the image as the only argument and restore real weights as FX attributes."""
    graph = traced.graph
    image, *weights = (node for node in graph.nodes if node.op == "placeholder")
    image.target = input_name
    attributes = {n.target: getattr(traced, n.target) for n in graph.nodes if n.op == "get_attr"}
    for node, (name, value) in zip(weights, state.items(), strict=True):
        if not node.users:
            graph.erase_node(node)
            continue
        node.op = "get_attr"
        node.target = f"state.{name}"
        attributes[node.target] = value
    return fx.GraphModule(attributes, graph).eval()


def _module_state(model):
    # Visit each module once, including every distinct parameter/buffer slot.
    # Replacing a shared module through two paths would restore a fake tensor.
    parameters, buffers = {}, {}
    for prefix, layer in model.named_modules():
        parameters.update(layer.named_parameters(prefix, recurse=False, remove_duplicate=False))
        buffers.update(layer.named_buffers(prefix, recurse=False, remove_duplicate=False))
    return parameters | buffers


@torch.no_grad()
def capture(model, input_shape) -> fx.GraphModule:
    """Trace with fake tensors. Functionalization makes writes to intermediate views explicit."""
    modes = [(layer, layer.training) for layer in model.modules()]
    try:
        model.eval()
        state = _module_state(model)
        first = next(iter(state.values()), None)
        image = torch.empty(
            input_shape, dtype=torch.float32, device=first.device if first is not None else None
        )
        name = next(iter(inspect.signature(model.forward).parameters), "input")

        def forward(x, *weights):
            replacements = dict(zip(state, weights, strict=True))
            return torch.func.functional_call(model, replacements, (x,), tie_weights=False)

        def trace(function):
            mode = FakeTensorMode(
                static_shapes=True, allow_fallback_kernels=False, allow_non_fake_inputs=True
            )
            with mode:
                args = [mode.from_tensor(x, static_shapes=True) for x in (image, *state.values())]
                return make_fx(function, tracing_mode="fake", _allow_non_fake_inputs=True)(*args)

        # Capture Python branches before functionalization wraps the tensors.
        # A wrapper can hide data-dependent reads such as Tensor.numpy().
        traced = trace(forward)
        if any(_writes(node) for node in traced.graph.nodes):
            traced = trace(torch.func.functionalize(traced))
    except (DataDependentOutputException, DynamicOutputShapeException) as exc:
        raise NotImplementedError(f"Torch FX tracing would freeze an input value or shape: {exc}") from exc
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError) as exc:
        if ".numpy()" in str(exc):
            raise NotImplementedError("Torch FX tracing would freeze an input value through NumPy") from exc
        raise RuntimeError(f"Torch FX capture failed for input_shape={input_shape}: {exc}") from exc
    finally:
        for layer, training in modes:
            layer.training = training

    for node in traced.graph.nodes:
        if _writes(node):
            raise NotImplementedError(f"FX node {node.name} writes to an input or model state")
    _normalize_slices(traced.graph)
    traced.graph.eliminate_dead_code()
    return _bind_state(traced, state, name)


def _normalize_slices(graph):
    """Canonicalize select(i).unsqueeze(dim) on the same axis to a unit slice."""
    for node in graph.nodes:
        if node.target != torch.ops.aten.unsqueeze.default:
            continue
        select, axis = node.args
        if select.target != torch.ops.aten.select.int:
            continue
        source, dim, index = select.args
        shape = source.meta["val"].shape
        if axis % len(shape) == dim % len(shape):
            index %= shape[dim]
            node.target = torch.ops.aten.slice.Tensor
            node.args = (source, dim, index, index + 1)


def _writes(node):
    return isinstance(node.target, torch._ops.OpOverload) and node.target._schema.is_mutable


def parse(source, *, input_shape=None):
    """Lower an nn.Module or restored Torchvision checkpoint directly to MBLT."""
    model = load_checkpoint(Path(source)) if isinstance(source, (str, PathLike)) else source
    declared = _torchvision_input_shape(model) if input_shape is None else None
    shape = resolve_image_shape(declared, input_shape)
    return to_model_dict(capture(model, shape))
