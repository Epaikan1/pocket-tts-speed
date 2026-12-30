"""Speaking rate control for Pocket TTS using the method of Verdini et al. (arXiv 2609.33810)."""

from pathlib import Path
from weakref import WeakKeyDictionary

import torch
from pocket_tts import TTSModel
from torch import nn
from torch.utils.hooks import RemovableHandle

from .axis import Axis

_ENGLISH = Path(__file__).with_name("english.rate.safetensors")
_hooks: WeakKeyDictionary[TTSModel, tuple[RemovableHandle, ...]] = WeakKeyDictionary()


def _clamp(output: torch.Tensor, direction: torch.Tensor, target: float) -> torch.Tensor:
    direction = direction.to(output)
    offset = target - output @ direction
    return output + offset[..., None] * direction


def _remove(model: TTSModel) -> None:
    for hook in _hooks.pop(model, ()):
        hook.remove()


def set_speed(model: TTSModel, speed: float, *, axis_path: str | Path = _ENGLISH) -> None:
    """Set the approximate rate for subsequent calls on this model. Use 1.0 to remove control."""
    if speed == 1.0:
        _remove(model)
        return

    axis = Axis.load(Path(axis_path), model)
    target = axis.coordinate(speed)
    flow = model.flow_lm
    layer = flow.transformer.layers[axis.layer]

    generating = False

    def identify_frame(
        module: nn.Module, args: tuple[object, ...], kwargs: dict[str, torch.Tensor]
    ) -> None:
        nonlocal generating
        # A single text token also produces a length-one layer output.
        generating = kwargs["sequence"].size(1) == 1 and kwargs["text_embeddings"].size(1) == 0

    def steer(module: nn.Module, args: tuple[object, ...], output: torch.Tensor) -> torch.Tensor:
        nonlocal generating
        if not generating:
            return output
        generating = False
        return _clamp(output, axis.direction, target)

    _remove(model)
    _hooks[model] = (
        flow.register_forward_pre_hook(identify_frame, with_kwargs=True),
        layer.register_forward_hook(steer),
    )
