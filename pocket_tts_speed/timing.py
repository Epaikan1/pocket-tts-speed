"""Optional two-pass rate control for one short English sentence on CPU."""

from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise
from typing import Final

import torch
from pocket_tts import TTSModel
from pocket_tts.default_parameters import MAX_TOKEN_PER_CHUNK
from pocket_tts.models.text_chunking import prepare_text_prompt
from pocket_tts.modules.stateful_module import ModelState
from pocket_tts.modules.text_conditioner import Tokenizer
from torch import nn

from . import _ENGLISH, _clamp, _hooks
from .axis import Axis

# We chose these settings on the 12 voices used to build the axis, before testing.
_GAIN: Final = 0.5
_MIN_COORDINATE: Final = -2.55
_MAX_COORDINATE: Final = 2.15
_MAX_ERROR_FRAMES: Final = 4

# The English model generates 12.5 frames per second at 24 kHz. See issue #347 for the head.
_SAMPLES_PER_FRAME: Final = 1920
_TRACKING_LAYER: Final = 3
_TRACKING_HEAD: Final = 8


def _word_indices(tokenizer: Tokenizer, text: str) -> torch.Tensor:
    """Map each token to the word containing its last character."""
    ids = tokenizer.encode(text)
    if len(ids) > MAX_TOKEN_PER_CHUNK:
        raise ValueError(f"Expected one sentence of at most {MAX_TOKEN_PER_CHUNK} tokens.")

    # tokenizers 1.0 dropped character offsets. Both versions can decode short prefixes.
    indices: list[int] = []
    for end in range(1, len(ids) + 1):
        prefix = tokenizer.decode(ids[:end])
        indices.append(max(0, len(prefix.split()) - 1))
    return torch.tensor(indices)


def _crossings(words: list[int], count: int) -> list[int]:
    """Record the first frame where two observations in a row confirm each word."""
    times = [0]
    for frame, (previous, current) in enumerate(pairwise(words), start=1):
        while len(times) <= min(previous, current):
            times.append(frame)
    # Use the end of the reading for any unheard words and the final boundary.
    return times + [len(words)] * (count + 1 - len(times))


@contextmanager
def _track_words(model: TTSModel, indices: torch.Tensor) -> Iterator[list[int]]:
    """Collect the word with the most attention at each generated frame."""
    attention = model.flow_lm.transformer.layers[_TRACKING_LAYER].self_attn
    active = False
    text_keys: torch.Tensor | None = None
    words: list[int] = []

    def enter(module: nn.Module, args: tuple[object, ...]) -> None:
        nonlocal active
        # All layers share the rotary embedding module. Watch only this layer's call.
        active = True

    def observe(
        module: nn.Module, args: tuple[object, ...], output: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        nonlocal active, text_keys
        if not active:
            return
        active = False
        queries, keys = output
        if text_keys is None:
            if keys.size(1) != indices.numel():
                raise ValueError("Expected a single text prefix.")
            text_keys = keys[0, :, _TRACKING_HEAD]
            return

        query = queries[0, 0, _TRACKING_HEAD]
        scores = text_keys @ query / query.numel() ** 0.5
        weights = torch.bincount(indices, weights=scores.softmax(0))
        words.append(int(weights.argmax()))

    with attention.register_forward_pre_hook(enter), attention.rope.register_forward_hook(observe):
        yield words


def generate_timed(model: TTSModel, state: ModelState, text: str, speed: float) -> torch.Tensor:
    """Read one English sentence on CPU, using a normal reading as a timing reference."""
    if model in _hooks:
        raise ValueError("Reset set_speed(model, 1.0) before using generate_timed.")
    if speed == 1.0:
        return model.generate_audio(state, text)

    axis = Axis.load(_ENGLISH, model)
    base = axis.coordinate(speed)
    text, _ = prepare_text_prompt(
        text,
        model.pad_with_spaces_for_short_inputs,
        model.remove_semicolons,
        model.append_terminal_punctuation,
        model.capitalize_first_letter,
        model.replace_characters,
    )
    count = len(text.split())
    if model.device.type != "cpu" or count < 5:
        raise ValueError("Expected one English sentence of at least five words on CPU.")
    indices = _word_indices(model.flow_lm.conditioner.tokenizer, text)

    # Restore the random state so both readings start with the same noise.
    with torch.random.fork_rng(devices=[]), _track_words(model, indices) as normal:
        audio = model.generate_audio(state, text)
    # The final stop decision produces no audio.
    if audio.numel() != (len(normal) - 1) * _SAMPLES_PER_FRAME:
        raise ValueError("Reference did not end normally.")
    reference = _crossings(normal[:-1], count)

    position = 0
    lag = 0.0

    def steer(module: nn.Module, args: tuple[object, ...], output: torch.Tensor) -> torch.Tensor:
        nonlocal position, lag
        if not words:  # The text prefix stays unchanged.
            return output
        target = base
        if len(words) >= 2:
            # Compare in normal-speed frames. A positive lag calls for faster speech.
            frame = (len(words) - 1) * speed
            word = min(words[-2:])
            if word > position:
                position = word
                lag = frame - reference[position]
            # Keep the last lag unless the next word is already further overdue.
            error = max(lag, frame - reference[position + 1])
            error = max(-_MAX_ERROR_FRAMES, min(_MAX_ERROR_FRAMES, error))
            target = max(_MIN_COORDINATE, min(_MAX_COORDINATE, base + _GAIN * error))
        return _clamp(output, axis.direction, target)

    layer = model.flow_lm.transformer.layers[axis.layer]
    with _track_words(model, indices) as words, layer.register_forward_hook(steer):
        return model.generate_audio(state, text)
