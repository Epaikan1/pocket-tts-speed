"""Fit and calibrate a rate axis using built-in voices and two sets of sentences."""

import copy
import queue
import threading
from collections.abc import Iterator
from pathlib import Path

import torch
import typer
from pocket_tts import TTSModel
from pocket_tts.modules.stateful_module import ModelState
from torch.nn.functional import interpolate

from . import _clamp
from .axis import Axis


def prompts(model: TTSModel, path: Path) -> Iterator[tuple[ModelState, int]]:
    for line in path.read_text(encoding="utf-8").splitlines():
        voice, text = line.split("\t", 1)
        state = model.get_state_for_audio_prompt(voice)
        tokens = model.flow_lm.conditioner.prepare(text)
        limit = model._estimate_max_gen_len(tokens.shape[1])
        model._expand_kv_cache(state, model._flow_lm_current_end(state) + tokens.shape[1] + limit)
        model._run_flow_lm_and_increment_step(state, text_tokens=tokens)
        yield state, limit


def calibration_span(speeds: torch.Tensor) -> slice:
    # Beyond the measured extrema, a stronger intervention can reverse the effect.
    span = slice(int(speeds.argmin()), int(speeds.argmax()) + 1)
    rates = speeds[span]
    if len(rates) < 2 or not (rates.diff() > 0).all() or not rates[0] < 1 < rates[-1]:
        raise ValueError(f"Invalid calibration {rates.tolist()}. Try more data or another layer.")
    return span


@torch.no_grad()
def build(
    fit: Path, calibration: Path, output: Path, language: str = "english", layer: int = 4
) -> None:
    model = TTSModel.load_model(language=language)
    block = model.flow_lm.transformer.layers[layer]

    def generate(state: ModelState, limit: int) -> torch.Tensor:
        torch.manual_seed(17)
        # The queue is also available on 4.0.1, which has no latents_out argument.
        latents: queue.Queue[torch.Tensor | None] = queue.Queue()
        model._autoregressive_generation(copy.deepcopy(state), limit, 0, latents, threading.Event())
        frames = list(iter(latents.get, None))
        if len(frames) == limit:
            raise ValueError("Generation did not stop. Reduce the coordinate range.")
        return torch.cat(frames, dim=1)

    outputs: list[list[torch.Tensor]] = [[], [], []]
    for state, limit in prompts(model, fit):
        x = generate(state, limit)
        for group, speed in zip(outputs, (0.65, 1.0, 1.6), strict=True):
            n = round(x.shape[1] / speed)
            y = interpolate(x.mT, n, mode="linear", align_corners=True).mT
            inputs = torch.cat([torch.full_like(y[:, :1], torch.nan), y[:, :-1]], dim=1)
            model._expand_kv_cache(state, model._flow_lm_current_end(state) + n)
            with block.register_forward_hook(lambda m, args, out, g=group: g.append(out[0])):
                model._run_flow_lm_and_increment_step(
                    copy.deepcopy(state), backbone_input_latents=inputs
                )
    slow, normal, fast = (torch.cat(group).mean(0) for group in outputs)
    delta = (fast - slow).norm() / 2
    direction = (fast - slow) / (2 * delta)
    coordinates = normal @ direction + delta * torch.tensor([-5, -4.5, -4, -3, -1.5, 0, 2, 4, 5])

    baseline = 0
    lengths = torch.zeros_like(coordinates)
    for state, limit in prompts(model, calibration):
        baseline += generate(state, limit).shape[1]
        for i, coordinate in enumerate(coordinates):
            with block.register_forward_hook(
                lambda m, args, out, c=float(coordinate): _clamp(out, direction, c)
            ):
                lengths[i] += generate(state, limit).shape[1]
    speeds = baseline / lengths
    span = calibration_span(speeds)
    Axis(layer, direction, coordinates[span], speeds[span]).save(output, model)


if __name__ == "__main__":
    typer.run(build)
