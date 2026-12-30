from pathlib import Path
from typing import cast

import pytest
import torch
from pocket_tts import TTSModel
from torch import nn

from pocket_tts_speed import set_speed
from pocket_tts_speed.axis import Axis


class Flow(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([nn.Identity()])
        self.transformer.norm = nn.LayerNorm(2)

    def forward(self, sequence: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        layers = cast(nn.ModuleList, self.transformer.layers)
        return layers[0](torch.cat([text_embeddings, sequence], dim=1))


def test_only_new_frames_and_full_reset(tmp_path: Path) -> None:
    wrapper = nn.Module()
    wrapper.flow_lm = Flow()
    model = cast(TTSModel, wrapper)
    flow = model.flow_lm
    path = tmp_path / "axis.safetensors"
    Axis(0, torch.tensor([1.0, 0.0]), torch.tensor([3.0, 5.0]), torch.tensor([0.5, 2.0])).save(
        path, model
    )
    frame = torch.tensor([[[7.0, 8.0]]])
    empty = frame[:, :0]
    set_speed(model, 0.5, axis_path=path)
    assert flow(sequence=frame, text_embeddings=empty).tolist() == [[[3.0, 8.0]]]
    assert torch.equal(flow(sequence=empty, text_embeddings=frame), frame)
    prefix = torch.cat([frame, frame], dim=1)
    assert torch.equal(flow(sequence=frame, text_embeddings=frame), prefix)
    assert torch.equal(flow(sequence=prefix, text_embeddings=empty), prefix)
    set_speed(model, 2.0, axis_path=path)
    with pytest.raises(ValueError, match="speed"):
        set_speed(model, 2.1, axis_path=path)
    assert flow(sequence=frame, text_embeddings=empty).tolist() == [[[5.0, 8.0]]]
    set_speed(model, 1.0)
    assert torch.equal(flow(sequence=frame, text_embeddings=empty), frame)
    assert not flow._forward_pre_hooks and not flow.transformer.layers[0]._forward_hooks


def test_wrong_model_rejected_before_installing_hooks() -> None:
    model = nn.Module()
    model.flow_lm = Flow()
    with pytest.raises(ValueError, match="weights"):
        set_speed(cast(TTSModel, model), 1.2)
    assert not model.flow_lm._forward_pre_hooks
