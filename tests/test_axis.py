import re
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from pocket_tts_speed.axis import Axis


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flow_lm = nn.Module()
        self.flow_lm.transformer = nn.Sequential(nn.LayerNorm(2), nn.Linear(2, 2))
        self.voice_encoder = nn.Linear(2, 2)


@pytest.fixture
def axis() -> Axis:
    return Axis(0, torch.tensor([1.0, 0.0]), torch.tensor([-3.0, 5.0]), torch.tensor([0.5, 2.0]))


def test_interpolates_in_log_speed(axis: Axis) -> None:
    assert axis.coordinate(0.5) == pytest.approx(-3.0)
    assert axis.coordinate(2.0) == pytest.approx(5.0)
    assert axis.coordinate(1.0) == pytest.approx(1.0)


@pytest.mark.parametrize("speed", [0.49, 2.1, float("nan")])
def test_rejects_extrapolation(axis: Axis, speed: float) -> None:
    with pytest.raises(ValueError, match=r"speed.*0\.5.*2\.0"):
        axis.coordinate(speed)


def test_printed_range_is_accepted() -> None:
    axis = Axis(0, torch.zeros(2), torch.tensor([-1.0, 1.0]), torch.tensor([0.7435898, 1.2767295]))
    with pytest.raises(ValueError, match="speed") as error:
        axis.coordinate(3.0)
    low, high = re.findall(r"\d\.\d+", str(error.value))[:2]
    assert (low, high) == ("0.744", "1.276")
    assert axis.coordinate(float(low)) < axis.coordinate(float(high))


def test_recognizes_the_backbone(axis: Axis, tmp_path: Path) -> None:
    path = tmp_path / "test.safetensors"
    model = Model()
    axis.save(path, model)
    with torch.no_grad():
        model.voice_encoder.bias.add_(1)
    loaded = Axis.load(path, model)
    assert torch.equal(loaded.direction, axis.direction)
    assert loaded.coordinate(0.5) == pytest.approx(-3.0)
    with torch.no_grad():
        model.flow_lm.transformer[0].bias[-1].add_(1)
    with pytest.raises(ValueError, match="weights"):
        Axis.load(path, model)


def test_refuses_a_model_without_layer_norms(axis: Axis, tmp_path: Path) -> None:
    model = Model()
    model.flow_lm.transformer = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="weights"):
        axis.save(tmp_path / "test.safetensors", model)


def test_missing_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "unsigned.safetensors"
    save_file({"layer": torch.tensor(4)}, path)
    with pytest.raises(ValueError, match="weights"):
        Axis.load(path, nn.Linear(2, 2))
