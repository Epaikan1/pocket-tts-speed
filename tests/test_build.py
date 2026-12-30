import pytest
import torch

from pocket_tts_speed.build_axis import calibration_span


def test_keeps_only_increasing_span() -> None:
    speeds = torch.tensor([0.85, 0.8, 1.05, 1.2, 1.1])
    assert speeds[calibration_span(speeds)].equal(speeds[1:4])


@pytest.mark.parametrize("values", [[0.8, 0.95, 0.94, 1.1], [1.01, 1.1], [0.8, 0.8]])
def test_rejects_bad_calibration(values: list[float]) -> None:
    with pytest.raises(ValueError, match="calibration"):
        calibration_span(torch.tensor(values))
