from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from pocket_tts import TTSModel

from pocket_tts_speed import set_speed

pytestmark = pytest.mark.model
TEXT = "We walked down the street. The shop was closed."


@pytest.fixture(scope="module")
def english() -> TTSModel:
    cache = Path(HF_HUB_CACHE)
    if not any(cache.glob("models--kyutai--*/snapshots/*/languages/english/model.safetensors")):
        pytest.skip("English weights are not cached")
    model = TTSModel.load_model(language="english")
    model.max_decoder_frames_per_call = 1
    return model


@pytest.fixture
def model(english: TTSModel) -> Iterator[TTSModel]:
    yield english
    set_speed(english, 1.0)


def test_duration_and_reset(model: TTSModel) -> None:
    state = model.get_state_for_audio_prompt("alba")

    def speak() -> torch.Tensor:
        torch.manual_seed(42)
        return model.generate_audio(state, TEXT)

    normal = speak()
    set_speed(model, 0.8)
    slow = speak()
    set_speed(model, 1.2)
    assert slow.numel() > speak().numel()
    set_speed(model, 1.0)
    assert torch.equal(normal, speak())


def test_speed_persists_across_stream_and_chunks(model: TTSModel) -> None:
    state = model.get_state_for_audio_prompt("marius")
    torch.manual_seed(42)
    normal = model.generate_audio(state, TEXT, max_tokens=8)
    set_speed(model, 1.2)
    torch.manual_seed(42)
    chunks = list(model.generate_audio_stream(state, TEXT, max_tokens=8))
    audio = torch.cat(chunks)
    assert not torch.equal(normal, audio)
    torch.manual_seed(42)
    assert torch.equal(audio, model.generate_audio(state, TEXT, max_tokens=8))


def test_cli_writes_audio(model: TTSModel, tmp_path: Path) -> None:
    from scipy.io import wavfile

    from pocket_tts_speed.cli import main

    output = tmp_path / "out.wav"
    main([TEXT, "--voice", "alba", "--speed", "1.2", "-o", str(output)])
    assert output.exists()
    rate, audio = wavfile.read(output)
    assert rate == model.sample_rate and audio.ndim == 1 and audio.any()


@pytest.mark.usefixtures("english")
def test_quantized_model() -> None:
    model = TTSModel.load_model(language="english", quantize=True)
    state = model.get_state_for_audio_prompt("alba")
    lengths = []
    for speed in (0.8, 1.2):
        set_speed(model, speed)
        torch.manual_seed(42)
        lengths.append(model.generate_audio(state, TEXT).numel())
    assert lengths[0] > lengths[1]
