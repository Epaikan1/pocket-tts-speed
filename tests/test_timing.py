from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from pocket_tts import TTSModel
from scipy.io import wavfile

from pocket_tts_speed import set_speed, timing
from pocket_tts_speed.cli import main
from pocket_tts_speed.timing import _crossings, _word_indices, generate_timed


def test_confirmed_crossings() -> None:
    # Ignore an isolated jump and a backward glance. Fill skipped words together.
    assert _crossings([0, 3, 0, 1, 1, 0, 3, 3], 4) == [0, 4, 7, 7, 8]
    assert _crossings([0, 1, 1, 2], 3) == [0, 2, 4, 4]


def test_word_indices_without_offsets() -> None:
    pieces = ["One", " ", "ba", "ke", "ry", "."]

    def decode(ids: list[int]) -> str:
        return "".join(pieces[i] for i in ids)

    tokenizer = Mock()
    tokenizer.encode.return_value = list(range(len(pieces)))
    tokenizer.decode.side_effect = decode
    assert _word_indices(tokenizer, "One bakery.").tolist() == [0, 0, 1, 1, 1, 1]


def test_normal_speed_skips_reference() -> None:
    model = Mock()
    assert generate_timed(model, {}, "Hello.", 1.0) is model.generate_audio.return_value
    model.generate_audio.assert_called_once_with({}, "Hello.")


def test_even_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock(sample_rate=24000)
    monkeypatch.setattr(TTSModel, "load_model", Mock(return_value=model))
    timed = Mock(return_value=torch.tensor([0.0, 0.25]))
    monkeypatch.setattr(timing, "generate_timed", timed)
    text = "The shop closes at six."
    output = tmp_path / "out.wav"
    main([text, "--even", "--voice", "marius", "--speed", "0.75", "-o", str(output)])
    model.get_state_for_audio_prompt.assert_called_once_with("marius")
    timed.assert_called_once_with(model, model.get_state_for_audio_prompt.return_value, text, 0.75)
    model.generate_audio.assert_not_called()
    rate, audio = wavfile.read(output)
    assert rate == 24000 and audio.tolist() == [0.0, 0.25]


@pytest.mark.model
def test_timed_reading() -> None:
    cache = Path(HF_HUB_CACHE)
    if not any(cache.glob("models--kyutai--*/snapshots/*/languages/english/model.safetensors")):
        pytest.skip("English weights are not cached")
    model = TTSModel.load_model(language="english")
    state = model.get_state_for_audio_prompt("alba")
    text = "There is a small bakery near the station that sells warm bread until midnight."

    def speak(rate: float) -> torch.Tensor:
        torch.manual_seed(104)
        return generate_timed(model, state, text, rate)

    with pytest.raises(ValueError, match="speed"):
        speak(2.0)
    with pytest.raises(ValueError, match="five words"):
        generate_timed(model, state, "Hello.", 0.9)
    with pytest.raises(ValueError, match="tokens"):
        generate_timed(model, state, "Hello " * 60, 0.9)

    normal = speak(1.0)
    slow = speak(0.75)
    assert normal.numel() / slow.numel() == pytest.approx(0.75, abs=0.06)
    assert normal.numel() > speak(1.2).numel()
    attention = model.flow_lm.transformer.layers[3].self_attn
    assert not attention._forward_pre_hooks and not attention.rope._forward_hooks
    assert not model.flow_lm.transformer.layers[4]._forward_hooks
    set_speed(model, 1.1)
    with pytest.raises(ValueError, match="Reset"):
        speak(0.9)
    set_speed(model, 1.0)
