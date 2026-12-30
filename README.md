# pocket-tts-speed

Set the speaking rate of [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
as it generates audio, without editing the library or retraining.
[Listen to samples](https://epaikan1.github.io/pocket-tts-speed/).

## Use

Python 3.10 or later. Pocket TTS downloads the weights and built-in voice on first use.

```sh
pip install git+https://github.com/Epaikan1/pocket-tts-speed
pocket-tts-speed "The shop closes at six." --voice alba --speed 1.2 -o output.wav
```

```python
from pocket_tts import TTSModel
from pocket_tts_speed import set_speed

model = TTSModel.load_model(language="english")
set_speed(model, 1.2)
audio = model.generate_audio(model.get_state_for_audio_prompt("alba"), "The shop closes at six.")
```

The setting persists across calls, streamed audio (`generate_audio_stream`) and text
chunks. Call `set_speed(model, 1.0)` to remove both hooks. The bundled axis covers
the public English weights only, from 0.744× to 1.276×. A missing or mismatched
weights fingerprint or a speed outside the calibrated range raises `ValueError`.

## Measurements

Nine built-in voices read four sentences each, all held out from fitting and calibration.
Obtained speed is total duration at 1.0 divided by total duration at the requested speed.
Whisper `small.en` provided the transcripts for word error rate (WER).

| Requested | Obtained | Range across voices | WER |
|---:|---:|---:|---:|
| 0.75× | 0.74× | 0.53–0.80× | 0.00% |
| 0.90× | 0.88× | 0.76–0.93× | 0.00% |
| 1.00× | 1.00× | | 0.34% |
| 1.10× | 1.08× | 1.05–1.15× | 0.34% |
| 1.20× | 1.16× | 1.11–1.25× | 0.51% |

Every word error was “Sundays” transcribed as “Sunday”, including at 1.0×.
[Inputs and measurements](results/) are included. Run `python results/table.py`
to reproduce the table.

On 16 prototype utterances, FFmpeg `atempo` gave comparable quality at matched
overall speeds. Both had 0% WER. Speaker similarity was 0.960 for FFmpeg versus
0.965 here at 0.81×, and 0.956 versus 0.952 at 1.28×. The advantage here is
frame-by-frame control during streaming, with no audio post-processing.

With `quantize=True`, four of these voices reading two of the sentences gave 0.76×
for 0.75× and 1.17× for 1.2×, with as many word errors as in float32.

## Limits

- The bundled axis is for the `english` model. Every other model needs its own.
- The speed is approximate and depends on the voice, mostly when slowing down. At
  0.75×, `alba` slowed to 0.53× and the other eight voices reached 0.72–0.80×.
- One `alba` reading at 0.75× came out at 0.43× and hit the length limit of Pocket TTS
  just after its last word. It is included in the table. A slower one would be cut.
- No listening tests have been run.

## How it works

[Verdini et al., *Controlling Speaking Rate in Autoregressive TTS via Activation
Steering*](https://arxiv.org/abs/2609.33810) set a single coordinate of one
transformer layer for each generated frame. Their method also works with the
continuous latents in Pocket TTS. We replay the model's own latents at 0.65×,
1× and 1.6×. The difference between the fast and slow mean activations gives
the direction. Calibration maps requested rates to coordinates in log-speed space.

A PyTorch pre-hook checks for one latent and no text or voice conditioning.
A second hook sets the coordinate at layer 4 (the fifth of six). This leaves
one-token prompts and previous chunks supplied as context untouched.

Dropping or repeating voice-state frames changed speed by at most 5%. Layers
0, 1, 2 and 5 gave inconsistent results. Adding a constant offset at layers 3
and 4 left 7 of 8 utterances without an end marker at a setting where fixing
the coordinate worked for all eight.

## Build another axis

Prepare two headerless UTF-8 files with one built-in voice name, a tab and a
sentence per line. Use several voices and different sentences for calibration.
See [fit.tsv](results/fit.tsv) and [calibration.tsv](results/calibration.tsv).
Choose the layer and validate the resulting rates for each model.

```sh
python -m pocket_tts_speed.build_axis fit.tsv calibration.tsv rate.safetensors \
    --language english --layer 4
```

Replace `english` with the target model name. Load that model and call
`set_speed(model, 1.2, axis_path="rate.safetensors")` with a rate inside its range.
The builder uses internal Pocket TTS methods for latent generation and replay.

## Credits

The Pocket TTS weights by Kyutai and the derived English axis are licensed under
[CC BY 4.0](NOTICE). Code is [MIT](LICENSE). The approach was discussed in
[Pocket TTS PR #504](https://github.com/kyutai-labs/pocket-tts/pull/504).
