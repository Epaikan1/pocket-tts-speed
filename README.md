# pocket-tts-speed

Set the speaking rate of [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
as it generates audio, without editing the library or retraining.
[Listen to samples](https://epaikan1.github.io/pocket-tts-speed/) or download
the [audio files](docs/audio).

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

## Even speed across voices (experimental)

For slower speech, try `--even` on one English sentence of at least five words
(up to 50 tokens) on CPU.

```sh
pocket-tts-speed "The shop closes at six." --voice alba --speed 0.75 --even -o output.wav
```

In Python, import `generate_timed` from `pocket_tts_speed.timing` and call
`generate_timed(model, state, text, 0.75)`. Reset any active speed with
`set_speed(model, 1.0)` first.

[Layer 3, head 8](https://github.com/kyutai-labs/pocket-tts/issues/347) is an
attention head that tracks the word being read. A first pass at normal speed
records word timings. The second pass compares progress with that reference
and adjusts the speed every frame. This uses Pocket TTS internals and takes
roughly twice the compute. Playback must wait for both passes to finish.

Both tests found less error at 0.75×. At 1.2× the independent check found more
error. Each arrow goes from `set_speed` to `--even`. We measured each voice's
speed from total durations and took its absolute difference from the request.

| Test | Requested | Mean error | Max error |
|---|---:|---:|---:|
| Study, 9 voices × 4 sentences | 0.75× | 0.050 → 0.008 | 0.225 → 0.018 |
| | 0.90× | 0.036 → 0.012 | 0.138 → 0.023 |
| | 1.10× | 0.032 → 0.010 | 0.050 → 0.020 |
| | 1.20× | 0.051 → 0.015 | 0.090 → 0.031 |
| Check, 5 voices × 2 new sentences | 0.75× | 0.069 → 0.018 | 0.167 → 0.034 |
| | 1.20× | 0.019 → 0.029 | 0.035 → 0.067 |

Whisper counted 5 → 8 word errors in 2,340 words in the study. In the check,
both methods had 0 errors in 140 words at each speed. [Data and method](results/#word-timing).

## Measurements with `set_speed`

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
- With `set_speed`, speed depends on the voice, mostly when slowing down. At
  0.75×, `alba` slowed to 0.53× and the other eight voices reached 0.72–0.80×.
- One `alba` reading at 0.75× came out at 0.43× and hit the length limit of Pocket TTS
  just after its last word. The table includes it.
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

## Tests

```bash
pip install pytest ruff
ruff check . && ruff format --check .
python -m pytest
```

Five tests use the real model. They are skipped when its English weights are not
in the Hugging Face cache. The results shown next to a commit come from my own
computer, with these weights, on Linux with Python 3.10, 3.12 and 3.14.

## Credits

The Pocket TTS weights by Kyutai and the derived English axis are licensed under
[CC BY 4.0](NOTICE). Code is [MIT](LICENSE). The approach was discussed in
[Pocket TTS PR #504](https://github.com/kyutai-labs/pocket-tts/pull/504).
