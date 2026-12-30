# Measurement files

Run `python results/table.py` from the repository root to print the `set_speed` table.
It uses only the Python standard library and the two final measurement files.

* `verif_a.json` and `verif_b.json` contain 180 readings from the English axis in
  [PR #504](https://github.com/kyutai-labs/pocket-tts/pull/504). Each of the nine voices
  read all four lines in `sentences.tsv` at each of the five speeds. The seed was reset
  for every reading. One of them, `alba` with the last
  sentence at 0.75, reached its length limit without an end marker. The table includes it.
* The original keys are `voix` (voice), `phrase` (zero-based sentence number), `vitesse`
  (requested speed), `echantillons` (full sample count at 24 kHz), `erreurs` (word errors),
  `mots` (reference words) and `lu` (transcript). Audio was resampled to 16 kHz for
  Whisper `small.en` on CPU (int8, beam size 5). Both texts went through
  `EnglishTextNormalizer` before scoring with jiwer.
* Each speed is the sum of sample counts at 1.0 divided by the sum at that speed,
  overall or within one voice. The original script printed three decimal places.
  For example, the lowest ratio at 0.75 was 0.52459, printed as 0.525 and then 0.53.
  WER is total errors divided by 585 reference words per setting.
* `int8.json` contains 24 readings with `quantize=True`: the first two sentences, four of
  the nine voices, three speeds, and the same seeds and scoring as above.
* `fit.tsv` and `calibration.tsv` are the original axis inputs. Each line pairs one
  built-in voice with a prepared sentence. The builder resets the seed to 17.
* `vitesses.json` is an earlier duration run on the first two sentences (90 readings).
  It used an earlier axis and is kept separate from the table.
* `qualite_c4_fixer.json` contains the separate prototype comparison with FFmpeg.
  The voices were alba, marius, charles and stuart_bell, each with seed 11, sentences
  2 and 3 from `sentences.tsv` and the two sentences below. Here `erreurs` is WER in
  percent and `voix` is mean speaker similarity to the other normal-speed sentences
  by the same voice, using WavLM Base Plus SV.

> The doctor told him to walk every morning and to stop drinking coffee after lunch.

> When the storm was over, the children ran outside to look for broken branches.

## Word timing

* [even-study.tsv](even-study.tsv) compares nine voices on the four sentences in
  [sentences.tsv](sentences.tsv), seeds 101–104. We fixed the correction rule on
  the 12 axis voices before testing. The baseline comes from `verif_a.json` and
  `verif_b.json`. The study ran generation and decoding in sequence and reused
  one normal reading for all four speeds.
* [even-check.tsv](even-check.tsv) repeats the comparison with five of those
  voices, two new sentences and the public `generate_audio` API. Each corrected
  reading used a fresh normal pass for timing.

| Seed | Check sentence |
|---:|---|
| 901 | The old bridge was closed for repairs, and everyone had to walk around the lake. |
| 902 | When the lights came back on, nobody could remember who had been speaking. |

Each row pairs readings of the same sentence with the same seed. Sample counts
cover the returned audio at 24 kHz. `normal` means 1×, `table` means `set_speed`
and `even` counts only the corrected pass. Word errors use the same Whisper
scoring as above.

For each voice and requested speed, sum each sample column over the sentences.
Divide the normal total by each method's total. Take the absolute difference
from the requested speed, then the mean and maximum across voices. Sum word
counts and errors separately for each speed.

## Sample equality check

`equivalence.tsv` records a separate check on Python 3.12.16 and PyTorch 2.16.0 CPU.
For the first two sentences, reset `torch.manual_seed` to the listed seed before each
`generate_audio` call. Use one compute thread and `model.max_decoder_frames_per_call = 1`
so decoder batches do not depend on thread timing. Each output on Pocket TTS
`cf3c180` with `set_speed` matched `81fe164` with `model.speed` under `torch.equal`.
At 1.0, all six matched unmodified `cf3c180` as well. The digest covers the raw
little-endian float32 samples, before WAV encoding.
