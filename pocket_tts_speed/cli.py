import argparse

from pocket_tts import TTSModel
from scipy.io.wavfile import write

from . import set_speed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Speak English text with Pocket TTS.")
    parser.add_argument("text")
    parser.add_argument("--voice", default="alba")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--even",
        action="store_true",
        help="Track word timing in two passes (experimental, one sentence of 5+ words on CPU).",
    )
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args(argv)
    model = TTSModel.load_model(language="english")
    try:
        state = model.get_state_for_audio_prompt(args.voice)
        if args.even:
            from .timing import generate_timed

            audio = generate_timed(model, state, args.text, args.speed)
        else:
            set_speed(model, args.speed)
            audio = model.generate_audio(state, args.text)
    except ValueError as error:
        parser.error(str(error))
    write(args.output, model.sample_rate, audio.numpy())


if __name__ == "__main__":
    main()
