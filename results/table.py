"""Reproduce the published table from the 180 saved readings."""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path


def ratio(normal: int, samples: int) -> Decimal:
    # The original measurement script reported three decimals before publication.
    measured = Decimal(f"{normal / samples:.3f}")
    return measured.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main() -> None:
    folder = Path(__file__).parent
    rows = []
    for name in ("verif_a.json", "verif_b.json"):
        rows.extend(json.loads((folder / name).read_text(encoding="utf-8")))
    voices = {r["voix"] for r in rows}

    def samples(speed: float, voice: str | None = None) -> int:
        return sum(
            r["echantillons"]
            for r in rows
            if r["vitesse"] == speed and (voice is None or r["voix"] == voice)
        )

    print("| Requested | Obtained | Range across voices | WER |")
    print("|---:|---:|---:|---:|")
    for speed in sorted({r["vitesse"] for r in rows}):
        selected = [r for r in rows if r["vitesse"] == speed]
        wer = sum(r["erreurs"] for r in selected) / sum(r["mots"] for r in selected)
        overall = ratio(samples(1.0), samples(speed))
        by_voice = [ratio(samples(1.0, v), samples(speed, v)) for v in voices]
        span = "" if speed == 1.0 else f"{min(by_voice)}–{max(by_voice)}× "
        print(f"| {speed:.2f}× | {overall}× | {span}| {wer:.2%} |")


if __name__ == "__main__":
    main()
