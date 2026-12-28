
import io
import wave
from pathlib import Path

EFFECTS = ("network", "gunship", "chamber", "radio")


def synthesize(text: str, output: str | Path | None = None, *, speed: float = 1.0,
               pause: float = 1.0, effect: str = "network", rules: dict[str, str] | None = None,
               overwrite: bool = False, format: str | None = None) -> bytes:
    """Return WAV or BFSTM bytes, optionally saving the same bytes to output.

    By default the filename selects the format, or WAV is used in memory.
    """

    if not .7 <= speed <= 1.35 or not .45 <= pause <= 2:
        raise ValueError("Speed must be 0.70–1.35 and pause must be 0.45–2.00.")
    if effect not in EFFECTS:
        raise ValueError("Choose an effect from " + ", ".join(EFFECTS))
    if len(text) > 15000:
        raise ValueError("Split scripts longer than 15,000 characters.")
    if format is not None:
        if not isinstance(format, str) or format.lower() not in ("wav", "bfstm"):
            raise ValueError("Choose 'wav' or 'bfstm' as the output format.")
        format = format.lower()
    if output is not None:
        output = Path(output)
        suffix = output.suffix.lower()
        if suffix not in (".wav", ".bfstm"):
            raise ValueError("Choose a .wav or .bfstm output file.")
        if format is not None and suffix != "." + format:
            raise ValueError("Output format must match the file extension.")
        format = suffix[1:]
        if not overwrite and output.exists():
            raise FileExistsError(f"{output} already exists.")

    import numpy as np
    from .english import words
    from .model import chunks, features
    from .sound import voice

    parts = []
    gap = np.zeros(max(0, int(.22 * 22050 * (pause - 1) + .5)), "f")
    for part in chunks(list(words(text, rules))):
        if parts and gap.size:
            parts.append(gap)
        parts.append(voice(features(part, speed, pause)))
        if sum(map(len, parts)) > 900 * 22050:
            raise ValueError("Split scripts longer than 15 minutes.")
    x = np.concatenate(parts)
    if effect != "network":
        from .effects import apply
        x = apply(x, effect)
    if not np.isfinite(x).all():
        raise ValueError("Invalid audio samples. Shorten the text and try again.")
    pcm = np.floor(x.clip(-1, 1) * 32767 + .5).astype("<i2")
    if format == "bfstm":
        from .bfstm import encode_bfstm
        data = encode_bfstm(pcm)
    else:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 22050, 0, "NONE", ""))
            wav.writeframes(pcm.tobytes())
        data = buf.getvalue()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb" if overwrite else "xb") as f:
            f.write(data)
    return data
