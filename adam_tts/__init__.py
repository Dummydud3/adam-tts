
import io
import wave
from functools import cache
from pathlib import Path

EFFECTS = ("network", "gunship", "chamber", "radio")


def synthesize(text: str, output: str | Path | None = None, *, speed: float = 1.0,
               pause: float = 1.0, effect: str = "network", rules: dict[str, str] | None = None,
               overwrite: bool = False, format: str | None = None) -> bytes:
    """Return WAV, BFSTM or BLUT bytes, optionally saving the same bytes to output.

    By default the filename selects the format, or WAV is used in memory.
    """

    if format is not None:
        if not isinstance(format, str) or format.lower() not in ("wav", "bfstm", "blut"):
            raise ValueError("Choose 'wav', 'bfstm' or 'blut' as the output format.")
        format = format.lower()
    if output is not None:
        output = Path(output)
        suffix = output.suffix.lower()
        if suffix not in (".wav", ".bfstm", ".blut"):
            raise ValueError("Choose a .wav, .bfstm or .blut output file.")
        if format is not None and suffix != "." + format:
            raise ValueError("Output format must match the file extension.")
        format = suffix[1:]
        _check_output(output, overwrite)

    pcm = _render_pcm(text, speed, pause, effect, rules)
    if format == "blut":
        from .blut import encode_blut
        data = encode_blut(pcm)
    elif format == "bfstm":
        from .bfstm import encode_bfstm
        data = encode_bfstm(pcm)
    else:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 22050, 0, "NONE", ""))
            wav.writeframes(pcm.tobytes())
        data = buf.getvalue()
    if output is not None:
        _write(output, data, overwrite)
    return data


def synthesize_station(text: str, output: str | Path | None = None, *, speed: float = 1.0,
                       pause: float = 1.0, effect: str = "network", rules: dict[str, str] | None = None,
                       overwrite: bool = False) -> tuple[bytes, bytes]:
    from .bfstm import encode_bfstm
    from .blut import encode_blut

    if output is not None:
        output = Path(output)
        if output.suffix.lower() != ".bfstm":
            raise ValueError("Choose a .bfstm output file for paired BFSTM and BLUT generation.")
        _check_output(output, overwrite)
        _check_output(output.with_suffix(".blut"), overwrite)

    pcm = _render_pcm(text, speed, pause, effect, rules)
    audio = encode_bfstm(pcm)
    table = encode_blut(pcm)
    if output is not None:
        _write(output, audio, overwrite)
        _write(output.with_suffix(".blut"), table, overwrite)
    return audio, table


@cache
def silent_station() -> tuple[bytes, bytes]:
    """Return 100 ms of silent BFSTM audio and its matching BLUT."""
    import numpy as np
    from .bfstm import encode_bfstm
    from .blut import encode_blut

    pcm = np.zeros(2205, dtype=np.int16)
    return encode_bfstm(pcm), encode_blut(pcm)


def _check_output(path, overwrite):
    if path.is_dir():
        raise IsADirectoryError(f"{path} is a directory.")
    if not overwrite and path.exists():
        raise FileExistsError(f"{path} already exists.")


def _write(path, data, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb" if overwrite else "xb") as f:
        f.write(data)


def _render_pcm(text, speed, pause, effect, rules):
    if not .7 <= speed <= 1.35 or not .45 <= pause <= 2:
        raise ValueError("Speed must be 0.70–1.35 and pause must be 0.45–2.00.")
    if effect not in EFFECTS:
        raise ValueError("Choose an effect from " + ", ".join(EFFECTS))
    if len(text) > 15000:
        raise ValueError("Split scripts longer than 15,000 characters.")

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
    return np.floor(x.clip(-1, 1) * 32767 + .5).astype("<i2")
