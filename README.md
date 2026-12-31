# ADAM Text-To-Speech generator

Its exactly what it sounds like. A TTS generator to replicate the ADAM voice from Metroid Dread.

## Installation

```python -m pip install https://github.com/Dummydud3/adam-tts/archive/refs/heads/main.zip```

## Usage

For a local checkout, run `python -m pip install .` from the project directory.
The output filename selects WAV, BFSTM or BLUT.

### Command line

```sh
adam-tts "Samus, return to the ship." -o output.wav
adam-tts "Samus, return to the ship." -o output.bfstm
```


### Python API

```python
from adam_tts import synthesize

synthesize("Mission complete.", "output.wav")
synthesize("Mission complete.", "output.bfstm")

# Return audio in memory without writing a file.
wav_bytes = synthesize("Mission complete.")
bfstm_bytes = synthesize("Mission complete.", format="bfstm")
```

### Network Station audio and timing

Generate `hint.bfstm` and `hint.blut` together from one speech render.

```sh
adam-tts "A Progressive Beam can be found in Artaria." -o hint.bfstm --blut
```


```python
from adam_tts import silent_station, synthesize_station

audio_bytes, blut_bytes = synthesize_station("Mission complete.")
silent_audio, silent_blut = silent_station()  # 100 ms of silence
synthesize_station("Mission complete.", "hint.bfstm")  # Also writes hint.blut
```
