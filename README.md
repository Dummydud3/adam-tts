# ADAM Text-To-Speech generator

Its exactly what it sounds like. A TTS generator to replicate the ADAM voice from Metroid Dread.

## Installation

```python -m pip install https://github.com/Dummydud3/adam-tts/archive/refs/heads/main.zip```

## Usage

For a local checkout, run `python -m pip install .` from the project directory.
The output filename selects WAV or BFSTM.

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
