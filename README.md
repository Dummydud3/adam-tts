# ADAM Text-To-Speech generator

Its exactly what it sounds like. A TTS generator to replicate the ADAM voice from Metroid Dread.

## Installation

```python -m pip install https://github.com/dummydud3/adam-tts/archive/refs/heads/main.zip```

## Usage

### Standalone:
```adam-tts "Samus, return to the ship" -o output.wav```

### Python API
```
from adam_tts import synthesize

sythesize("Mission complete.", "output.wav")
```
or my if you're funny and want to keep it in memory:
```
from adam_tts import synthesize

wav_bytes = sythesize("Mission complete.")
```