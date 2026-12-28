import struct

import numpy as np

_FRAME_SAMPLES = 14
_BLOCK_BYTES = 0x2000
_BLOCK_SAMPLES = _BLOCK_BYTES // 8 * _FRAME_SAMPLES

_PREDICTORS = (
    (0, 0), (1024, 0), (1843, 0), (3686, -1659),
    (3072, -1229), (0, -1331), (2048, -1434), (-1024, 0),
)
_A, _B = np.array(_PREDICTORS, dtype=np.int32).T[:, :, None]


def _frame_parameters(block, hist1, hist2):
    x = np.empty(len(block) + 2, dtype=np.int32)
    x[:2] = hist2, hist1
    x[2:] = block
    prediction = (_A * x[1:-1] + _B * x[:-2] + 1024) >> 11
    error = x[2:] - prediction
    tail = -len(block) % _FRAME_SAMPLES
    if tail:
        error = np.pad(error, ((0, 0), (0, tail)))
    frames = error.reshape(len(_PREDICTORS), -1, _FRAME_SAMPLES)
    peaks = np.maximum(frames.max(axis=2) * 8, -frames.min(axis=2) * 7)
    return peaks.argmin(axis=0).tolist(), peaks.min(axis=0).tolist()


def _encode_block(block, hist1, hist2, output):
    predictors, peaks = _frame_parameters(block, hist1, hist2)
    samples = block.tolist()
    for i, (index, peak) in enumerate(zip(predictors, peaks)):
        a, b = _PREDICTORS[index]
        start = i * _FRAME_SAMPLES
        frame = samples[start:start + _FRAME_SAMPLES]
        shift = min(12, (max(0, peak - 1) // 56).bit_length())
        while True:
            y1, y2 = hist1, hist2
            bits = (index << 4) | shift
            rounding = (1 << shift) >> 1
            for sample in frame:
                predicted = (a * y1 + b * y2 + 1024) >> 11
                code = (sample - predicted + rounding) >> shift
                if code < -8 or code > 7:
                    if shift < 12:
                        break
                    code = max(-8, min(7, code))
                bits = (bits << 4) | (code & 15)
                value = predicted + (code << shift)
                y2, y1 = y1, max(-32768, min(32767, value))
            else:
                bits <<= 4 * (_FRAME_SAMPLES - len(frame))
                output.extend(bits.to_bytes(8, "big"))
                hist1, hist2 = y1, y2
                break
            shift += 1
    return hist1, hist2


def encode_bfstm(pcm: np.ndarray) -> bytes:
    pcm = np.asarray(pcm)
    if pcm.ndim != 1 or pcm.size == 0 or pcm.dtype.kind != "i" or pcm.itemsize != 2:
        raise ValueError("Expected a nonempty mono int16 PCM array.")
    count = len(pcm)
    blocks = (count - 1) // _BLOCK_SAMPLES + 1
    last_samples = count - (blocks - 1) * _BLOCK_SAMPLES
    frames, remainder = divmod(last_samples, _FRAME_SAMPLES)
    last_bytes = frames * 8 + (1 + (remainder + 1) // 2 if remainder else 0)
    padded = (last_bytes + 63) & ~63

    seek_size = (8 + 4 * blocks + 31) & ~31
    data_offset = 0x100 + seek_size
    data_size = 0x20 + (blocks - 1) * _BLOCK_BYTES + padded
    size = data_offset + data_size
    out = bytearray(data_offset + 0x20)
    struct.pack_into("<4sHHIII", out, 0, b"FSTM", 0xFEFF, 0x40, 0x00060400, size, 3)
    struct.pack_into("<3I", out, 0x14, 0x4000, 0x40, 0xC0)
    struct.pack_into("<3I", out, 0x20, 0x4001, 0x100, seek_size)
    struct.pack_into("<3I", out, 0x2C, 0x4002, data_offset, data_size)

    struct.pack_into("<4sI6I", out, 0x40, b"INFO", 0xC0, 0x4100, 0x18, 0, 0xFFFFFFFF, 0x101, 0x68)
    struct.pack_into("<4B11I", out, 0x60, 2, 0, 1, 0, 22050, 0, count, blocks,
                     _BLOCK_BYTES, _BLOCK_SAMPLES, last_bytes, last_samples, padded, 4, _BLOCK_SAMPLES)
    struct.pack_into("<8I", out, 0x90, 0x1F00, 0x18, 0x100, 0, 0xFFFFFFFF, 0, count, 0)
    struct.pack_into("<5I", out, 0xB0, 1, 0x4102, 0xC, 0x300, 8)
    struct.pack_into("<16h", out, 0xC4, *(c for pair in _PREDICTORS for c in pair))

    struct.pack_into("<4sI", out, 0x100, b"SEEK", seek_size)
    struct.pack_into("<4sI", out, data_offset, b"DATA", data_size)
    history = (0, 0)
    for i in range(blocks):
        struct.pack_into("<hh", out, 0x108 + i * 4, *history)
        start = i * _BLOCK_SAMPLES
        history = _encode_block(pcm[start:start + _BLOCK_SAMPLES], *history, out)
    out[0xE4] = out[0xEA] = out[data_offset + 0x20]
    out.extend(bytes(size - len(out)))
    return bytes(out)
