import struct

import numpy as np


def encode_blut(pcm: np.ndarray) -> bytes:
    pcm = np.asarray(pcm)
    if pcm.ndim != 1 or pcm.size == 0 or pcm.dtype.kind != "i" or pcm.itemsize != 2:
        raise ValueError("Expected a nonempty mono int16 PCM array.")

    count = max(1, len(pcm) * 20 // 22050)
    values = np.zeros(count, dtype="<f4")
    for i in range(count):
        window = pcm[i * 22050 // 20:(i + 1) * 22050 // 20]
        if len(window) >= 3:
            change = np.abs(np.diff(window.astype(np.float32), n=2))
            values[i] = np.log1p(change).mean() ** 3.4

    span = np.ptp(values)
    if span > 0:
        values[:] = (values.max() - values) / span
    else:
        values.fill(1)
    values[-1] = 1
    return struct.pack("<3sHBBI", b"LUT", 1, 1, 0, count) + values.tobytes()
