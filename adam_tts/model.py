import math

import numpy as np

from .english import IDS, W


def chunks(words):

    while words:
        sizes = np.cumsum([len(p) for p, _ in words])
        i = int(sizes.searchsorted(375, side="right"))
        if i < len(words):
            i = max(range(1, i + 1), key=lambda n: (min(words[n - 1][1], 2), n))
        part, words = words[:i], words[i:]
        phones, mark = part[-1]
        part[-1] = phones, mark or 1
        yield part


def features(words, speed, pause):
    seq = [(0, 0, 0, 0, 2, 6)]
    for i, (phones, mark) in enumerate(words):
        for j, p in enumerate(phones):
            stress = int(p[-1]) + 1 if p[-1].isdigit() else 0
            seq.append((IDS[p.rstrip("012")], stress, j, len(phones) - j - 1, mark, 0))
        if mark:
            gap = 19 if i == len(words) - 1 else max(2, int(pause * (0, 10, 26, 50)[mark] + .5))
            seq.append((0, 0, 0, 0, mark, gap))
    ph, stress, left, right, boundary, silence = np.array(seq).T
    b = np.minimum(boundary, 2) / 2
    flags = [left == 0, right == 0, np.exp(-.48 * left), np.exp(-.48 * right),
             np.minimum((left + right) / 10, 1), b, b * np.exp(-.48 * right), boundary == 1]
    base = np.column_stack([np.eye(40)[ph], np.eye(4)[stress], *flags]).astype("f")
    th = (ph == IDS["TH"]) & (np.roll(ph, -1) == IDS["R"]) & (right > 0)
    base[np.ix_(th, [IDS["TH"], IDS["DH"], IDS["S"]])] = (.5, .25, .25)

    def context(x, offsets):
        return np.hstack([x[(np.arange(len(x)) + k).clip(0, len(x) - 1)] for k in offsets])

    near = context(base, (0, -1, 1))
    x = np.hstack((near, context(base[:, :40], (-2, 2)), context(base[:, 44:], (-2, 2, -3, 3))))
    for i in (0, 3, 6):
        x = layer(x, f"dur.net.{i}", i != 6)
    lengths = np.clip(8 * np.exp(x.ravel().astype(float)), 2.8, 26) / speed
    duration = []
    residual = 0
    for gap, length in zip(silence, lengths):
        d = gap / math.sqrt(speed) if gap else length + residual
        duration.append(max(2, int(d + .5)))
        if not gap:
            residual = d - duration[-1]
    d = np.array(duration)
    if d.sum() > 16000:
        raise ValueError("Shorten this sentence or reduce pauses.")

    idx = np.repeat(np.arange(len(d)), d)
    r = d.cumsum()[idx] - np.arange(len(idx)) - .5
    l = d[idx] - r
    u = l / d[idx]
    log_d = context(np.log(d.clip(2, 40)[:, None] / 8), (0, -1, 1))
    x = np.column_stack([near[idx], log_d[idx], np.minimum(2, l / 12), np.minimum(2, r / 12),
                         2*u - 1, np.sin(np.pi*u), np.exp(-l/2), np.exp(-r/2),
                         np.exp(-l/5), np.exp(-r/5), l < 1, r < 1]).astype("f")
    x = layer(x, "input")
    for i, k in enumerate((1, 2, 3, 2, 1)):
        prefix = f"layers.{i}."
        z = np.pad(norm(x, prefix + "norm"), ((k, k), (0, 0)))
        windows = np.hstack((z[:-2*k], z[k:-k], z[2*k:]))
        x += layer(layer(windows, prefix + "a", True), prefix + "b")
    y = layer(layer(norm(x, "out.0"), "out.1", True), "out.3")
    return y * W["std"] + W["mean"]


def layer(x, key, activate=False):
    y = x @ W[key + ".weight"].reshape(-1, x.shape[1]).T + W[key + ".bias"]
    return y / (1 + np.exp(-np.clip(y, -80, 80))) if activate else y


def norm(x, key):
    z = x - x.mean(axis=1, keepdims=True)
    z /= np.sqrt((z*z).mean(axis=1, keepdims=True) + 1e-5)
    return z * W[key + ".weight"] + W[key + ".bias"]
