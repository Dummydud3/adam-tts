import numpy as np

from .sound import W, filtered


def radio(x):
    a, c = 1664525, 1013904223
    n = len(x)
    seq = np.empty(n + 3 * (1 + n // 4233), np.uint32)
    seq[0] = (48269 * a + c) % 2**32
    k = 1
    while k < len(seq):
        seq[k:2*k] = seq[:min(k, len(seq)-k)] * a + c
        a, c = a*a % 2**32, c*(a+1) % 2**32
        k *= 2
    raw = seq / 2**32
    depth = np.zeros(n)
    start, skip = 5200, []
    while start < n:
        i = start + len(skip)
        gap, strength, wait = raw[i:i+3]
        skip.extend((i, i+1, i+2))
        end = start + int(22050 * (.042 + .205*gap))
        depth[start:end] = .48 + .52*strength
        start = end + int(22050 * (.15 + .59*wait))
    noise = np.delete(raw, skip)[:n] - .5
    fade = filtered(depth, .004 * .996**np.arange(6500)).clip(0, 1)
    y = filtered(x, W["radio_in"])
    level = filtered(abs(y), .006 * .994**np.arange(4400))
    t = np.arange(n)
    delay = 1 + (21 * fade * (1 + .78*np.sin(.0081*t))).astype(int)
    mixed = y * (1 - .48*fade) + .22*fade*x[(t - delay).clip(0)]
    noise[1:] -= .42*noise[:-1]
    y = np.tanh(3.5*mixed) / 2.5 + noise * (.012 + (.078 + 1.2*level)*fade)
    return filtered(y, W["radio_out"])


def apply(x, effect):
    tail = {"radio": 0, "chamber": 25137, "gunship": 10584}[effect]
    y = radio(x) if not tail else filtered(x, W[effect], tail)
    y *= min(2.6, .111 / max(.01, np.sqrt(np.mean(y[:len(x)]**2))))
    y = np.sign(y) * (np.minimum(abs(y), .77) + .19*np.tanh(np.maximum(abs(y)-.77, 0)/.19))
    y[:120] *= np.arange(120)/120
    y[-330:] *= np.arange(329, -1, -1)/330
    return y
