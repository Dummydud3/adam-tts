from functools import lru_cache

import numpy as np
from numpy.fft import rfft, irfft
from numpy.lib.stride_tricks import sliding_window_view as windows

from .english import W

HOP, PERIOD, N = 220, 550, 1100


@lru_cache(2)
def noise(blocks):
    states = W["seeds"][:blocks].copy()
    draws = np.empty((1024, len(states)), np.float32)
    for row in draws:
        states ^= states << 13
        states ^= states >> 17
        states ^= states << 5
        row[:] = states >> 8
    u, v = ((draws.T.reshape(-1, 2) + .5) / 16777216).T
    return np.sqrt(-2 * np.log(u)) * np.cos(2 * np.pi * v)


def smooth(x, width, axis=0):
    radius = int(4 * width + .5)
    weights = np.exp(-.5 * (np.arange(-radius, radius + 1) / width)**2)
    padded = np.pad(x, [(radius, radius) if i == axis else (0, 0) for i in range(x.ndim)], "symmetric")
    return np.einsum("...i,i->...", windows(padded, len(weights), axis=axis), (weights / weights.sum()).astype("f"))


def envelope(frames):
    def interpolate(x, grid):
        j = np.minimum(grid.astype(int), x.shape[1] - 2)
        a = x.take(j, axis=1)
        return a + (x.take(j + 1, axis=1) - a) * (grid - j).astype("f")

    cep = irfft(interpolate(frames[:, :86], W["mel"]).clip(-13, 2.5))
    cep[:, 1:PERIOD] *= 2
    cep[:, PERIOD+1:] = 0
    v = frames[:, 86:]
    floor = v[:, :3].max(1, keepdims=True) * .62 * np.array([1, 1, .92, .91, .87, .72, .46, .1], "f")
    power = interpolate((1.26 * np.maximum(v, floor)).clip(0, 1), W["voicing"])
    return np.exp(rfft(cep)), power


def pulses(v):
    active = windows(np.pad(v, 2), 5).max(1) > .24
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    for a, b in edges.reshape(-1, 2):
        onset = np.flatnonzero(v[a:b] > .4)
        offset = (onset[0] if onset.size else 2) * HOP % PERIOD
        start = a * HOP + offset
        if offset > PERIOD // 2 and start >= PERIOD:
            start -= PERIOD
        yield from range(start, b * HOP, PERIOD)


def filtered(x, response, tail=0):
    n = 1 << (len(x) + max(tail, len(response) - 1) - 1).bit_length()
    return irfft(rfft(x, n) * rfft(response, n))[:len(x) + tail]


def voice(y):
    spec, v = y[:, :86], y[:, 86:]
    low = v[:, :3].max(1, keepdims=True).clip(0, 1)
    spec += W["equalizer"] + (1 - (low - .1) * 1.3).clip(0, 1) * W["air"]
    j = np.arange(8) / 7
    v += .18 * (1 - .55*j) * v.clip(0, 1) + .1 * (1-j) * np.maximum(0, .8*low - v)
    np.clip(v, 0, 1, out=v)
    spec += .18 * (spec - smooth(spec, 2.6, 1))
    spec += .13 * (spec - smooth(spec, 2.2))
    spec += .07 * (spec - smooth(spec, 9)).clip(-1.4, 1.4)

    ticks = np.fromiter(pulses(v[:, :3].max(1)), int)
    n, m = len(y) * HOP, len(ticks)
    needed = n + 2 * m * (PERIOD + 2)
    blocks = (needed + 511) // 512
    source = noise(min(1 << (blocks - 1).bit_length(), len(W["seeds"])))
    window = W["window"]
    h, power = envelope(y)
    excitation = windows(np.pad(source[:n], PERIOD), N)[::HOP][:-1]
    frames = irfft(rfft(excitation * window) * h * np.sqrt(1 - power))
    frames *= window * (HOP / (N * .375))
    out = np.zeros(n + N, "f")
    for i, frame in enumerate(frames):
        out[i*HOP:i*HOP + N] += frame

    if m:
        def variation(x, slow, wide):
            z = smooth(smooth(x, slow), wide, 1)
            return z / max(.0001, z.std())

        a, b = source[n:needed-2*m].reshape(2, m, PERIOD+1)
        jitter, spread = source[needed-2*m:needed].reshape(2, m, 1)
        k = np.arange(PERIOD + 1, dtype="f")
        delay = 2 * np.pi * k / N
        phase = 1.04 * W["phase"] + .6 * variation(a, 1.8, 6) * np.minimum(2.45, .018*k)
        phase += 1.5 * delay * smooth(jitter, 1)
        offset = (.45 * PERIOD + 2 * smooth(spread, 1.8)) * delay
        mix = np.sqrt(1 - W["split"]) + np.sqrt(W["split"]) * np.exp(1j * offset)
        i = np.minimum(len(y)-2, ticks // HOP)
        frac = ((ticks - i*HOP) / HOP).clip(0, 1).astype("f")[:, None]
        h, power = envelope(y[i] * (1-frac) + y[i+1] * frac)
        gain = np.sqrt(power) * np.exp(.14 * variation(b, .75, 2.5) - .0196)
        wave = irfft(h * gain * mix * np.exp(1j * phase)) * np.sqrt(PERIOD)
        for t, p in zip(ticks, np.roll(wave, PERIOD, axis=1)):
            out[t:t+N] += p

    x = filtered(out[PERIOD:PERIOD+n], W["hp"])
    x *= .118 / max(.016, np.sqrt(np.mean(x*x)))
    x = np.sign(x) * (np.minimum(abs(x), .78) + .22*np.tanh(np.maximum(abs(x)-.78, 0)/.22)) * .954
    fade = (np.arange(6*HOP) / (6*HOP))**2
    x[:len(fade)] *= fade
    x[-len(fade):] *= fade[::-1]
    taps = windows(np.pad(x, (11, 12 + (-n) % 440)), 24).reshape(-1, 440, 24)
    result = np.empty((len(taps), 441), x.dtype)
    result[:, 0] = x[::440]
    np.einsum("ijk,jk->ij", taps, W["resample"][:0:-1], out=result[:, 1:])
    return result.ravel()[:(n*441 + 439)//440].clip(-.998, .998)
