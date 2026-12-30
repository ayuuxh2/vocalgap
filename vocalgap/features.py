"""The same front end is implemented for the browser in web/dsp.c."""
import numpy as np
from scipy.fft import rfft

RATE = 16000
HOP = 320
FPS = RATE // HOP
N = 512
BANDS = 48
DIM = BANDS + 1
WINDOW = np.hanning(N + 1)[:N].astype(np.float32)


def mel_matrix():
    frequencies = np.arange(N // 2 + 1) * (RATE / N)
    points = np.geomspace(700 + 55, 700 + 7750, BANDS + 2) - 700
    weights = []
    for left, middle, right in zip(points, points[1:], points[2:]):
        triangle = np.minimum((frequencies-left)/(middle-left), (right-frequencies)/(right-middle))
        weights.append(np.maximum(0, triangle))
    return np.stack(weights, axis=1).astype(np.float32)


MEL = mel_matrix()


def extract(samples):
    """One frame per 20 ms. Frame k starts at k * HOP, with a 32 ms analysis window."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Expected nonempty finite mono PCM")
    count = (len(samples) + HOP - 1) // HOP
    pcm = np.pad(samples, (0, N))
    windows = np.lib.stride_tricks.sliding_window_view(pcm, N)[::HOP][:count]
    out = np.empty((count, DIM), np.float32)
    peak = np.empty(count, np.float32)
    for start in range(0, count, 2048):
        sl = slice(start, start + 2048)
        frame = windows[sl]
        peak[sl] = np.max(np.abs(frame), axis=1)
        spec = rfft(frame * WINDOW)
        energy = (spec.real ** 2 + spec.imag ** 2) @ MEL
        db = 10 * np.log10(energy * (1 / 16384) + 1e-10)
        top = db.max(axis=1)
        out[sl, :BANDS] = np.clip((db - top[:, None] + 25) / 25, -1, 1)
        out[sl, BANDS] = np.clip((top + 40) / 35, -1, 1)
    return out, peak
