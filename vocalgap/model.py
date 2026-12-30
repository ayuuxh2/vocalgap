"""Portable inference. The only weight representation is a fixed layout of float32 values."""
from pathlib import Path

import numpy as np
from scipy.special import expit

from .features import DIM, extract

WIDTH = 32
DILATIONS = (1, 2, 4, 8, 16)
LAYERS = [(5, DIM, WIDTH)] + [(3, WIDTH, WIDTH)] * len(DILATIONS) + [(1, WIDTH, 1)]
SIZE = sum((k * i + 1) * o for k, i, o in LAYERS)
WEIGHTS = Path(__file__).with_name("vocalgap.bin")


def parameters(raw):
    if raw.size != SIZE or not np.isfinite(raw).all():
        raise ValueError("Invalid VocalGap weights")
    cursor = 0
    for k, i, o in LAYERS:
        end = cursor + k*i*o
        yield raw[cursor:end].reshape(k, i, o), raw[end:end+o]
        cursor = end + o


class Detector:
    def __init__(self, weights=WEIGHTS):
        self.layers = list(parameters(np.fromfile(weights, dtype="<f4")))

    def forward(self, features):
        x = np.asarray(features, dtype=np.float32)
        for layer, ((w, b), dilation) in enumerate(zip(self.layers, (1, *DILATIONS, 1))):
            pad = dilation * (len(w)//2)
            z = np.pad(x, ((pad, pad), (0, 0)))
            y = np.broadcast_to(b, (len(x), len(b))).copy()
            for j, kernel in enumerate(w):
                y += z[j*dilation:j*dilation + len(x)] @ kernel
            if layer == len(self.layers)-1:
                return expit(y[:, 0])
            if layer > 0:
                y += x
            x = np.maximum(y, 0)

    def analyze(self, samples):
        features, peaks = extract(samples)
        scores = self.forward(features)
        scores[peaks < 1e-5] = 0
        return scores, peaks
