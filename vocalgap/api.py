"""Small, local-only API for PCM buffers and media files."""
from dataclasses import dataclass
from math import gcd
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from . import __version__
from .features import FPS, RATE
from .gaps import Gap, find_gaps
from .model import Detector


@dataclass
class Result:
    duration: float
    gaps: list[Gap]
    scores: np.ndarray
    peaks: np.ndarray
    threshold: float
    minimum: float
    guard: float

    def as_dict(self, frames=False):
        data = dict(model=f"vocalgap-{__version__}", duration=round(self.duration, 6),
                    fps=FPS, threshold=self.threshold, minimum=self.minimum, guard=self.guard,
                    gaps=[g.as_dict() for g in self.gaps])
        if frames:
            data["scores"] = [round(float(v), 5) for v in self.scores]
        return data


def pcm(samples, rate):
    x = np.asarray(samples)
    if x.ndim not in (1, 2) or not x.size or x.dtype.kind not in "iuf":
        raise ValueError("Expected mono or frames-by-channels PCM")
    if not isinstance(rate, (int, np.integer)) or not 1000 <= rate <= 384000:
        raise ValueError("Invalid sample rate")
    if x.dtype.kind in "iu":
        scale = 2 ** (8 * x.dtype.itemsize - 1)
        offset = scale if x.dtype.kind == "u" else 0
        x = (x.astype(np.float32) - offset) / scale
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 32:
        raise ValueError("Provide finite, normalized floating-point PCM or integer samples")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != RATE:
        step = gcd(RATE, rate)
        x = resample_poly(x, RATE // step, rate // step)
    return x


def analyze(samples, rate, *, threshold=.35, minimum=.40, guard=.12, detector=None):
    """Return gaps in seconds. Smaller thresholds are more conservative."""
    x = pcm(samples, rate)
    duration = len(x) / RATE
    scores, peaks = (detector if detector is not None else Detector()).analyze(x)
    gaps = find_gaps(scores, peaks, duration, threshold=threshold, minimum=minimum, guard=guard)
    return Result(duration, gaps, scores, peaks, threshold, minimum, guard)


def analyze_file(path, **options):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No local file at {path}")
    if path.suffix.lower() == ".wav":
        try:
            rate, samples = wavfile.read(path)
        except (ValueError, EOFError):
            pass
        else:
            return analyze(samples, rate, **options)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install FFmpeg for compressed formats, or supply a PCM WAV file")
    ff = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                         "-i", str(path.resolve()), "-vn", "-ac", "1", "-ar", str(RATE),
                         "-f", "f32le", "pipe:1"], capture_output=True)
    if ff.returncode:
        raise ValueError("FFmpeg could not decode this file")
    return analyze(np.frombuffer(ff.stdout, dtype="<f4"), RATE, **options)
