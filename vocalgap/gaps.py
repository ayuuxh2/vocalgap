"""Convert frame scores to editable low-voice regions."""

from dataclasses import asdict, dataclass
from math import ceil

import numpy as np

from .features import FPS


@dataclass(frozen=True)
class Gap:
    start: float
    end: float
    cue: float
    score: float

    def as_dict(self):
        return asdict(self)


def find_gaps(scores, peaks, duration, *, threshold=.35, minimum=.40, guard=.12):
    """Trim guard seconds from each internal edge. Suppress all-silent regions."""
    if not (0 < threshold < 1 and .02 <= minimum <= 60 and 0 <= guard <= 10):
        raise ValueError("Expected threshold in (0,1), minimum in [.02,60] and guard in [0,10].")
    p = np.asarray(scores)
    peaks = np.asarray(peaks)
    if p.ndim != 1 or p.shape != peaks.shape or not np.isfinite(p).all() or not np.isfinite(peaks).all():
        raise ValueError("Frame scores and peaks must be finite vectors of equal length")
    if not (0 < duration <= len(p)/FPS + 1e-6 and duration > (len(p)-1)/FPS):
        raise ValueError("Duration disagrees with the frame count")
    allowed = p < threshold
    edges = np.flatnonzero(np.diff(np.pad(allowed.astype(np.int8), (1, 1))))
    margin = ceil(guard * FPS)
    gaps = []
    for start, stop in edges.reshape(-1, 2):
        a = int(start + (margin if start else 0))
        b = int(stop - (margin if stop < len(p) else 0))
        end = min(duration, b / FPS)
        if end - a / FPS + 1e-8 < minimum or b <= a or np.max(peaks[a:b]) < 1e-5:
            continue
        # Centre bias makes the pick insensitive to brief score fluctuations.
        mid = (a + b - 1) / 2
        indices = np.arange(a, b)
        cost = p[a:b] + .14 * np.abs(indices-mid) / max(1, b-a)
        chosen = int(indices[np.argmin(cost)])
        cue = min((chosen+.5)/FPS, end)
        gaps.append(Gap(a / FPS, round(end, 6), round(cue, 6), round(float(p[chosen]), 5)))
    return gaps
