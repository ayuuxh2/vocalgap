"""Generate labeled probes from real speech, sustained vowels and non-musical interference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

from vocalgap.features import FPS, HOP, RATE, extract

FRAMES = 8 * FPS
SIZE = FRAMES * HOP
T = np.arange(SIZE, dtype=np.float32) / RATE
GROUPS = ("hi_in", "pa_in", "en_us", "vowels")
SEEDS = {"train": 13001, "dev": 13901, "test": 14901}


def fold(name):
    singer = name.split("_")[0]
    if singer in ("m10", "m11", "f8", "f9"):
        return "test"
    if singer in ("m9", "f7"):
        return "dev"
    return "train"


def sources(root, split, group):
    folder = root / "vowels" if group == "vowels" else root / "speech" / split / group
    manifest = json.loads((folder / "manifest.json").read_text())["files"]
    return [folder / name for name in sorted(manifest) if group != "vowels" or fold(name) == split]


def utterance(path):
    rate, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / 2 ** (8 * x.dtype.itemsize - 1)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != RATE:
        factor = math.gcd(rate, RATE)
        x = signal.resample_poly(x, RATE // factor, rate // factor)
    return x.astype(np.float32)


def normalized(x):
    return x / max(np.sqrt((x*x).mean()), 1e-7)


def clutter(rng):
    # Shaped noise, independent unpitched impacts and stationary partials. No song samples.
    x = rng.standard_normal(SIZE, dtype=np.float32)
    x = signal.lfilter([1.], [1., -rng.uniform(-.6, .99)], x).astype(np.float32)
    if rng.random() < .6:
        x = signal.sosfilt(signal.butter(2, rng.uniform(300, 5000), fs=RATE, output="sos"), x).astype(np.float32)
    x = normalized(x) * rng.uniform(.04, .7)
    if rng.random() < .89:
        for _ in range(int(rng.integers(1, 6))):
            f0 = np.exp(rng.uniform(np.log(46), np.log(1800)))
            phase = (2 * np.pi * f0 * T + rng.uniform(0, 2 * np.pi)).astype(np.float32)
            env = np.interp(T, np.linspace(0, 8, 20), rng.random(20)**2).astype(np.float32)
            partial = np.zeros_like(x)
            for h in range(1, min(int(7400 / f0), int(rng.integers(2, 10))) + 1):
                partial += np.sin(phase * h + rng.uniform(-3.14, 3.14)) * rng.uniform(.2, 1.2) / h**.85
            x += partial * env * rng.uniform(.3, 2.)
    for _ in range(int(rng.integers(6, 58))):
        start = int(rng.integers(0, SIZE-1))
        n = min(SIZE - start, int(rng.integers(800, 6500)))
        t = T[:n]
        z = rng.standard_normal(n, dtype=np.float32)
        if rng.random() < .55:
            z = np.sin(2 * np.pi * (t * rng.uniform(48, 240) + 1.5 * (1 - np.exp(-t*52)))) + z * .12
        x[start:start + n] += z * np.exp(-t * rng.uniform(8, 85)) * rng.uniform(.25, 2.5)
    return normalized(x)


def scene(source, rng, index):
    # Drop genuine utterances into random slots. The energy mask is a proxy for activity.
    foreground = np.zeros(SIZE, np.float32)
    if index % 15 != 0:
        pos = int(rng.integers(0, RATE))
        start = int(rng.integers(max(1, len(source) - SIZE)))
        while pos < SIZE - RATE // 4:
            n = min(SIZE - pos, len(source), int(rng.integers(7800, 50000)))
            if start + n > len(source):
                start = int(rng.integers(max(1, len(source) - n + 1)))
            frag = source[start:start+n].copy()
            ramp = min(n // 2, 160)
            fade = np.linspace(0, 1, ramp, dtype=np.float32)
            frag[:ramp] *= fade
            frag[-ramp:] *= fade[::-1]
            foreground[pos:pos+n] = frag * rng.uniform(.6, 1.25)
            pos += n + int(rng.integers(2200, 24000))
            start += n
    v = normalized(foreground)
    energy = (v.reshape(-1, HOP)**2).mean(axis=1)
    active = energy > max(np.quantile(energy, .97)*.0025, .0005)
    mask = ndimage.binary_closing(active, structure=np.ones(9), border_value=0)
    mask[:5] = active[:5]
    mask[-5:] = active[-5:]
    mask = ndimage.maximum_filter1d(mask, 3)
    snr = rng.uniform(-8., 15.)
    noise = clutter(rng) if index % 10 or index % 15 == 0 else np.zeros_like(v)
    x = v + noise * 10 ** (-snr / 20)
    x *= rng.uniform(.1, .98) / max(1e-6, np.max(abs(x)))
    rms = (x.reshape(-1, HOP)**2).mean(axis=1)
    relative = 10 * np.log10((rms + 1e-10) / (np.quantile(rms, .95) + 1e-10))
    feat, _ = extract(x)
    return feat, mask, relative.astype(np.float32)


def prepare(root, split, repeats, out, group):
    files = sources(root, split, group)
    rng = np.random.default_rng(SEEDS[split] + GROUPS.index(group))
    inputs, targets, rms = [], [], []
    for idx, path in enumerate(files):
        voice = utterance(path)
        for j in range(repeats):
            feat, mask, level = scene(voice, rng, idx + j * len(files))
            inputs.append(feat)
            targets.append(mask)
            rms.append(level)
    fingerprint = hashlib.sha256("\n".join(p.name for p in files).encode()).hexdigest()
    np.savez(out / f"{split}-{group}.npz", x=np.stack(inputs), y=np.stack(targets),
             rms=np.stack(rms), count=len(files), file_list_sha256=fingerprint)
    print(f"{split} {group}: {len(files)} sources, {len(inputs)} scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--groups", nargs="+", default=GROUPS, choices=GROUPS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    for split in ("train", "dev", "test"):
        for group in args.groups:
            prepare(args.data, split, 2 if split == "train" else 1, args.out, group)
    print(f"Completed in {monotonic()-start:.1f}s")
