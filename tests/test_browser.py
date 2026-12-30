"""Compare the actual offline WebAssembly backend and NumPy over block boundaries."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

import vocalgap as vg

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
const fs = require('fs');
const engine = require('./web/engine.js');
const raw = fs.readFileSync(0);
const x = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
const result = engine.analyzePCM(x, fs.readFileSync('web/core.wasm'), fs.readFileSync('vocalgap/vocalgap.bin'));
const gaps = engine.detectGaps(result.scores, result.peaks, x.length / 16000);
process.stdout.write(JSON.stringify([Array.from(result.scores), gaps]));
"""


@unittest.skipUnless(shutil.which("node") and shutil.which("ffmpeg"), "Need Node and FFmpeg for browser parity")
class ParityTests(unittest.TestCase):
    def test_portable_model(self):
        sample = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(ROOT / "web/sample.mp3"),
                                          "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"])
        x = np.frombuffer(sample * 6, "<f4")[:-37]
        self.assertGreater(len(x), 16000 * 90)
        native = vg.analyze(x, 16000)
        script = subprocess.check_output(["node", "-e", SCRIPT], cwd=ROOT, input=x.tobytes())
        scores, gaps = json.loads(script)
        np.testing.assert_allclose(scores, native.scores, atol=.0003, rtol=0)
        self.assertGreaterEqual(len(gaps), 20)
        for field in ("start", "cue", "end"):
            self.assertEqual([g[field] for g in gaps], [getattr(g,field) for g in native.gaps])
