import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import vocalgap as vg
from vocalgap.api import pcm
from vocalgap.model import SIZE, WEIGHTS
from vocalgap.__main__ import render


class CoreTests(unittest.TestCase):
    def test_silence_has_no_markers_or_activity(self):
        out = vg.analyze(np.zeros(44100 * 12, np.float32), 44100)
        self.assertEqual(out.gaps, [])
        self.assertEqual(out.scores.shape, (600,))
        self.assertTrue((out.scores == 0).all())

    def test_guards_only_apply_to_internal_edges(self):
        p = np.r_[np.zeros(30), np.ones(15), np.zeros(31), np.ones(8), np.zeros(27)]
        result = vg.find_gaps(p, np.ones_like(p), 2.22)
        self.assertEqual([(g.start, g.end) for g in result], [(0., .48), (1.8, 2.22)])
        self.assertTrue(all(g.start <= g.cue <= g.end for g in result))

    def test_partial_last_frame(self):
        r = vg.analyze(np.ones(16001, dtype=np.float32) * .02, 16000)
        self.assertEqual(len(r.scores), 51)
        self.assertLessEqual(max([g.end for g in r.gaps] or [0]), r.duration + .000001)

    def test_mono_and_identical_stereo_agree(self):
        x = np.random.default_rng(8).normal(0, .08, 88200)
        mono = vg.analyze(x, 44100)
        stereo = vg.analyze(np.stack([x,x],axis=1), 44100)
        np.testing.assert_array_equal(mono.scores, stereo.scores)

    def test_reject_invalid_pcm(self):
        for x, sr in [([], 16000), ([np.nan], 44100), ([.1], -1), ([[[]]], 16000)]:
            with self.subTest(x=x, sr=sr), self.assertRaises(ValueError):
                vg.analyze(x, sr)

    def test_uint8_and_signed(self):
        self.assertEqual(float(pcm([np.uint8(128)], 16000)[0]), 0.)
        self.assertEqual(float(pcm(np.array([-32768], dtype=np.int16), 16000)[0]), -1.)

    def test_truncated_weights(self):
        self.assertEqual(WEIGHTS.stat().st_size, 4*SIZE)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.bin"
            path.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                vg.Detector(path)

    def test_formats(self):
        r = vg.analyze(np.zeros(16000), 16000)
        r.gaps = [vg.Gap(.2, .8, .5, .1)]
        self.assertEqual(json.loads(render(r, frames=True))["gaps"][0]["cue"], .5)
        self.assertEqual(render(r,"csv").splitlines()[0], "start,end,cue,score")
        self.assertIn("0.200000\t0.800000\tGap 01", render(r,"labels"))

    def test_cli_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as d:
            audio, out = Path(d) / "silence.wav", Path(d) / "result.json"
            wavfile.write(audio, 16000, np.zeros(16000, dtype=np.int16))
            args = [sys.executable, "-m", "vocalgap", str(audio), "-o", str(out)]
            subprocess.run(args, check=True)
            self.assertEqual(json.loads(out.read_text())["gaps"], [])
            out.write_text("keep")
            rerun = subprocess.run(args, capture_output=True)
            self.assertNotEqual(rerun.returncode, 0)
            self.assertEqual(out.read_text(), "keep")

    def test_no_placeholder_cues(self):
        scores = np.full(100, .9, dtype=np.float32)
        self.assertFalse(vg.find_gaps(scores, np.ones(100), 2.))
        with self.assertRaises(ValueError):
            vg.find_gaps(scores, np.ones(100), 2., threshold=1.2)


if __name__ == "__main__":
    unittest.main()
