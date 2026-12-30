# VocalGap

**Find the pauses in a voice track.** Drop in audio, hear both sides of a suggested cut and export markers. The model is 93,700 bytes. The browser app runs entirely on your device.

**[Open the demo](https://ayuuxh2.github.io/vocalgap/) · [Hear the mixes](#listener-picks) · [Download the offline app](https://github.com/ayuuxh2/vocalgap/releases/latest) · [Model card](vocalgap/MODEL.md)**

[![VocalGap timeline with four numbered gaps in the synthetic spoken demo](web/preview.png)](https://ayuuxh2.github.io/vocalgap/)

## Listener picks

Start with **Money Trees × Brown Rang**. Listen for the last word of the rap as the next voice fades in.

We picked these five edits from the top of [Side B’s listener rankings](https://mix.ayuuxh.com/). Listeners rate each transition for smoothness and excitement. All five edits predate VocalGap.

Play a full edit or tap a timestamp to hear the four seconds leading into the switch.

| Full edit | Length | Jump to blend |
| --- | ---: | ---: |
| [Money Trees × Brown Rang](https://mix.ayuuxh.com/audio/e5678f1947ac64ba071bea484f98f323c62a9abf61cf160c30923d51ca5ba8e8) | 0:54 | [▶ 0:11](https://mix.ayuuxh.com/audio/e5678f1947ac64ba071bea484f98f323c62a9abf61cf160c30923d51ca5ba8e8#t=11.494) |
| [Sorry × Main Tera Boyfriend](https://mix.ayuuxh.com/audio/4114a3a500bd83dfe382e4d73a2460391136e56e38b309686de6cf814816bbb3) | 0:33 | [▶ 0:11](https://mix.ayuuxh.com/audio/4114a3a500bd83dfe382e4d73a2460391136e56e38b309686de6cf814816bbb3#t=11) |
| [Love the Way You Lie × Faded](https://mix.ayuuxh.com/audio/1afc76b8f7a61b5ce37688b9a58740d1fa5e53cba04f3f709eedc2e551f45141) | 0:33 | [▶ 0:11](https://mix.ayuuxh.com/audio/1afc76b8f7a61b5ce37688b9a58740d1fa5e53cba04f3f709eedc2e551f45141#t=11) |
| [Hate Me × Hypnotic (Lofi)](https://mix.ayuuxh.com/audio/b9e28f8766ead9ec1073a2c7a3d1f524ed79da95e6154a18af1fe53974024f89) | 0:39 | [▶ 0:10](https://mix.ayuuxh.com/audio/b9e28f8766ead9ec1073a2c7a3d1f524ed79da95e6154a18af1fe53974024f89#t=10.001) |
| [Levitating × Mi Gente](https://mix.ayuuxh.com/audio/0b5b63bd4111689b6c745769aef7d356386bee7e6df811315a1cc60b232073ec) | 0:33 | [▶ 0:11](https://mix.ayuuxh.com/audio/0b5b63bd4111689b6c745769aef7d356386bee7e6df811315a1cc60b232073ec#t=11) |

## Try it in a minute

1. Press **Preview** beside a cue. You hear 1.6 seconds on either side of it. Click a timestamp to jump there.
2. Open a recording or drop one onto the page. Adjust the maximum voice score, minimum gap and edge padding.
3. Export Audacity labels, CSV or JSON. **Save offline app** gives you a standalone HTML file. It includes the spoken example and the model. Your audio stays out of the download.

The model estimates voice activity. Instruments can sound like voices to it, especially in a dense mix. Check cues by ear before cutting. It does not transcribe lyrics or isolate stems.

## Python and CLI

Python 3.10 or newer, NumPy and SciPy. PCM WAV works directly. Install FFmpeg for MP3, M4A and other compressed formats.

```bash
python -m pip install "git+https://github.com/ayuuxh2/vocalgap.git@v0.1.0"
vocalgap recording.wav
vocalgap recording.wav --format labels -o edit-points.txt
vocalgap recording.wav --minimum 0.6 --guard 0.15 --format csv
```

```python
from vocalgap import analyze_file

result = analyze_file("recording.wav")
for gap in result.gaps:
    print(f"Try {gap.cue:.2f}s in the gap from {gap.start:.2f}s to {gap.end:.2f}s")
```

Pass a NumPy array to `vocalgap.analyze(samples, rate)` for PCM input. Use mono or frames × channels. `result.scores` contains 50 voice scores per second. Scores are estimates in [0, 1]. Lower means less estimated voice activity. See [the inference API](vocalgap/api.py).

## How it works

A small temporal convolutional network reads 48 mel bands and a level feature. VocalGap groups frames below the voice threshold, trims both edges near a voice and picks a low-score point near the middle. It suppresses completely silent regions. NumPy and WebAssembly use the same flat weights. The browser uses a worker and overlapping chunks, with no CDN, server, analytics or API key.

| Held-out task | VocalGap | Relative volume threshold |
|---|---:|---:|
| Frame F1 on 280 constructed 8-second clips | 0.922 | 0.766 |
| Clips with at least one suggested edit | 262 | 76 |
| Cues near a labelled voice | 35 of 594 | 9 of 137 |

Test clips combine real speech or isolated vowel sounds with synthetic interference. Labels come from the isolated signal's energy. These results do not establish performance on released songs. More details in [scores and limitations](vocalgap/MODEL.md).

## Reproduce and contribute

- [Train the model and review sources](training/README.md)
- [Build the offline app](web/README.md)
- From a clone, install with `python -m pip install -e .` and run `python -m unittest discover -s tests`. Node and FFmpeg enable the cross-runtime test.

A useful bug report includes your browser or CLI version, input format, settings and where you expected a cue. Please keep recordings private unless you have permission to share them.

[MIT code](LICENSE) · [CC BY 4.0 model weights](vocalgap/WEIGHTS-LICENSE.txt) · [Training credits](training/DATA.md)
