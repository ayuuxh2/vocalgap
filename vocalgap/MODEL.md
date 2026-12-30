# VocalGap 0.1 · model card

**Task** — local voice activity estimation and low-voice edit suggestions. Each 20 ms frame has a score between 0 and 1. A score is a ranking signal, not a calibrated probability. The intended workflow is to audition suggested cuts. This model cannot guarantee intact words.

## Architecture

- Input is mono 16 kHz PCM. Each 32 ms periodic Hann window gives 48 mel bands and one level feature. The hop is 320 samples.
- A 32-channel convolution with kernel size 5 feeds five residual blocks with kernel size 3 and dilations of 1, 2, 4, 8 and 16. The final projection produces one sigmoid score.
- The noncausal receptive field spans 67 frames. The browser keeps 33 frames of context per side and accounts for the extra FFT samples at each boundary.
- Batch norms are folded into the exported kernels. The binary contains 23,425 little-endian float32 values (93,700 bytes) in kernel, input, output order followed by each layer's bias. The maximum difference from PyTorch on the five export checks was below 0.000002.
- SHA-256 of `vocalgap.bin` is `d0b2a9b5ff28356cc74aac6f72205e27c00091a97f16f54569e3b119cec0be4a`.

## Evaluation

The network was trained from scratch with 2,200 constructed 8-second examples from 1,100 source files. Development used 164 source clips. Selection used development frame F1 at a 0.5 threshold, choosing epoch 24 of 26. The relative RMS baseline's threshold was also selected on development data, at −16 dB relative to each scene's 95th percentile frame energy.

| Test group | Clips | Voice F1 | RMS F1 | Suggested cues near voice / all cues |
|---|---:|---:|---:|---:|
| Hindi read speech | 80 | 0.923 | 0.767 | 5 / 159 |
| Punjabi read speech | 80 | 0.932 | 0.774 | 4 / 169 |
| English read speech | 80 | 0.921 | 0.762 | 15 / 168 |
| Isolated sustained vowels | 40 | 0.902 | 0.755 | 11 / 98 |
| Pooled | 280 | 0.922 | 0.766 | 35 / 594 |

The 112,000 test frames are correlated within clips. Voice F1 uses energy-derived labels from the isolated foreground. A few scenes intentionally contain no foreground. For the edit test, a candidate counts as near voice if any proxy-positive frame falls within three frames of the proposed cue frame. The default selector uses a 0.35 threshold, 120 ms padding on internal edges and a minimum 400 ms gap. The RMS comparison returns 137 cues, 9 near voice. Coverage differs, so these counts alone cannot establish a preference between systems. See [all scores](https://github.com/ayuuxh2/vocalgap/blob/main/training/scores.json).

## Limitations

Speech and sustained vowel exercises are weak substitutes for mixed songs. The test uses generated backgrounds from the same recipe as training. It does not measure lyric accuracy, listener preference, beat alignment or the quality of a complete DJ mix. No previous private checkpoints, songs or embeddings are needed. Loud synths, backing voices, reverb, phase-cancelled stereo and breathy speech can confuse this model. Do not use it as a gate for sensitive recordings.

For source details, see the [data notes](https://github.com/ayuuxh2/vocalgap/blob/main/training/DATA.md). Weights use [CC BY 4.0](WEIGHTS-LICENSE.txt).
