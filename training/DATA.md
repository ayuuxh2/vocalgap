# Training data and attribution

Both sources are credited under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Source audio is excluded from this repository.

- [FLEURS](https://huggingface.co/datasets/google/fleurs), Google, Alexis Conneau et al., [FLEURS paper](https://arxiv.org/abs/2205.12446). The fetcher reads the first 320 training, 48 development and 80 test utterances in the respective archives for Hindi, Punjabi and US English at revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. These are convenience subsets. They are not representative of every accent or recording condition.
- [VocalSet](https://doi.org/10.5281/zenodo.1442513), Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo. Only 200 isolated straight and forte long-vowel exercises from the included VocalSet11 archive are used. The scripts request exact file ranges. No song excerpts, arpeggios or scales are selected. The split holds out four singers for test and two for development, leaving 14 for training.

Utterances are trimmed, resampled, level-adjusted and placed into randomly timed slots with generated noise, non-melodic partials and transient interference. The target is the isolated foreground's short-term energy with small holes filled. The model receives only spectral features of the mixture. This approach supplies approximate activity targets without a lyric transcript.

The example in the browser is separate. It consists of original spoken prompts synthesized with [eSpeak NG](https://github.com/espeak-ng/espeak-ng) and generated room noise. No speaker recordings from either training corpus are bundled in the demo.
