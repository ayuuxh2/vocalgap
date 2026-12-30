# Retrain on CPU

Run from the repository root. Store the source cache outside the checkout. See [data attribution and transformations](DATA.md). The two downloads need network access and several GB of temporary space.

```bash
python -m pip install -e . torch
python -m training.fetch_speech ../vg-data
python -m training.fetch_vowels ../vg-data
export OPENBLAS_NUM_THREADS=1
python -m training.examples ../vg-data ../vg-features
python -m training.fit ../vg-features ../vg-run
```

The output directory must be new. The training script selects an epoch using development data and checks its folded weights against PyTorch. It writes `vocalgap.bin` and `scores.json`. Test labels come from the clean foreground before mixing. See [the model card](../vocalgap/MODEL.md) for the limits of this test.

The reference run used Python 3.12, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.15.0 CPU on ARM64 and two PyTorch threads. Default seed 7031. Each split has its own generator seed. The fetchers save a per-file digest manifest beside the audio. File list checksums appear in [the results](scores.json). Different libraries or hardware can change exact floating point output.
