# Build the offline page

```bash
python web/build.py
```

Open `docs/index.html` locally. The page contains all the resources it needs. Use a modern browser with WebAssembly, canvas, Web Audio and web workers.

To rebuild the DSP module, install Zig 0.14.1 and run `sh web/compile.sh`. To regenerate the optional spoken demonstration, install `espeakng-loader==0.2.4`, NumPy, SciPy and FFmpeg, then run `python web/sample.py`. Repeat the page build after changing any inputs.

The browser accepts formats its decoder supports. It limits inputs to 180 MB and 20 minutes. A decoded track can use far more memory than the original file, so start with short clips on a phone. Both playback and analysis stay on the device. The source links in the help panel open external sites only when clicked.
