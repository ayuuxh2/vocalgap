"""Make the project's synthetic spoken tutorial. Requires espeakng-loader and FFmpeg."""
import ctypes as c
from pathlib import Path
import subprocess

import espeakng_loader
import numpy as np
from scipy.signal import lfilter, resample_poly

RATE = 16000
LIB = c.CDLL(espeakng_loader.get_library_path())
CALLBACK = c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
audio = []


@CALLBACK
def on_audio(ptr, n, events):
    if bool(ptr) and n:
        audio.append(np.ctypeslib.as_array(ptr, shape=(n,)).astype(np.float32) / 32768.)
    return 0


def say(text, voice, rate):
    audio.clear()
    assert LIB.espeak_SetVoiceByName(voice.encode()) == 0
    LIB.espeak_SetParameter(1, rate, 0)
    data = text.encode("utf-8")
    status = LIB.espeak_Synth(c.c_char_p(data), c.c_size_t(len(data)+1), 0, 1, 0, 1, None, None)
    if status or not audio:
        raise RuntimeError(f"Could not synthesize speech: {status}")
    s = np.concatenate(audio)
    audible = np.flatnonzero(np.abs(s) > .002)
    x = s[max(0, audible[0]-400):audible[-1]+400]
    return resample_poly(x, RATE, source_rate)


if __name__ == "__main__":
    source_rate = LIB.espeak_Initialize(2, 0, str(Path(espeakng_loader.get_data_path()).parent).encode(), 0)
    if source_rate <= 0:
        raise RuntimeError("Could not initialize speech synthesizer")
    LIB.espeak_SetSynthCallback(on_audio)
    lines = [
        ("This is Vocal Gap. Listen closely.", "en-us", 150, 1.32),
        ("Did you hear that space?", "en-us+f3", 165, 1.82),
        ("Try a cut, right between two voices.", "en-us", 158, 1.26),
        ("क्या आपको ये आवाज़ सुनाई दी?", "hi", 150, 1.70),
        ("Now try your own recording.", "en-us+f3", 150, .38),
    ]
    parts = [np.zeros(int(.25*RATE))]
    for text, voice, speed, pause in lines:
        utterance = say(text, voice, speed)
        parts.extend((utterance * (.82 / max(abs(utterance))), np.zeros(round(pause*RATE))))
    sample = np.concatenate(parts)
    rng = np.random.default_rng(9891)
    room = lfilter([1.], [1., -.86], rng.standard_normal(len(sample)))
    sample += .008 * room / room.std()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "1",
                    "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", "48k",
                    str(Path(__file__).with_name("sample.mp3"))], input=sample.astype("<f4").tobytes(), check=True)
    print(f"{len(sample) / RATE:.2f}s spoken tutorial")
