"""Fetch a reproducible subset of spoken FLEURS utterances, without extracting arbitrary paths."""

import argparse
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import time
from urllib.request import Request, urlopen

from scipy.io import wavfile

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGUAGES = ("hi_in", "pa_in", "en_us")
LIMITS = {"train": 320, "dev": 48, "test": 80}


def fetch(root, lang, split):
    path = root / "speech" / split / lang
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "manifest.json"
    url = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/{lang}/audio/{split}.tar.gz"
    expected = LIMITS[split]
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["url"] == url and len(old["files"]) == expected and all(
            hashlib.sha256((path / f).read_bytes()).hexdigest() == h for f, h in old["files"].items()
        ):
            return
    for attempt in range(4):
        files = {}
        try:
            req = Request(url, headers={"User-Agent": "VocalGap reproduction 0.1"})
            with urlopen(req, timeout=80) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
                for member in tar:
                    name = Path(member.name).name
                    if not member.isfile() or not re.fullmatch(r"[0-9]+\.wav", name):
                        continue
                    if not 0 < member.size < 12_000_000 or name in files:
                        raise ValueError(f"Unexpected entry in {split}/{lang}")
                    data = tar.extractfile(member).read()
                    sr, audio = wavfile.read(io.BytesIO(data))
                    if sr != 16000 or audio.ndim != 1:
                        raise ValueError(f"Unexpected audio in {name}")
                    files[name] = hashlib.sha256(data).hexdigest()
                    (path / name).write_bytes(data)
                    if len(files) == expected:
                        break
            if len(files) != expected:
                raise ValueError(f"Incomplete split {split}/{lang}: {len(files)}")
            manifest.write_text(json.dumps(dict(url=url, files=files), indent=2) + "\n")
            print(f"{split}/{lang}  {len(files)} clips", flush=True)
            return
        except (EOFError, OSError, tarfile.TarError) as error:
            if attempt == 3:
                raise
            print(f"Retry {lang}/{split}: {type(error).__name__}", flush=True)
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(fetch, args.data, lang, split) for split in LIMITS for lang in LANGUAGES]
        for job in jobs:
            job.result()
