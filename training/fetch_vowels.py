"""Select isolated single-vowel exercises only, via HTTP ranges. See DATA.md."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

URL = "https://zenodo.org/records/1442513/files/VocalSet11.zip"
SIZE, DIRECTORY = 2077243579, 2076682133
SINGLE = re.compile(r"FULL/((?:fe)?male\d+)/long_tones/(straight|forte)/[a-z0-9_]+_[aeiou]\.wav")


def block(start, stop):
    """Refuse a server that ignores Range. Never download a full mixed-content archive."""
    for attempt in range(6):
        try:
            req = Request(URL, headers={"Range": f"bytes={start}-{stop-1}",
                                         "User-Agent": "VocalGap isolated vowels research/0.1"})
            with urlopen(req, timeout=60) as res:
                if res.status != 206 or res.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{SIZE}":
                    raise ValueError("Server did not return the requested slice")
                data = res.read(stop - start + 1)
                if len(data) != stop - start:
                    raise OSError("Partial response")
                return data
        except OSError as err:
            if attempt >= 5:
                raise
            backoff = 2 ** (attempt + 1)
            if isinstance(err, HTTPError) and err.code == 429:
                backoff = max(60, int(err.headers.get("Retry-After", 60)))
            time.sleep(backoff)


def fetch(root):
    root = root / "vowels"
    root.mkdir(parents=True, exist_ok=True)
    directory = block(DIRECTORY, SIZE)
    # Reading a standalone ZIP directory shifts member offsets by -DIRECTORY.
    archive = zipfile.ZipFile(io.BytesIO(directory))
    entries = sorted(archive.infolist(), key=lambda e: e.header_offset)
    batches = []
    for idx, info in enumerate(entries):
        match = SINGLE.fullmatch(info.filename)
        if not match:
            continue
        if info.file_size > 8_000_000 or info.header_offset >= 0:
            raise ValueError("Unexpected member size or offset")
        if not batches or idx != batches[-1][-1] + 1:
            batches.append([])
        batches[-1].append(idx)
    total = sum(map(len, batches))
    if total < 180:
        raise RuntimeError(f"Unexpected count of single vowels: {total}")
    files = {}
    for batch in batches:
        start = DIRECTORY + entries[batch[0]].header_offset
        end = batch[-1] + 1
        stop = DIRECTORY + entries[end].header_offset if end < len(entries) else DIRECTORY
        needed = []
        for i in batch:
            info = entries[i]
            path = root / Path(info.filename).name
            if path.exists() and zipfile.crc32(path.read_bytes()) == info.CRC:
                files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                needed.append(i)
        if not needed:
            continue
        # Isolated slice with the central directory, so ZipFile validates each member's CRC.
        data = block(start, stop)
        segment = io.BytesIO(data + directory)
        with zipfile.ZipFile(segment) as subset:
            for i in needed:
                info = entries[i]
                local = subset.getinfo(info.filename)
                local.header_offset = DIRECTORY + info.header_offset - start
                local._end_offset = len(data)
                sample = subset.read(local)
                path = root / Path(info.filename).name
                path.write_bytes(sample)
                files[path.name] = hashlib.sha256(sample).hexdigest()
        print(f"{len(files)}/{total} single vowels", flush=True)
        time.sleep(1)
    if len(files) != total:
        raise ValueError("Unexpected duplicate filenames")
    (root / "manifest.json").write_text(json.dumps(dict(url=URL, files=files), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    fetch(parser.parse_args().data)
