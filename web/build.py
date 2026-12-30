"""Embed all resources in a single offline HTML app. No package manager or CDN."""
import base64
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
html = (HERE / "template.html").read_text()
notices = (ROOT / "LICENSE").read_text() + "\n" + (ROOT / "vocalgap/WEIGHTS-LICENSE.txt").read_text()
html = html.replace("<head>", "<head>\n<!--\n" + notices + "\n-->")
for name, source in {"CSS": "style.css", "ENGINE": "engine.js", "WORKER": "worker.js", "APP": "app.js"}.items():
    html = html.replace(f"__{name}__", (HERE / source).read_text())
for name, path in {"MODEL": ROOT / "vocalgap" / "vocalgap.bin", "WASM": HERE / "core.wasm",
                   "LESSON": HERE / "sample.mp3"}.items():
    html = html.replace(f"__{name}__", base64.b64encode(path.read_bytes()).decode("ascii"))
dest = ROOT / "docs"
dest.mkdir(exist_ok=True)
(dest / ".nojekyll").write_text("")
(dest / "index.html").write_text(html)
print(f"Built offline app ({len(html.encode())} bytes)")
