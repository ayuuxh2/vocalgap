import argparse
import csv
import io
import json
from pathlib import Path
import sys

from . import __version__, analyze_file


def render(result, fmt="json", frames=False):
    if fmt == "json":
        return json.dumps(result.as_dict(frames=frames), indent=2) + "\n"
    if fmt == "labels":
        return "".join(f"{g.start:.6f}\t{g.end:.6f}\tGap {i:02d} at {g.cue:.3f}s\n"
                       for i, g in enumerate(result.gaps, 1))
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["start", "end", "cue", "score"])
    writer.writerows((g.start, g.end, g.cue, g.score) for g in result.gaps)
    return out.getvalue()


def main():
    p = argparse.ArgumentParser(prog="vocalgap", description="Find low-voice gaps in a local audio file.")
    p.add_argument("audio", type=Path)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-o", "--output", type=Path, help="write a new file (default stdout)")
    p.add_argument("--format", choices=("json", "csv", "labels"), default="json")
    p.add_argument("--frames", action="store_true", help="include 50 Hz voice scores in JSON")
    p.add_argument("--threshold", type=float, default=.35, help="maximum voice score (default .35)")
    p.add_argument("--minimum", type=float, default=.40, help="minimum gap in seconds")
    p.add_argument("--guard", type=float, default=.12, help="edge padding in seconds")
    args = p.parse_args()
    if args.frames and args.format != "json":
        p.error("--frames requires JSON output")
    try:
        result = analyze_file(args.audio, threshold=args.threshold, minimum=args.minimum, guard=args.guard)
        content = render(result, args.format, args.frames)
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="") as output:
                output.write(content)
        else:
            sys.stdout.write(content)
    except (ValueError, RuntimeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
