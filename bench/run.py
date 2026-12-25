# /// script
# requires-python = ">=3.10"
# ///
"""Runs the benchmark over the whole dataset.

    uv run bench/run.py              # 5 sessions, 3 runs per setting
    uv run bench/run.py 1 1          # sessions and runs per setting, for a quick test

Needs the images first: uv run data/fetch.py

Every image is run through the three edits with 1 to 10 goroutines. One CSV
file per session is written to bench/runs/. The full run takes a few hours;
leave the machine alone while it runs.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMGCLI = ROOT / "imgcli" / "imgcli"
DATASET = ROOT / "data" / "nasa" / "dataset"
MANIFEST = ROOT / "data" / "nasa" / "dataset.json"
RUNS = ROOT / "bench" / "runs"
COUNTS = "1,2,3,4,5,6,7,8,9,10"


def main():
    sessions = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    subprocess.run(["go", "build", "-o", "imgcli", "."], cwd=ROOT / "imgcli", check=True)
    entries = sorted(json.loads(MANIFEST.read_text()), key=lambda e: -e["width"] * e["height"])
    images = [DATASET / f"{e['id']}.jpg" for e in entries]
    images = [p for p in images if p.exists()]
    if not images:
        sys.exit("no images found: run data/fetch.py first")
    RUNS.mkdir(parents=True, exist_ok=True)
    for old in RUNS.glob("session_*.csv"):
        old.unlink()
    for k in range(1, sessions + 1):
        out = RUNS / f"session_{k}.csv"
        for i, image in enumerate(images, 1):
            print(f"session {k} of {sessions}: image {i} of {len(images)}, {image.name}", flush=True)
            done = subprocess.run([IMGCLI, "bench", "-edit", "stretch,sharpen,stars", "-n", COUNTS,
                                   "-csv", out, "-reps", str(reps), image], capture_output=True, text=True)
            if done.returncode != 0:
                print(f"  failed, skipping: {done.stderr.strip()[-300:]}", flush=True)


if __name__ == "__main__":
    main()
