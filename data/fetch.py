# /// script
# requires-python = ">=3.10"
# ///
"""Downloads the benchmark images listed in data/nasa/dataset.json.

    uv run data/fetch.py

The images are public Hubble and Webb gallery pictures (esahubble.org,
esawebb.org), about 1.4 GB in total. They go to data/nasa/dataset/, which is
not kept in git. Files that are already there are skipped.
"""
import json
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "nasa" / "dataset.json"
DATASET = HERE / "nasa" / "dataset"


def main():
    images = json.loads(MANIFEST.read_text())
    DATASET.mkdir(parents=True, exist_ok=True)
    failed = 0
    for i, image in enumerate(images, 1):
        path = DATASET / f"{image['id']}.jpg"
        megapixels = image["width"] * image["height"] / 1e6
        if path.exists():
            print(f"{i}/{len(images)} {path.name}: already here")
            continue
        print(f"{i}/{len(images)} {path.name} ({megapixels:.0f} MP)", flush=True)
        part = path.with_suffix(".part")
        try:
            request = urllib.request.Request(image["url"], headers={"User-Agent": "dataset-fetch"})
            with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out)
            part.rename(path)
        except Exception as error:  # keep going: one missing image should not stop the rest
            part.unlink(missing_ok=True)
            failed += 1
            print(f"  failed: {error}", file=sys.stderr)
    if failed:
        sys.exit(f"{failed} image(s) could not be downloaded; run again to retry")


if __name__ == "__main__":
    main()
