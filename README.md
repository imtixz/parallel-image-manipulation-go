# Parallel image manipulation in Go

A command-line tool, `imgcli`, that edits very large images by splitting the
rows between goroutines, and a benchmark that measures how much faster each
edit gets with more goroutines.

Three edits, each a different parallel pattern:

| Edit | Command | Pattern |
|---|---|---|
| Contrast stretch | `imgcli stretch` | per-goroutine histograms, merged, then a parallel remap |
| Sharpen (unsharp mask) | `imgcli sharpen` | each pixel reads its neighbours, writes only its own row |
| Star count | `imgcli stars` | label blobs per strip in parallel, then stitch the borders on one core |

## Build

    cd imgcli && go build -o imgcli .

## Use

    imgcli stretch -n 8 -o out.jpg in.jpg
    imgcli sharpen -n 8 -o out.jpg in.jpg
    imgcli stars   -n 8 -o mask.png in.jpg
    imgcli bench -edit stretch,sharpen,stars -n 1,2,4,8 -reps 3 -csv timings.csv in.jpg

`-n` is the number of goroutines. `bench` checks that the output is identical
at every goroutine count, and records clock time, CPU time and memory for the
process.

## Dataset and benchmark

    uv run data/fetch.py    # downloads the 93 images listed in data/nasa/dataset.json (about 1.4 GB)
    uv run bench/run.py     # every image, every edit, 1 to 10 goroutines; writes bench/runs/*.csv

The images are public Hubble and Webb gallery pictures (NASA, ESA, CSA, STScI),
from esahubble.org and esawebb.org. They are not stored in this repository.
