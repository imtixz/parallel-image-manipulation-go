# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "opencv-python-headless", "matplotlib"]
# ///
"""Short EDA for the parallel image manipulation project.

Counts the pixels in every DIV2K image and the operations each of the four
edits (grayscale, Gaussian blur, Sobel, Canny) performs on them.

    uv run eda/eda.py

Writes eda/out/images.csv, eda/out/ops_per_pixel.csv, eda/out/summary.txt and
the figures in eda/figures/.
"""

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "DIV2K"
OUT = ROOT / "eda" / "out"
FIG = ROOT / "eda" / "figures"

# ---------------------------------------------------------------------------
# Algorithm parameters (the finalized choices)
# ---------------------------------------------------------------------------
BLUR_SIGMA = 2.0
BLUR_TAPS = 2 * int(np.ceil(3 * BLUR_SIGMA)) + 1  # 13: radius = 3 sigma
CANNY_SIGMA = 1.4
CANNY_TAPS = 5
CANNY_LOW, CANNY_HIGH = 50, 100  # on the Sobel gradient magnitude

# ---------------------------------------------------------------------------
# Operation-count model
#
# Each entry is the number of operations done for ONE unit of work:
#   read / write : memory accesses (one channel value)
#   mul, add     : multiplications, additions or subtractions
#   sqrt, cmp    : square roots, comparisons (abs and clamp count as cmp)
# ---------------------------------------------------------------------------
KINDS = ["read", "write", "mul", "add", "sqrt", "cmp"]
ARITH = ["mul", "add", "sqrt", "cmp"]


def ops(**kw):
    return {k: kw.get(k, 0) for k in KINDS}


def total(*parts):
    return {k: sum(p[k] for p in parts) for k in KINDS}


def times(p, n):
    return {k: v * n for k, v in p.items()}


# Y = 0.299 R + 0.587 G + 0.114 B
GRAY = ops(read=3, mul=3, add=2, write=1)


def conv1d(taps):
    """One 1-D convolution pass over one channel."""
    return ops(read=taps, mul=taps, add=taps - 1, write=1)


# Gx and Gy from the 8 neighbours (the centre weight is 0); the x2 weights
# are the 4 multiplications. Magnitude = sqrt(gx*gx + gy*gy).
SOBEL_GRADIENT = ops(read=8, mul=4, add=10)
MAGNITUDE = ops(mul=2, add=1, sqrt=1)

# Per pixel, every pixel -----------------------------------------------------
GRAYSCALE = GRAY
# Separable: horizontal pass + vertical pass, on each of R, G, B.
BLUR = times(conv1d(BLUR_TAPS), 2 * 3)
# What the same blur costs as one 2-D 13x13 kernel (for comparison only).
BLUR_2D = times(conv1d(BLUR_TAPS * BLUR_TAPS), 3)
SOBEL = total(GRAY, SOBEL_GRADIENT, MAGNITUDE, ops(cmp=1, write=1))  # clamp to 255

CANNY_STAGES_FIXED = {
    "1 grayscale": GRAY,
    "2 blur": times(conv1d(CANNY_TAPS), 2),
    # direction: |gx|, |gy|, two multiplies and three compares to pick 1 of 4
    "3 gradient": total(SOBEL_GRADIENT, MAGNITUDE, ops(cmp=5, mul=2, write=2)),
    # every pixel is tested against the low threshold
    "4 suppression": ops(read=1, cmp=1),
    # every pixel is tested once as a possible strong seed
    "5 hysteresis": ops(read=1, cmp=1),
}
# Canny, data dependent ------------------------------------------------------
# A candidate (magnitude >= low) reads its direction and two neighbours, is
# compared with both and with the high threshold, and its class is written.
CANNY_PER_CANDIDATE = ops(read=3, cmp=3, write=1)
# An edge pixel in the output has its 8 neighbours checked, and is written.
CANNY_PER_EDGE = ops(read=8, cmp=8, write=1)


def n_arith(p):
    return sum(p[k] for k in ARITH)


def n_mem(p):
    return p["read"] + p["write"]


# ---------------------------------------------------------------------------
# Per-image measurements
# ---------------------------------------------------------------------------
def measure(path_str):
    """Pixel counts for one image, plus the Canny counts that depend on content."""
    path = Path(path_str)
    img = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (CANNY_TAPS, CANNY_TAPS), CANNY_SIGMA).astype(np.float32)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ax, ay = np.abs(gx), np.abs(gy)

    candidate = mag >= CANNY_LOW
    pad = np.pad(mag, 1)

    def shifted(dy, dx):
        return pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]

    horizontal = ay <= 0.41421356 * ax
    vertical = ay >= 2.41421356 * ax
    diagonal = ~horizontal & ~vertical
    same_sign = (gx > 0) == (gy > 0)
    keep = np.zeros((h, w), bool)
    for mask, (dy, dx) in (
        (horizontal, (0, 1)),
        (vertical, (1, 0)),
        (diagonal & same_sign, (1, 1)),
        (diagonal & ~same_sign, (-1, 1)),
    ):
        keep |= mask & (mag >= shifted(dy, dx)) & (mag > shifted(-dy, -dx))
    thin = candidate & keep
    strong = thin & (mag >= CANNY_HIGH)

    # Hysteresis: keep every 8-connected group of thin pixels with a strong one.
    n_labels, labels = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
    has_strong = np.zeros(n_labels, bool)
    has_strong[labels[strong]] = True
    has_strong[0] = False
    edges = has_strong[labels]

    return {
        "file": path.name,
        "split": "train" if "train" in path.parent.name else "valid",
        "width": w,
        "height": h,
        "pixels": w * h,
        "file_bytes": path.stat().st_size,
        "canny_candidates": int(candidate.sum()),
        "canny_thin": int(thin.sum()),
        "canny_strong": int(strong.sum()),
        "canny_edges": int(edges.sum()),
    }


def load_rows():
    cache = OUT / "images.csv"
    if cache.exists() and "--recompute" not in sys.argv:
        with cache.open() as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in r:
                if k not in ("file", "split"):
                    r[k] = int(r[k])
        return rows
    paths = sorted(str(p) for p in DATA.glob("DIV2K_*_HR/*.jpeg"))
    if not paths:
        sys.exit(f"no images under {DATA}")
    with Pool() as pool:
        rows = pool.map(measure, paths, chunksize=8)
    bad = [p for p, r in zip(paths, rows) if r is None]
    if bad:
        sys.exit(f"could not read {len(bad)} images, e.g. {bad[0]}")
    with cache.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    col = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
    px, w, h = col("pixels"), col("width"), col("height")
    cand, edge = col("canny_candidates"), col("canny_edges")
    N = px.sum()
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    # ---- dataset ----------------------------------------------------------
    say("DATASET")
    say(f"images               {len(rows)}  (train {sum(r['split'] == 'train' for r in rows)}, "
        f"valid {sum(r['split'] == 'valid' for r in rows)})")
    say(f"total pixels         {N:,.0f}  ({N / 1e9:.3f} billion)")
    say(f"pixels per image     min {px.min():,.0f}  median {np.median(px):,.0f}  "
        f"mean {px.mean():,.0f}  max {px.max():,.0f}")
    say(f"megapixels           min {px.min() / 1e6:.2f}  median {np.median(px) / 1e6:.2f}  "
        f"max {px.max() / 1e6:.2f}")
    say(f"width                min {w.min():.0f}  median {np.median(w):.0f}  max {w.max():.0f}")
    say(f"height               min {h.min():.0f}  median {np.median(h):.0f}  max {h.max():.0f}")
    long_side = np.maximum(w, h)
    say(f"long side = 2040     {np.mean(long_side == 2040) * 100:.1f}% of images")
    say(f"landscape / portrait {int((w > h).sum())} / {int((w < h).sum())}  (square {int((w == h).sum())})")
    say(f"distinct sizes       {len({(r['width'], r['height']) for r in rows})}")
    say(f"files on disk        {col('file_bytes').sum() / 1e6:,.0f} MB JPEG; "
        f"decoded RGBA {N * 4 / 1e9:.1f} GB in total, {px.max() * 4 / 1e6:.1f} MB for the largest image")

    # ---- operations per pixel ----------------------------------------------
    cand_pp, edge_pp = cand / px, edge / px  # per image, per pixel
    canny_fixed = total(*CANNY_STAGES_FIXED.values())

    def canny_ops(c, e):
        """Canny op counts per pixel at candidate rate c and edge rate e."""
        return total(canny_fixed, times(CANNY_PER_CANDIDATE, c), times(CANNY_PER_EDGE, e))

    mean_c, mean_e = cand.sum() / N, edge.sum() / N  # pixel-weighted
    algos = {
        "Grayscale": GRAYSCALE,
        "Sobel": SOBEL,
        "Canny": canny_ops(mean_c, mean_e),
        "Gaussian blur": BLUR,
    }
    say()
    say("OPERATIONS PER PIXEL  (Canny at the dataset-wide candidate and edge rates)")
    say(f"{'algorithm':<16}" + "".join(f"{k:>8}" for k in KINDS) + f"{'arith':>9}{'memory':>9}{'total':>9}")
    with (OUT / "ops_per_pixel.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["algorithm", *KINDS, "arithmetic", "memory", "total", "dataset_total_ops"])
        for name, p in algos.items():
            a, m = n_arith(p), n_mem(p)
            say(f"{name:<16}" + "".join(f"{p[k]:>8.2f}" for k in KINDS) + f"{a:>9.2f}{m:>9.2f}{a + m:>9.2f}")
            wr.writerow([name, *(round(p[k], 3) for k in KINDS), round(a, 3), round(m, 3),
                         round(a + m, 3), round((a + m) * N)])
    b2 = n_arith(BLUR_2D) + n_mem(BLUR_2D)
    b1 = n_arith(BLUR) + n_mem(BLUR)
    say(f"(the same blur as one 2-D {BLUR_TAPS}x{BLUR_TAPS} kernel: {b2} per pixel, {b2 / b1:.1f}x the separable form)")

    say()
    say("OPERATIONS OVER THE WHOLE DATASET  (arithmetic + memory)")
    for name, p in algos.items():
        t = n_arith(p) + n_mem(p)
        say(f"{name:<16}{t * N / 1e9:>8.1f} billion   median image {t * np.median(px) / 1e6:>7.1f} million")

    # ---- Canny: the data-dependent part ------------------------------------
    say()
    say("CANNY: CONTENT-DEPENDENT WORK")
    pct = lambda a: f"min {a.min() * 100:.2f}%  median {np.median(a) * 100:.2f}%  max {a.max() * 100:.2f}%"
    say(f"candidates (>= low)  {pct(cand_pp)}   of the image's pixels")
    say(f"edge pixels (output) {pct(edge_pp)}")

    stage_tot = {}
    for name, p in CANNY_STAGES_FIXED.items():
        stage_tot[name] = n_arith(p) + n_mem(p)
    stage_tot["4 suppression"] += (n_arith(CANNY_PER_CANDIDATE) + n_mem(CANNY_PER_CANDIDATE)) * mean_c
    stage_tot["5 hysteresis"] += (n_arith(CANNY_PER_EDGE) + n_mem(CANNY_PER_EDGE)) * mean_e
    all_stages = sum(stage_tot.values())
    say("stage share of Canny operations (dataset-wide):")
    for name, v in stage_tot.items():
        say(f"  {name:<15}{v:>7.2f} ops/pixel  {v / all_stages * 100:>5.1f}%")

    # Serial fraction per image: hysteresis ops / all Canny ops.
    cost = lambda p: n_arith(p) + n_mem(p)
    hyst = cost(CANNY_STAGES_FIXED["5 hysteresis"]) + cost(CANNY_PER_EDGE) * edge_pp
    full = cost(canny_fixed) + cost(CANNY_PER_CANDIDATE) * cand_pp + cost(CANNY_PER_EDGE) * edge_pp
    serial = hyst / full
    canny_range = (full.min(), np.median(full), full.max())
    say(f"Canny ops/pixel      min {canny_range[0]:.1f}  median {canny_range[1]:.1f}  max {canny_range[2]:.1f}")
    say(f"serial fraction      min {serial.min() * 100:.1f}%  median {np.median(serial) * 100:.1f}%  "
        f"max {serial.max() * 100:.1f}%   (hysteresis share of operations)")
    amdahl = lambda s, n: 1 / (s + (1 - s) / n)
    say("Amdahl ceiling by operation count (median image / worst image):")
    for n in (2, 4, 8, 10, 16):
        say(f"  n = {n:<3} {amdahl(np.median(serial), n):>5.2f}x / {amdahl(serial.max(), n):>5.2f}x   (ideal {n}x)")

    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")

    plots(rows, px, w, h, algos, edge_pp, serial, amdahl)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"


def style(ax, grid="y"):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)


def plots(rows, px, w, h, algos, edge_pp, serial, amdahl):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "figure.dpi": 160})

    # 1. dataset: pixels per image, and image shapes
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.hist(px / 1e6, bins=30, color=BLUE, edgecolor="white", linewidth=1)
    a.axvline(np.median(px) / 1e6, color=INK, linewidth=1, linestyle="--")
    a.annotate(f"median {np.median(px) / 1e6:.2f} MP", (np.median(px) / 1e6, a.get_ylim()[1]),
               xytext=(-6, -4), textcoords="offset points", ha="right", va="top", color=INK, fontsize=9)
    a.set_xlabel("megapixels per image")
    a.set_ylabel("images")
    style(a)
    title(a, "Pixels per image")
    b.scatter(w, h, s=18, color=BLUE, alpha=0.45, edgecolors="white", linewidths=0.4)
    b.set_xlabel("width (px)")
    b.set_ylabel("height (px)")
    b.set_xlim(0, 2200)
    b.set_ylim(0, 2200)
    b.set_aspect("equal")
    style(b, grid="both")
    title(b, "Image shapes: the long side is 2040 px")
    fig.tight_layout()
    fig.savefig(FIG / "1_dataset_pixels.png", facecolor="white")
    plt.close(fig)

    # 2. operations per pixel, by algorithm
    names = list(algos)[::-1]
    arith = [n_arith(algos[n]) for n in names]
    mem = [n_mem(algos[n]) for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(names))
    ax.barh(y, arith, height=0.5, color=BLUE, label="arithmetic and comparisons", edgecolor="white", linewidth=1.5)
    ax.barh(y, mem, left=arith, height=0.5, color=ORANGE, label="memory reads and writes", edgecolor="white", linewidth=1.5)
    for i, (x1, x2) in enumerate(zip(arith, mem)):
        ax.text(x1 + x2 + 3, i, f"{x1 + x2:.0f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(y, names, color=INK, fontsize=10)
    ax.set_xlabel("operations per pixel")
    ax.set_xlim(0, (arith[0] + mem[0]) * 1.12)
    style(ax, grid="x")
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK2)
    title(ax, "Operations per pixel")
    fig.tight_layout()
    fig.savefig(FIG / "2_ops_per_pixel.png", facecolor="white")
    plt.close(fig)

    # 3. Canny: edge density, and the speedup ceiling it implies
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.hist(edge_pp * 100, bins=30, color=BLUE, edgecolor="white", linewidth=1)
    a.set_xlabel("edge pixels in the Canny output (% of the image)")
    a.set_ylabel("images")
    style(a)
    title(a, "Edge density varies a lot between images")
    n = np.arange(1, 17)
    b.plot(n, n, color=AXIS, linewidth=1.5, linestyle="--")
    b.fill_between(n, amdahl(serial.max(), n), amdahl(serial.min(), n), color=BLUE, alpha=0.18, linewidth=0)
    b.plot(n, amdahl(np.median(serial), n), color=BLUE, linewidth=2)
    b.annotate("ideal: grayscale, blur and\nSobel have no serial stage", (13, 13), xytext=(-8, 4),
               textcoords="offset points", ha="right", va="bottom", color=INK2, fontsize=9)
    b.annotate(f"Canny, median image\n(band: all {len(rows)} images)", (16, amdahl(serial.max(), 16)),
               xytext=(-4, -22), textcoords="offset points", ha="right", va="top", color=INK, fontsize=9)
    b.set_xlabel("goroutines")
    b.set_ylabel("speedup ceiling (Amdahl)")
    b.set_xlim(1, 16)
    b.set_ylim(1, 16)
    b.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16])
    style(b, grid="both")
    title(b, "Speedup ceiling from operation counts")
    fig.tight_layout()
    fig.savefig(FIG / "3_canny_serial_fraction.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
