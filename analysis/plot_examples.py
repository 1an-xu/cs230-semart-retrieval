# Qualitative figure for the progress report: per example, the painting with the best-matching view (sentence-tile head)
# of its 3 highest-weighted sentences (sentence aggregator), numbered; the sentences with their weights on the right.
# Usage: plot_examples.py <viz.json> <SemArt Images dir> <out.png> <idx:label;...>
import sys
import json
import textwrap
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as pa
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
R = {r["test_idx"]: r for r in json.load(open(sys.argv[1]))}
ex = [(int(k), l) for k, l in (e.split(":", 1) for e in sys.argv[4].split(";"))]
COL = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED = "#1f1f1e", "#6b6a64"


def box(v, w, h):  # view index -> (x0, y0, x1, y1) in image pixels
    if v == 0:
        return 0, 0, w, h
    g, k = (2, v - 1) if v <= 4 else (4, v - 5)
    j, i = divmod(k, g)
    return i * w / g, j * h / g, (i + 1) * w / g, (j + 1) * h / g


fig = plt.figure(figsize=(12, 4.1 * len(ex)))
gs = fig.add_gridspec(len(ex), 2, width_ratios=[1, 1.5], wspace=0.04, hspace=0.25)
for row, (i, label) in enumerate(ex):
    r = R[i]
    im = Image.open(f'{sys.argv[2]}/{r["file"]}')
    im.draft("RGB", (900, 900))
    im = im.convert("RGB")
    w, h = im.size
    ax = fig.add_subplot(gs[row, 0])
    ax.imshow(im)
    ax.axis("off")
    wt, cos = np.array(r["weight"]), np.array(r["view_cos"])
    top = np.argsort(-wt)[:3]
    for n, s in enumerate(top):
        x0, y0, x1, y1 = box(int(cos[s].argmax()), w, h)
        inset = 0.012 * min(w, h) * (n + 1)
        ax.add_patch(
            pa.Rectangle(
                (x0 + inset, y0 + inset),
                x1 - x0 - 2 * inset,
                y1 - y0 - 2 * inset,
                fill=False,
                lw=2.5,
                ec=COL[n],
            )
        )
        ax.text(
            x0 + inset + 0.015 * w,
            y0 + inset + 0.015 * h,
            str(n + 1),
            color="white",
            fontsize=11,
            weight="bold",
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc=COL[n], ec="none"),
        )
    tx = fig.add_subplot(gs[row, 1])
    tx.axis("off")
    tx.text(
        0,
        1,
        f'{label}\n{r["title"]}  ({r["author"].title()})',
        fontsize=11.5,
        weight="bold",
        color=INK,
        va="top",
        transform=tx.transAxes,
    )
    tx.text(
        0,
        0.86,
        f"{len(wt)} sentences; uniform weight would be {1 / len(wt):.2f}",
        fontsize=9.5,
        color=MUTED,
        va="top",
        transform=tx.transAxes,
    )
    y = 0.76
    for n, s in enumerate(top):
        body = textwrap.fill(r["sentences"][s], 92)
        lines = body.count("\n") + 1
        tx.text(
            0,
            y,
            f"{n + 1}",
            fontsize=10,
            color="white",
            weight="bold",
            va="top",
            transform=tx.transAxes,
            bbox=dict(boxstyle="round,pad=0.25", fc=COL[n], ec="none"),
        )
        tx.text(0.035, y, f"weight {wt[s]:.2f}", fontsize=9.5, color=MUTED, va="top", transform=tx.transAxes)
        tx.text(
            0.035, y - 0.065, body, fontsize=9.5, color=INK, va="top", transform=tx.transAxes, linespacing=1.3
        )
        y -= 0.065 + 0.062 * lines + 0.05
fig.savefig(sys.argv[3], dpi=170, bbox_inches="tight", facecolor="white")
print("saved", sys.argv[3])
