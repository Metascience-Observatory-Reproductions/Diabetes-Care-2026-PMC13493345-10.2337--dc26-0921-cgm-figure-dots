"""Overlay the generated dot times on Figure 1 of the article PDF.

Writes overlays/figure_1_overlay.png (left: the figure as published; right: the same crop with markers) and
overlays/figure_1_zoom_M+6.png (a close-up of the M+6 panel). Markers:
  - red ring: a plotted dot whose time of day replay.py reproduces;
  - black +: the generated time, at the dot's own height (the time axis is calibrated on the hourly grid lines);
  - grey ring: a plotted dot that is not reproduced (isolated dots at whole minutes, and unmatched draws);
  - a small vertical label on each reproduced window: draws and window bounds in minutes after 00:00.
Needs PyMuPDF, NumPy and matplotlib. Run extract_figure_points.py and replay.py first (they write the CSV files).
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import PANELS, POINTS  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.2337--dc26-0921.pdf"
OUT = HERE / "overlays"
ZOOM = 6  # pixels per pt of the PDF page


def render(page, clip, zoom=ZOOM):
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def draw(ax, img, clip, points, gen_x, groups, zoom, label_size):
    ax.imshow(img, extent=(clip.x0, clip.x1, clip.y1, clip.y0), interpolation="lanczos")
    ax.set_xlim(clip.x0, clip.x1)
    ax.set_ylim(clip.y1, clip.y0)
    ax.axis("off")
    r_ring = 1.9
    for p in points:
        if not (clip.x0 < p["x"] < clip.x1 and clip.y0 < p["y"] < clip.y1):
            continue
        col = "#d62728" if p["key"] in gen_x else "#808080"
        ax.add_patch(plt.Circle((p["x"], p["y"]), r_ring, fill=False, ec=col, lw=0.9 * zoom / 6 * 1.5))
        if p["key"] in gen_x:
            ax.plot([gen_x[p["key"]]], [p["y"]], marker="+", color="black", ms=3.2 * zoom / 6 * 1.5,
                    mew=0.5 * zoom / 6 * 1.5, ls="none")
    for (x, y0, text) in groups:
        if clip.x0 < x < clip.x1 and clip.y0 < y0 < clip.y1:
            ax.text(x, y0, text, rotation=90, ha="center", va="top", fontsize=label_size, color="#1f1f8f",
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.2))


def main():
    OUT.mkdir(exist_ok=True)
    page = fitz.open(str(PDF))[1]
    # time axis calibration: hourly grid lines
    ax_rows = list(csv.reader(open(HERE / "axes.csv")))
    grid = [(float(r[0]) * 60, float(r[1])) for r in ax_rows[1:26]]
    b, a = np.polyfit([g[0] for g in grid], [g[1] for g in grid], 1)           # x_pt = a + b * minutes
    panel_top = {r[0]: float(r[1]) for r in ax_rows[28:]}
    pts = list(csv.DictReader(open(POINTS)))
    gen = {(r["panel"], int(r["dot"])): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    points = [{"key": (r["panel"], int(r["dot"])), "x": float(r["x_pt"]), "y": float(r["y_pt"])} for r in pts]
    gen_x = {k: a + b * float(g["generated"]) for k, g in gen.items()}
    dmax_min = max(abs(float(g["diff"])) for g in gen.values())
    dmax_pt = max(abs(gen_x[k] - float(next(r for r in pts if (r["panel"], int(r["dot"])) == k)["x_pt"]))
                  for k in gen_x)
    # window labels: stream positions and bounds, drawn at the top of the panel
    groups, pos_of = [], {}
    for panel, (seed, wins) in PANELS.items():
        pos = 0
        for first, last, lo, hi, *extra in wins:
            n = extra[0] if (extra and lo is None) else last - first + 1
            if lo is not None:
                xs = [float(next(r for r in pts if r["panel"] == panel and int(r["dot"]) == d)["x_pt"])
                      for d in range(first, last + 1)]
                groups.append((float(np.mean(xs)), panel_top[panel] + 1.0,
                               f"draws {pos}-{pos + n - 1}: {lo}+{hi - lo}u"))
            pos += n
    n_rep, n_all = len(gen), len(points)
    clip = fitz.Rect(96, 60, 488, 362)
    img = render(page, clip)
    fig, axs = plt.subplots(1, 2, figsize=(2 * clip.width * ZOOM / 300, clip.height * ZOOM / 300 + 0.8), dpi=300)
    draw(axs[0], img, clip, [], {}, [], ZOOM, 3.6)
    axs[0].set_title("Figure 1 as published", fontsize=9)
    draw(axs[1], img, clip, points, gen_x, groups, ZOOM, 3.0)
    axs[1].set_title(f"Figure 1: {n_rep} of {n_all} dots reproduced by np.random.seed(42..46); uniform()", fontsize=9)
    handles = [Line2D([], [], marker="o", mfc="none", mec="#d62728", ls="none", ms=6, label="published dot reproduced"),
               Line2D([], [], marker="+", color="black", ls="none", ms=6, label="generated time (at the dot's height)"),
               Line2D([], [], marker="o", mfc="none", mec="#808080", ls="none", ms=6, label="dot not reproduced")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.004, f"largest |published - generated| in the figure: {dmax_min:.4f} min ({dmax_pt:.4f} pt)",
             ha="center", fontsize=7)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.10, wspace=0.01)
    fig.savefig(OUT / "figure_1_overlay.png")
    plt.close(fig)

    # close-up of the densest panel (M+6)
    zc = fitz.Rect(205, 138, 440, 194)
    zz = 14
    zimg = render(page, zc, zz)
    fig, axs = plt.subplots(2, 1, figsize=(zc.width * zz / 300, 2 * zc.height * zz / 300 + 0.7), dpi=300)
    draw(axs[0], zimg, zc, [], {}, [], zz, 6)
    draw(axs[1], zimg, zc, points, gen_x, groups, zz, 5)
    n_m6 = sum(1 for k in gen if k[0] == "M+6")
    axs[1].set_title(f"Panel M+6: {n_m6} of 106 dots reproduced by np.random.seed(43); uniform()", fontsize=9)
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.07, hspace=0.12)
    fig.savefig(OUT / "figure_1_zoom_M+6.png")
    plt.close(fig)
    print(f"wrote overlays/figure_1_overlay.png and overlays/figure_1_zoom_M+6.png "
          f"({n_rep} of {n_all} dots reproduced; largest difference {dmax_min:.4f} min)")


if __name__ == "__main__":
    main()
