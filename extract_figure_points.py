"""Read the plotted dots of Figure 1 (page 2 of the article PDF) and convert their horizontal
position to clock time.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.2337--dc26-0921.pdf (open access, not redistributed with this repository).
Writes two CSV files that the other scripts read:

  axes.csv            the 25 hourly vertical grid lines of the time axis (PDF x coordinate, hour of day), and the
                      top and bottom of each panel and of its grey target-glucose band (70-180 mg/dL per the caption)
  <name>.csv          one row per plotted dot: panel, dot number, PDF x and y (pt), time of day in minutes,
                      and the y of the drawn blue curve at the dot's x

How it works. The figure has five panels (M+2, M+6, M+10, M+14, M+21), each 24 h wide. Every small circle is a
filled and outlined circle (eight Bezier curves, 2.0 pt wide); its centre is the centre of its bounding box.
The time axis is calibrated on the 25 vertical grid lines (one per hour, 00:00 on the left edge of the panels,
24:00 on the right edge): minutes = a + b * x_pt, fitted by least squares. The letters of the axis labels are
outlines, not text, so the hour of each grid line is its rank from the left; the solid (not dotted) lines are
06:00, 12:00 and 18:00 in the printed figure. The blue curve of each panel is a polyline; `curve_y_pt` is its
y at the dot's x by linear interpolation.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.2337--dc26-0921.pdf"
OUT = HERE / "Diabetes-Care-2026-PMC13493345-10.2337--dc26-0921-cgm-figure-dots.csv"
AXES = HERE / "axes.csv"
PAGE = 2
PANELS = ["M+2", "M+6", "M+10", "M+14", "M+21"]
BLUE = (0.288, 0.440, 0.625)


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    dots, grid, curves, borders, bands = [], set(), [], set(), []
    order = 0
    for d in page.get_drawings(extended=True):
        if "rect" not in d:
            continue
        order += 1
        r = d["rect"]
        ops = "".join(it[0] for it in d["items"])
        if d["type"] == "fs" and ops == "c" * 8 and abs(r.width - 2) < 0.2 and abs(r.height - 2) < 0.2:
            dots.append((order, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d["type"] == "s" and r.width == 0 and 54 < r.height < 56 and d["color"] != (0.0, 0.0, 0.0):
            grid.add(round(r.x0, 3))
        elif d["type"] == "f" and d["fill"] and abs(d["fill"][0] - 0.898) < 0.001 and r.width > 360:
            bands.append((round(r.y0, 3), round(r.y1, 3)))
        elif d["type"] == "s" and r.height == 0 and r.width > 360 and d["color"] == (0.0, 0.0, 0.0):
            borders.add(round(r.y0, 3))
        elif d["type"] == "s" and r.width > 360 and d["color"] and all(abs(a - b) < 0.001 for a, b in zip(d["color"], BLUE)):
            pts = [(d["items"][0][1].x, d["items"][0][1].y)] + [(it[2].x, it[2].y) for it in d["items"]]
            curves.append(np.array(pts))
    grid = sorted(grid)
    borders = sorted(borders)
    assert len(bands) == 5 and len(grid) == 25 and len(borders) == 6 and len(curves) == 5 and len(dots) == 230, \
        (len(grid), len(borders), len(curves), len(dots))
    hours = np.arange(25)
    b, a = np.polyfit(grid, hours * 60.0, 1)
    print(f"time axis: minutes = {a:.4f} + {b:.6f} * x_pt; largest grid-line residual "
          f"{np.abs(a + b * np.array(grid) - hours * 60).max():.4f} min")
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hour", "grid_x_pt"])
        for h, x in zip(hours, grid):
            w.writerow([int(h), f"{x:.3f}"])
        w.writerow([])
        w.writerow(["panel", "top_y_pt", "bottom_y_pt", "target_band_top_y_pt", "target_band_bottom_y_pt"])
        for p, t, bt, (b0, b1) in zip(PANELS, borders[:-1], borders[1:], sorted(bands)):
            w.writerow([p, f"{t:.3f}", f"{bt:.3f}", f"{b0:.3f}", f"{b1:.3f}"])
    rows, count = [], {p: 0 for p in PANELS}
    for order, x, y in dots:
        k = int(np.searchsorted(borders, y)) - 1
        panel = PANELS[k]
        count[panel] += 1
        c = curves[k]
        cy = float(np.interp(x, c[:, 0], c[:, 1]))
        t = a + b * x
        rows.append({"panel": panel, "dot": count[panel], "draw_order": order, "x_pt": f"{x:.4f}",
                     "y_pt": f"{y:.4f}", "time_min": f"{t:.4f}", "curve_y_pt": f"{cy:.4f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.name}: {len(rows)} dots; per panel {count}; wrote {AXES.name}")


if __name__ == "__main__":
    main()
