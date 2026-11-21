"""Regenerate the horizontal positions (time of day) of the plotted dots of Figure 1 with NumPy and compare.

For each of the five CGM panels, np.random.seed(S) is called once (S = 42, 43, 44, 45, 46 for M+2, M+6, M+10,
M+14, M+21). The dots of the panel are then drawn window by window, in order, with
np.random.uniform(lo, hi, n): lo and hi are whole minutes after midnight, n is the number of dots of the window.
Dots outside any window (isolated dots at whole-minute times) use no draws. Draws that no window explains are
consumed but not compared.

Reads the dots read out of the article PDF by extract_figure_points.py (`<name>.csv`), writes compare.csv
(published = time in minutes read off the figure, generated = the generator's output, diff = published - generated)
and exits non-zero unless every compared dot agrees within TOL_MIN (see below).

Run:  python replay.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Diabetes-Care-2026-PMC13493345-10.2337--dc26-0921-cgm-figure-dots.csv"

# The PDF stores coordinates to 0.001 pt and the time axis is 0.2559 pt per minute, so one minute of time is
# known to about +-0.002 min from rounding plus +-0.002 min from the grid-line calibration. 0.005 min = 0.0013 pt.
TOL_MIN = 0.005

# panel: (seed, [(first dot, last dot, lo minute, hi minute), ...]); dots are numbered from 1 within the panel in the
# order the PDF draws them. lo = hi = None: draws consumed by dots that no window explains (not compared); a fifth
# number, where present, is the number of draws that stretch consumed when it is not the number of dots.
PANELS = {
    "M+2": (42, [(5, 14, 990, 1025), (15, 18, 1055, 1070), (19, 23, 1080, 1110), (24, 35, 1115, 1155),
                 (36, 40, 1205, 1262)]),
    "M+6": (43, [(5, 29, 435, 555), (30, 34, 620, 650), (35, 69, 750, 905), (70, 89, 930, 1025),
                 (90, 94, 1050, 1090), (95, 100, 1130, 1170), (101, 106, 1180, 1280)]),
    "M+10": (44, [(3, 11, 750, 810), (12, 14, 820, 845), (15, 17, 900, 945), (19, 20, None, None),
                  (21, 22, 1125, 1145), (23, 27, 1165, 1200)]),
    "M+14": (45, [(1, 2, 465, 480), (3, 5, 805, 830), (6, 7, 850, 860), (8, 12, 865, 900), (13, 16, 910, 930)]),
    "M+21": (46, [(1, 3, 20, 35), (5, 9, 380, 395), (11, 13, 530, 578), (16, 18, 693, 718), (20, 21, 775, 788),
                  (22, 23, 805, 810), (24, 26, 845, 875), (28, 28, None, None, 2), (29, 31, 965, 980)]),
}


def main():
    pts = {(r["panel"], int(r["dot"])): r for r in csv.DictReader(open(POINTS, encoding="utf-8"))}
    out, unmatched = [], {}
    for panel, (seed, windows) in PANELS.items():
        np.random.seed(seed)
        pos = 0
        for first, last, lo, hi, *extra in windows:
            n = last - first + 1
            if lo is None:
                n = extra[0] if extra else n
                np.random.random_sample(n)
                unmatched[panel] = unmatched.get(panel, 0) + n
                pos += n
                continue
            gen = np.random.uniform(lo, hi, n)
            for i in range(n):
                dot = first + i
                pub = float(pts[(panel, dot)]["time_min"])
                d = pub - gen[i]
                out.append({"panel": panel, "dot": dot, "stream_position": pos + i,
                            "window": f"{lo}-{hi}", "x_pt": pts[(panel, dot)]["x_pt"],
                            "published": repr(round(pub, 4)), "generated": repr(float(gen[i])),
                            "diff": "0" if d == 0 else f"{d:.2e}", "_d": abs(d)})
            pos += n
    ok = [r["_d"] <= TOL_MIN for r in out]
    for r in out:
        r.pop("_d")
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for panel in PANELS:
        rows = [(r, k) for r, k in zip(out, ok) if r["panel"] == panel]
        print(f"{panel}: seed {PANELS[panel][0]}, {sum(k for _, k in rows)} of {len(rows)} dots reproduced"
              + (f" ({unmatched[panel]} more draws not matched)" if panel in unmatched else ""))
    dmax = max(abs(float(r["diff"])) for r in out)
    n_ok = sum(ok)
    print(f"largest |published - generated| = {dmax:.4f} min (tolerance {TOL_MIN} min)")
    print(f"{n_ok} of {len(out)} dots reproduced (time of day within {TOL_MIN} min of the generated draw)")
    sys.exit(0 if n_ok == len(out) else 1)


if __name__ == "__main__":
    main()
