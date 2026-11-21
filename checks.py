"""Consistency checks for Figure 1 that need no generator beyond NumPy's own seeded streams.

Run:  python checks.py        (about one minute; the seed scan in check 5 is the slow part)
"""

import csv
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from replay import PANELS, POINTS, TOL_MIN

HERE = Path(__file__).resolve().parent
pts = list(csv.DictReader(open(POINTS, encoding="utf-8")))
P = {(r["panel"], int(r["dot"])): r for r in pts}
axes_rows = list(csv.reader(open(HERE / "axes.csv")))
bands = {r[0]: (float(r[3]), float(r[4])) for r in axes_rows[28:]}
PT_PER_MIN = 368.442 / 1440

def windows_with_draws():
    """(panel, first, last, lo, hi, seed, stream start) for every window with draws, including unmatched ones."""
    out = []
    for panel, (seed, wins) in PANELS.items():
        pos = 0
        for first, last, lo, hi, *extra in wins:
            out.append((panel, first, last, lo, hi, seed, pos))
            pos += extra[0] if extra else last - first + 1
    return out

W = windows_with_draws()
print("1. Window bounds are whole minutes (free fit of each window, no rounding imposed)")
worst = 0.0
n_win = 0
for panel, first, last, lo, hi, seed, pos in W:
    if lo is None or last - first + 1 < 3:
        continue
    u = np.random.RandomState(seed).random_sample(pos + last - first + 1)[pos:]
    t = np.array([float(P[(panel, d)]["time_min"]) for d in range(first, last + 1)])
    b, a = np.polyfit(u, t, 1)
    worst = max(worst, abs(a - lo), abs(a + b - hi))
    n_win += 1
print(f"   {n_win} windows with 3 or more dots: free-fit start and end differ from the whole minutes in the table "
      f"(replay.py) by at most {worst:.4f} min")
n2 = sum(1 for w in W if w[3] is not None and w[2] - w[1] + 1 == 2)
print(f"   {n2} windows with 2 dots: for these the whole-minute bounds are the only constraint "
      f"(two dots fit any straight line); the chance that both bounds of one such window come out within 0.01 min "
      f"of whole minutes is about {(0.02) ** 2:.0e}")

print("2. Isolated dots (no draw) sit at whole minutes of the day")
inwin = {(w[0], d) for w in W for d in range(w[1], w[2] + 1)}
iso = [(r["panel"], int(r["dot"]), float(r["time_min"])) for r in pts if (r["panel"], int(r["dot"])) not in inwin]
dev = [abs(t - round(t)) for _, _, t in iso]
print(f"   {len(iso)} dots belong to no window; {sum(d < 0.01 for d in dev)} of them are within 0.01 min of a whole "
      f"minute (about {len(iso) * 0.02:.1f} expected by chance)")
drawn_t = [float(P[(w[0], d)]["time_min"]) for w in W if w[3] is not None for d in range(w[1], w[2] + 1)]
nint = sum(abs(t - round(t)) < 0.01 for t in drawn_t)
print(f"   of the {len(drawn_t)} dots reproduced by a draw, {nint} lie within 0.01 min of a whole minute "
      f"(about {len(drawn_t) * 0.02:.1f} expected by chance)")

print("3. Same windows, draws shifted along the stream")
for shift in (1, 2, 50):
    ok = tot = 0
    for panel, first, last, lo, hi, seed, pos in W:
        if lo is None:
            continue
        n = last - first + 1
        g = lo + (hi - lo) * np.random.RandomState(seed).random_sample(pos + n + shift)[pos + shift:]
        t = np.array([float(P[(panel, d)]["time_min"]) for d in range(first, last + 1)])
        ok += int((np.abs(t - g) <= TOL_MIN).sum())
        tot += n
    print(f"   shifted by {shift}: {ok} of {tot} dots within {TOL_MIN} min")

print("4. Same windows, other seeds")
ok = 0
for seed in range(0, 200):
    for panel, (s0, wins) in PANELS.items():
        if seed == s0:
            continue
        rs = np.random.RandomState(seed)
        for first, last, lo, hi, *extra in wins:
            n = last - first + 1
            if lo is None:
                rs.random_sample(extra[0] if extra else n)
                continue
            g = rs.uniform(lo, hi, n)
            t = np.array([float(P[(panel, d)]["time_min"]) for d in range(first, last + 1)])
            ok += int((np.abs(t - g) <= TOL_MIN).sum())
print(f"   seeds 0-199 except the panel's own: {ok} dots within {TOL_MIN} min (summed over all panels and windows)")

print("5. Scan of seeds 0-999: any 5 consecutive dots whose x positions are a straight-line image of 5 consecutive draws")
x = np.array([float(r["x_pt"]) for r in pts])
hits = {}
for seed in range(1000):
    s = np.random.RandomState(seed).random_sample(300)
    Wd = sliding_window_view(s, 5)
    Wc = Wd - Wd.mean(1, keepdims=True)
    Wn = Wc / np.linalg.norm(Wc, axis=1, keepdims=True)
    for i in range(len(x) - 4):
        a = x[i:i + 5]
        ac = a - a.mean()
        if np.linalg.norm(ac) < 1e-9:
            continue
        for j in np.where(np.abs(Wn @ (ac / np.linalg.norm(ac))) > 0.9999)[0]:
            c = np.polyfit(Wd[j], a, 1)
            if np.abs(np.polyval(c, Wd[j]) - a).max() < 0.0016:
                hits.setdefault(seed, set()).update(range(i, i + 5))
print("   seeds with a hit (number of dots covered): " + ", ".join(f"{s}: {len(v)}" for s, v in sorted(hits.items())))

print("6. Height of the dots: offset from the drawn curve against the normal draws that follow the uniform draws")
def groups(panel):
    n_dots = sum(1 for k in P if k[0] == panel)
    seed, wins = PANELS[panel]
    g = [(f, l, "window" if lo is not None else "unmatched draws") for f, l, lo, hi, *_ in wins]
    covered = {d for f, l, _ in g for d in range(f, l + 1)}
    rest = [d for d in range(1, n_dots + 1) if d not in covered]
    runs = []
    for d in rest:
        (runs[-1].append(d) if runs and runs[-1][-1] == d - 1 else runs.append([d]))
    return n_dots, g + [(r[0], r[-1], "isolated dots") for r in runs]
ratios, resid_true, resid_null, var = [], [], [], []
band_h = {p: b[1] - b[0] for p, b in bands.items()}
base = None
for panel, (seed, wins) in PANELS.items():
    n_dots, gr = groups(panel)
    n_uni = sum((e[0] if e else l - f + 1) for f, l, lo, hi, *e in wins)
    rs = np.random.RandomState(seed)
    rs.random_sample(n_uni)
    z = rs.standard_normal(n_dots + 1)
    off = np.array([float(P[(panel, d)]["y_pt"]) - float(P[(panel, d)]["curve_y_pt"]) for d in range(1, n_dots + 1)])
    for f, l, kind in gr:
        if l - f + 1 < 3:
            continue
        sl = slice(f - 1, l)
        s = float(np.dot(z[sl], off[sl]) / np.dot(z[sl], z[sl]))
        e = off[sl] - s * z[sl]
        zn = z[1:][sl]
        sn = float(np.dot(zn, off[sl]) / np.dot(zn, zn))
        en = off[sl] - sn * zn
        mg = -s / (band_h[panel] / 110)
        print(f"   {panel} dots {f}-{l} ({kind}): offset = {s:+.3f} * z, i.e. an sd of {mg:.2f} mg/dL if the grey band "
              f"is 70-180 mg/dL; residual sd {e.std():.3f} pt (z shifted by one: {en.std():.3f} pt; "
              f"offsets' own sd {off[sl].std():.3f} pt)")
        ratios.append(mg)
        resid_true.append(e.std()); resid_null.append(en.std())
print(f"   {len(ratios)} groups of 3 or more dots; fitted sd in mg/dL: " + ", ".join(f"{r:.2f}" for r in ratios))
print(f"   median residual sd with the generator's z: {np.median(resid_true):.3f} pt; with z shifted by one position: "
      f"{np.median(resid_null):.3f} pt (one pt = {110 / band_h['M+2']:.2f} mg/dL)")
print("   (the curve is a drawn polyline, so these offsets are exact only to a few hundredths of a point)")

print("7. Paper statistics: the figure is the paper's only graphic and the text reports no number that can be "
      "recomputed from the dots; nothing to recompute.")
