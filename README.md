# Reproducing data in "Reactive Hypoglycemia as a Transient Metabolic Phenotype of Stage 1 and 2 Type 1 Diabetes" with a random number generator

**Summary**

- The horizontal positions (time of day) of 200 of the 230 small circles in the CGM panels of Figure 1 equal draws of NumPy's seeded generator: `np.random.seed(S)` with S = 42, 43, 44, 45, 46 for the panels M+2, M+6, M+10, M+14, M+21, then `np.random.uniform(lo, hi, n)` window by window. All 200 agree to within 0.0024 min (0.0006 pt).
- The window bounds `lo`, `hi` are whole minutes after midnight, found by free fits before any rounding. The 27 other dots that use no draw are at whole minutes too.
- The caption says: "Shown are CGM data (FreeStyle Libre 2+; Abbott) displayed via the LibreView platform". Nothing in the article says the dot positions were generated.
- Most dot heights also relate to the same stream: the offset of a dot from the drawn curve equals a constant times the normal draws that follow the uniform draws, to within 0.04 pt in 27 of the 29 groups tested (check 6). This is not counted as a reproduction.

## Paper

Bleuenn Dreves and Michael Joubert, "Reactive Hypoglycemia as a Transient Metabolic Phenotype of Stage 1 and 2 Type 1 Diabetes", *Diabetes Care* 2026, 49(9): e150-e152. DOI: [10.2337/dc26-0921](https://doi.org/10.2337/dc26-0921). Europe PMC: [PMC13493345](https://europepmc.org/article/PMC/PMC13493345).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 1 (page 2 of the article PDF) has five stacked 24-hour panels (M+2, M+6, M+10, M+14, M+21 months), each a blue curve with small circles. The circles are vector shapes in the PDF, so their positions can be read out (`extract_figure_points.py`: 230 circles; 41, 106, 29, 20 and 34 per panel). The time axis is calibrated on the 25 hourly grid lines (largest residual 0.0019 min). The paper says, in the caption of Figure 1 (patient 3):

> "Shown are CGM data (FreeStyle Libre 2+; Abbott) displayed via the LibreView platform, obtained at successive time points following initial evaluation (2, 6, 10, 14, and 21 months [M])."

The text says: "Serial CGM documented transition from reactive postprandial hypoglycemia to increasing hyperglycemia (Fig. 1)." The Acknowledgements say: "The authors also wish to thank Gaspard Joubert for his valuable assistance in producing the high-resolution version of Fig. 1." The extract has no Methods section and no data availability statement, and no sentence about simulation or random numbers.

## Finding

```python
import numpy as np

# seed and, in dot order, the uniform windows (lo, hi, number of dots), in minutes after 00:00.
# lo = None: draws consumed by dots that no window explains.
SPEC = {
    "M+2":  (42, [(990, 1025, 10), (1055, 1070, 4), (1080, 1110, 5), (1115, 1155, 12), (1205, 1262, 5)]),
    "M+6":  (43, [(435, 555, 25), (620, 650, 5), (750, 905, 35), (930, 1025, 20), (1050, 1090, 5),
                  (1130, 1170, 6), (1180, 1280, 6)]),
    "M+10": (44, [(750, 810, 9), (820, 845, 3), (900, 945, 3), (None, None, 2), (1125, 1145, 2),
                  (1165, 1200, 5)]),
    "M+14": (45, [(465, 480, 2), (805, 830, 3), (850, 860, 2), (865, 900, 5), (910, 930, 4)]),
    "M+21": (46, [(20, 35, 3), (380, 395, 5), (530, 578, 3), (693, 718, 3), (775, 788, 2), (805, 810, 2),
                  (845, 875, 3), (None, None, 2), (965, 980, 3)]),
}

for panel, (seed, windows) in SPEC.items():
    np.random.seed(seed)
    times = []
    for lo, hi, n in windows:
        if lo is None:
            np.random.random_sample(n)
        else:
            times.append(np.random.uniform(lo, hi, n))
    times = np.concatenate(times)
    print(panel, len(times), "times; first", np.round(times[:3], 3))
```

- **Ranges.** Each window is a uniform distribution on `[lo, hi)` minutes after 00:00 (for example M+6, draws 30-64: 750 + 155 u, that is 12:30 to 15:05). There are 30 windows: 25 with 3 or more dots and 5 with 2 dots.
- **Stream positions.** One seed per panel. Draws are consecutive in the order the PDF draws the dots, from stream position 0 of each seed. M+6 uses draws 0-101 with no gap.
- **Not drawn.** 27 isolated dots (M+2 dots 1-4 and 41, M+6 dots 1-4, M+10 dots 1, 2, 18, 28, 29, M+14 dots 17-20, M+21 dots 4, 10, 14, 15, 19, 27, 32-34) use no draw.
- **Derived columns.** None for the claimed values. The y heights are discussed in check 6.
- The paper does not say that the dot positions were simulated.

Run `python replay.py`; it ends with:

```
200 of 200 dots reproduced (time of day within 0.005 min of the generated draw)
```

The tolerance of 0.005 min (0.0013 pt) is set by the PDF, which stores coordinates to 0.001 pt (0.004 min); the kit's own tolerance (1e-8) is smaller than the data's resolution, which is why the kit reports every figure block as "0 reproduced".

## Published vs generated values

"Published" is the time read from the PDF; `generated` is `np.random.uniform(lo, hi, n)`. First and last reproduced dot of each panel (all 200 in `compare.csv`):

<table>
<tr><th>panel</th><th>dot</th><th>draw</th><th>window (min)</th><th>published (min after 00:00)</th><th>generated</th><th>diff</th></tr>
<tr><td>M+2</td><td>5</td><td>0</td><td>990-1025</td><td>1003.109</td><td>1003.109</td><td>-0.0003</td></tr>
<tr><td>M+2</td><td>40</td><td>35</td><td>1205-1262</td><td>1251.078</td><td>1251.079</td><td>-0.0007</td></tr>
<tr><td>M+6</td><td>5</td><td>0</td><td>435-555</td><td>448.807</td><td>448.807</td><td>-0.0000</td></tr>
<tr><td>M+6</td><td>106</td><td>101</td><td>1180-1280</td><td>1229.011</td><td>1229.011</td><td>+0.0004</td></tr>
<tr><td>M+10</td><td>3</td><td>0</td><td>750-810</td><td>800.089</td><td>800.091</td><td>-0.0013</td></tr>
<tr><td>M+10</td><td>27</td><td>23</td><td>1165-1200</td><td>1195.583</td><td>1195.585</td><td>-0.0020</td></tr>
<tr><td>M+14</td><td>1</td><td>0</td><td>465-480</td><td>479.835</td><td>479.835</td><td>-0.0003</td></tr>
<tr><td>M+14</td><td>16</td><td>15</td><td>910-930</td><td>915.655</td><td>915.653</td><td>+0.0020</td></tr>
<tr><td>M+21</td><td>1</td><td>0</td><td>20-35</td><td>31.758</td><td>31.757</td><td>+0.0004</td></tr>
<tr><td>M+21</td><td>31</td><td>25</td><td>965-980</td><td>979.858</td><td>979.858</td><td>-0.0001</td></tr>
</table>

## Figure overlays

Red ring: published point the generator reproduces. Black `+`: the generated value. Grey ring: not reproduced.

![Figure 1: 200 of 230 points reproduced](overlays/figure_1_overlay.png)

Figure 1 of Dreves et al. 2026 (Diabetes Journals licence: educational, non-commercial use if properly cited and unaltered), with markers added.

![Panel M+6: 102 of 106 points reproduced](overlays/figure_1_zoom_M+6.png)

Figure 1 (panel M+6) of Dreves et al. 2026 (Diabetes Journals licence: educational, non-commercial use if properly cited and unaltered), with markers added.

## Supporting observations (`python checks.py`)

1. **Whole-minute bounds.** Free fits of the 25 windows with 3 or more dots give start and end within 0.0044 min of whole minutes. For the 5 two-dot windows only the whole-minute bounds constrain the fit (chance about 4e-04 each).
2. **Isolated dots.** All 27 dots that use no draw lie within 0.01 min of a whole minute (about 0.5 expected by chance). Among the 200 drawn dots 5 do (about 4.0 expected).
3. **Shifted draws.** The same windows with the draws shifted by 1, 2 or 50 positions reproduce 1, 0 and 0 of 200 dots.
4. **Other seeds.** Seeds 0-199 other than the panel's own reproduce 15 dots in total, summed over all windows.
5. **Seed scan.** Of seeds 0-999, only 42, 43, 44, 45 and 46 give any run of 5 consecutive dots that is a straight-line image of 5 consecutive draws (covering 32, 102, 14, 5 and 5 dots).
6. **Heights.** The offset of each dot from the drawn curve (polyline, linear interpolation), taken in dot order, equals a constant times the normal draws `np.random.standard_normal` made after the uniform draws on the same seed, with the sign flipped (PDF y points down). In 27 of 29 groups of 3 or more dots the residual is at most 0.04 pt; with the draws shifted by one position it is 0.12-3.4 pt. The fitted standard deviation is about 5.5 mg/dL in most groups (using the caption's 70-180 mg/dL band for the scale), but 2.7 to 24.8 mg/dL in others. The curve is a polyline, so this is accurate to hundredths of a point, not to printed precision.
7. **Paper statistics.** The text gives no number that can be recomputed from the dots.

## Not explained

- **30 of 230 dots are not reproduced:** the 27 isolated dots (whole-minute times, no draw) and 3 dots that consume draws without a matching window: M+10 dots 19-20 (draws 15-16) and M+21 dot 28 (two draws, 21-22, for one visible dot; whether a second dot is hidden or absent is not known).
- The isolated dots could be recorded times; this was not checked.
- The y offsets of M+14 dots 17-20 and M+21 dots 32-34 (the last dots of those panels) fit the normal draws less well (0.12 and 0.27 pt residual); the other 27 groups fit to 0.04 pt or better.
- Why the noise standard deviation differs between windows is not known.

## Open checks

- Whether the dot positions come from the data plotted by LibreView or were generated when the "high-resolution version" of Figure 1 was prepared: not known from the article.
- The y-offset relation was not screened with `rngdetect` (no table of values).
- The article's licence permits reuse only "unaltered"; the overlay images add markers. Their use needs a person's decision before the repository is shared.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13493345.1/PMC13493345.1.pdf [page 2], x 'p2-fam1' | `np.random.seed(43)`, then `298.6138123223425 + 39.658587436177 * np.random.random_sample(65)` | `rng(43)`, then `298.6138123223425 + 39.658587436177 * rand(65, 1)` | 30–64 | 0 of 34 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13493345.1/PMC13493345.1.pdf [page 2], x 'p2-fam1' | `np.random.seed(43)`, then `218.01692029963857 + 30.70365521670482 * np.random.random_sample(25)` | `rng(43)`, then `218.01692029963857 + 30.70365521670482 * rand(25, 1)` | 0–24 | 0 of 25 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13493345.1/PMC13493345.1.pdf [page 2], x 'p2-fam1' | `np.random.seed(43)`, then `344.66888115655746 + 24.307075985260777 * np.random.random_sample(85)` | `rng(43)`, then `344.66888115655746 + 24.307075985260777 * rand(85, 1)` | 65–84 | 0 of 19 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Diabetes-Care-2026-PMC13493345-10.2337--dc26-0921-cgm-figure-dots.csv` | the 230 circles of Figure 1 read from the PDF (x, y, time of day, curve y) |
| `axes.csv` | the hourly grid lines, panel borders and target bands of Figure 1 |
| `extract_figure_points.py` | reads the circles and axes from `sources/10.2337--dc26-0921.pdf` |
| `replay.py` | regenerates the 200 dot times with NumPy and compares; writes `compare.csv` |
| `compare.csv` | published, generated and diff for every reproduced dot |
| `checks.py` | the supporting observations above |
| `make_overlays.py`, `overlays/` | marked-up figure images |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.2337--dc26-0921.pdf
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated.** None in the article.
