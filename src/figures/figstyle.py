"""Shared style and data loading for every paper figure and table.

WHY ONE FILE
------------
Each figure has its own script (src/figures/f*.py, a*.py, tab*.py), but they
must look like one paper: same fonts, widths, colours, and the same meaning
for every colour. Keeping the style and the across-seed statistics here means
a policy can never change colour between figures, and every error bar is
computed the same way.

STYLE
-----
Widths: 3.3 in (single column) or 6.9 in (double). Fonts 8 pt (9 pt titles).
Every figure is saved as a vector PDF and a 300-dpi PNG.
Colours (categorical, fixed per POLICY). They are slots 1-3 of a colour-blind-
safe reference palette; the blue/orange pair, the one shown together most
often, was checked with that palette's validator (CVD separation and
contrast pass). Policies are also told apart by marker and line style, so
colour is never the only cue:
    confidence routing  blue    #2a78d6
    random routing      orange  #eb6834
    oracle              aqua    #1baf7a
    full network        near-black #222222
    fixed exits 1-3     grey    #8c8c8c (told apart by marker and label)
The training correlation p is ORDINAL, so it gets a single-hue light-to-dark
ramp (purples) rather than categorical hues, and no policy uses purple.

ERROR BARS
----------
Always the 95% t-interval across seeds (n = 3, t_{0.975,2} = 4.303), from
analysis.t_interval, i.e. mean +/- 4.303 * SD / sqrt(3). Captions say so.

DATA
----
Everything is read from runs/v2_analysis/<run>/ (written by analysis.py) and
runs/v2_derived/<run>/model/probes.json; nothing is recomputed from the
network here, except the appendix margin histograms, which read the saved
test logits in runs/v2/<run>/.
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import OUT as ANALYSIS, t_interval   # noqa: E402
from common import PROJECT                         # noqa: E402
from features import DERIVED                       # noqa: E402

RESULTS = Path(os.environ.get("NN_RESULTS", PROJECT / "results"))   # see run_all.sh
P_VALUES = (0.8, 0.9, 0.95, 0.99)
SEEDS = (0, 1, 2)
MID_BUDGET = 0.50
TABLE_BUDGETS = (0.35, 0.50, 0.65)       # low / mid / high, used by Tab1
SINGLE, DOUBLE = 3.3, 6.9

COLORS = {"confidence": "#2a78d6", "random": "#eb6834", "oracle": "#1baf7a",
          "full network": "#222222", "fixed": "#8c8c8c"}
EXIT_MARKERS = {1: "s", 2: "^", 3: "D", 4: "o"}
CI_NOTE = "Error bars: 95% t-interval across 3 seeds (mean ± 4.30·SD/√3)."


def p_color(p):
    """Ramp colour for a training correlation p (lighter = weaker correlation)."""
    shade = {0.8: 0.45, 0.9: 0.62, 0.95: 0.80, 0.99: 0.97}[p]
    return plt.get_cmap("Purples")(shade)


def apply_style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "sans-serif",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.markersize": 4,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    })


def save(fig, name, table):
    """Writes results/<name>.pdf, .png (300 dpi) and .csv (the plotted values)."""
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / f"{name}.pdf")
    fig.savefig(RESULTS / f"{name}.png", dpi=300)
    table.to_csv(RESULTS / f"{name}.csv", index=False)
    plt.close(fig)


def run_name(p, seed):
    return f"dominoes_core-cifar_p{p}_seed{seed}"


def read_runs(filename, p_values=P_VALUES):
    """Concatenates runs/v2_analysis/<run>/<filename> over every p and seed,
    adding p and seed columns."""
    frames = []
    for p in p_values:
        for s in SEEDS:
            df = pd.read_csv(ANALYSIS / run_name(p, s) / filename)
            df["p"], df["seed"] = p, s
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def read_json(p, seed, which):
    """sanity.json (analysis) or probes.json (derived) for one run."""
    path = (ANALYSIS / run_name(p, seed) / "sanity.json" if which == "sanity"
            else DERIVED / run_name(p, seed) / "model" / "probes.json")
    return json.loads(path.read_text())


def across_seeds(df, keys, cols):
    """Mean and 95% t-interval half-width over seeds for each group of `keys`.

    Output columns: keys, n_seeds, <col>_mean, <col>_ci95 for each col.
    """
    rows = []
    for key, grp in df.groupby(list(keys), sort=True):
        r = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        r["n_seeds"] = int(grp["seed"].nunique())
        for c in cols:
            r[f"{c}_mean"], r[f"{c}_ci95"] = t_interval(grp[c].to_numpy())
        rows.append(r)
    return pd.DataFrame(rows)
