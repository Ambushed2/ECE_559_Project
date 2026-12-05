"""F1: worst-group accuracy vs. compute at p = 0.95.

    python src/figures/f1_wga_vs_compute.py

Lines: confidence routing and compute-matched random routing, one point per
budget (x = test compute actually used, mean over seeds; y = worst-group
accuracy, min over groups for each policy). Points: each fixed exit (exit 4 =
full network) and the oracle, at their own compute. Error bars: 95% t-interval
across the 3 seeds, in both x and y where x varies.
Source: runs/v2_analysis/<p=0.95 runs>/budgets.csv and references.csv.
"""
import pandas as pd

from figstyle import (CI_NOTE, COLORS, EXIT_MARKERS, SINGLE, across_seeds, apply_style, read_runs, save)
import matplotlib.pyplot as plt

P = 0.95
apply_style()
b = read_runs("budgets.csv", (P,))
r = read_runs("references.csv", (P,))

lines = across_seeds(b, ["budget"], ["test_cost", "wga_conf", "wga_rand"])
points = across_seeds(r, ["policy"], ["cost", "wga"])

fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
for pol, col in (("confidence", "wga_conf"), ("random", "wga_rand")):
    ax.errorbar(lines["test_cost_mean"], lines[f"{col}_mean"], yerr=lines[f"{col}_ci95"],
                xerr=lines["test_cost_ci95"], color=COLORS[pol], marker="o" if pol == "confidence" else "s",
                ms=3, lw=1.5, ls="-" if pol == "confidence" else "--", capsize=1.5, elinewidth=0.7,
                label=f"{pol} routing")
for _, row in points.iterrows():
    pol = row["policy"]
    if pol == "oracle":
        kw = dict(color=COLORS["oracle"], marker="*", ms=8, label="oracle")
    elif pol == "full network":
        kw = dict(color=COLORS["full network"], marker=EXIT_MARKERS[4], ms=5, label="full network (exit 4)")
    else:
        k = int(pol.split()[-1])
        kw = dict(color=COLORS["fixed"], marker=EXIT_MARKERS[k], ms=4, label=f"fixed exit {k}")
    ax.errorbar(row["cost_mean"], row["wga_mean"], yerr=row["wga_ci95"], ls="none", capsize=1.5,
                elinewidth=0.7, **kw)
ax.set_xlabel("average compute (fraction of full network)")
ax.set_ylabel("worst-group accuracy")
ax.set_title(f"p = {P}")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)   # below: inside it covered the curves

table = pd.concat([lines.assign(kind="routing"), points.assign(kind="reference")], ignore_index=True)
save(fig, "F1_wga_vs_compute_p0.95", table)
print("F1 done.", CI_NOTE)
