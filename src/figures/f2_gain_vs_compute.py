"""F2: worst-group gain (confidence - random) vs. compute, one line per p.

    python src/figures/f2_gain_vs_compute.py

Gain = worst-group accuracy of confidence routing minus that of compute-
matched random routing (each policy's own worst group), at every budget.
x = test compute actually used (mean over seeds). Shaded band: 95% t-interval
across the 3 seeds. The dotted line marks zero gain.
Source: runs/v2_analysis/<run>/budgets.csv for every p and seed.
"""
import matplotlib.pyplot as plt

from figstyle import CI_NOTE, DOUBLE, P_VALUES, across_seeds, apply_style, read_runs, save

# Ordered roughly light to dark so the p order is still visible.
F2_COLORS = {0.8: "#e0a100", 0.9: "#d6336c", 0.95: "#0e7c86", 0.99: "#2b2d6e"}

apply_style()
b = read_runs("budgets.csv")
agg = across_seeds(b, ["p", "budget"], ["test_cost", "gain_wga"])

fig, ax = plt.subplots(figsize=(DOUBLE / 2 + 0.2, 2.4))
ax.axhline(0, color="#555555", lw=0.8, ls=":")
for p in P_VALUES:
    d = agg[agg.p == p]
    ax.plot(d["test_cost_mean"], d["gain_wga_mean"], color=F2_COLORS[p], marker="o", ms=2.5, label=f"p = {p}")
    ax.fill_between(d["test_cost_mean"], d["gain_wga_mean"] - d["gain_wga_ci95"],
                    d["gain_wga_mean"] + d["gain_wga_ci95"], color=F2_COLORS[p], alpha=0.18, lw=0)
ax.set_xlabel("average compute (fraction of full network)")
ax.set_ylabel("worst-group gain\n(confidence − random)")
ax.legend(loc="upper right")
save(fig, "F2_gain_vs_compute", agg)
print("F2 done.", CI_NOTE)
