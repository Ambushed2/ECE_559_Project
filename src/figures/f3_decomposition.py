"""F3: allocation / selection / total for the worst group at the mid budget, per p.

    python src/figures/f3_decomposition.py

"Worst group" here is the full network's worst group, chosen on val-B and
held fixed (analysis.py, worst_group_fixed_from_valB), so it is one group per
run that does not depend on the routing policy. It can differ between seeds;
each seed contributes its own worst group. Budget = 0.50 of full compute
(thresholds from val-B). total = allocation + selection exactly (asserted in
analysis.py). Error bars: 95% t-interval across the 3 seeds.
Source: runs/v2_analysis/<run>/groups.csv and sanity.json.
"""
import matplotlib.pyplot as plt
import numpy as np

from figstyle import (CI_NOTE, MID_BUDGET, P_VALUES, SINGLE, SEEDS, across_seeds, apply_style,
                      read_json, read_runs, save)

apply_style()
g = read_runs("groups.csv")
g = g[np.isclose(g.budget, MID_BUDGET)]
worst = {(p, s): read_json(p, s, "sanity")["worst_group_fixed_from_valB"] for p in P_VALUES for s in SEEDS}
g = g[[row.group == worst[(row.p, row.seed)] for row in g.itertuples()]]
agg = across_seeds(g, ["p"], ["allocation", "selection", "total", "test_cost"])
agg["worst_groups_by_seed"] = [",".join(f"g{worst[(p, s)]}" for s in SEEDS) for p in agg.p]

parts = [("allocation", "#9ec5f4", None), ("selection", "#2a78d6", None), ("total", "#222222", "//")]
fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
x = np.arange(len(agg))
w = 0.26
for i, (name, color, hatch) in enumerate(parts):
    ax.bar(x + (i - 1) * w, agg[f"{name}_mean"], w, yerr=agg[f"{name}_ci95"], color=color,
           edgecolor="white" if hatch is None else "#222222", hatch=hatch, linewidth=0.6,
           capsize=1.5, error_kw={"elinewidth": 0.7}, label=name,
           **({"facecolor": "white"} if hatch else {}))
ax.axhline(0, color="#555555", lw=0.8)
ax.set_xticks(x, [f"p = {p}" for p in agg.p])
ax.set_ylabel(f"gain on worst group\n(budget {MID_BUDGET:.2f})")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)   # below: inside it touched an error bar
save(fig, "F3_decomposition_mid_budget", agg)
print("F3 done.", CI_NOTE)
