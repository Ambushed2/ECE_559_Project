"""Appendix A1: test accuracy of each exit on each group, per p.

    python src/figures/a1_per_exit_group_accuracy.py

Every input forced to exit k (no routing). One panel per p. Majority groups
(g0, g3) solid, minority groups (g1, g2) dashed. Error bars: 95% t-interval
across the 3 seeds.
Source: runs/v2_analysis/<run>/references.csv (the fixed-exit rows).
"""
import matplotlib.pyplot as plt
import pandas as pd

from figstyle import CI_NOTE, DOUBLE, P_VALUES, across_seeds, apply_style, read_runs, save

apply_style()
r = read_runs("references.csv")
r = r[r.policy != "oracle"].copy()
r["exit"] = [4 if pol == "full network" else int(pol.split()[-1]) for pol in r.policy]
long = pd.concat([r[["p", "seed", "exit"]].assign(group=k, acc=r[f"acc_g{k}"]) for k in range(4)])
agg = across_seeds(long, ["p", "group", "exit"], ["acc"])

style = {0: ("#222222", "o", "-", "g0 (y=0, a=0) majority"), 3: ("#222222", "s", "-", "g3 (y=1, a=1) majority"),
         1: ("#008300", "^", "--", "g1 (y=0, a=1) minority"), 2: ("#008300", "v", "--", "g2 (y=1, a=0) minority")}
fig, axes = plt.subplots(1, len(P_VALUES), figsize=(DOUBLE, 2.0), sharey=True)
for ax, p in zip(axes, P_VALUES):
    for grp in (0, 3, 1, 2):
        d = agg[(agg.p == p) & (agg.group == grp)]
        color, marker, ls, label = style[grp]
        ax.errorbar(d["exit"], d["acc_mean"], yerr=d["acc_ci95"], color=color, marker=marker, ls=ls,
                    ms=3, lw=1, capsize=1.5, elinewidth=0.7, label=label)
    ax.set_title(f"p = {p}")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("exit")
axes[0].set_ylabel("test accuracy")
axes[0].set_ylim(0, 1.02)
fig.legend(*axes[-1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)  # below: inside it covered the p = 0.99 panel
save(fig, "A1_per_exit_group_accuracy", agg)
print("A1 done.", CI_NOTE)
