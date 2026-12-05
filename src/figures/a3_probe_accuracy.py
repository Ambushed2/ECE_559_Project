"""Appendix A3: test accuracy of the vehicle and digit probes at each exit, per p.

    python src/figures/a3_probe_accuracy.py

Probes are fit on val-A (C by 5-fold CV), temperature-calibrated on val-B,
and scored on test (probes.py). Left: vehicle probe; right: digit probe.
Error bars: 95% t-interval across the 3 seeds.
Source: runs/v2_derived/<run>/model/probes.json for every p and seed.
"""
import matplotlib.pyplot as plt
import pandas as pd

from figstyle import CI_NOTE, DOUBLE, P_VALUES, SEEDS, across_seeds, apply_style, p_color, read_json, save

apply_style()
rows = []
for p in P_VALUES:
    for s in SEEDS:
        for e in read_json(p, s, "probes")["exits"]:
            rows.append({"p": p, "seed": s, "exit": e["exit"], "vehicle_acc": e["vehicle"]["test_acc"],
                         "digit_acc": e["digit"]["test_acc"]})
agg = across_seeds(pd.DataFrame(rows), ["p", "exit"], ["vehicle_acc", "digit_acc"])

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.62, 2.0))
for ax, col, title in ((axes[0], "vehicle_acc", "vehicle probe"), (axes[1], "digit_acc", "digit probe")):
    for p in P_VALUES:
        d = agg[agg.p == p]
        ax.errorbar(d["exit"], d[f"{col}_mean"], yerr=d[f"{col}_ci95"], color=p_color(p), marker="o", ms=3,
                    lw=1.1, capsize=1.5, elinewidth=0.7, label=f"p = {p}")
    ax.set_title(title)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("exit")
axes[0].set_ylabel("test accuracy")
axes[1].legend(loc="lower right", fontsize=6)
fig.subplots_adjust(wspace=0.4)   # the right panel's tick labels collided with the left panel
save(fig, "A3_probe_accuracy", agg)
print("A3 done.", CI_NOTE)
