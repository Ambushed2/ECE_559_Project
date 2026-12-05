"""F5: predicted vs. observed minority accuracy by exit, per p (claim C2).

    python src/figures/f5_t2_minority_accuracy.py

One panel per p. Observed: minority (g1 and g2 pooled) test accuracy at each
exit. Predicted, theory: fraction of minority inputs with l_{v,k} > logit(p).
Predicted, fitted: same with beta_s / beta_l (T1 on val-B) in place of
logit(p). Error bars: 95% t-interval across the 3 seeds.
Source: runs/v2_analysis/<run>/t2.csv (subset == "minority") for every p, seed.
"""
import matplotlib.pyplot as plt

from figstyle import CI_NOTE, DOUBLE, P_VALUES, across_seeds, apply_style, read_runs, save

apply_style()
t2 = read_runs("t2.csv")
t2 = t2[t2.subset == "minority"]
agg = across_seeds(t2, ["p", "exit"], ["observed", "pred_theory", "pred_fitted"])

series = [("observed", "observed", "#222222", "o", "-"),
          ("pred_theory", "predicted: l > logit(p)", "#6e6e6e", "^", "--"),
          ("pred_fitted", r"predicted: l > $\beta_s/\beta_l$ (val-B)", "#a8a8a8", "s", ":")]
fig, axes = plt.subplots(1, len(P_VALUES), figsize=(DOUBLE, 2.0), sharey=True)
for ax, p in zip(axes, P_VALUES):
    d = agg[agg.p == p]
    for i, (col, label, color, marker, ls) in enumerate(series):
        ax.errorbar(d["exit"] + (i - 1) * 0.08, d[f"{col}_mean"], yerr=d[f"{col}_ci95"], color=color,
                    marker=marker, ms=3.5, ls=ls, lw=1.1, capsize=1.5, elinewidth=0.7, label=label)
    ax.set_title(f"p = {p}")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("exit")
axes[0].set_ylabel("minority accuracy")
axes[0].set_ylim(0, 1)
fig.legend(*axes[-1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)  # below: inside it covered the p = 0.99 panel
save(fig, "F5_minority_accuracy_pred_vs_obs", agg)
print("F5 done.", CI_NOTE)
