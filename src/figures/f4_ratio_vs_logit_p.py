"""F4: beta_s / beta_l vs. logit(p), per exit, with the identity line (claim C1).

    python src/figures/f4_ratio_vs_logit_p.py

beta_s / beta_l from the T1 regression on test (gamma_k ~ beta_l * l_{v,k} +
beta_s * s + c), one point per p and exit, mean over seeds with 95%
t-interval across the 3 seeds. Exits are slightly offset horizontally so
their error bars do not overlap. Claim C1 predicts points on the identity line.
Source: runs/v2_analysis/<run>/t1.csv for every p and seed.
"""
import matplotlib.pyplot as plt
import numpy as np

from figstyle import CI_NOTE, EXIT_MARKERS, SINGLE, across_seeds, apply_style, read_runs, save

apply_style()
t1 = read_runs("t1.csv")
agg = across_seeds(t1, ["p", "exit"], ["logit_p", "test_ratio", "test_beta_s", "test_beta_l"])

grey = {1: "#c7c7c7", 2: "#969696", 3: "#5e5e5e", 4: "#222222"}     # ordinal: exit depth
fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
xlim = [0, agg["logit_p_mean"].max() * 1.12]
ylim = [0, (agg["test_ratio_mean"] + agg["test_ratio_ci95"]).max() * 1.05]
ax.plot(xlim, xlim, color="#555555", lw=0.8, ls=":", label="identity (C1)")
for k in range(1, 5):
    d = agg[agg.exit == k]
    ax.errorbar(d["logit_p_mean"] + (k - 2.5) * 0.06, d["test_ratio_mean"], yerr=d["test_ratio_ci95"],
                color=grey[k], marker=EXIT_MARKERS[k], ms=4, lw=0.9, capsize=1.5, elinewidth=0.7,
                label=f"exit {k}")
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.set_xlabel("logit(p)")
ax.set_ylabel(r"$\beta_s / \beta_l$")
# p on a top axis (labels inside the plot overlapped at p = 0.8 / 0.9)
ps = sorted(agg.p.unique())
top = ax.secondary_xaxis("top")
top.set_xticks([np.log(p / (1 - p)) for p in ps], labels=[str(p) for p in ps])
top.tick_params(labelsize=6)
top.set_xlabel("p", fontsize=7)
ax.legend(loc="upper left")
save(fig, "F4_ratio_vs_logit_p", agg)
print("F4 done.", CI_NOTE)
