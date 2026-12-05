"""Appendix A2: histograms of minority signed margins gamma_k, per exit and p.

    python src/figures/a2_minority_margins.py

gamma_k = true-class logit minus other-class logit at exit k (> 0 means
correct), for minority test inputs (g1 and g2), pooled over the 3 seeds
(3 x 980 inputs per panel). Rows: p; columns: exit. The dotted line marks 0.
No error bars: this shows distributions, not a seed-averaged statistic.
Source: runs/v2/<run>/logits_test.npz (saved by train.py / convert_runs.py).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figstyle import DOUBLE, P_VALUES, SEEDS, apply_style, p_color, run_name, save
from common import PROJECT
from run_schema import load_split
from theory import signed_margins

apply_style()
margins = {}
for p in P_VALUES:
    pooled = []
    for s in SEEDS:
        d = load_split(PROJECT / "runs" / "v2" / run_name(p, s), "test")
        m = np.isin(d["g"], (1, 2))
        pooled.append(signed_margins(d["logits"], d["y"])[m])
    margins[p] = np.concatenate(pooled)                  # (3 * 980, 4)

lim = np.ceil(max(np.percentile(np.abs(v), 99.5) for v in margins.values()))
bins = np.linspace(-lim, lim, 41)
rows = []
fig, axes = plt.subplots(len(P_VALUES), 4, figsize=(DOUBLE, 4.6), sharex=True, sharey="row")
for i, p in enumerate(P_VALUES):
    for k in range(4):
        ax = axes[i, k]
        counts, _ = np.histogram(np.clip(margins[p][:, k], -lim, lim), bins=bins)
        ax.bar(bins[:-1], counts, width=np.diff(bins), align="edge", color=p_color(p), edgecolor="white",
               linewidth=0.3)
        ax.axvline(0, color="#555555", lw=0.8, ls=":")
        frac_pos = float((margins[p][:, k] > 0).mean())
        ax.text(0.97, 0.92, f"{frac_pos:.2f} > 0", transform=ax.transAxes, ha="right", va="top", fontsize=6)
        if i == 0:
            ax.set_title(f"exit {k + 1}")
        if k == 0:
            ax.set_ylabel(f"p = {p}\ncount")
        if i == len(P_VALUES) - 1:
            ax.set_xlabel(r"margin $\gamma_k$")
        rows += [{"p": p, "exit": k + 1, "bin_left": float(l), "bin_right": float(r), "count": int(c)}
                 for l, r, c in zip(bins[:-1], bins[1:], counts)]
save(fig, "A2_minority_margin_histograms", pd.DataFrame(rows))
print(f"A2 done. Margins clipped to ±{lim:g} for display (outermost bins include the tails).")
