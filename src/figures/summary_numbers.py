"""Derived numbers quoted in results/summary.md, computed from the per-p summaries.

    python summary_numbers.py

WHY
---
summary.md compares the observed results with notes/predictions.md and with
claims C1-C3. Those comparisons need a few numbers that no figure or table
shows directly: the largest worst-group gain per p and where it occurs, the
budgets where the across-seed 95% interval of the gain excludes zero, whether
logit(p) lies inside each exit's ratio interval, and the gap between predicted
and observed minority accuracy. Computing them here (rather than by eye from
the figures) keeps the rule that every reported number comes from code that ran.

Inputs: runs/v2_analysis/phase3_summary_p<p>/{budgets,t1,t2}.csv (means and
95% t-intervals across 3 seeds) and each run's budgets.csv (per-seed gains
with within-group bootstrap intervals).

Outputs (results/):
    S1_gain_by_p.csv      peak gain, its budget, gain at 0.50, budgets whose
                          interval excludes 0 (above / below)
    S2_ratio_vs_logit.csv per p and exit: ratio, interval, logit(p) inside it?
    S3_t2_gaps.csv        per p and exit: observed minus predicted minority
                          accuracy (theory and fitted versions)
    S4_gain_per_seed.csv  per p and seed: gain at 0.50 with bootstrap interval
"""

import numpy as np
import pandas as pd

from figstyle import ANALYSIS, MID_BUDGET, P_VALUES, RESULTS, SEEDS


def summary(p, name):
    return pd.read_csv(ANALYSIS / f"phase3_summary_p{p}" / f"{name}.csv")


def excludes_zero(mean, half):
    """+1 if the interval mean +/- half lies above 0, -1 if below, 0 otherwise."""
    return np.where(mean - half > 0, 1, np.where(mean + half < 0, -1, 0))


def gain_by_p():
    rows = []
    for p in P_VALUES:
        b = summary(p, "budgets")
        side = excludes_zero(b.gain_wga_mean.to_numpy(), b.gain_wga_ci95.to_numpy())
        i = b.gain_wga_mean.idxmax()
        mid = b[np.isclose(b.budget, MID_BUDGET)].iloc[0]
        rows.append({"p": p, "peak_gain": b.gain_wga_mean[i], "peak_gain_ci95": b.gain_wga_ci95[i],
                     "peak_budget": b.budget[i], "gain_mid": mid.gain_wga_mean, "gain_mid_ci95": mid.gain_wga_ci95,
                     "budgets_ci_above_0": " ".join(f"{x:.2f}" for x in b.budget[side > 0]),
                     "budgets_ci_below_0": " ".join(f"{x:.2f}" for x in b.budget[side < 0]),
                     "n_budgets": len(b)})
    return pd.DataFrame(rows)


def ratio_vs_logit():
    rows = []
    for p in P_VALUES:
        t = summary(p, "t1")
        for _, r in t.iterrows():
            lo, hi = r.test_ratio_mean - r.test_ratio_ci95, r.test_ratio_mean + r.test_ratio_ci95
            rows.append({"p": p, "exit": int(r.exit), "logit_p": r.logit_p_mean, "ratio": r.test_ratio_mean,
                         "ratio_lo": lo, "ratio_hi": hi, "logit_p_inside": bool(lo <= r.logit_p_mean <= hi),
                         "ratio_over_logit_p": r.test_ratio_mean / r.logit_p_mean})
    return pd.DataFrame(rows)


def t2_gaps():
    rows = []
    for p in P_VALUES:
        t = summary(p, "t2")
        for _, r in t[t.subset == "minority"].iterrows():
            rows.append({"p": p, "exit": int(r.exit), "observed": r.observed_mean,
                         "pred_theory": r.pred_theory_mean, "pred_fitted": r.pred_fitted_mean,
                         "gap_theory": r.observed_mean - r.pred_theory_mean,
                         "gap_fitted": r.observed_mean - r.pred_fitted_mean})
    return pd.DataFrame(rows)


def gain_per_seed():
    rows = []
    for p in P_VALUES:
        for s in SEEDS:
            b = pd.read_csv(ANALYSIS / f"dominoes_core-cifar_p{p}_seed{s}" / "budgets.csv")
            r = b[np.isclose(b.budget, MID_BUDGET)].iloc[0]
            rows.append({"p": p, "seed": s, "gain_wga": r.gain_wga, "boot_lo": r.gain_wga_lo, "boot_hi": r.gain_wga_hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    for name, df in (("S1_gain_by_p", gain_by_p()), ("S2_ratio_vs_logit", ratio_vs_logit()),
                     ("S3_t2_gaps", t2_gaps()), ("S4_gain_per_seed", gain_per_seed())):
        df.to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"== {name}\n{df.round(4).to_string(index=False)}\n")
