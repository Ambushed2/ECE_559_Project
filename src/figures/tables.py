"""Tab1 and Tab2, as CSV and LaTeX (booktabs).

    python src/figures/tables.py

Tab1, per p: full-network worst-group accuracy; worst-group accuracy of
    confidence and random routing at three budgets (0.35, 0.50, 0.65 of full
    compute; thresholds from val-B) and the gain (confidence - random).
Tab2, per p and exit: beta_s, beta_l and beta_s / beta_l from T1 (test),
    logit(p), and the test accuracy of the digit and vehicle probes.
All entries: mean ± 95% t-interval half-width across the 3 seeds.
Sources: runs/v2_analysis/<run>/{references,budgets,t1}.csv and
runs/v2_derived/<run>/model/probes.json.
"""
import numpy as np
import pandas as pd

from figstyle import P_VALUES, RESULTS, SEEDS, TABLE_BUDGETS, across_seeds, read_json, read_runs


def pm(mean, ci, digits=3):
    return f"{mean:.{digits}f} ± {ci:.{digits}f}"


def to_latex(df, path, caption, label, colfmt):
    """booktabs table; ± rendered as $\\pm$."""
    body = df.to_latex(index=False, escape=False, column_format=colfmt).replace("±", r"$\pm$")
    body = body.replace(r"\begin{tabular}", "\\begin{table}[t]\n\\centering\n\\small\n"
                        f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{tabular}}", 1)
    path.write_text(body.replace(r"\end{tabular}", "\\end{tabular}\n\\end{table}", 1))


RESULTS.mkdir(exist_ok=True)

# ---------------- Tab1 ----------------
ref = read_runs("references.csv")
full = across_seeds(ref[ref.policy == "full network"], ["p"], ["wga"])
b = read_runs("budgets.csv")
b = b[np.isclose(b.budget.to_numpy()[:, None], TABLE_BUDGETS).any(axis=1)]
bud = across_seeds(b, ["p", "budget"], ["test_cost", "wga_conf", "wga_rand", "gain_wga"])
rows, latex_rows = [], []
for p in P_VALUES:
    f = full[full.p == p].iloc[0]
    r = {"p": p, "full_wga_mean": f.wga_mean, "full_wga_ci95": f.wga_ci95}
    lr = {"$p$": p, "full net WGA": pm(f.wga_mean, f.wga_ci95)}
    for bb in TABLE_BUDGETS:
        x = bud[(bud.p == p) & np.isclose(bud.budget, bb)].iloc[0]
        for c in ("test_cost", "wga_conf", "wga_rand", "gain_wga"):
            r[f"{c}_{bb}_mean"], r[f"{c}_{bb}_ci95"] = x[f"{c}_mean"], x[f"{c}_ci95"]
        lr[f"conf {bb:.2f}"] = f"{x.wga_conf_mean:.3f}"
        lr[f"rand {bb:.2f}"] = f"{x.wga_rand_mean:.3f}"
        lr[f"gain {bb:.2f}"] = pm(x.gain_wga_mean, x.gain_wga_ci95)
    rows.append(r)
    latex_rows.append(lr)
pd.DataFrame(rows).to_csv(RESULTS / "Tab1_worst_group.csv", index=False)
to_latex(pd.DataFrame(latex_rows), RESULTS / "Tab1_worst_group.tex",
         "Worst-group test accuracy (WGA) of the full network, and of confidence (conf) and "
         "compute-matched random (rand) routing at budgets 0.35, 0.50 and 0.65 of full compute "
         "(thresholds chosen on val-B). Gain = conf $-$ rand. Mean (gain: $\\pm$ 95\\% t-interval) over 3 seeds.",
         "tab:wga", "l" + "c" * (1 + 3 * len(TABLE_BUDGETS)))

# ---------------- Tab2 ----------------
t1 = read_runs("t1.csv")
pr = []
for p in P_VALUES:
    for s in SEEDS:
        for e in read_json(p, s, "probes")["exits"]:
            pr.append({"p": p, "seed": s, "exit": e["exit"], "digit_acc": e["digit"]["test_acc"],
                       "vehicle_acc": e["vehicle"]["test_acc"]})
t = t1.merge(pd.DataFrame(pr), on=["p", "seed", "exit"])
cols = ["test_beta_s", "test_beta_l", "test_ratio", "logit_p", "digit_acc", "vehicle_acc"]
agg = across_seeds(t, ["p", "exit"], cols)
agg.to_csv(RESULTS / "Tab2_theory_probes.csv", index=False)
lat = pd.DataFrame({
    "$p$": agg.p, "exit": agg.exit,
    r"$\beta_s$": [pm(m, c, 2) for m, c in zip(agg.test_beta_s_mean, agg.test_beta_s_ci95)],
    r"$\beta_l$": [pm(m, c, 2) for m, c in zip(agg.test_beta_l_mean, agg.test_beta_l_ci95)],
    r"$\beta_s/\beta_l$": [pm(m, c, 2) for m, c in zip(agg.test_ratio_mean, agg.test_ratio_ci95)],
    r"logit$(p)$": [f"{m:.2f}" for m in agg.logit_p_mean],
    "digit probe": [pm(m, c, 3) for m, c in zip(agg.digit_acc_mean, agg.digit_acc_ci95)],
    "vehicle probe": [pm(m, c, 3) for m, c in zip(agg.vehicle_acc_mean, agg.vehicle_acc_ci95)],
})
to_latex(lat, RESULTS / "Tab2_theory_probes.tex",
         "T1 regression on test ($\\gamma_k \\sim \\beta_l\\, l_{v,k} + \\beta_s\\, s + c$) and probe test "
         "accuracies, per $p$ and exit. Mean $\\pm$ 95\\% t-interval over 3 seeds.",
         "tab:theory", "llcccccc")
print("Tab1, Tab2 done.")
