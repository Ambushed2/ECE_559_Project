"""Two follow-up checks on the finished analysis (requested 2026-11-25).

    python src/checks_2026_11_25.py

Nothing is retrained and no existing file is changed. Reads the saved test
logits (runs/v2/<run>/), the vehicle-probe log-odds (runs/v2_derived/<run>/),
the per-run analysis (runs/v2_analysis/<run>/) and the Nov 5 mechanism tables
(runs/dominoes_core-cifar_p0.95_seed0/mechanism/). Writes only to
runs/v2_checks/ and refuses to run if that folder already has files.

CHECK 1  Is the T1 ratio beta_s / beta_l at p = 0.99 an estimation artifact?
    T1 (analysis.py) is plain OLS of the head's signed margin on the
    calibrated vehicle-probe log-odds and the majority sign:
        gamma_k = beta_l * l_k + beta_s * s + c        (test set, all groups)
    It is not logistic, so separation cannot occur; the questions for OLS are
    whether l saturates, whether the probe is calibrated on minority images,
    whether a few points drive the fit, and whether a robust loss agrees.
    For p in {0.95, 0.99}, exits 1 and 2, seeds 0-2:
      * baseline OLS (must reproduce runs/v2_analysis/<run>/t1.csv);
      * l and gamma quantiles for majority and minority images, and how many
        |l| exceed 10, 20 and the float64 saturation point of the sigmoid;
      * vehicle-probe ECE and a reliability table, majority vs minority;
      * Cook's distance, and OLS after dropping the top 1% by Cook's distance;
      * Huber regression (epsilon 1.35, no penalty);
      * OLS with a separate l-slope for majority and minority images, to show
        whether one slope describes both (descriptive, not part of T1);
      * bootstrap of the ratio resampling test images within each group of each
        seed (1000 resamples, seed 0: the same resamples as analysis.py), per
        seed and for the mean over the 3 seeds;
      * minority test images per exit, and how many of them the exit gets right.
    Across seeds: mean +/- 95% t-interval, as in the summary.

CHECK 2  Did the decomposition change between v1 and v2?
    No v1 code computed an allocation/selection decomposition (see the report),
    so there is no v1 definition to recompute. This script instead writes:
      * the v2 terms at budget 0.50 per group and per exit, from groups.csv, so
        the sign of each exit's contribution to selection is visible;
      * the same v2 formulas applied to the Nov 5 operating point (p = 0.95,
        seed 0, tau = 0.92), from that day's per-exit tables, labelled as
        derived here, not as a v1 result.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import HuberRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theory as TH                                    # noqa: E402
from analysis import BOOT_SEED, N_BOOT, OUT as ANALYSIS, bootstrap_index, t_interval  # noqa: E402
from common import PROJECT                             # noqa: E402
from probes import load_probes                         # noqa: E402
from run_schema import load_split                      # noqa: E402

OUT = PROJECT / "runs" / "v2_checks"
P_CHECK = (0.95, 0.99)
EXITS = (1, 2)
SEEDS = (0, 1, 2)
MINORITY = (1, 2)
SIGMOID_SATURATES = 36.7      # 1 - sigmoid(36.7) < float64 eps: probability rounds to exactly 1
DROP_FRAC = 0.01
N_BINS = 10


def run_name(p, seed):
    return f"dominoes_core-cifar_p{p}_seed{seed}"


# --------------------------------------------------------------------------- #
# Regression diagnostics
# --------------------------------------------------------------------------- #
def design(l, s):
    return np.column_stack([l, s, np.ones_like(l)])


def cooks_distance(gamma, l, s):
    """Cook's distance of every point in the T1 OLS.

    D_i = e_i^2 / (P * MSE) * h_i / (1 - h_i)^2, with P = 3 parameters, the
    leverages h_i = diag(X (X'X)^-1 X') and MSE = SSE / (n - P). This equals
    the squared change in all fitted values when point i is left out, scaled
    by P * MSE (tested against that definition in check_checks.py).
    """
    X = design(l, s)
    beta, *_ = np.linalg.lstsq(X, gamma, rcond=None)
    e = gamma - X @ beta
    h = np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X)
    n, P = X.shape
    mse = e @ e / (n - P)
    return e ** 2 / (P * mse) * h / (1 - h) ** 2


def ols_drop_top(gamma, l, s, frac=DROP_FRAC):
    """OLS after removing the frac of points with the largest Cook's distance.
    Returns (fit dict, mask of dropped points)."""
    d = cooks_distance(gamma, l, s)
    n_drop = int(round(frac * len(d)))
    drop = np.zeros(len(d), bool)
    drop[np.argsort(d)[::-1][:n_drop]] = True
    return TH.ols(gamma[~drop], l[~drop], s[~drop]), drop


def huber(gamma, l, s, epsilon=1.35):
    """Huber regression (no penalty). Same parametrisation as TH.ols."""
    m = HuberRegressor(epsilon=epsilon, alpha=0.0, max_iter=10000).fit(np.column_stack([l, s]), gamma)
    bl, bs = m.coef_
    return {"beta_l": float(bl), "beta_s": float(bs), "c": float(m.intercept_), "ratio": float(bs / bl),
            "converged": bool(m.n_iter_ < 10000), "scale": float(m.scale_)}


def separate_slopes(gamma, l, s):
    """OLS gamma ~ b_maj * l * [s=+1] + b_min * l * [s=-1] + beta_s * s + c.

    Descriptive only: if one slope described both groups, b_maj ~ b_min."""
    maj = (s > 0).astype(float)
    X = np.column_stack([l * maj, l * (1 - maj), s, np.ones_like(l)])
    (bmaj, bmin, bs, c), *_ = np.linalg.lstsq(X, gamma, rcond=None)
    return {"beta_l_majority": float(bmaj), "beta_l_minority": float(bmin), "beta_s": float(bs), "c": float(c)}


# --------------------------------------------------------------------------- #
# Probe calibration
# --------------------------------------------------------------------------- #
def reliability(l, n_bins=N_BINS):
    """Reliability table and ECE of a binary probe from its true-class log-odds l.

    The probe predicts the class with the larger probability; its confidence is
    sigmoid(|l|) in [0.5, 1] and it is correct when l > 0. Equal-width bins on
    [0.5, 1]. ECE = sum over bins of (n_bin / n) * |accuracy - mean confidence|.
    """
    conf = 1.0 / (1.0 + np.exp(-np.abs(l)))
    correct = (l > 0).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        m = b == i
        rows.append({"bin_lo": edges[i], "bin_hi": edges[i + 1], "n": int(m.sum()),
                     "mean_conf": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    table = pd.DataFrame(rows)
    nz = table[table.n > 0]
    ece = float((nz.n / len(l) * (nz.accuracy - nz.mean_conf).abs()).sum())
    return table, ece


# --------------------------------------------------------------------------- #
# Check 1
# --------------------------------------------------------------------------- #
def load_run(p, seed):
    name = run_name(p, seed)
    test = load_split(PROJECT / "runs" / "v2" / name, "test")
    pr = load_probes(name)
    return {"gamma": TH.signed_margins(test["logits"], test["y"]), "s": TH.majority_sign(test["y"], test["a"]),
            "l": np.stack(pr["lv_test"], axis=1), "g": test["g"],
            "t1": pd.read_csv(ANALYSIS / name / "t1.csv")}


def quantiles(x, prefix):
    q = np.quantile(x, [0, 0.01, 0.5, 0.99, 1])
    return {f"{prefix}_{k}": float(v) for k, v in zip(("min", "q01", "median", "q99", "max"), q)}


def check1():
    fits, sat, calib_rows, ece_rows, counts, boot_rows = [], [], [], [], [], []
    boot_store = {}
    for p in P_CHECK:
        for seed in SEEDS:
            r = load_run(p, seed)
            minority = np.isin(r["g"], MINORITY)
            idx = bootstrap_index(r["g"], N_BOOT, BOOT_SEED)        # identical to analysis.py
            for k in EXITS:
                j = k - 1
                gam, l, s = r["gamma"][:, j], r["l"][:, j], r["s"]
                base = TH.ols(gam, l, s)
                saved = r["t1"][r["t1"].exit == k].iloc[0]
                if not np.isclose(base["ratio"], saved.test_ratio, rtol=1e-9):
                    raise ValueError(f"{p} {seed} exit {k}: OLS {base['ratio']} != t1.csv {saved.test_ratio}")
                drop_fit, dropped = ols_drop_top(gam, l, s)
                hub = huber(gam, l, s)
                sep = separate_slopes(gam, l, s)
                d = cooks_distance(gam, l, s)
                fits.append({"p": p, "seed": seed, "exit": k, "logit_p": TH.logit(p),
                             "ols_beta_l": base["beta_l"], "ols_beta_s": base["beta_s"], "ols_ratio": base["ratio"],
                             "ols_r2": 1 - np.var(gam - design(l, s) @ [base["beta_l"], base["beta_s"], base["c"]])
                             / np.var(gam),
                             "drop1pct_ratio": drop_fit["ratio"], "drop1pct_beta_l": drop_fit["beta_l"],
                             "drop1pct_beta_s": drop_fit["beta_s"], "n_dropped": int(dropped.sum()),
                             "n_dropped_minority": int((dropped & minority).sum()),
                             "cooks_max": float(d.max()), "n_cooks_gt_4_over_n": int((d > 4 / len(d)).sum()),
                             "huber_ratio": hub["ratio"], "huber_beta_l": hub["beta_l"], "huber_beta_s": hub["beta_s"],
                             "huber_converged": hub["converged"],
                             "sep_beta_l_majority": sep["beta_l_majority"], "sep_beta_l_minority": sep["beta_l_minority"],
                             "sep_beta_s": sep["beta_s"]})
                for label, m in (("majority", ~minority), ("minority", minority)):
                    sat.append({"p": p, "seed": seed, "exit": k, "subset": label, "n": int(m.sum()),
                                **quantiles(l[m], "l"), **quantiles(gam[m], "gamma"),
                                "n_abs_l_gt_10": int((np.abs(l[m]) > 10).sum()),
                                "n_abs_l_gt_20": int((np.abs(l[m]) > 20).sum()),
                                "n_sigmoid_saturated": int((np.abs(l[m]) > SIGMOID_SATURATES).sum())})
                    table, ece = reliability(l[m])
                    calib_rows.append(table.assign(p=p, seed=seed, exit=k, subset=label))
                    ece_rows.append({"p": p, "seed": seed, "exit": k, "subset": label, "ece": ece,
                                     "probe_acc": float((l[m] > 0).mean()),
                                     "mean_conf": float((1 / (1 + np.exp(-np.abs(l[m])))).mean())})
                counts.append({"p": p, "seed": seed, "exit": k, "n_minority": int(minority.sum()),
                               "n_minority_correct": int((gam[minority] > 0).sum()),
                               "n_g1_correct": int((gam[r["g"] == 1] > 0).sum()),
                               "n_g2_correct": int((gam[r["g"] == 2] > 0).sum())})
                bl, bs, _ = TH.ols_batch(gam[idx], l[idx], s[idx])
                ratio_b = bs / bl
                boot_store[(p, seed, k)] = ratio_b
                lo, hi = np.percentile(ratio_b, [2.5, 97.5])
                boot_rows.append({"p": p, "seed": seed, "exit": k, "ratio": base["ratio"], "boot_lo": lo,
                                  "boot_hi": hi, "t1csv_lo": saved.test_ratio_lo, "t1csv_hi": saved.test_ratio_hi,
                                  "logit_p_inside": bool(lo <= TH.logit(p) <= hi)})
        for k in EXITS:     # mean over seeds: each seed resampled independently (same resample index across seeds)
            mean_b = np.mean([boot_store[(p, s_, k)] for s_ in SEEDS], axis=0)
            lo, hi = np.percentile(mean_b, [2.5, 97.5])
            boot_rows.append({"p": p, "seed": "mean", "exit": k,
                              "ratio": float(np.mean([b["ratio"] for b in boot_rows
                                                      if b["p"] == p and b["exit"] == k and b["seed"] != "mean"])),
                              "boot_lo": lo, "boot_hi": hi, "t1csv_lo": np.nan, "t1csv_hi": np.nan,
                              "logit_p_inside": bool(lo <= TH.logit(p) <= hi)})

    fits = pd.DataFrame(fits)
    cols = ["ols_ratio", "drop1pct_ratio", "huber_ratio", "ols_beta_l", "ols_beta_s", "huber_beta_l", "huber_beta_s",
            "sep_beta_l_majority", "sep_beta_l_minority", "ols_r2"]
    agg = []
    for (p, k), d in fits.groupby(["p", "exit"]):
        row = {"p": p, "exit": k, "logit_p": TH.logit(p)}
        for c in cols:
            m, h = t_interval(d[c].to_numpy())
            row[f"{c}_mean"], row[f"{c}_ci95"] = m, h
        agg.append(row)
    ece = pd.DataFrame(ece_rows)
    ece_agg = []
    for (p, k, sub), d in ece.groupby(["p", "exit", "subset"]):
        m, h = t_interval(d.ece.to_numpy())
        ma, ha = t_interval(d.probe_acc.to_numpy())
        ece_agg.append({"p": p, "exit": k, "subset": sub, "ece_mean": m, "ece_ci95": h,
                        "probe_acc_mean": ma, "probe_acc_ci95": ha})
    return {"c1_fits_per_seed": fits, "c1_fits_across_seeds": pd.DataFrame(agg),
            "c1_saturation": pd.DataFrame(sat), "c1_reliability": pd.concat(calib_rows, ignore_index=True),
            "c1_ece_per_seed": ece, "c1_ece_across_seeds": pd.DataFrame(ece_agg),
            "c1_minority_counts": pd.DataFrame(counts), "c1_bootstrap": pd.DataFrame(boot_rows)}


# --------------------------------------------------------------------------- #
# Check 2
# --------------------------------------------------------------------------- #
def selection_by_exit(row, k=4):
    """Per-exit pieces of allocation and selection from one groups.csv row:
        alloc_k = (pi_conf[g,k] - pi[k]) * A[g,k]
        sel_k   = pi_conf[g,k] * (A_conf[g,k] - A[g,k])   (0 when pi_conf = 0)"""
    out = {}
    for e in range(1, k + 1):
        pc, pi, A, Ac = row[f"pi_conf_exit{e}"], row[f"pi_exit{e}"], row[f"A_exit{e}"], row[f"A_conf_exit{e}"]
        out[f"alloc_exit{e}"] = (pc - pi) * A
        out[f"sel_exit{e}"] = pc * (Ac - A) if pc > 0 else 0.0
    return out


def check2():
    rows = []
    for p in (0.8, 0.9, 0.95, 0.99):
        for seed in SEEDS:
            g = pd.read_csv(ANALYSIS / run_name(p, seed) / "groups.csv")
            mid = g[np.isclose(g.budget, 0.50)]
            for _, r in mid.iterrows():
                parts = selection_by_exit(r)
                if not (np.isclose(sum(parts[f"sel_exit{e}"] for e in range(1, 5)), r.selection) and
                        np.isclose(sum(parts[f"alloc_exit{e}"] for e in range(1, 5)), r.allocation)):
                    raise ValueError(f"per-exit pieces do not sum to groups.csv ({p}, {seed}, g{r.group})")
                rows.append({"p": p, "seed": seed, "group": int(r.group), "test_cost": r.test_cost,
                             "allocation": r.allocation, "selection": r.selection, "total": r.total, **parts})
    per_seed = pd.DataFrame(rows)
    value_cols = ["allocation", "selection", "total"] + [f"{t}_exit{e}" for t in ("alloc", "sel") for e in range(1, 5)]
    agg = []
    for (p, grp), d in per_seed.groupby(["p", "group"]):
        row = {"p": p, "group": grp}
        for c in value_cols:
            row[f"{c}_mean"], row[f"{c}_ci95"] = t_interval(d[c].to_numpy())
        agg.append(row)

    # The Nov 5 operating point (p = 0.95, seed 0, tau = 0.92), from that day's tables
    mech = PROJECT / "runs" / "dominoes_core-cifar_p0.95_seed0" / "mechanism"
    s1 = pd.read_csv(mech / "step1_per_exit_accuracy.csv")
    s2 = pd.read_csv(mech / "step2_exit_behavior.csv")
    s2 = s2[s2.group != "all"].astype({"group": int})
    v0 = json.loads((mech / "step0_verification.json").read_text())
    nov5 = []
    for grp in range(4):
        r = {"pi_exit%d" % e: v0["pi"][e - 1] for e in range(1, 5)}
        for e in range(1, 5):
            a = s1[(s1.group == grp) & (s1.exit == e)].iloc[0]
            b = s2[(s2.group == grp) & (s2.exit == e)].iloc[0]
            r[f"A_exit{e}"], r[f"pi_conf_exit{e}"], r[f"A_conf_exit{e}"] = a.acc, b.frac_of_group, b.acc_among_exiting
        parts = selection_by_exit(r)
        alloc = sum(parts[f"alloc_exit{e}"] for e in range(1, 5))
        sel = sum(parts[f"sel_exit{e}"] for e in range(1, 5))
        total = v0["acc_g_confidence"][grp] - v0["acc_g_random"][grp]
        if not np.isclose(alloc + sel, total, atol=1e-9):
            raise ValueError(f"Nov 5 decomposition does not add up for g{grp}: {alloc + sel} vs {total}")
        nov5.append({"group": grp, "tau": v0["tau"], "cost": v0["avg_cost_confidence"],
                     "allocation": alloc, "selection": sel, "total": total, **parts})
    return {"c2_v2_budget050_per_seed": per_seed, "c2_v2_budget050_across_seeds": pd.DataFrame(agg),
            "c2_nov5_tau092_p095_seed0": pd.DataFrame(nov5)}


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"{OUT} already has files; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in {**check1(), **check2()}.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"wrote {OUT / name}.csv  ({len(df)} rows)")


if __name__ == "__main__":
    main()
