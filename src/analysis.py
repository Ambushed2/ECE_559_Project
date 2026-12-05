"""Routing results, decomposition, theory tests and sanity checks for one run.

    python src/analysis.py dominoes_core-cifar_p0.95_seed0 [...]       # per run
    python src/analysis.py --summary dominoes_core-cifar_p0.95_seed{0,1,2}   # across seeds

Inputs (all must exist; see features.py and probes.py):
    runs/v2/<run>/logits_{train,val,test}.npz   saved per-exit logits
    runs/v2_derived/<run>/model/probes.npz      vehicle evidence l_{v,k}
Outputs: runs/v2_analysis/<run>/  (a new folder; run folders are never written,
and an existing analysis folder is never overwritten: analyze_run refuses)

DATA DISCIPLINE
---------------
    val-A   probes only (fit in probes.py).
    val-B   probe temperatures (probes.py); the routing THRESHOLDS for every
            budget; the full network's worst group for the "held fixed"
            worst-group metric; the T1 ratio used by the fitted version of T2.
    test    only evaluated. The one regression run on test is T1, which is a
            descriptive statistic requested as such; nothing downstream uses
            its coefficients (the fitted T2 uses the val-B ratio instead).

ROUTING (definitions unchanged from routing.py)
-----------------------------------------------
Confidence routing: an input leaves at the first exit among 1..K-1 whose
max-softmax probability is >= tau, otherwise at exit K.
Budgets: the cheapest achievable average compute (everyone at exit 1), then
every multiple of 0.05 above it up to 1.0. For each budget, tau is the
candidate threshold whose average compute ON VAL-B is closest to the budget
(ties to the smaller tau). Candidates are all distinct val-B confidences at
exits 1..K-1, plus +inf (nobody leaves early), so every achievable val-B
compute level is available. That tau is then applied to test; the compute
actually used on test is reported next to the budget.
Matched random routing: on test, the same fraction pi_k of inputs at every
exit as confidence routing, assigned independently of the input; group
accuracies are the exact expectations  acc_rand[g] = sum_k pi_k * A[g, k].
References: each fixed exit (exit 4 = full network) and an oracle that sends
each input to its earliest correct exit (exit K if none is correct), with
the oracle's own average compute.

METRICS, per budget
-------------------
per-group accuracy; worst-group accuracy (a) min over groups, separately for
each policy, (b) on the full network's worst group, chosen on val-B and held
fixed; average accuracy (test groups are equal-sized, so this is the mean
over inputs); gains = confidence - random, overall and per group.

DECOMPOSITION, per group (exact identity, asserted to 1e-9)
    total      = acc_conf[g] - acc_rand[g]
    allocation = sum_k (pi_conf[g,k] - pi[k]) * A[g,k]
    selection  = sum_k pi_conf[g,k] * (A_conf[g,k] - A[g,k])
pi_conf[g,k]: fraction of group g that confidence routing sends to exit k.
A_conf[g,k]: exit-k accuracy on exactly those inputs (term is 0 when none).
Allocation: gain from sending group g to better or worse exits than average.
Selection: gain from WHICH group-g inputs go to each exit.

UNCERTAINTY
-----------
Within one run: bootstrap over test inputs, resampling within each group (so
group sizes stay fixed), 1000 resamples, fixed seed; thresholds stay fixed
(they come from val-B); pi_k, A[g,k] and therefore the random baseline are
recomputed in each resample. 95% percentile intervals.
Across seeds (--summary): mean and 95% t-interval, mean +/- t_{0.975,n-1} *
SD / sqrt(n) with n = number of seeds (3: t = 4.303).

THEORY TESTS: T1 (claim C1) and T2 (claim C2); see theory.py. T3 and T4 were
dropped from scope on 2026-11-22. (The p = 0.95 analysis folders made before
that date also contain t3.csv and t4.csv; they are not used.)
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import theory as TH
from common import PROJECT
from features import DERIVED
from probes import load_probes, split_val
from routing import NUM_GROUPS, exit_predictions, route_confidence
from run_schema import load_split

RUNS = PROJECT / "runs" / "v2"
# NN_ANALYSIS: see features.DERIVED; default is the project's own folder.
OUT = Path(os.environ.get("NN_ANALYSIS", PROJECT / "runs" / "v2_analysis"))
BUDGET_STEP = 0.05
MID_BUDGET = 0.50        # the budget used for headline/decomposition summaries
N_BOOT = 1000
BOOT_SEED = 0
MINORITY = (1, 2)        # g = 2y + a: (y=0, a=1) and (y=1, a=0)


# --------------------------------------------------------------------------- #
# Budgets and thresholds (val-B only)
# --------------------------------------------------------------------------- #
def budget_grid(min_cost, step=BUDGET_STEP):
    """The cheapest achievable compute, then each multiple of `step` above it
    up to 1.0. Rounded to 10 decimals so 0.35 is 0.35, not 0.35000000000000003."""
    k0 = int(np.floor(min_cost / step + 1e-9)) + 1
    return [float(min_cost)] + [round(k * step, 10) for k in range(k0, int(round(1 / step)) + 1)]


def threshold_curve(conf, cost):
    """Every candidate threshold and the average compute it gives on `conf`.

    Candidates: distinct confidences at exits 1..K-1, plus +inf.
    """
    taus = np.append(np.unique(conf[:, :-1]), np.inf)
    costs = np.array([cost[route_confidence(conf, t)].mean() for t in taus])
    return taus, costs


def choose_threshold(taus, costs, budget):
    """The candidate whose compute is closest to `budget`; ties -> smaller tau."""
    i = np.lexsort((taus, np.abs(costs - budget)))[0]
    return float(taus[i]), float(costs[i])


# --------------------------------------------------------------------------- #
# Evaluation on test
# --------------------------------------------------------------------------- #
def group_means(values, g):
    """Mean of `values` (N,) or (N, K) within each group -> (4,) or (4, K)."""
    return np.stack([values[g == grp].mean(axis=0) for grp in range(NUM_GROUPS)])


def evaluate(exits, correct, g, cost, worst_fixed):
    """All metrics and the decomposition for one assignment of inputs to exits.

    correct: (N, K) bool, whether exit k is right on input i.
    Returns a dict of scalars and per-group arrays.
    """
    n, k = correct.shape
    chosen = correct[np.arange(n), exits]
    acc_c = group_means(chosen.astype(float), g)
    A = group_means(correct.astype(float), g)                      # (4, K)
    pi = np.bincount(exits, minlength=k) / n
    acc_r = A @ pi

    pi_conf = np.zeros((NUM_GROUPS, k))
    A_conf = np.zeros((NUM_GROUPS, k))
    for grp in range(NUM_GROUPS):
        m = g == grp
        pi_conf[grp] = np.bincount(exits[m], minlength=k) / m.sum()
        for j in range(k):
            sel = m & (exits == j)
            A_conf[grp, j] = correct[sel, j].mean() if sel.any() else A[grp, j]   # weight 0 anyway
    allocation = ((pi_conf - pi) * A).sum(axis=1)
    selection = (pi_conf * (A_conf - A)).sum(axis=1)
    total = acc_c - acc_r
    err = float(np.abs(allocation + selection - total).max())
    assert err <= 1e-9, f"decomposition does not add up: max error {err}"

    return {
        "test_cost": float(pi @ cost), "pi": pi,
        "acc_conf": acc_c, "acc_rand": acc_r,
        "avg_conf": float(chosen.mean()), "avg_rand": float(correct.mean(axis=0) @ pi),
        "wga_conf": float(acc_c.min()), "worst_conf": int(acc_c.argmin()),
        "wga_rand": float(acc_r.min()), "worst_rand": int(acc_r.argmin()),
        "wgaF_conf": float(acc_c[worst_fixed]), "wgaF_rand": float(acc_r[worst_fixed]),
        "pi_conf": pi_conf, "A_conf": A_conf, "A": A,
        "allocation": allocation, "selection": selection, "total": total, "decomp_max_err": err,
    }


def bootstrap_index(g, reps, seed):
    """(reps, N) indices resampling within each group: column positions that
    belong to group g are filled only with positions from group g."""
    rng = np.random.default_rng(seed)
    idx = np.empty((reps, len(g)), dtype=np.int64)
    for grp in range(NUM_GROUPS):
        where = np.flatnonzero(g == grp)
        idx[:, where] = rng.choice(where, size=(reps, len(where)))
    return idx


def bootstrap_gains(idx, exits, correct, g, worst_fixed):
    """Gains (confidence - random) in every resample, vectorised over resamples.

    Returns dict of arrays (R,): gain_wga, gain_wgaF, gain_avg, gain_g0..3,
    wga_conf, wga_rand. pi_k and A[g,k] are recomputed from each resample, so
    the random baseline stays compute-matched within the resample.
    """
    reps, n = idx.shape
    k = correct.shape[1]
    corr = correct[idx]                                   # (R, N, K)
    ex = exits[idx]                                       # (R, N)
    chosen = np.take_along_axis(corr, ex[..., None], axis=2)[..., 0]
    acc_c = np.stack([chosen[:, g == grp].mean(axis=1) for grp in range(NUM_GROUPS)], axis=1)   # (R, 4)
    A = np.stack([corr[:, g == grp].mean(axis=1) for grp in range(NUM_GROUPS)], axis=1)         # (R, 4, K)
    pi = np.stack([(ex == j).mean(axis=1) for j in range(k)], axis=1)                          # (R, K)
    acc_r = np.einsum("rgk,rk->rg", A, pi)
    out = {"gain_wga": acc_c.min(1) - acc_r.min(1),
           "gain_wgaF": acc_c[:, worst_fixed] - acc_r[:, worst_fixed],
           "gain_avg": chosen.mean(1) - np.einsum("rk,rk->r", corr.mean(1), pi),
           "wga_conf": acc_c.min(1), "wga_rand": acc_r.min(1)}
    out.update({f"gain_g{grp}": acc_c[:, grp] - acc_r[:, grp] for grp in range(NUM_GROUPS)})
    return out


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def oracle_exits(correct):
    """Earliest correct exit per input; the last exit when none is correct."""
    k = correct.shape[1]
    return np.where(correct.any(axis=1), correct.argmax(axis=1), k - 1)


# --------------------------------------------------------------------------- #
# The budget sweep
# --------------------------------------------------------------------------- #
def sweep(conf_B, conf_T, correct_T, g_T, cost, worst_fixed, budgets, boot_idx=None):
    """Thresholds from val-B, evaluation on test, at every budget.

    Returns (rows, details): one summary row per budget, and the evaluate()
    dicts keyed by budget (for the per-group tables).
    """
    taus, costs = threshold_curve(conf_B, cost)
    rows, details = [], {}
    for b in budgets:
        tau, valB_cost = choose_threshold(taus, costs, b)
        exits = route_confidence(conf_T, tau)
        ev = evaluate(exits, correct_T, g_T, cost, worst_fixed)
        ev["exits"], ev["tau"] = exits, tau
        row = {"budget": b, "tau": tau, "valB_cost": valB_cost, "test_cost": ev["test_cost"],
               "avg_conf": ev["avg_conf"], "avg_rand": ev["avg_rand"], "gain_avg": ev["avg_conf"] - ev["avg_rand"],
               "wga_conf": ev["wga_conf"], "wga_rand": ev["wga_rand"], "gain_wga": ev["wga_conf"] - ev["wga_rand"],
               "worst_conf": ev["worst_conf"], "worst_rand": ev["worst_rand"],
               "wgaF_conf": ev["wgaF_conf"], "wgaF_rand": ev["wgaF_rand"],
               "gain_wgaF": ev["wgaF_conf"] - ev["wgaF_rand"]}
        for grp in range(NUM_GROUPS):
            row[f"acc_conf_g{grp}"] = float(ev["acc_conf"][grp])
            row[f"acc_rand_g{grp}"] = float(ev["acc_rand"][grp])
            row[f"gain_g{grp}"] = float(ev["total"][grp])
        row.update({f"pi_exit{j + 1}": float(v) for j, v in enumerate(ev["pi"])})
        if boot_idx is not None:
            bs = bootstrap_gains(boot_idx, exits, correct_T, g_T, worst_fixed)
            for key, vals in bs.items():
                row[f"{key}_lo"], row[f"{key}_hi"] = ci(vals)
        rows.append(row)
        details[b] = ev
    return pd.DataFrame(rows), details


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #
def analyze_run(run_name, n_boot=N_BOOT):
    run_dir = RUNS / run_name
    meta = json.loads((run_dir / "meta.json").read_text())
    p, cost, k = float(meta["p"]), np.array(meta["exit_cost"]), int(meta["num_exits"])
    lp = TH.logit(p)
    out = OUT / run_name
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists; refusing to overwrite an analysis")
    out.mkdir(parents=True, exist_ok=True)

    val, test, train = (load_split(run_dir, s) for s in ("val", "test", "train"))
    pr = load_probes(run_name)
    in_a = split_val(val["g"])
    assert np.array_equal(in_a, pr["valA_mask"]), "val-A/val-B split differs from the one the probes used"
    B = {key: v[~in_a] for key, v in val.items()}               # val-B only from here on

    pred_B, conf_B = exit_predictions(B["logits"])
    pred_T, conf_T = exit_predictions(test["logits"])
    correct_B = pred_B == B["y"][:, None]
    correct_T = pred_T == test["y"][:, None]
    g_T = test["g"]

    # Full network's worst group, chosen on val-B and held fixed.
    full_B = group_means(correct_B[:, -1].astype(float), B["g"])
    worst_fixed = int(full_B.argmin())
    budgets = budget_grid(cost[0])
    boot_idx = bootstrap_index(g_T, n_boot, BOOT_SEED)

    # ---- routing at every budget, with bootstrap ----
    budget_df, details = sweep(conf_B, conf_T, correct_T, g_T, cost, worst_fixed, budgets, boot_idx)
    budget_df.insert(0, "run", run_name)
    budget_df.insert(1, "p", p)
    budget_df.insert(2, "seed", meta["seed"])
    budget_df.to_csv(out / "budgets.csv", index=False)

    # ---- per group: exit fractions, accuracies, decomposition ----
    grows = []
    for b, ev in details.items():
        for grp in range(NUM_GROUPS):
            r = {"budget": b, "test_cost": ev["test_cost"], "group": grp,
                 "acc_conf": ev["acc_conf"][grp], "acc_rand": ev["acc_rand"][grp],
                 "allocation": ev["allocation"][grp], "selection": ev["selection"][grp],
                 "total": ev["total"][grp], "decomp_max_err": ev["decomp_max_err"]}
            for j in range(k):
                r[f"pi_conf_exit{j + 1}"] = ev["pi_conf"][grp, j]
                r[f"pi_exit{j + 1}"] = ev["pi"][j]
                r[f"A_exit{j + 1}"] = ev["A"][grp, j]
                r[f"A_conf_exit{j + 1}"] = ev["A_conf"][grp, j] if ev["pi_conf"][grp, j] > 0 else np.nan
            grows.append(r)
    pd.DataFrame(grows).to_csv(out / "groups.csv", index=False)

    # ---- references: fixed exits (exit 4 = full network) and the oracle ----
    A_T = group_means(correct_T.astype(float), g_T)
    refs = []
    for j in range(k):
        refs.append({"policy": "full network" if j == k - 1 else f"exit {j + 1}", "cost": float(cost[j]),
                     **{f"acc_g{grp}": A_T[grp, j] for grp in range(NUM_GROUPS)},
                     "wga": float(A_T[:, j].min()), "avg": float(correct_T[:, j].mean())})
    ox = oracle_exits(correct_T)
    oacc = group_means(correct_T[np.arange(len(ox)), ox].astype(float), g_T)
    refs.append({"policy": "oracle", "cost": float(cost[ox].mean()),
                 **{f"acc_g{grp}": oacc[grp] for grp in range(NUM_GROUPS)},
                 "wga": float(oacc.min()), "avg": float(correct_T[np.arange(len(ox)), ox].mean())})
    pd.DataFrame(refs).to_csv(out / "references.csv", index=False)

    # ---- theory ----
    gam_T = TH.signed_margins(test["logits"], test["y"])
    gam_B = TH.signed_margins(B["logits"], B["y"])
    s_T = TH.majority_sign(test["y"], test["a"])
    s_B = TH.majority_sign(B["y"], B["a"])
    lv_T = np.stack(pr["lv_test"], axis=1)                       # (N_test, K)
    lv_B = np.stack(pr["lv_valB"], axis=1)                       # (N_valB, K)
    minT = np.isin(g_T, MINORITY)

    t1, t2 = [], []
    for j in range(k):
        f_T = TH.ols(gam_T[:, j], lv_T[:, j], s_T)
        f_B = TH.ols(gam_B[:, j], lv_B[:, j], s_B)
        bl, bs, c = TH.ols_batch(gam_T[boot_idx, j], lv_T[boot_idx, j], s_T[boot_idx])
        ratio = bs / bl
        t1.append({"exit": j + 1, "logit_p": lp, **{f"test_{key}": v for key, v in f_T.items()},
                   "test_beta_l_lo": ci(bl)[0], "test_beta_l_hi": ci(bl)[1],
                   "test_beta_s_lo": ci(bs)[0], "test_beta_s_hi": ci(bs)[1],
                   "test_ratio_lo": ci(ratio)[0], "test_ratio_hi": ci(ratio)[1],
                   **{f"valB_{key}": v for key, v in f_B.items()}})

        # T2, pooled minority and each minority group
        for label, mask in (("minority", minT), ("g1", g_T == 1), ("g2", g_T == 2)):
            obs = float((gam_T[mask, j] > 0).mean())
            pt = TH.predicted_minority_accuracy(lv_T[mask, j], lp)
            pf = TH.predicted_minority_accuracy(lv_T[mask, j], f_B["ratio"])
            # bootstrap: restrict each resample to the rows of this subset
            cols = np.flatnonzero(mask)
            sub = boot_idx[:, cols]                              # within-group resample of these rows
            obs_b = (gam_T[sub, j] > 0).mean(1)
            pt_b = (lv_T[sub, j] > lp).mean(1)
            t2.append({"exit": j + 1, "subset": label, "n": int(mask.sum()), "observed": obs,
                       "observed_lo": ci(obs_b)[0], "observed_hi": ci(obs_b)[1],
                       "pred_theory": pt, "pred_theory_lo": ci(pt_b)[0], "pred_theory_hi": ci(pt_b)[1],
                       "pred_fitted": pf, "fitted_threshold_valB_ratio": f_B["ratio"], "logit_p": lp})
    pd.DataFrame(t1).to_csv(out / "t1.csv", index=False)
    pd.DataFrame(t2).to_csv(out / "t2.csv", index=False)

    # ---- sanity checks ----
    pred_tr = exit_predictions(train["logits"])[0]
    corr_tr = pred_tr == train["y"][:, None]
    sanity = {
        "run": run_name, "p": p, "seed": meta["seed"],
        "minority_acc_train": [float(corr_tr[np.isin(train["g"], MINORITY), j].mean()) for j in range(k)],
        "minority_acc_test": [float(correct_T[minT, j].mean()) for j in range(k)],
        "n_minority_train": int(np.isin(train["g"], MINORITY).sum()),
        "n_minority_test": int(minT.sum()),
        "exit4_on_minority": {
            f"g{grp}": {"n": int((g_T == grp).sum()),
                        "frac_predicts_label": float((pred_T[g_T == grp, -1] == test["y"][g_T == grp]).mean()),
                        "frac_predicts_digit_class": float((pred_T[g_T == grp, -1] == test["a"][g_T == grp]).mean()),
                        "frac_predicts_class1": float((pred_T[g_T == grp, -1] == 1).mean())}
            for grp in MINORITY},
        "thresholds": {
            "source": "val-B only: threshold_curve() receives the val-B confidences and nothing else",
            "n_valB": int((~in_a).sum()),
            "valB_idx_sha256": hashlib.sha256(np.flatnonzero(~in_a).tobytes()).hexdigest(),
            "valA_mask_matches_probes": True,
        },
        "worst_group_fixed_from_valB": worst_fixed,
        "full_network_group_acc_valB": full_B.tolist(),
        "decomposition_max_abs_error": float(max(ev["decomp_max_err"] for ev in details.values())),
        "n_boot": n_boot, "boot_seed": BOOT_SEED,
    }
    (out / "sanity.json").write_text(json.dumps(sanity, indent=2) + "\n")
    return out


# --------------------------------------------------------------------------- #
# Across seeds
# --------------------------------------------------------------------------- #
def t_interval(x):
    """Mean and 95% t-interval half-width over seeds (n-1 degrees of freedom)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return float(x.mean()), float(half)


def summarize(run_names, out_path):
    """Mean +/- 95% t-interval across runs for the budget table, T1 and T2."""
    def agg(frames, keys, cols):
        df = pd.concat(frames)
        rows = []
        for key, grp in df.groupby(keys, sort=True):
            r = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            r["n_seeds"] = len(grp)
            for c in cols:
                r[f"{c}_mean"], r[f"{c}_ci95"] = t_interval(grp[c])
            rows.append(r)
        return pd.DataFrame(rows)

    load = lambda f: [pd.read_csv(OUT / r / f) for r in run_names]
    bcols = ["test_cost", "wga_conf", "wga_rand", "gain_wga", "wgaF_conf", "wgaF_rand", "gain_wgaF",
             "avg_conf", "avg_rand", "gain_avg"] + [f"gain_g{g}" for g in range(NUM_GROUPS)]
    out_path = Path(out_path)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(f"{out_path} already exists; refusing to overwrite a summary")
    out_path.mkdir(parents=True, exist_ok=True)
    agg(load("budgets.csv"), ["budget"], bcols).to_csv(out_path / "budgets.csv", index=False)
    agg(load("t1.csv"), ["exit"], ["test_beta_l", "test_beta_s", "test_ratio", "valB_ratio", "logit_p"]) \
        .to_csv(out_path / "t1.csv", index=False)
    agg(load("t2.csv"), ["exit", "subset"], ["observed", "pred_theory", "pred_fitted"]) \
        .to_csv(out_path / "t2.csv", index=False)
    agg(load("groups.csv"), ["budget", "group"], ["allocation", "selection", "total"]) \
        .to_csv(out_path / "decomposition.csv", index=False)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", help="run names (folders under runs/v2)")
    parser.add_argument("--summary", help="write the across-seed summary to runs/v2_analysis/<this name>")
    args = parser.parse_args()
    if args.summary:
        print(summarize(args.runs, OUT / args.summary))
    else:
        for run in args.runs:
            print(analyze_run(run))


if __name__ == "__main__":
    main()
