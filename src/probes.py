"""Linear probes for vehicle and digit evidence at each exit.

    python src/probes.py dominoes_core-cifar_p0.95_seed0 [more run names]

WHAT A PROBE MEASURES HERE
--------------------------
The theory writes the Bayes log-odds for the true class as
    gamma*(x) = l_v(x) + s(x) * logit(p),
where l_v is the evidence from the VEHICLE alone. To measure l_v at exit k
we fit a logistic regression that predicts the vehicle class from exactly the
features exit head k sees (features.py). It is fit on BALANCED data (val,
p = 0.5), where the digit carries no information about the label, so the
probe has no incentive to use the digit: its output estimates vehicle
evidence only. The output is turned into calibrated log-odds and oriented to
the TRUE class:
    l_{v,k}(x) = (2y - 1) * z_k(x) / T_k,
positive when the probe favours the correct vehicle class.

A digit probe is fit the same way (target a). Its accuracy is reported
because the theory assumes the digit is nearly perfectly decodable.

DATA DISCIPLINE (nothing is fit on test)
    val-A  (half of val, stratified by group, fixed seed): standardisation,
           the probe weights, and the choice of C by 5-fold CV.
    val-B  (the other half): the temperature T_k only.
    test   only has the fitted probe applied to it.

WHY THESE CHOICES
    Standardise features: the L2 penalty then treats every channel alike,
        whatever its scale.
    C by 5-fold stratified CV on log-loss: the quantity used downstream is a
        log-odds VALUE, not just a decision, so the probe is tuned for
        probability quality, not accuracy.
    Temperature scaling on val-B: L2 shrinks log-odds toward 0 and
        in-sample fits overshoot; one scalar per probe corrects the overall
        scale without changing which side of 0 any input falls on.

OUTPUT: runs/v2_derived/<run>/model/probes.npz and probes.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from features import DERIVED, load_features

VAL_SPLIT_SEED = 0                      # fixed: val-A / val-B are the same for every run
C_GRID = np.logspace(-4, 2, 13)         # inverse L2 strength; 1e-4 .. 1e2
CV_FOLDS = 5


def split_val(g, seed=VAL_SPLIT_SEED):
    """Boolean mask selecting val-A; ~mask is val-B.

    Stratified by group: within each group a fixed random half goes to A, so
    A and B have the same group sizes (to within 1 for odd counts) and the same
    balance (p = 0.5) as val. Every run uses the same images in val, so with
    the same seed every run gets the same A/B partition.
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(g), dtype=bool)
    for grp in np.unique(g):
        where = np.flatnonzero(g == grp)
        mask[rng.permutation(where)[: len(where) // 2]] = True
    return mask


def fit_temperature(z, t):
    """The temperature T > 0 minimising the log-loss of sigmoid(z / T) on (z, t).

    Optimised over log T so T stays positive; bounds e^-5 .. e^5 are far wider
    than anything plausible. Returns T.
    """
    sign = 2 * t - 1

    def nll(log_temp):
        return np.mean(np.logaddexp(0.0, -sign * z / np.exp(log_temp)))

    return float(np.exp(minimize_scalar(nll, bounds=(-5, 5), method="bounded").x))


class Probe:
    """Standardiser + L2 logistic regression (C by CV) + temperature."""

    def fit(self, X_a, t_a, X_b, t_b, seed=0):
        self.scaler = StandardScaler().fit(X_a)
        self.clf = LogisticRegressionCV(
            Cs=C_GRID, cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed),
            scoring="neg_log_loss", max_iter=10000).fit(self.scaler.transform(X_a), t_a)
        self.C = float(self.clf.C_[0])
        self.T = fit_temperature(self.raw_log_odds(X_b), t_b)
        return self

    def raw_log_odds(self, X):
        """Uncalibrated log-odds of class 1."""
        return self.clf.decision_function(self.scaler.transform(X))

    def log_odds(self, X):
        """Calibrated log-odds of class 1."""
        return self.raw_log_odds(X) / self.T


def mean_nll(z, t):
    return float(np.mean(np.logaddexp(0.0, -(2 * t - 1) * z)))


def run_probes(run_name, root=DERIVED, checkpoint="model"):
    """Fits vehicle and digit probes at every exit of one run; saves outputs.

    Saves, for val-B and test, per exit: l_v (calibrated vehicle log-odds of the
    TRUE class) and the digit probe's calibrated log-odds of a = 1.
    """
    val = load_features(run_name, "val", checkpoint, root)
    test = load_features(run_name, "test", checkpoint, root)
    in_a = split_val(val["g"])
    out_arrays = {"valA_mask": in_a}
    report = {"run": run_name, "checkpoint": checkpoint, "n_valA": int(in_a.sum()),
              "n_valB": int((~in_a).sum()), "n_test": int(len(test["y"])), "exits": []}

    for k in range(len(val["f"])):
        Xa, Xb, Xt = val["f"][k][in_a], val["f"][k][~in_a], test["f"][k]
        row = {"exit": k + 1}
        for name, target in (("vehicle", "y"), ("digit", "a")):
            ta, tb, tt = val[target][in_a], val[target][~in_a], test[target]
            pr = Probe().fit(Xa, ta, Xb, tb)
            zb, zt = pr.log_odds(Xb), pr.log_odds(Xt)
            row[name] = {
                "C": pr.C, "T": pr.T,
                "valB_acc": float(((zb > 0) == tb).mean()),
                "test_acc": float(((zt > 0) == tt).mean()),
                "valB_nll_raw": mean_nll(pr.raw_log_odds(Xb), tb),
                "valB_nll_cal": mean_nll(zb, tb),
                "test_nll_cal": mean_nll(zt, tt),
            }
            if name == "vehicle":
                out_arrays[f"lv_valB_{k}"] = (2 * tb - 1) * zb     # oriented to the true class
                out_arrays[f"lv_test_{k}"] = (2 * tt - 1) * zt
            else:
                out_arrays[f"digit_valB_{k}"] = zb
                out_arrays[f"digit_test_{k}"] = zt
        report["exits"].append(row)

    out = Path(root) / run_name / checkpoint
    np.savez_compressed(out / "probes.npz", **out_arrays)
    (out / "probes.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def load_probes(run_name, root=DERIVED, checkpoint="model"):
    """Returns dict with valA_mask, lv_valB / lv_test / digit_valB / digit_test
    as lists over exits."""
    with np.load(Path(root) / run_name / checkpoint / "probes.npz") as d:
        raw = {k: d[k] for k in d.files}
    k = sum(1 for key in raw if key.startswith("lv_test_"))
    out = {"valA_mask": raw["valA_mask"]}
    for name in ("lv_valB", "lv_test", "digit_valB", "digit_test"):
        out[name] = [raw[f"{name}_{j}"] for j in range(k)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", help="run names (folders under runs/v2_derived)")
    parser.add_argument("--checkpoint", default="model")
    args = parser.parse_args()
    for run in args.runs:
        rep = run_probes(run, checkpoint=args.checkpoint)
        for r in rep["exits"]:
            v, d = r["vehicle"], r["digit"]
            print(f"{run} exit {r['exit']}: vehicle C={v['C']:.4g} T={v['T']:.3f} "
                  f"acc valB {v['valB_acc']:.4f} test {v['test_acc']:.4f} | "
                  f"digit acc valB {d['valB_acc']:.4f} test {d['test_acc']:.4f}")


if __name__ == "__main__":
    main()
