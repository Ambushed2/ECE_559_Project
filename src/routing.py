"""Exit rules and metrics, computed from saved logits. No network is run here.

INPUT
-----
For one trained network and one evaluation set, train.py saves:
    logits  (N, K, C)  the class scores of every image at every exit
                       (N images, K = 4 exits, C = 2 classes)
    y       (N,)       true label
    a       (N,)       spurious attribute
    g       (N,)       group = 2*y + a
An "exit rule" assigns each image one exit index in 0..K-1 (0 = earliest). The
prediction used for an image is the one made at its assigned exit.

THE THREE RULES
---------------
1. Confidence exiting (the method being studied).
   Turn each exit's logits into probabilities with softmax. The exit's
   "confidence" is its largest probability. Walk through the exits in order and
   leave at the first one whose confidence is at least a threshold tau; if none
   of the first K-1 qualifies, use the last exit. Raising tau makes the rule
   pickier, so more images travel deeper and average compute rises.

2. Fixed cutoff (a baseline).
   Every image leaves at the same exit k. Four operating points, one per exit.

3. Random routing (the key control).
   Send the SAME FRACTION of images to each exit as confidence exiting does at
   a given threshold, but choose WHICH images at random, ignoring the input.
   It therefore has exactly the same average compute. Any difference from
   confidence exiting is then due to *which* images get less computation, not
   *how much* computation is used overall.

"MATCHED COMPUTE", PRECISELY
----------------------------
Two rules are compute-matched here when they send the same number of images to
every exit (pi_k below). That implies the same average MACs. It is the stronger
of the two possible definitions: matching only the average MACs would allow a
different mix of exits.

RANDOM ROUTING HAS A CLOSED FORM
--------------------------------
Let A[g, k] be the accuracy of exit k on group g (everyone in g forced to exit
k), and pi[k] the fraction of all images sent to exit k. Under random routing
an image's exit is independent of everything about the image, so

    expected accuracy on group g  =  sum over k of  pi[k] * A[g, k].

That is an exact expectation, with no sampling noise, and it is what is reported
as `acc_g*` and `wga` on the random-routing rows:

    wga(random) = min over g of [ sum_k pi[k] * A[g, k] ].

Note this is the worst group's EXPECTED accuracy. A single random draw has
group accuracies that scatter around those expectations, and the minimum of
noisy numbers is on average a little lower than the minimum of their means. To
show how large that effect is, `sweep` also draws actual random assignments and
reports the mean and standard deviation of the worst-group accuracy across the
draws (`wga_draw_mean`, `wga_draw_std`).
"""

import numpy as np
import pandas as pd

NUM_GROUPS = 4


# --------------------------------------------------------------------------- #
# Per-exit quantities
# --------------------------------------------------------------------------- #
def softmax(logits):
    """Converts scores to probabilities along the last axis.

    softmax(z)_c = exp(z_c) / sum_j exp(z_j). Subtracting the row maximum first
    changes nothing mathematically (it cancels) but avoids overflow in exp.
    """
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def exit_predictions(logits):
    """Returns (pred, conf), each of shape (N, K).

    pred[i, k] = the class exit k predicts for image i (the largest score).
    conf[i, k] = exit k's confidence for image i (the largest probability).
    With two classes, conf is always between 0.5 and 1.
    """
    prob = softmax(logits.astype(np.float64))
    return prob.argmax(axis=-1), prob.max(axis=-1)


# --------------------------------------------------------------------------- #
# The exit rules: each returns an array `exits` of shape (N,), values in 0..K-1
# --------------------------------------------------------------------------- #
def route_confidence(conf, tau):
    """Leave at the first exit whose confidence is >= tau, else at the last exit."""
    n, k = conf.shape
    qualifies = conf[:, : k - 1] >= tau              # the last exit is the fallback
    first = qualifies.argmax(axis=1)                 # index of the first True (0 if none)
    return np.where(qualifies.any(axis=1), first, k - 1)


def route_fixed(n, k):
    """Every image leaves at exit k."""
    return np.full(n, k, dtype=np.int64)


def route_random(exits, rng):
    """A random assignment with the same number of images at each exit as `exits`.

    Shuffling the assignment keeps the counts identical and breaks any link
    between an image and its exit.
    """
    return rng.permutation(exits)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def group_accuracy(correct, g):
    """Accuracy within each of the four groups. NaN for an empty group."""
    out = np.full(NUM_GROUPS, np.nan)
    for grp in range(NUM_GROUPS):
        mask = g == grp
        if mask.any():
            out[grp] = correct[mask].mean()
    return out


def per_exit_group_accuracy(pred, y, g):
    """A[g, k]: accuracy of exit k on group g when everyone is forced to exit k."""
    k = pred.shape[1]
    return np.stack([group_accuracy(pred[:, j] == y, g) for j in range(k)], axis=1)


def equalized_odds_gap(chosen_pred, y, a):
    """How differently the two values of the spurious attribute are treated.

    For each true class y, compare the rate of predicting class 1 between a=0
    and a=1. The gap is the larger of the two differences. Zero means the
    prediction, given the true label, does not depend on a. This is the fairness
    measure of Hardt et al. (2016) and the one Chiu et al. report; it is here
    so the results can be compared with theirs. Note that it can be small when
    all groups are served equally badly, which is why worst-group accuracy is
    the primary metric.
    """
    gaps = []
    for cls in (0, 1):
        rates = [chosen_pred[(y == cls) & (a == att)].mean() for att in (0, 1)]
        gaps.append(abs(rates[0] - rates[1]))
    return float(max(gaps))


def summarize(exits, pred, y, a, g, cost):
    """All metrics for one assignment of images to exits.

    cost[k] is the compute of leaving at exit k (any unit; see compute.py).
    """
    n, k = pred.shape
    chosen = pred[np.arange(n), exits]               # the prediction actually used
    correct = chosen == y
    acc_g = group_accuracy(correct, g)
    frac = np.bincount(exits, minlength=k) / n
    row = {
        "avg_cost": float(frac @ cost),
        "avg_acc": float(correct.mean()),
        "wga": float(np.nanmin(acc_g)),
        "worst_group": int(np.nanargmin(acc_g)),
        "eo_gap": equalized_odds_gap(chosen, y, a),
    }
    row.update({f"acc_g{i}": float(v) for i, v in enumerate(acc_g)})
    row.update({f"frac_exit{j + 1}": float(v) for j, v in enumerate(frac)})
    return row


def exit_distribution_by_group(exits, g, num_exits):
    """D[g, k]: of the images in group g, the fraction that leave at exit k."""
    out = np.zeros((NUM_GROUPS, num_exits))
    for grp in range(NUM_GROUPS):
        mask = g == grp
        if mask.any():
            out[grp] = np.bincount(exits[mask], minlength=num_exits) / mask.sum()
    return out


# --------------------------------------------------------------------------- #
# The sweep: every rule, every threshold
# --------------------------------------------------------------------------- #
def default_thresholds():
    """Confidence thresholds to sweep.

    With two classes confidence lies in [0.5, 1]. A trained network is very
    confident on most images, so the interesting thresholds are crowded close
    to 1; the grid is therefore even from 0.5 to 0.99 and then steps towards 1
    as 1 - 10^-k. The final value, above 1, can never be reached, so it sends
    every image to the last exit (the full network).
    """
    coarse = np.linspace(0.5, 0.99, 50)
    fine = 1.0 - np.logspace(-2, -8, 25)
    return np.unique(np.concatenate([coarse, fine, [1.01]]))


def sweep(logits, y, a, g, cost, thresholds=None, n_draws=200, seed=0):
    """Evaluates all three rules.

    Returns (curves, exit_table):

    curves: one row per operating point, with a `rule` column:
        "fixed"       4 rows, one per exit (`threshold` is empty)
        "confidence"  one row per threshold
        "random"      one row per threshold, compute-matched to the confidence
                      row with the same threshold. Its accuracies are the exact
                      expectations; `wga_draw_mean` / `wga_draw_std` come from
                      `n_draws` actual random assignments.

    exit_table: for confidence exiting, at every threshold, the fraction of
        each group leaving at each exit (long format: threshold, group, exit,
        fraction). This is the diagnostic that shows WHICH groups are routed
        early.
    """
    thresholds = default_thresholds() if thresholds is None else np.asarray(thresholds)
    cost = np.asarray(cost, dtype=np.float64)
    pred, conf = exit_predictions(logits)
    n, k = pred.shape
    rng = np.random.default_rng(seed)
    A = per_exit_group_accuracy(pred, y, g)          # (groups, exits)
    rows, exit_rows = [], []

    for j in range(k):
        rows.append({"rule": "fixed", "threshold": np.nan, "exit": j + 1,
                     **summarize(route_fixed(n, j), pred, y, a, g, cost)})

    for tau in thresholds:
        exits = route_confidence(conf, tau)
        conf_row = summarize(exits, pred, y, a, g, cost)
        rows.append({"rule": "confidence", "threshold": float(tau), "exit": np.nan, **conf_row})

        D = exit_distribution_by_group(exits, g, k)
        for grp in range(NUM_GROUPS):
            for j in range(k):
                exit_rows.append({"threshold": float(tau), "group": grp, "exit": j + 1,
                                  "fraction": float(D[grp, j])})

        # Random routing with the same per-exit fractions pi.
        pi = np.bincount(exits, minlength=k) / n
        acc_g = A @ pi                               # exact expected group accuracies
        acc_all = (pred == y[:, None]).mean(axis=0) @ pi   # exact expected overall accuracy
        # The equalized-odds gap has no equally simple closed form, so it is
        # averaged over actual random draws, as are the wga_draw_* columns.
        draws = [summarize(route_random(exits, rng), pred, y, a, g, cost) for _ in range(n_draws)]
        rand_row = {
            "avg_cost": float(pi @ cost),
            "avg_acc": float(acc_all),
            "wga": float(np.nanmin(acc_g)),
            "worst_group": int(np.nanargmin(acc_g)),
            "eo_gap": float(np.mean([d["eo_gap"] for d in draws])),
            "wga_draw_mean": float(np.mean([d["wga"] for d in draws])),
            "wga_draw_std": float(np.std([d["wga"] for d in draws])),
        }
        rand_row.update({f"acc_g{i}": float(v) for i, v in enumerate(acc_g)})
        rand_row.update({f"frac_exit{j + 1}": float(v) for j, v in enumerate(pi)})
        rows.append({"rule": "random", "threshold": float(tau), "exit": np.nan, **rand_row})

    return pd.DataFrame(rows), pd.DataFrame(exit_rows)
