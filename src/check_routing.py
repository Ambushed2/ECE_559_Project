"""Checks routing.py on small cases whose answers are known in advance.

    python src/check_routing.py

Exit code 0 means every check passed. Run it after any edit to routing.py.
"""
import sys

import numpy as np

import routing as R

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


# ---- a hand-built case: 4 images, 3 exits, 2 classes -------------------------
# Logits are chosen so the softmax confidences are easy to state:
# logit gap 0 -> confidence 0.5;  gap ln(3) -> 0.75;  gap ln(9) -> 0.9.
L3, L9 = np.log(3.0), np.log(9.0)
logits = np.array([
    # exit 1        exit 2        exit 3
    [[L9, 0.0],    [0.0, 0.0],   [0.0, L3]],   # image 0: conf .9 .5 .75, pred 0 0 1
    [[0.0, L3],    [0.0, L9],    [L9, 0.0]],   # image 1: conf .75 .9 .9, pred 1 1 0
    [[0.0, 0.0],   [L3, 0.0],    [0.0, L9]],   # image 2: conf .5 .75 .9, pred 0 0 1
    [[0.0, 0.0],   [0.0, 0.0],   [L3, 0.0]],   # image 3: conf .5 .5 .75, pred 0 0 0
])
y = np.array([0, 1, 1, 0])
a = np.array([0, 1, 0, 1])
g = 2 * y + a                                   # groups 0, 3, 2, 1
cost = np.array([0.25, 0.5, 1.0])

pred, conf = R.exit_predictions(logits)
check("softmax confidences", np.allclose(conf, [[.9, .5, .75], [.75, .9, .9], [.5, .75, .9], [.5, .5, .75]]))
check("predictions", np.array_equal(pred, [[0, 0, 1], [1, 1, 0], [0, 0, 1], [0, 0, 0]]))

# tau = 0.8: image 0 leaves at exit 1 (.9); image 1 at exit 2 (.9); images 2, 3 reach the last exit.
exits = R.route_confidence(conf, 0.8)
check("confidence routing at tau=0.8", np.array_equal(exits, [0, 1, 2, 2]), str(exits.tolist()))
s = R.summarize(exits, pred, y, a, g, cost)
# predictions used: 0, 1, 1, 0 -> all correct. cost = (0.25 + 0.5 + 1 + 1) / 4.
check("accuracy and cost at tau=0.8", s["avg_acc"] == 1.0 and s["wga"] == 1.0 and np.isclose(s["avg_cost"], 0.6875),
      f"acc={s['avg_acc']} wga={s['wga']} cost={s['avg_cost']}")

# tau = 0.7: image 0 exit 1; image 1 exit 1 (.75); image 2 exit 2 (.75); image 3 last.
exits = R.route_confidence(conf, 0.7)
check("confidence routing at tau=0.7", np.array_equal(exits, [0, 0, 1, 2]), str(exits.tolist()))
s = R.summarize(exits, pred, y, a, g, cost)
# predictions used: 0 (right), 1 (right), 0 (wrong, y=1), 0 (right) -> group 2 has accuracy 0.
check("worst group at tau=0.7 is group 2 with accuracy 0",
      s["wga"] == 0.0 and s["worst_group"] == 2 and s["avg_acc"] == 0.75)

# Images 2 and 3 have confidence exactly 0.5 at exit 1, so this also checks that
# the rule is "at least tau" (>=), not "more than tau".
check("tau = 0.5 sends everything to exit 1", np.array_equal(R.route_confidence(conf, 0.5), [0, 0, 0, 0]))
check("tau > 1 sends everything to the last exit", np.array_equal(R.route_confidence(conf, 1.01), [2, 2, 2, 2]))

# ---- properties on a larger random case --------------------------------------
rng = np.random.default_rng(0)
N, K = 4000, 4
y = rng.integers(0, 2, N)
a = rng.integers(0, 2, N)
g = 2 * y + a
# later exits are more accurate; the spurious attribute pulls early exits
signal = np.array([0.3, 0.8, 1.5, 2.5])
spur = np.array([2.0, 1.2, 0.5, 0.0])
margin = (2 * y[:, None] - 1) * signal + (2 * a[:, None] - 1) * spur + rng.normal(0, 1, (N, K))
logits = np.stack([-margin / 2, margin / 2], axis=-1)
cost = np.array([0.28, 0.52, 0.76, 1.0])

curves, exit_table = R.sweep(logits, y, a, g, cost, n_draws=300, seed=1)
fixed = curves[curves.rule == "fixed"].reset_index(drop=True)
confd = curves[curves.rule == "confidence"].reset_index(drop=True)
rand = curves[curves.rule == "random"].reset_index(drop=True)

check("fixed cutoffs cost exactly the per-exit cost", np.allclose(fixed.avg_cost, cost))
check("confidence at the lowest threshold equals fixed exit 1",
      np.isclose(confd.wga.iloc[0], fixed.wga.iloc[0]) and np.isclose(confd.avg_cost.iloc[0], cost[0]))
check("confidence at the highest threshold equals the full network",
      np.isclose(confd.wga.iloc[-1], fixed.wga.iloc[-1]) and np.isclose(confd.avg_cost.iloc[-1], 1.0))
check("average cost never decreases as the threshold rises", bool((np.diff(confd.avg_cost) >= -1e-12).all()))
check("random routing has exactly the same cost and exit fractions as confidence",
      np.allclose(rand.avg_cost, confd.avg_cost)
      and np.allclose(rand[[f"frac_exit{k}" for k in range(1, 5)]], confd[[f"frac_exit{k}" for k in range(1, 5)]]))
check("random at the two ends equals the fixed cutoffs",
      np.isclose(rand.wga.iloc[0], fixed.wga.iloc[0]) and np.isclose(rand.wga.iloc[-1], fixed.wga.iloc[-1]))

# closed form versus brute force, at one mid threshold
pred, conf = R.exit_predictions(logits)
tau = 0.9
exits = R.route_confidence(conf, tau)
brute = np.mean([R.group_accuracy(pred[np.arange(N), rng.permutation(exits)] == y, g) for _ in range(4000)], axis=0)
pi = np.bincount(exits, minlength=K) / N
closed = R.per_exit_group_accuracy(pred, y, g) @ pi
check("random routing: closed-form group accuracies match 4000 brute-force draws",
      np.allclose(brute, closed, atol=2e-3), f"max diff {np.abs(brute - closed).max():.5f}")
# The worst group of a single draw is, on average, no better than the worst
# group's expected accuracy (the minimum of noisy numbers is biased downwards).
# The draw mean is itself an estimate from 300 draws, so allow it 4 standard errors.
slack = 4 * rand.wga_draw_std / np.sqrt(300) + 1e-9
check("mean worst-group accuracy over draws is not above the closed-form value",
      bool((rand.wga_draw_mean <= rand.wga + slack).all()),
      f"largest shortfall {float((rand.wga - rand.wga_draw_mean).max()):.4f}")

# exit table rows sum to 1 within each (threshold, group)
sums = exit_table.groupby(["threshold", "group"]).fraction.sum()
check("exit fractions sum to 1 within every group", np.allclose(sums, 1.0))

# equalized odds: identical treatment -> 0; prediction = attribute -> 1
check("equalized-odds gap is 0 when predictions ignore a", R.equalized_odds_gap(y.copy(), y, a) == 0.0)
check("equalized-odds gap is 1 when the prediction is a", R.equalized_odds_gap(a.copy(), y, a) == 1.0)

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
