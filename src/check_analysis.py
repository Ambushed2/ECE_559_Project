"""Checks analysis.py's building blocks on cases with known answers.

    python src/check_analysis.py

Exit code 0 means every check passed.
"""
import sys

import numpy as np

import analysis as AN
from routing import route_confidence

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


# ---- budget grid ----
bg = AN.budget_grid(0.2756)
check("budget grid: min cost, then 0.30 .. 1.00 by 0.05",
      bg[0] == 0.2756 and bg[1:] == [round(0.30 + 0.05 * i, 10) for i in range(15)], str(bg))
check("budget grid when min cost is on the grid does not repeat it", AN.budget_grid(0.3)[:2] == [0.3, 0.35])

# ---- thresholds ----
conf = np.array([[0.6, 0.9, 0.5], [0.95, 0.7, 0.5], [0.55, 0.65, 0.5], [0.99, 0.99, 0.5]])
cost = np.array([0.25, 0.5, 1.0])
taus, costs = AN.threshold_curve(conf, cost)
check("candidate thresholds include +inf (everyone at the last exit)", taus[-1] == np.inf and costs[-1] == 1.0)
check("each candidate's compute matches route_confidence",
      all(np.isclose(c, cost[route_confidence(conf, t)].mean()) for t, c in zip(taus, costs)))
tau, c = AN.choose_threshold(taus, costs, 0.25)
check("budget at min cost: everyone leaves at exit 1", c == 0.25 and (route_confidence(conf, tau) == 0).all())
check("tie in distance goes to the smaller threshold",
      AN.choose_threshold(np.array([0.7, 0.8]), np.array([0.4, 0.6]), 0.5)[0] == 0.7)

# ---- evaluate: decomposition identity and closed-form random ----
rng = np.random.default_rng(0)
n, k = 400, 4
g = np.repeat(np.arange(4), n // 4)
correct = rng.random((n, k)) < np.linspace(0.4, 0.9, k)
exits = rng.integers(0, k, n)
ev = AN.evaluate(exits, correct, g, np.array([0.25, 0.5, 0.75, 1.0]), worst_fixed=1)
check("allocation + selection = total gap (to 1e-9)", ev["decomp_max_err"] <= 1e-9)
brute = np.mean([AN.group_means(correct[np.arange(n), rng.permutation(exits)].astype(float), g)
                 for _ in range(3000)], axis=0)
check("random-routing closed form matches 3000 shuffles", np.allclose(brute, ev["acc_rand"], atol=0.01),
      f"max diff {np.abs(brute - ev['acc_rand']).max():.4f}")
same = AN.evaluate(np.full(n, 2), correct, g, np.array([0.25, 0.5, 0.75, 1.0]), 1)
check("everyone at one exit: zero gain, zero allocation and selection",
      np.allclose(same["total"], 0) and np.allclose(same["allocation"], 0) and np.allclose(same["selection"], 0))

# ---- bootstrap index keeps every column inside its group ----
idx = AN.bootstrap_index(g, 50, seed=0)
check("within-group bootstrap preserves group membership", np.array_equal(g[idx], np.broadcast_to(g, idx.shape)))
bs = AN.bootstrap_gains(np.arange(n)[None, :], exits, correct, g, 1)
check("bootstrap_gains on the identity resample equals evaluate()",
      np.isclose(bs["gain_wga"][0], ev["wga_conf"] - ev["wga_rand"])
      and np.isclose(bs["gain_g2"][0], ev["total"][2]))

# ---- oracle ----
c3 = np.array([[False, True, True], [False, False, False], [True, False, False]])
check("oracle: earliest correct exit, else the last", np.array_equal(AN.oracle_exits(c3), [1, 2, 0]))

# ---- t-interval for n = 3 uses t_{0.975, 2} = 4.3027 ----
m, half = AN.t_interval([1.0, 2.0, 3.0])
check("t-interval, n = 3", m == 2.0 and np.isclose(half, 4.302652729911275 * 1.0 / np.sqrt(3)), f"{half:.6f}")

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
