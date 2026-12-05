"""Checks the helper functions of checks_2026_11_25.py on cases with known answers.

    python src/check_checks.py

Exit code 0 means every check passed.
"""
import sys

import numpy as np

import checks_2026_11_25 as C
import theory as TH

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


rng = np.random.default_rng(0)
n = 200
l = rng.normal(size=n)
s = rng.choice([-1.0, 1.0], size=n)
gamma = 1.5 * l + 4.0 * s - 0.3 + rng.normal(scale=0.5, size=n)
gamma[7] += 15.0                                               # one gross outlier

# Cook's distance equals its leave-one-out definition
d = C.cooks_distance(gamma, l, s)
X = C.design(l, s)
beta, *_ = np.linalg.lstsq(X, gamma, rcond=None)
mse = np.sum((gamma - X @ beta) ** 2) / (n - 3)
brute = []
for i in range(n):
    keep = np.arange(n) != i
    b_i, *_ = np.linalg.lstsq(X[keep], gamma[keep], rcond=None)
    brute.append(np.sum((X @ beta - X @ b_i) ** 2) / (3 * mse))
check("Cook's distance matches the leave-one-out definition", np.allclose(d, brute))
check("the planted outlier has the largest Cook's distance", int(np.argmax(d)) == 7)

fit, dropped = C.ols_drop_top(gamma, l, s, frac=0.01)
check("drop-top-1% removes 2 of 200 points, including the outlier", dropped.sum() == 2 and dropped[7])
exact = 1.5 * l + 4.0 * s - 0.3
exact[7] += 15.0                                               # noiseless data + one outlier
fit_x, dropped_x = C.ols_drop_top(exact, l, s, frac=0.01)
check("noiseless data + one outlier: dropping the top 1% recovers the coefficients exactly",
      dropped_x[7] and np.allclose([fit_x["beta_l"], fit_x["beta_s"], fit_x["c"]], [1.5, 4.0, -0.3]))

h = C.huber(gamma, l, s)
check("Huber recovers the coefficients despite the outlier",
      abs(h["beta_l"] - 1.5) < 0.15 and abs(h["beta_s"] - 4.0) < 0.15, f"{h['beta_l']:.3f}, {h['beta_s']:.3f}")

clean = 1.5 * l + 4.0 * s - 0.3
sep = C.separate_slopes(clean, l, s)
check("separate slopes are equal when one slope generated the data",
      np.isclose(sep["beta_l_majority"], 1.5) and np.isclose(sep["beta_l_minority"], 1.5))

# Reliability: a calibrated probe has ECE ~ 0; a probe always 100% sure but 75% right has ECE 0.25
z = rng.normal(scale=2.0, size=200000)
correct = rng.random(z.size) < 1 / (1 + np.exp(-np.abs(z)))
l_cal = np.where(correct, np.abs(z), -np.abs(z))
check("calibrated probe: ECE < 0.01", C.reliability(l_cal)[1] < 0.01, f"{C.reliability(l_cal)[1]:.4f}")
l_over = np.where(np.arange(1000) % 4 == 0, -50.0, 50.0)
check("overconfident probe (conf 1, accuracy 0.75): ECE = 0.25", np.isclose(C.reliability(l_over)[1], 0.25))

# Per-exit pieces of the decomposition sum to the totals
row = {"pi_conf_exit1": 0.3, "pi_exit1": 0.5, "A_exit1": 0.4, "A_conf_exit1": 0.2,
       "pi_conf_exit2": 0.7, "pi_exit2": 0.2, "A_exit2": 0.6, "A_conf_exit2": 0.65,
       "pi_conf_exit3": 0.0, "pi_exit3": 0.2, "A_exit3": 0.5, "A_conf_exit3": np.nan,
       "pi_conf_exit4": 0.0, "pi_exit4": 0.1, "A_exit4": 0.5, "A_conf_exit4": np.nan}
parts = C.selection_by_exit(row)
acc_conf = 0.3 * 0.2 + 0.7 * 0.65
acc_rand = 0.5 * 0.4 + 0.2 * 0.6 + 0.2 * 0.5 + 0.1 * 0.5
check("per-exit allocation + selection pieces sum to acc_conf - acc_rand",
      np.isclose(sum(parts.values()), acc_conf - acc_rand))

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
