"""Checks probes.py on synthetic data with known answers.

    python src/check_probes.py

Exit code 0 means every check passed.
"""
import sys

import numpy as np

from probes import Probe, fit_temperature, split_val

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


# ---- split_val ----
g = np.repeat([0, 1, 2, 3], [500, 500, 500, 501])
m = split_val(g)
check("val-A takes half of every group (floor for odd sizes)",
      [int(m[g == k].sum()) for k in range(4)] == [250, 250, 250, 250])
check("split is deterministic for a fixed seed", np.array_equal(m, split_val(g)))
check("a different seed gives a different split", not np.array_equal(m, split_val(g, seed=1)))

# ---- fit_temperature: data generated with true log-odds w; give the
# optimiser 2*w, so the right temperature is 2 ----
rng = np.random.default_rng(0)
w = rng.normal(0, 2, size=200_000)
t = (rng.random(w.size) < 1 / (1 + np.exp(-w))).astype(int)
T = fit_temperature(2 * w, t)
check("temperature recovers a known over-confidence factor of 2", abs(T - 2) < 0.05, f"T={T:.4f}")

# ---- Probe: two Gaussian classes in 20-d, only feature 0 informative.
# Bayes log-odds = 2 * mu * x0 / sigma^2 with mu = 1, sigma = 1 -> 2 * x0. ----
def make(n):
    t = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 20))
    X[:, 0] += 2 * t - 1
    return X, t

Xa, ta = make(4000)
Xb, tb = make(4000)
Xt, tt = make(20000)
pr = Probe().fit(Xa, ta, Xb, tb)
z = pr.log_odds(Xt)
slope = float(np.polyfit(2 * Xt[:, 0], z, 1)[0])
check("calibrated probe log-odds track the Bayes log-odds (slope ~1)", abs(slope - 1) < 0.1, f"slope={slope:.3f}")
check("probe accuracy near Bayes (Phi(1) = 0.841)", abs(((z > 0) == tt).mean() - 0.841) < 0.015,
      f"acc={((z > 0) == tt).mean():.4f}")
check("temperature does not change predictions", np.array_equal(z > 0, pr.raw_log_odds(Xt) > 0))

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
