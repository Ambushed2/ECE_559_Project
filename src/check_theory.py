"""Checks theory.py on cases with known answers.

    python src/check_theory.py

Exit code 0 means every check passed.
"""
import sys

import numpy as np

import theory as TH

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


check("logit(0.95) = ln 19", np.isclose(TH.logit(0.95), np.log(19)))

logits = np.array([[[2.0, -1.0], [0.0, 1.0]],     # y=0: margins 3, -1
                   [[0.5, 0.0], [-2.0, 2.0]]])    # y=1: margins -0.5, 4
y = np.array([0, 1])
check("signed margins: true minus other", np.allclose(TH.signed_margins(logits, y), [[3, -1], [-0.5, 4]]))
check("majority sign", np.array_equal(TH.majority_sign(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])),
                                      [1, -1, -1, 1]))

# OLS recovers known coefficients exactly (no noise) and in batch form
rng = np.random.default_rng(0)
l = rng.normal(size=500)
s = rng.choice([-1.0, 1.0], size=500)
gamma = 1.5 * l + 4.0 * s - 0.3
fit = TH.ols(gamma, l, s)
check("OLS recovers beta_l, beta_s, c and the ratio",
      np.allclose([fit["beta_l"], fit["beta_s"], fit["c"], fit["ratio"]], [1.5, 4.0, -0.3, 4.0 / 1.5]))
bl, bs, c = TH.ols_batch(np.stack([gamma, 2 * gamma]), np.stack([l, l]), np.stack([s, s]))
check("batch OLS matches single OLS (and scales with gamma)",
      np.allclose(bl, [1.5, 3.0]) and np.allclose(bs, [4.0, 8.0]) and np.allclose(c, [-0.3, -0.6]))

check("predicted minority accuracy counts l > threshold",
      TH.predicted_minority_accuracy(np.array([-1.0, 2.0, 3.0, 5.0]), 2.5) == 0.5)

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
