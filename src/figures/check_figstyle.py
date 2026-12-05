"""Checks the helpers in figstyle.py.

    python src/figures/check_figstyle.py

Exit code 0 means every check passed.
"""
import sys

import numpy as np
import pandas as pd
from matplotlib.colors import rgb_to_hsv

from figstyle import COLORS, P_VALUES, across_seeds, p_color

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        fails.append(name)


value = [rgb_to_hsv(p_color(p)[:3])[2] for p in P_VALUES]
check("p ramp gets darker as p increases (ordinal encoding)", all(np.diff(value) < 0), str(np.round(value, 3)))
check("every policy has its own colour", len(set(COLORS.values())) == len(COLORS))

df = pd.DataFrame({"p": [0.9] * 3 + [0.95] * 3, "seed": [0, 1, 2] * 2, "x": [1.0, 2.0, 3.0, 5.0, 5.0, 5.0]})
agg = across_seeds(df, ["p"], ["x"])
check("across_seeds: mean, t-interval, and n_seeds per group",
      np.allclose(agg.x_mean, [2.0, 5.0]) and np.isclose(agg.x_ci95[0], 4.302652729911275 / np.sqrt(3))
      and agg.x_ci95[1] == 0 and list(agg.n_seeds) == [3, 3])

from summary_numbers import excludes_zero   # noqa: E402
check("excludes_zero: +1 above, -1 below, 0 when the interval contains 0 (touching counts as containing)",
      list(excludes_zero(np.array([0.5, -0.5, 0.1, 0.1]), np.array([0.1, 0.1, 0.2, 0.1]))) == [1, -1, 0, 0])

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
