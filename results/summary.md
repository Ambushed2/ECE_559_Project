# Results summary

**Question.** At matched compute, does confidence-based early exiting help or hurt worst-group accuracy (WGA) compared with random routing, on Dominoes with a 4-exit ResNet-18?

**Runs.** p ∈ {0.8, 0.9, 0.95, 0.99}, seeds 0, 1 and 2: 12 runs with one shared training config (`train_config_hash` d23810acc323b85a).

**Conventions.**
- "±" is the 95% t-interval half-width across the 3 seeds.
- "Gain" is confidence WGA minus matched-random WGA on test.
- Thresholds are chosen on val-B, probes are fit on val-A, and every number is computed on test.
- Each number gives the CSV it comes from, relative to the project root: `A/` = `runs/v2_analysis/`, `R/` = `results/`.

## Headline numbers

### Worst-group gain from confidence routing

| p | full-network WGA | gain at budget 0.50 | peak gain (budget) | budgets where the gain interval excludes 0 |
|---|---|---|---|---|
| 0.8 | 0.873 ± 0.020 | 0.039 ± 0.020 | 0.041 ± 0.013 (0.45) | 12 of 16 above 0 (0.35–0.90); none below |
| 0.9 | 0.678 ± 0.095 | 0.062 ± 0.057 | 0.071 ± 0.034 (0.40) | 5 above 0 (0.30–0.50); 3 below 0 (0.85–0.95) |
| 0.95 | 0.472 ± 0.146 | 0.082 ± 0.025 | 0.086 ± 0.029 (0.45) | 8 above 0 (0.30–0.65); none below |
| 0.99 | 0.019 ± 0.051 | 0.007 ± 0.035 | 0.008 ± 0.039 (0.40) | none |

Sources: `R/Tab1_worst_group.csv` and `R/S1_gain_by_p.csv`, both from `A/phase3_summary_p<p>/budgets.csv`.

- **Below-zero budgets at p = 0.9.** The gains at budgets 0.85–0.95 are small: the lowest is −0.010 ± 0.009 at 0.85 (`A/phase3_summary_p0.9/budgets.csv`).
- **Per-seed gains at budget 0.50** (`R/S4_gain_per_seed.csv`), with the within-group bootstrap interval:

  | p | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | 0.8 | 0.046 [0.013, 0.064] | 0.042 [0.006, 0.056] | 0.030 [0.005, 0.044] |
  | 0.9 | 0.039 [0.016, 0.078] | 0.062 [0.035, 0.084] | 0.085 [0.056, 0.111] |
  | 0.95 | 0.071 [0.048, 0.097] | 0.091 [0.052, 0.121] | 0.084 [0.057, 0.113] |
  | 0.99 | 0.023 [0.011, 0.033] | −0.002 [−0.010, 0.006] | −0.001 [−0.006, 0.005] |

- **Average-accuracy gain at budget 0.50:** 0.016 (p 0.8), 0.035 (0.9), 0.043 (0.95), 0.006 (0.99). Source: column `gain_avg_mean` in `A/phase3_summary_p<p>/budgets.csv`.
- **Reference points at p = 0.95** (`R/F1_wga_vs_compute_p0.95.csv`):

  | policy | compute | WGA |
  |---|---|---|
  | fixed exit 1 | 0.276 | 0.304 ± 0.159 |
  | fixed exit 2 | 0.517 | 0.472 ± 0.238 |
  | fixed exit 3 | 0.759 | 0.487 ± 0.227 |
  | full network | 1.0 | 0.472 ± 0.146 |
  | oracle | 0.468 ± 0.077 | 0.595 ± 0.240 |

### Where the gain comes from (budget 0.50)

Source: `R/F3_decomposition_mid_budget.csv`. The gap is measured on the full network's val-B worst group for each seed.

| p | allocation | selection | total |
|---|---|---|---|
| 0.8 | 0.008 ± 0.007 | 0.026 ± 0.032 | 0.035 ± 0.039 |
| 0.9 | 0.040 ± 0.010 | 0.032 ± 0.030 | 0.072 ± 0.028 |
| 0.95 | 0.055 ± 0.017 | 0.023 ± 0.022 | 0.077 ± 0.016 |
| 0.99 | 0.002 ± 0.009 | 0.005 ± 0.026 | 0.007 ± 0.035 |

The decomposition is exact: the largest error across the 12 runs is 2.1e-16 (each run's `A/<run>/sanity.json`).

### C1: the digit's weight, β_s/β_l, compared with logit(p)

Sources: `R/S2_ratio_vs_logit.csv` and `A/phase3_summary_p<p>/t1.csv`.

| p | logit(p) | exit 1 | exit 2 | exit 3 | exit 4 |
|---|---|---|---|---|---|
| 0.8 | 1.386 | 1.16 ± 0.36 | 1.06 ± 0.34 | 1.14 ± 0.49 | 1.19 ± 0.57 |
| 0.9 | 2.197 | 2.38 ± 0.25 | 2.08 ± 0.28 | 2.15 ± 0.37 | 2.48 ± 0.78 |
| 0.95 | 2.944 | 3.25 ± 0.53 | 2.75 ± 0.65 | 3.09 ± 0.12 | 3.38 ± 1.47 |
| 0.99 | 4.595 | 8.24 ± 1.21 | 5.75 ± 1.02 | 5.03 ± 1.68 | 4.99 ± 2.90 |

- logit(p) lies inside the ratio's interval for 13 of the 16 (p, exit) pairs.
- The three exceptions:
  - p = 0.95, exit 3: [2.97, 3.21] against 2.94;
  - p = 0.99, exit 1: [7.03, 9.44] against 4.60;
  - p = 0.99, exit 2: [4.73, 6.76] against 4.60.

### C2: predicted vs. observed minority accuracy

Source: `R/S3_t2_gaps.csv` (from `A/phase3_summary_p<p>/t2.csv`).

**Theory version (threshold logit(p)).** Across the 16 (p, exit) pairs, |observed − predicted| ranges from 0.001 to 0.054.
- The largest gap is at p = 0.95, exit 2: observed 0.483, predicted 0.429.
- At p = 0.8 the prediction is below the observation at all 4 exits, by 0.024–0.036.

**Fitted version (threshold = the val-B ratio).** The gaps range from 0.003 to 0.072. The largest is at p = 0.95, exit 4: observed 0.483, predicted 0.411.

### C3: the worst-group gain depends on p

The peak gain is:
- 0.041 ± 0.013 at p = 0.8;
- 0.071 ± 0.034 at p = 0.9;
- 0.086 ± 0.029 at p = 0.95;
- 0.008 ± 0.039 at p = 0.99.

Source: `R/S1_gain_by_p.csv`.

## Comparison with `notes/predictions.md`

### P4 (headline) — not matched

P4 has four parts; two matched and two did not.

| part of P4 | observed | verdict |
|---|---|---|
| Gain ≈ 0 at p = 0.8 and 0.9 | Gain at 0.50 is 0.039 ± 0.020 (p 0.8) and 0.062 ± 0.057 (p 0.9). The interval excludes 0 at 12 of 16 budgets for p = 0.8 and at 5 of 16 for p = 0.9. All 6 per-seed bootstrap intervals at 0.50 are above 0. | not matched |
| Positive gain at p = 0.95 | 0.082 ± 0.025 at 0.50; the interval excludes 0 at budgets 0.30–0.65. | matched |
| Gain ≈ 0 at p = 0.99 | 0.007 ± 0.035 at 0.50, and no budget's interval excludes 0. Seeds 1 and 2 are ≈ 0 (−0.002 and −0.001). Seed 0's bootstrap interval excludes 0: 0.023 [0.011, 0.033]. | matched across seeds; one seed is an exception |
| Transition between p = 0.9 and 0.95 | The gain at 0.50 is positive at 0.8, 0.9 and 0.95 (0.039, 0.062, 0.082) and drops to 0.007 at 0.99. The drop to ≈ 0 is between 0.95 and 0.99. | not matched |

**P4's stated mechanism.** P4 says minority inputs are "confidently right at early exits" at p = 0.8 and 0.9. Only accuracy was measured, not the confidence of minority inputs specifically. Minority accuracy at exit 1 is 0.824 (p 0.8) and 0.554 (p 0.9), against 0.309 at p = 0.95 (`R/S3_t2_gaps.csv`).

### P1 — partly matched

P1 made no prediction about the size of β_s/β_l, and expected it to differ across exits.

- **Size.** Measured anyway: at p ≤ 0.95 the ratio is within 0.77–1.15× logit(p) at every exit. At p = 0.99, exit 1 is 1.79× and exit 2 is 1.25× (`R/S2_ratio_vs_logit.csv`).
- **Differences across exits.** At p = 0.8, 0.9 and 0.95 the per-exit intervals overlap one another, so these data do not show the exits differing. At p = 0.99, exit 1 (8.24, [7.03, 9.44]) does not overlap exit 2 ([4.73, 6.76]), exit 3 ([3.34, 6.71]) or exit 4 ([2.09, 7.89]).
- **Caveat.** Non-overlap of t-intervals from 3 seeds is a descriptive check, not a formal test.

The exits differ at one p of the four.

### P2 — partly matched

| part of P2 | observed | verdict |
|---|---|---|
| The count roughly matches observed minority accuracy | The theory-version gap is at most 0.054 in absolute value at all 16 (p, exit) pairs. Minority accuracy itself ranges from 0.008 to 0.878 across those pairs. | matched |
| The match quality varies by exit | The gaps do vary across exits, but no exit is consistently worst. The largest gap per p is at exit 1 (p 0.8, 0.036), exit 2 (p 0.9, 0.033), exit 2 (p 0.95, 0.054) and exit 4 (p 0.99, 0.024). | not clearly supported |

## Caveats that affect reading the numbers

- **Only 3 seeds per p.** The t-intervals use t = 4.30, so they are wide. WGA itself varies a lot between seeds at p = 0.9 and 0.95; for example, full-network WGA at p = 0.95 is 0.472 ± 0.146.
- **The worst group changes between seeds.** The full network's val-B worst group is g1 in some seeds and g2 in others (`R/F3_decomposition_mid_budget.csv`, column `worst_groups_by_seed`).
- **T1 uses test labels.** T1 is fit on test, as the brief specifies. Only the fitted version of T2 uses a ratio, and that ratio is fit on val-B.
- **Training time of one run.** Run p = 0.8 seed 0 took 2991 s instead of about 1500 s, because of stalls consistent with the machine sleeping. Its training is otherwise identical: same config hash, clean commit.
