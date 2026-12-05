# Figure and table captions

Shared conventions, unless a caption says otherwise:

- **Data.** Dominoes (MNIST 0/1 on top, CIFAR car/truck below). The vehicle is the core feature; the digit agrees with the label with probability p in training. Validation and test are group-balanced: val 500 per group, test 490 per group.
- **Model.** Multi-exit ResNet-18, with all 4 exits trained jointly using the config `config/dominoes.yaml`. Only p and seed differ between runs.
- **Seeds and error bars.** n = 3 seeds (0, 1, 2) per p. Points are seed means; error bars or bands are 95% t-intervals across seeds (mean ± 4.303·SD/√3).
- **Data discipline.** Thresholds and calibration are chosen on val-B, probes are fit on val-A, and everything is reported on test. The val split is stratified and seeded 0, with 1000 inputs each in val-A and val-B.
- **Compute.** Average MACs relative to the full network. The exit costs are 0.276, 0.517, 0.759 and 1.0.
- **Routing.**
  - *Confidence routing* exits at the first exit whose max-softmax is at least τ. τ is chosen on val-B to hit each budget.
  - *Random routing* is matched to the same per-exit exit fractions (π), so it has exactly the same compute. Its accuracy is computed in closed form: Σ_k π_k·A[g,k].
  - *Worst-group accuracy (WGA)* is the minimum over the 4 groups g = 2y + a. The minority groups are g1 and g2.
- **Sources.** Every figure's plotted values are in the `.csv` file next to it. Per-run values come from `runs/v2_analysis/<run>/` and per-p means from `runs/v2_analysis/phase3_summary_p<p>/`.

## F1 — `F1_wga_vs_compute_p0.95.{pdf,png,csv}`
Test worst-group accuracy against average compute at p = 0.95, for confidence routing (blue) and matched random routing (orange). Budgets run from the exit-1 cost (0.276) to 1.0 in steps of 0.05.

Reference points are drawn on the same axes:
- each fixed exit (grey);
- the full network, exit 4 (black);
- the per-input oracle (green), which uses the first correct exit, or exit 4 if no exit is correct.

Horizontal bars show the across-seed interval of the realised test compute. Sources: `runs/v2_analysis/phase3_summary_p0.95/budgets.csv` and each run's `references.csv`.

## F2 — `F2_gain_vs_compute.{pdf,png,csv}`
Worst-group gain (confidence WGA minus random WGA) against average compute, one line per p (amber, rose, teal and dark indigo for 0.8, 0.9, 0.95 and 0.99). The bands are 95% t-intervals across seeds. The gain is exactly 0 at both ends, since only exit 1 or only exit 4 is used there. Source: `runs/v2_analysis/phase3_summary_p<p>/budgets.csv` (column `gain_wga`).

## F3 — `F3_decomposition_mid_budget.{pdf,png,csv}`
Decomposition of the confidence-minus-random accuracy gap at budget 0.50.

- **Group.** The gap is measured on one fixed group per seed: the full network's worst group on val-B, listed in the CSV column `worst_groups_by_seed`. Its value therefore differs slightly from the `gain_wga` of Tab1 and F2, which take the minimum over groups separately for each policy.
- **Terms.**
  - allocation = Σ_k (π_conf[g,k] − π_k)·A[g,k], i.e. whether the group is sent to different exits than average.
  - selection = Σ_k π_conf[g,k]·(A_conf[g,k] − A[g,k]), i.e. whether the inputs confidence keeps at an exit are more accurate than that exit is on the group overall.
- **Check.** allocation + selection = total for every run, with a maximum absolute error of 2.1e-16 (see each run's `sanity.json`).

Source: `runs/v2_analysis/phase3_summary_p<p>/decomposition.csv`.

## F4 — `F4_ratio_vs_logit_p.{pdf,png,csv}`
Claim C1, from T1.
- **Fit.** Per run and exit, test-set OLS of the signed margin, γ_k ~ β_l·l_{v,k} + β_s·s + c. Here l_{v,k} is the calibrated vehicle-probe log-odds at exit k, and s is +1 for majority inputs and −1 for minority inputs.
- **Plot.** The ratio β_s/β_l against logit(p), one series per exit. Exits are shifted horizontally by 0.06 to keep them apart. The dotted line is the identity that C1 predicts. The top axis gives p.
- **Error bars.** Across-seed t-intervals. Per-run bootstrap intervals are in each run's `t1.csv`.

Source: `runs/v2_analysis/phase3_summary_p<p>/t1.csv`.

## F5 — `F5_minority_accuracy_pred_vs_obs.{pdf,png,csv}`
Claim C2, from T2. Shows test minority accuracy (g1 ∪ g2, 980 inputs per run) at each exit, for each p, as three series:
- the observed accuracy (black);
- the theory's prediction: the fraction of minority inputs with l_{v,k} > logit(p) (dark grey, dashed);
- the fitted prediction: the same fraction with the run's val-B β_s/β_l as the threshold in place of logit(p) (light grey, dotted).

Source: `runs/v2_analysis/phase3_summary_p<p>/t2.csv` (subset `minority`). Rows for g1 and g2 separately are in the same file.

## A1 — `A1_per_exit_group_accuracy.{pdf,png,csv}`
Test accuracy of each group at each fixed exit, for each p. Majority groups g0 and g3 are drawn solid in black; minority groups g1 and g2 are drawn dashed in green. Source: each run's `groups.csv`.

## A2 — `A2_minority_margin_histograms.{pdf,png,csv}`
Histograms of the signed margin γ_k (true-class logit minus other-class logit) for test minority inputs. Rows are p values and columns are exits. The 3 seeds are pooled, giving 2940 inputs per panel. Margins are clipped to ±20 for display. The number in each panel is the fraction with γ_k > 0, which equals the minority accuracy. Source: the logits in `runs/v2/<run>/logits_test.npz`; counts are in the CSV.

## A3 — `A3_probe_accuracy.{pdf,png,csv}`
Test accuracy of the linear probes on each exit's pooled features: vehicle probe on the left, digit probe on the right. Probes are fit on val-A (balanced) and temperature-calibrated on val-B. The t-intervals for the digit probe extend above 1.0 because accuracies are close to 1 with n = 3; they are not clipped. Source: each run's `runs/v2_derived/<run>/model/probes.json`.

## Tab1 — `Tab1_worst_group.{csv,tex}`
For each p:
- the full network's WGA;
- at budgets 0.35, 0.50 and 0.65: the realised test compute, confidence WGA, matched-random WGA, and the gain (confidence − random).

All values are means ± 95% t-interval half-widths over 3 seeds. Source: `runs/v2_analysis/phase3_summary_p<p>/budgets.csv`.

## Tab2 — `Tab2_theory_probes.{csv,tex}`
For each p and exit:
- the T1 coefficients β_s and β_l and their ratio, next to logit(p);
- the test accuracy of the digit and vehicle probes.

All values are means ± 95% t-interval half-widths over 3 seeds. Sources: `runs/v2_analysis/phase3_summary_p<p>/t1.csv` and `probes.json`.

## S1–S4 — `S*_*.csv` (no figure)
Derived numbers quoted in `summary.md`, written by `src/figures/summary_numbers.py`:
- **S1:** peak gain per p, and the budgets whose gain interval excludes 0.
- **S2:** whether each ratio interval contains logit(p).
- **S3:** observed minus predicted minority accuracy.
- **S4:** gain at 0.50 for each seed, with its within-group bootstrap interval (1000 resamples).
