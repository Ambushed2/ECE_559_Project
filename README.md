# Early exiting and worst-group accuracy

ECE/CS 559, Fall 2026.

**Question.** At matched compute, does confidence-based early exiting help or hurt worst-group accuracy compared with random routing, when the training data has a spurious correlation?

**Setup.** Dominoes (MNIST 0/1 on top, CIFAR car/truck below) with a 4-exit ResNet-18. The training correlation p is swept over 0.8, 0.9, 0.95 and 0.99, with 3 seeds each.

**Results.** `results/summary.md` has the headline numbers and the comparison with `notes/predictions.md`. `results/captions.md` describes every figure and table.

## Environment and hardware

| | |
|---|---|
| Machine | Apple MacBook Air, M2 (8-core GPU), 16 GB RAM, macOS (Darwin 24.1) |
| Training device | MPS (Apple GPU). Feature extraction for the analysis runs on CPU. |
| Python | 3.11 (the runs used 3.11.17) |
| Packages | Pinned in `pyproject.toml`. `uv.lock` holds every indirect dependency at the exact installed version. |

```bash
uv sync --locked          # creates .venv exactly as used for the paper's runs
```

Install `uv` first (https://docs.astral.sh/uv/). Training also runs on CUDA or CPU (`src/common.py` picks CUDA, then MPS, then CPU); results can differ in the last decimals across devices. The scripts find the project folder themselves. Commands below use `.venv/bin/python3`, or `python` after `source .venv/bin/activate`.

## Data

Nothing needs to be downloaded by hand. On first use, `src/dominoes.py` downloads CIFAR-10 and MNIST into `data/` through torchvision (`download=True`). It then builds Dominoes deterministically from fixed seeds.

| split | size | group balance |
|---|---|---|
| train | 4000 per class | correlated with probability p |
| val | 500 per group | balanced |
| test | 490 per group | balanced |

Each saved split records the source CIFAR and MNIST index of every image (`vehicle_id`, `digit_id`).

### Preprocessing (`src/dominoes.py`, `src/model.py`)

- **Classes.** CIFAR-10 automobile (label y = 0) and truck (y = 1); MNIST digits 0 and 1 (spurious attribute a = 0, 1). Group g = 2y + a: g0 and g3 are majority, g1 and g2 minority.
- **Image.** MNIST 28×28 is zero-padded to 32×32 and copied to 3 channels, then stacked **on top of** the 32×32 CIFAR image: a 64×32 RGB image. The digit image is drawn independently of the vehicle image given the label.
- **Splits.** For each class, a fixed permutation (seed 0) puts 80% of the CIFAR-10 / MNIST training images in train and 20% in val; test uses the official test sets. No source image is shared between splits or reused within one.
- **Correlation.** In train, exactly round(p·4000) images per class have a = y; val and test use p = 0.5 (balanced groups).
- **Pixel scaling.** uint8 → [0, 1] (÷255), then (x − 0.5)/0.5 → [−1, 1] inside the model. Fixed constants, nothing fitted to data.
- **No data augmentation.**

## Model and training

- **Model** (`src/model.py`). ResNet-18 (BasicBlocks [2, 2, 2, 2], widths 64/128/256/512) with a CIFAR-style stem: one 3×3 convolution, stride 1, no max-pool. One exit after each of the 4 stages; each exit is global average pooling followed by a linear layer to 2 classes. Exit 4 is the full network.
- **Compute** (`src/compute.py`, fvcore). The cost of leaving at exit k is the backbone through stage k plus heads 1..k, as a fraction of the full network: 0.276, 0.517, 0.759, 1.0 (full network = 1.113 GMACs per image).
- **Hyperparameters** (`config/dominoes.yaml`, identical for all 12 runs):

  | setting | value |
  |---|---|
  | loss | sum of the 4 exits' cross-entropies, weights [1, 1, 1, 1] (trained jointly) |
  | optimizer | SGD, momentum 0.9, weight decay 5×10⁻⁴ |
  | learning rate | 0.05, cosine decay to 0 over all steps (per step) |
  | batch size | 128 (the last partial batch of each epoch is dropped) |
  | epochs | 30 |
  | model selection | none: the final weights are used (validation is only logged) |

## Evaluation procedure (`src/routing.py`, `src/probes.py`, `src/analysis.py`)

Everything is computed from the saved per-exit logits; the network is not rerun.

1. **Validation split.** Val (2000 images) is split, stratified by group with seed 0, into val-A (1000; probes only) and val-B (1000; probe temperatures and routing thresholds). Every reported number is on test.
2. **Confidence routing.** An input leaves at the first of exits 1–3 whose maximum softmax probability is ≥ τ; otherwise at exit 4.
3. **Budgets and thresholds.** 16 budgets: 0.276 (all inputs at exit 1), then 0.30, 0.35, …, 1.00. For each budget, τ is the candidate whose average compute **on val-B** is closest to the budget; that τ is applied unchanged to test.
4. **Matched-random routing (control).** Sends the same fraction π_k of test inputs to each exit as confidence routing, independently of the input. Group accuracies are the exact expectation Σ_k π_k·A[g,k], where A[g,k] is exit k's test accuracy on group g.
5. **Metrics.** Worst-group accuracy (WGA) = minimum test accuracy over the 4 groups, per run. Gain = WGA(confidence) − WGA(random) at the same budget. Also: fixed exits, and an oracle sending each input to its earliest correct exit.
6. **Margin-model checks.** A vehicle probe (standardised features, L2 logistic regression with C by 5-fold CV on val-A, temperature on val-B) gives the vehicle log-odds ℓ_v at each exit. T1: least squares of the signed margin on ℓ_v and the majority sign s (test), reported as β_s/β_l against logit(p). T2: observed minority accuracy against the fraction of minority inputs with ℓ_v > logit(p).
7. **Aggregation.** Each quantity is computed per run, then averaged over the 3 seeds. "±" is the 95% t-interval, mean ± 4.303·SD/√3. Within-run intervals are percentile bootstraps (1000 resamples within each group).

## Check the main results quickly (about 1 minute)

All intermediate outputs are included, so the figures, tables and headline numbers can be regenerated without training or feature extraction. To write them into a fresh folder and compare with `results/`:

```bash
export NN_RESULTS=$PWD/check_results
(cd src/figures && for s in f1_wga_vs_compute f2_gain_vs_compute f3_decomposition f4_ratio_vs_logit_p \
    f5_t2_minority_accuracy a1_per_exit_group_accuracy a2_minority_margins a3_probe_accuracy tables summary_numbers; do
    ../../.venv/bin/python3 $s.py; done)
for f in results/*.csv results/*.tex; do cmp -s $f check_results/$(basename $f) && echo "same $f" || echo "DIFFERS $f"; done
```

The headline numbers are in `results/S1_gain_by_p.csv` (WGA gain per p) and `results/Tab2_theory_probes.csv` (β_s/β_l per p and exit).

## Reproduce

### 1. Tests (26 s on the M2)

```bash
for t in check_run_schema check_ids check_features check_probes check_theory check_analysis check_routing \
         check_checks check_dominoes check_train; do
    .venv/bin/python3 src/$t.py; done
(cd src/figures && ../../.venv/bin/python3 check_figstyle.py)
```

Each test ends with `FAILED: none`. `run_all.sh` runs them first anyway.

### 2. Train (about 5 hours, one run at a time)

```bash
bash train_all.sh                       # 12 runs into runs/retrain/
```

A single run:

```bash
.venv/bin/python3 src/train.py --config config/dominoes.yaml --p 0.95 --seed 0 --out-root runs/v2
```

- Every run uses `config/dominoes.yaml` unchanged; only `--p` and `--seed` differ. All 12 runs share `train_config_hash` d23810acc323b85a, recorded in `meta.json`.
- `train.py` refuses to write into a non-empty run folder.
- It records the git commit and whether the tree was dirty when the run started, so commit before training.

### 3. Analysis, figures and tables (about 1 minute with the included outputs; about 50 minutes on CPU with `FRESH=1`, mostly feature extraction)

```bash
bash run_all.sh            # fills in anything missing, then redraws results/
FRESH=1 bash run_all.sh    # recomputes everything from runs/v2/ into repro/<timestamp>/
```

`FRESH=1` re-extracts features from each run's `model.pt`, and the weights are not included in this submission. To use it, first retrain the runs (step 2, writing into `runs/v2/`). The default mode needs no weights: it reuses the included features, probes and analysis outputs.

`run_all.sh` reads `runs/v2/<run>/`. It runs these steps for each p and seed:

| step | script | what it does | time per run |
|---|---|---|---|
| 1 | `src/features.py` | pooled exit-head inputs for every split; refuses if the recomputed logits differ from the saved ones | 2–4 min |
| 2 | `src/probes.py` | vehicle and digit probes: fit on val-A, temperature on val-B | about 5–10 s |
| 3 | `src/analysis.py` | routing at 16 budgets (thresholds from val-B), decomposition, T1, T2, sanity checks, bootstrap intervals | about 5 s |

Then it writes the per-p summaries, all figures and tables, and the numbers quoted in the summary (`src/figures/summary_numbers.py`). Every Python step refuses to overwrite an existing output.

## Seeds

| what | seed |
|---|---|
| training runs | 0, 1, 2 for each p (`--seed`). Seeds data construction, initialisation and data order. |
| train/val image split | 0 (`dominoes.SPLIT_SEED`); fixed for every run |
| val and test construction | 0 (`data.eval_seed` in the config), so every run is scored on the same images |
| val-A / val-B split | 0 (`probes.VAL_SPLIT_SEED`), stratified by group |
| bootstrap | 0 (`analysis.BOOT_SEED`), 1000 resamples within each group |

## Wall times of the paper's runs

Training ran on MPS, one run at a time. Sources: `runs/v2/<run>/meta.json`, field `wall_time_s`, and `runs/v2/_logs/queue.log`.

| p | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 0.8 | 2988 s * | 1603 s | 1448 s |
| 0.9 | 1441 s | 1555 s | 1447 s |
| 0.95 | 1370 s † | 1848 s † | 1562 s † |
| 0.99 | 1490 s | 1515 s | 1558 s |

\* This run includes stalls consistent with the machine sleeping: most epochs took about 44 s, but three took up to 972 s. Its training is otherwise identical.

† The p = 0.95 runs were trained earlier with the `train.py` of commit 9cc28e2, then converted to the current format by a converter that checked the checkpoints reproduce the saved logits exactly (recorded in each run's `conversion.json`; the converter itself is not included here). These runs have no recorded total wall time, so the figure shown is the training loop time from `history.csv`. The current `train.py` trains bit-identically to the old one (`src/check_train.py`).

The analysis (Phase 3) of the 9 new runs took 2–4 minutes per run (almost all of it feature extraction), as each run finished (`runs/v2_analysis/_logs/phase3.log`).

## Layout

```
config/       training settings (YAML)
data/         CIFAR-10 / MNIST, downloaded automatically on first use (not included)
notes/        DECISIONS.md (design choices), predictions.md (written before the p sweep), checks_2026-11-25.md (follow-up checks behind runs/v2_checks/)
results/      paper figures (PDF + PNG + CSV of plotted values), tables (CSV + LaTeX), captions.md, summary.md
runs/v2/             the 12 trained runs: config, meta, history, logits for train/val/test; _logs/ has the training logs (model weights not included, see below)
runs/v2_derived/     val/test features and the probes per run (train-split features are omitted: nothing downstream reads them)
runs/v2_analysis/    per-run analysis CSVs, per-p summaries (phase3_summary_p*), _logs/phase3.log
runs/v2_checks/      follow-up checks (src/checks_2026_11_25.py), cited in the paper's Section 5.3 and Appendix A
runs/dominoes_core-cifar_p0.95_seed0/mechanism/   three Nov 5 tables that src/checks_2026_11_25.py reads (check 2)
src/          all code; src/figures/ draws the paper outputs
```

| file | what it does |
|---|---|
| `src/dominoes.py` | builds Dominoes, with source-image ids |
| `src/model.py`, `src/compute.py` | the multi-exit ResNet-18 and its per-exit MAC cost |
| `src/train.py` | trains one run; saves logits of every exit for train/val/test (schema v2) |
| `src/run_schema.py` | the run-folder format: writer, loader, validator |
| `src/features.py` | the pooled features each exit head sees |
| `src/probes.py` | linear probes (val-A) with temperature calibration (val-B) |
| `src/theory.py` | the quantities for claims C1–C3: signed margins, OLS, predicted minority accuracy |
| `src/analysis.py` | routing, metrics, decomposition, T1/T2, bootstrap, per-p summaries |
| `src/figures/*.py` | F1–F5, A1–A3, Tab1, Tab2, S1–S4 |
| `src/checks_2026_11_25.py` | follow-up checks: T1 ratio robustness and the per-exit decomposition (writes runs/v2_checks/) |
| `src/check_*.py` | tests |

## What a run folder (runs/v2/<run>/) contains

| file | contents |
|---|---|
| `config.yaml` | the exact settings |
| `meta.json` | schema version, p, seed, config hashes, git commit and dirty flag, wall time, exit costs, split sizes, library versions |
| `history.csv` | per epoch: loss and validation accuracy of each exit |
| `model.pt` | final weights (**not included in this submission**, to keep it small; `train.py` recreates them) |
| `logits_{train,val,test}.npz` | logits [N, 4, 2] and y, a, g, idx, vehicle_id, digit_id |
