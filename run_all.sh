#!/usr/bin/env bash
# Regenerates every analysis, figure and table from the TRAINED runs.
#
#     bash run_all.sh                # fill in anything missing, then redraw all figures/tables into results/
#     FRESH=1 bash run_all.sh        # recompute everything from the runs into repro/<timestamp>/
#
# Input: the trained runs in runs/v2/<run>/ (included; or retrain them with
# train_all.sh). Nothing here
# trains or changes a run.
#
# Steps, for each p in {0.8, 0.9, 0.95, 0.99} and seed in {0, 1, 2}:
#   1. src/features.py   pooled exit-head inputs for train/val/test (CPU)
#   2. src/probes.py     vehicle and digit probes (val-A fit, val-B calibrated)
#   3. src/analysis.py   routing at every budget, decomposition, T1, T2, sanity
# then per-p summaries, then every figure (F1-F5, A1-A3), table (Tab1, Tab2) and
# the derived numbers quoted in results/summary.md (S1-S4).
#
# Default mode skips steps whose outputs already exist (the Python scripts
# refuse to overwrite earlier results) and redraws the figures/tables into
# results/. FRESH=1 points every output folder at a new repro/<timestamp>/
# tree via NN_DERIVED / NN_ANALYSIS / NN_RESULTS, so the whole pipeline is
# recomputed from the logits and checkpoints without touching earlier outputs.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python3}

if [ "${FRESH:-0}" = "1" ]; then
    ROOT=repro/$(date +%Y%m%d_%H%M%S)
    export NN_DERIVED=$PWD/$ROOT/derived NN_ANALYSIS=$PWD/$ROOT/analysis NN_RESULTS=$PWD/$ROOT/results
    echo "FRESH run: outputs in $ROOT/"
fi
DERIVED=${NN_DERIVED:-runs/v2_derived}
ANALYSIS=${NN_ANALYSIS:-runs/v2_analysis}

echo "== tests"
for t in check_run_schema check_ids check_features check_probes check_theory check_analysis check_routing; do
    $PY src/$t.py > /dev/null || { echo "test $t FAILED"; exit 1; }
done
(cd src/figures && $PY check_figstyle.py > /dev/null) || { echo "test check_figstyle FAILED"; exit 1; }

for p in 0.8 0.9 0.95 0.99; do
    for seed in 0 1 2; do
        run=dominoes_core-cifar_p${p}_seed${seed}
        [ -f runs/v2/$run/meta.json ] || { echo "missing trained run runs/v2/$run"; exit 1; }
        [ -f $DERIVED/$run/model/features_test.npz ] || { echo "== features $run"; $PY src/features.py runs/v2/$run --device cpu; }
        [ -f $DERIVED/$run/model/probes.npz ]        || { echo "== probes $run";   $PY src/probes.py $run; }
        [ -f $ANALYSIS/$run/sanity.json ]            || { echo "== analysis $run"; $PY src/analysis.py $run; }
    done
    [ -d $ANALYSIS/phase3_summary_p$p ] || $PY src/analysis.py --summary phase3_summary_p$p \
        dominoes_core-cifar_p${p}_seed0 dominoes_core-cifar_p${p}_seed1 dominoes_core-cifar_p${p}_seed2
done

echo "== figures and tables"
cd src/figures
for s in f1_wga_vs_compute f2_gain_vs_compute f3_decomposition f4_ratio_vs_logit_p f5_t2_minority_accuracy \
         a1_per_exit_group_accuracy a2_minority_margins a3_probe_accuracy tables summary_numbers; do
    $PY $s.py
done
echo "done"
