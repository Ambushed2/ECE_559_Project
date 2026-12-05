#!/usr/bin/env bash
# Trains every run used in the paper: p in {0.8, 0.9, 0.95, 0.99} x seeds {0, 1, 2}.
#
#     bash train_all.sh                         # into runs/retrain/ (never touches runs/v2/)
#     OUT=runs/somewhere bash train_all.sh      # elsewhere
#
# Every run uses config/dominoes.yaml unchanged; only --p and --seed differ, so
# all runs share one train_config_hash (meta.json). One run is about 24 min on
# an Apple M2 (MPS); 12 runs take about 5 hours, one at a time (a second
# concurrent run would only share the same GPU).
#
# How the paper's runs were actually made:
#   * p = 0.95 seeds 0-2 were trained with the train.py of commit 9cc28e2 into
#     runs/dominoes_core-cifar_p0.95_seed*, then converted into runs/v2/
#     (checkpoints reproduced the saved logits exactly; see conversion.json).
#   * p = 0.99, 0.9, 0.8 were trained by a queue script into runs/v2/
#     (runs/v2/_logs/queue.log).
# The current train.py produces bit-identical training to the old one
# (src/check_train.py), so this script reproduces both kinds of run.
set -u
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python3}
OUT=${OUT:-runs/retrain}
mkdir -p "$OUT/_logs"
for seed in 0 1 2; do
    for p in 0.8 0.9 0.95 0.99; do
        name=dominoes_core-cifar_p${p}_seed${seed}
        echo "$(date '+%F %T') START $name" | tee -a "$OUT/_logs/train_all.log"
        $PY src/train.py --config config/dominoes.yaml --p $p --seed $seed --out-root "$OUT" \
            > "$OUT/_logs/$name.log" 2>&1
        echo "$(date '+%F %T') END   $name exit=$?" | tee -a "$OUT/_logs/train_all.log"
    done
done
