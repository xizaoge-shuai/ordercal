#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SAMPLES="${SAMPLES:-200}"
SEED_START="${SEED_START:-42}"
SEED_END="${SEED_END:-44}"
TOLERANCE_MS="${TOLERANCE_MS:-50}"

echo "========== ORDERCAL V0.2 =========="
echo "ROOT=$ROOT"
echo "SAMPLES=$SAMPLES"
echo "SEEDS=$SEED_START..$SEED_END"

python -c \
'import numpy, yaml; from ordercal.evaluation.runner_v02 import run_experiment_v02'

# Preflight all inputs and outputs before starting.
for profile in light medium heavy; do
    for seed in $(seq "$SEED_START" "$SEED_END"); do

        INPUT="data/processed/rq1_${profile}_n${SAMPLES}_s${seed}_async.jsonl"
        OUT="outputs/runs/rq1_${profile}_n${SAMPLES}_s${seed}_v02"

        if [[ ! -s "$INPUT" ]]; then
            echo "[ERROR] Missing input: $INPUT" >&2
            exit 2
        fi

        if [[ -e "$OUT" ]]; then
            if [[ -s "$OUT/metrics.csv" &&
                  -s "$OUT/summary.json" &&
                  -s "$OUT/identity.json" &&
                  -s "$OUT/predictions.jsonl" ]]; then
                echo "[SKIP COMPLETE] $OUT"
            else
                echo "[ERROR] Incomplete output directory: $OUT" >&2
                echo "Preserve it and inspect before retrying." >&2
                exit 2
            fi
        fi
    done
done

echo "========== ALL INPUTS VERIFIED =========="

for profile in light medium heavy; do
    for seed in $(seq "$SEED_START" "$SEED_END"); do

        INPUT="data/processed/rq1_${profile}_n${SAMPLES}_s${seed}_async.jsonl"
        OUT="outputs/runs/rq1_${profile}_n${SAMPLES}_s${seed}_v02"

        if [[ -s "$OUT/metrics.csv" &&
              -s "$OUT/summary.json" &&
              -s "$OUT/identity.json" &&
              -s "$OUT/predictions.jsonl" ]]; then
            continue
        fi

        echo
        echo "========== $profile / seed=$seed =========="

        python scripts/re_evaluate_rq1_v02.py \
            --input "$INPUT" \
            --output "$OUT" \
            --seed "$seed" \
            --tolerance-ms "$TOLERANCE_MS"

        echo "[DONE] $OUT"
    done
done

echo
echo "========== ALL NINE EXPERIMENTS COMPLETE =========="
