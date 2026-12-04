#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SAMPLES="${SAMPLES:-200}"
SEED="${SEED:-42}"
PROFILE="${PROFILE:-medium}"
RUN_ID="rq1_${PROFILE}_n${SAMPLES}_s${SEED}"
CLEAN="data/processed/${RUN_ID}_clean.jsonl"
ASYNC="data/processed/${RUN_ID}_async.jsonl"
OUT="outputs/runs/${RUN_ID}"

mkdir -p data/processed outputs/runs
python -m ordercal.cli make-synthetic \
  --output "$CLEAN" --samples "$SAMPLES" --events-per-sample 8 --seed "$SEED"
python -m ordercal.cli build-async \
  --input "$CLEAN" --config "configs/async/${PROFILE}.yaml" \
  --output "$ASYNC" --seed "$SEED"
python -m ordercal.cli run-baselines \
  --input "$ASYNC" --output "$OUT" --seed "$SEED" --tolerance-ms 50
echo "Results: $OUT"
