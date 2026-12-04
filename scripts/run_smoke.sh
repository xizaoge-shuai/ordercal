#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data/processed outputs/runs
RUN_ID="smoke_$(date -u +%Y%m%dT%H%M%SZ)"
CLEAN="data/processed/${RUN_ID}_clean.jsonl"
ASYNC="data/processed/${RUN_ID}_async.jsonl"
OUT="outputs/runs/${RUN_ID}"

python -m ordercal.cli make-synthetic \
  --output "$CLEAN" --samples 12 --events-per-sample 6 --seed 42
python -m ordercal.cli build-async \
  --input "$CLEAN" --config configs/async/medium.yaml \
  --output "$ASYNC" --seed 42
python -m ordercal.cli run-baselines \
  --input "$ASYNC" --output "$OUT" --seed 42
echo
echo "Smoke run complete: $OUT"
cat "$OUT/summary.json"
