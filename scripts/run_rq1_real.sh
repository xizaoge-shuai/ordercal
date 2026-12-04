#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <clean-normalized-events.jsonl> <run-id> [profile]"
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CLEAN="$1"
RUN_ID="$2"
PROFILE="${3:-medium}"
ASYNC="data/processed/${RUN_ID}_async.jsonl"
OUT="outputs/runs/${RUN_ID}"
mkdir -p data/processed outputs/runs

python -m ordercal.cli build-async \
  --input "$CLEAN" --config "configs/async/${PROFILE}.yaml" \
  --output "$ASYNC" --seed 42
python -m ordercal.cli run-baselines \
  --input "$ASYNC" --output "$OUT" --seed 42 --tolerance-ms 50
echo "Controlled-corruption results: $OUT"
echo "NOTE: this is not a physical network replay experiment."
