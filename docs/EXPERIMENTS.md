# Phase-1 experiment plan

## RQ1: Does arrival order distort cross-modal event relations?

Use a fixed clean event set and apply controlled independent clocks and network
delays. Compare:
- event-time oracle;
- arrival-order;
- uncalibrated local timestamp;
- affine OLS;
- robust affine.

Vary offset, drift, delay, jitter, dropout, and random seed independently in
the final study. The supplied light/medium/heavy profiles are pilot profiles. The synthetic
smoke generator uses a relatively dense event cadence so jitter can create
observable reordering; this is a diagnostic stress setup, not a claim about the
natural event rate of any target dataset.

## Initial pilot

1. Run `scripts/run_smoke.sh`.
2. Run 200 synthetic samples with `configs/async/medium.yaml`.
3. Repeat with light and heavy profiles.
4. Repeat each profile with at least three seeds.
5. Inspect per-sample failures and coverage before producing paper plots.

## Metrics

- timestamp MAE (ms);
- strict pairwise order accuracy for ground-truth BEFORE/AFTER pairs;
- temporal relation accuracy for BEFORE/AFTER/OVERLAP pairs;
- order-pair coverage;
- event prediction coverage.

Overlapping event intervals are not forced into an arbitrary total order.
