# Phase-1 baselines

## Implemented

### Event-Time Oracle
Uses evaluator-side true event intervals. This is an upper bound for observed
events, not a deployable algorithm.

### Arrival-Order
Uses fusion-server arrival intervals. This is the direct diagnostic for
arrival-order confusion.

### Local-Timestamp
Uses device-local timestamps without clock calibration. Comparing timestamps
from independent clocks is intentionally naive.

### Affine OLS
For each modality, estimates:

`local_time = slope * reference_time + intercept`

from declared calibration anchors, then inverts the affine mapping.

### Robust Affine
Uses Huber iteratively reweighted least squares on the same anchors. It is
intended to test sensitivity to anchor outliers.

## Not yet integrated

DTW, Soft-DTW, TCC, MulT, SynNeura, ACGR, and event-relation neural models are
not included as placeholder implementations. Integration requires:
1. checking the original paper and official code;
2. defining the exact input features and supervision available to each method;
3. matching training/validation/test splits;
4. recording pretrained checkpoint and preprocessing versions;
5. ensuring that no method receives hidden ground-truth timestamps.

## Interpretation warning

A lower timestamp MAE does not automatically imply better semantic
cross-modal matching. Report timestamp error, strict pairwise order accuracy,
relation accuracy, and coverage separately.
