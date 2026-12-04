# OrderCal

**Event-Order-Guided Temporal Calibration for Distributed Multimodal Streams**

OrderCal studies temporal calibration and event-order reasoning when video, audio,
IMU, and other sensor streams are produced by independent devices and arrive at a
fusion server with clock offset, clock drift, network delay, jitter, packet
reordering, and missing events.

This repository is the **Phase-1 reproducible baseline scaffold**. It provides:

- a normalized event-stream schema;
- controlled asynchronous corruption for clean timestamped events;
- five temporal baselines (`event_time_oracle`, `arrival_order`,
  `local_timestamp`, `affine_ols`, `robust_affine`);
- pairwise temporal-relation and timestamp metrics;
- run identity, input hashing, JSONL predictions, CSV metrics, and summaries;
- synthetic smoke tests so the pipeline can be verified before preparing
  licensed real datasets.

It does **not** yet implement the proposed OrderCal method, nor does it claim
that the synthetic corruption is a real network experiment. Those are separate
research steps.

## 1. Repository layout

```text
ordercal/
├── configs/                 # versioned experiment settings
├── data/                    # empty data mount points; do not commit raw data
├── docs/                    # data protocol, baselines, experiment notes
├── scripts/                 # reproducible launchers
├── src/ordercal/
│   ├── baselines/            # reference methods, not our proposed method
│   ├── evaluation/           # metrics and experiment runner
│   ├── simulation.py         # controlled clock/network corruption
│   ├── schema.py             # input validation
│   ├── io.py                 # JSONL and hashes
│   └── cli.py                # command-line entry points
├── tests/                   # unit tests
└── outputs/                 # generated runs (not committed)
```

The structure borrows organizational ideas from the MMDM evaluation toolkit
(clear evaluation entry points, immutable inputs, run identities, machine-readable
outputs) and Skill-Alpha (separation of `src/`, `configs/`, `scripts/`, `docs/`,
and outputs). No research method or source code is copied from those projects.

## 2. Environment

Recommended: Python 3.10 or 3.11. The Phase-1 baseline runner uses CPU and only
requires NumPy and PyYAML. No GPU is required for the first temporal baselines.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

If using Conda:

```bash
conda create -n ordercal python=3.11 -y
conda activate ordercal
pip install -e ".[dev]"
```

## 3. Run the complete synthetic smoke experiment

From the repository root:

```bash
bash scripts/run_smoke.sh
```

This creates a small clean synthetic dataset, applies medium asynchronous
corruption, runs the five baselines, writes a run directory, and prints a
summary. It is intended to finish quickly on CPU.

For a larger first pilot:

```bash
python -m ordercal.cli make-synthetic \
  --output data/processed/synthetic_clean.jsonl \
  --samples 200 --seed 42

python -m ordercal.cli build-async \
  --input data/processed/synthetic_clean.jsonl \
  --config configs/async/medium.yaml \
  --output data/processed/synthetic_async_medium_s42.jsonl \
  --seed 42

python -m ordercal.cli run-baselines \
  --input data/processed/synthetic_async_medium_s42.jsonl \
  --output outputs/runs/rq1_medium_s42 \
  --seed 42
```

## 4. Prepare real dataset annotations

The first real-data step is to convert curated event annotations into the
normalized JSONL format in `docs/DATA_PROTOCOL.md`. This repository deliberately
does not assume undocumented EPIC-KITCHENS / EPIC-SOUNDS annotation column names
or invent cross-modal event correspondences.

After producing a normalized clean JSONL file, apply *controlled* asynchronous
corruption using `build-async`, then run the same baseline runner. This is a
controlled robustness experiment, not a substitute for real network replay.

Important:
- keep original event-time labels in the evaluator-side fields;
- never pass `true_start_time` / `true_end_time` to non-oracle baselines;
- only provide calibration anchors when the experiment protocol explicitly
  allows them;
- report the anchor budget and whether anchors are simulated, externally
  synchronized, or derived from known correspondences;
- do not commit raw EPIC-KITCHENS, Ego-Exo4D, or M3ED data unless their licenses
  explicitly permit redistribution.

## 5. Current Phase-1 baselines

| Baseline | Information used | Role |
|---|---|---|
| `event_time_oracle` | ground-truth event time | evaluator-only upper bound |
| `arrival_order` | fusion-server arrival timestamps | arrival-order failure diagnostic |
| `local_timestamp` | uncalibrated device-local timestamps | naive multi-device baseline |
| `affine_ols` | local timestamps + calibration anchors | ordinary offset/drift calibration |
| `robust_affine` | local timestamps + calibration anchors | robust offset/drift calibration |

The runner enforces evaluator/model separation: non-oracle baselines receive
only local/arrival timestamps, received flags, and declared calibration anchors;
true event times, labels, and correspondence IDs remain evaluator-side.

`affine_ols` and `robust_affine` estimate the mapping
`local_time = slope * reference_time + intercept` from calibration anchors and
invert it to recover reference time. They require at least two anchors per
modality. The synthetic generator creates explicit calibration pulses for
testing; real experiments must state how such anchors are obtained.

DTW, Soft-DTW, TCC, MulT, SynNeura, and event-matching models are not silently
stubbed as baselines. They should be integrated only after the real feature and
annotation interfaces have been fixed and their original implementations have
been checked.

## 6. Output contract

Each run writes:

```text
outputs/runs/<run_id>/
├── identity.json
├── predictions.jsonl
├── per_sample_metrics.jsonl
├── metrics.csv
├── summary.json
└── logs/run.log
```

`identity.json` records the input SHA-256, source revision (when available),
configuration, random seed, Python/platform information, and code hashes.
Use a new output directory for a changed input, seed, method, or configuration.

## 7. Tests

```bash
pytest -q
```

## 8. Current research scope

The first milestone answers a narrow question:

> Under controlled independent device clocks and network delays, how much do
> arrival-time and uncalibrated local-time ordering distort cross-modal event
> relations, and how much can simple affine calibration recover?

Only after this failure analysis is reproducible should the project add
cross-modal correspondence, partial-order-constrained matching, joint inference,
and the proposed OrderCal model.
