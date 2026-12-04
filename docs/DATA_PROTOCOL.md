# Data protocol

## 1. Clean event JSONL

One JSON object per sample:

```json
{
  "schema_version": "ordercal.events.v1",
  "sample_id": "clip_0001",
  "events": [
    {
      "event_id": "video_0001",
      "modality": "video",
      "start_time": 1.20,
      "end_time": 1.75,
      "correspondence_id": "optional_shared_event_id",
      "label": "optional_annotation"
    },
    {
      "event_id": "audio_0001",
      "modality": "audio",
      "start_time": 1.31,
      "end_time": 1.62
    }
  ],
  "metadata": {
    "source": "dataset_and_annotation_version"
  }
}
```

Rules:
- timestamps are seconds on the clean reference timeline;
- `event_id` is unique within a sample;
- `start_time <= end_time`;
- `correspondence_id` is optional and must only be populated when a defensible
  cross-modal correspondence annotation exists;
- do not infer a correspondence solely because two events are close in time;
- keep dataset split information in a separate manifest or metadata field;
- do not place raw media bytes in JSONL.

## 2. Asynchronous event JSONL

`build-async` preserves evaluator-side `true_start_time` and `true_end_time`
and adds:
- `local_start_time`, `local_end_time`: device-local timestamps after clock
  offset and drift;
- `arrival_start_time`, `arrival_end_time`: event arrival timestamps after
  per-event network delay;
- `received`: whether the event survives simulated packet loss;
- `calibration_anchors`: per-modality `(local_time, reference_time)` pairs.

The baseline interface receives local timestamps, arrival timestamps, received
flags, and explicitly declared calibration anchors. The non-oracle baselines
must not access `true_*` fields. Only `event_time_oracle` uses those fields.

## 3. Calibration-anchor policy

Affine calibration requires at least two anchors spanning distinct reference
times for each modality. The synthetic generator creates idealized clock
calibration pulses with configurable noise and outliers. For real data, the
paper must explicitly define the source of anchors, e.g.:
- externally synchronized calibration pulses;
- known shared events with reliable correspondence;
- a separately measured clock synchronization channel.

Do not quietly use all ground-truth event timestamps as anchors. That would leak
the evaluation target and make the baseline unfairly strong.

## 4. Dataset preparation

EPIC-KITCHENS / EPIC-SOUNDS, Ego-Exo4D, and M3ED have different native
annotation and licensing arrangements. Inspect the exact release and annotation
files before writing a dataset-specific adapter. This repository includes a
generic CSV converter, but it does not claim that the official datasets share a
common annotation schema.

Example:

```bash
ordercal convert-csv \
  --input data/annotations/curated_events.csv \
  --output data/processed/epic_curated_clean.jsonl \
  --sample-col clip_id \
  --event-col event_id \
  --modality-col modality \
  --start-col start_sec \
  --end-col end_sec \
  --correspondence-col correspondence_id
```

If no defensible cross-modal event correspondence is available, leave the
correspondence column empty. The Phase-1 temporal-order baselines do not require
correspondence IDs.

## 5. Controlled corruption versus real network replay

`build-async` applies a controlled mathematical corruption to clean timestamps.
It is useful for isolating clock offset, drift, delay, jitter, dropout, and
reordering effects. It is **not** a physical network experiment.

A later real-network experiment should replay modality streams on separate
processes or nodes, record sender/receiver timestamps, and report the clock
synchronization mechanism and network impairment configuration separately.
