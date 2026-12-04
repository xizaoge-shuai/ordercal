from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ordercal.baselines import (
    BASELINE_REGISTRY,
    BaselineError,
    run_baseline,
)
from ordercal.evaluation.metrics_v02 import (
    evaluate_sample_v02,
    aggregate_metrics_v02,
)
from ordercal.evaluation.runner import (
    DEFAULT_BASELINES,
    baseline_input_view,
    _git_commit,
    _code_hashes,
)
from ordercal.io import (
    sha256_file,
    sha256_object,
    write_json,
    write_jsonl,
)
from ordercal.schema import validate_async_record


COLUMNS = [
    "baseline",
    "samples",
    "total_events",
    "received_events",
    "predicted_events",
    "prediction_coverage",
    "timestamp_mae_ms",
    "order_pairs_total",
    "order_pairs_evaluated",
    "order_pair_coverage",
    "order_accuracy",
    "relation_pairs_total",
    "relation_pairs_evaluated",
    "relation_pair_coverage",
    "relation_accuracy",
    "cross_modal_order_pairs_total",
    "cross_modal_order_pairs_evaluated",
    "cross_modal_order_pairs_correct",
    "cross_modal_order_pair_coverage",
    "cross_modal_order_accuracy",
    "cross_modal_relation_pairs_total",
    "cross_modal_relation_pairs_evaluated",
    "cross_modal_relation_pairs_correct",
    "cross_modal_relation_pair_coverage",
    "cross_modal_relation_accuracy",
    "failed_samples",
]


def run_experiment_v02(
    input_path: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    tolerance_ms: float = 50.0,
    baselines: list[str] | None = None,
) -> dict[str, Any]:

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    names = baselines or DEFAULT_BASELINES
    unknown = sorted(set(names) - set(BASELINE_REGISTRY))
    if unknown:
        raise ValueError(f"Unknown baselines: {unknown}")

    records = []
    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            validate_async_record(record)
            records.append(record)

    if not records:
        raise ValueError("Empty input JSONL.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}"
        )

    identity = {
        "project": "OrderCal",
        "evaluation_version": "v0.2",
        "metric_protocol": "full_ground_truth_pair_denominator",
        "cross_modal_metrics": True,
        "failed_samples_counted_as_zero_prediction": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path_name": input_path.name,
        "input_sha256": sha256_file(input_path),
        "seed": seed,
        "tolerance_ms": tolerance_ms,
        "baselines": names,
        "sample_count": len(records),
        "git_commit": _git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "code_sha256": _code_hashes(),
    }

    identity["run_fingerprint"] = sha256_object(identity)
    write_json(output_dir / "identity.json", identity)

    predictions_out = []
    per_sample_out = []

    summary = {
        "project": "OrderCal",
        "evaluation_version": "v0.2",
        "input_sha256": identity["input_sha256"],
        "run_fingerprint": identity["run_fingerprint"],
        "baseline_results": {},
    }

    log_path = output_dir / "logs" / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"OrderCal v0.2: {identity['run_fingerprint']}\n")

        for name in names:
            sample_metrics = []
            failures = []

            for record in records:
                try:
                    model_input = baseline_input_view(record, name)
                    pred, metadata = run_baseline(name, model_input)

                    metric = evaluate_sample_v02(
                        record,
                        pred,
                        tolerance_s=tolerance_ms / 1000.0,
                    )

                    predictions_out.append({
                        "sample_id": record["sample_id"],
                        "baseline": name,
                        "status": "complete",
                        "predictions": [
                            {"event_id": eid, **values}
                            for eid, values in sorted(pred.items())
                        ],
                        "metadata": metadata,
                    })

                    per_sample_out.append({
                        "baseline": name,
                        "status": "complete",
                        **metric,
                    })

                except BaselineError as exc:
                    failures.append({
                        "sample_id": record["sample_id"],
                        "error": str(exc),
                    })

                    # Failed samples remain in the denominator.
                    metric = evaluate_sample_v02(
                        record,
                        {},
                        tolerance_s=tolerance_ms / 1000.0,
                    )

                    predictions_out.append({
                        "sample_id": record["sample_id"],
                        "baseline": name,
                        "status": "blocked",
                        "error": str(exc),
                        "predictions": [],
                    })

                    per_sample_out.append({
                        "baseline": name,
                        "status": "failed",
                        **metric,
                    })

                sample_metrics.append(metric)

            aggregate = aggregate_metrics_v02(sample_metrics)
            aggregate["failed_samples"] = len(failures)
            aggregate["failure_examples"] = failures[:5]

            summary["baseline_results"][name] = aggregate

            log.write(
                f"{name}: {json.dumps(aggregate, ensure_ascii=False)}\n"
            )
            log.flush()

    write_jsonl(output_dir / "predictions.jsonl", predictions_out)
    write_jsonl(output_dir / "per_sample_metrics.jsonl", per_sample_out)
    write_json(output_dir / "summary.json", summary)

    with (output_dir / "metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()

        for name, values in summary["baseline_results"].items():
            writer.writerow({
                "baseline": name,
                **{
                    key: values.get(key)
                    for key in COLUMNS
                    if key != "baseline"
                },
            })

    return summary
