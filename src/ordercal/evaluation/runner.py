from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ordercal.baselines import BASELINE_REGISTRY, BaselineError, run_baseline
from ordercal.evaluation.metrics import aggregate_metrics, evaluate_sample
from ordercal.io import sha256_file, sha256_object, write_json, write_jsonl
from ordercal.schema import validate_async_record


DEFAULT_BASELINES = [
    "event_time_oracle",
    "arrival_order",
    "local_timestamp",
    "affine_ols",
    "robust_affine",
]


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def _code_hashes() -> dict[str, str]:
    source_root = Path(__file__).resolve().parents[1]
    result = {}
    for path in sorted(source_root.rglob("*.py")):
        result[str(path.relative_to(source_root.parent.parent))] = sha256_file(path)
    return result



def baseline_input_view(record: dict[str, Any], baseline_name: str) -> dict[str, Any]:
    """Expose only the fields permitted to a baseline; keep labels evaluator-side."""
    if baseline_name == "event_time_oracle":
        event_keys = {"event_id", "modality", "true_start_time", "true_end_time", "received"}
    else:
        event_keys = {
            "event_id", "modality", "local_start_time", "local_end_time",
            "arrival_start_time", "arrival_end_time", "received",
        }
    visible_events = [
        {key: value for key, value in event.items() if key in event_keys}
        for event in record["events"]
    ]
    view = {
        "schema_version": record.get("schema_version"),
        "sample_id": record["sample_id"],
        "events": visible_events,
    }
    if baseline_name != "event_time_oracle":
        view["calibration_anchors"] = record.get("calibration_anchors", {})
    return view

def run_experiment(
    input_path: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    tolerance_ms: float = 50.0,
    baselines: list[str] | None = None,
) -> dict[str, Any]:
    input_path, output_dir = Path(input_path), Path(output_dir)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use a new run directory."
        )

    records = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                record = json.loads(line)
                validate_async_record(record)
                records.append(record)
    if not records:
        raise ValueError("Input JSONL contains no records.")
    names = baselines or DEFAULT_BASELINES
    unknown = sorted(set(names) - set(BASELINE_REGISTRY))
    if unknown:
        raise ValueError(f"Unknown baselines: {unknown}")

    identity = {
        "project": "OrderCal",
        "schema_version": "ordercal.events.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path_name": input_path.name,
        "input_sha256": sha256_file(input_path),
        "seed": seed,
        "tolerance_ms": tolerance_ms,
        "baselines": names,
        "sample_count": len(records),
        "simulation_config": records[0].get("simulation", {}).get("config"),
        "simulation_seed_first_sample": records[0].get("simulation", {}).get("seed"),
        "git_commit": _git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "code_sha256": _code_hashes(),
    }
    identity["run_fingerprint"] = sha256_object(identity)
    write_json(output_dir / "identity.json", identity)

    predictions_out = []
    per_sample_out = []
    summary: dict[str, Any] = {
        "project": "OrderCal",
        "input_sha256": identity["input_sha256"],
        "run_fingerprint": identity["run_fingerprint"],
        "baseline_results": {},
    }

    log_path = output_dir / "logs" / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"OrderCal baseline run: {identity['run_fingerprint']}\n")
        log.write(f"Input: {input_path} ({len(records)} samples)\n")
        for name in names:
            sample_metrics = []
            failures = []
            for record in records:
                try:
                    model_input = baseline_input_view(record, name)
                    pred, metadata = run_baseline(name, model_input)
                    metric = evaluate_sample(
                        record, pred, tolerance_s=float(tolerance_ms) / 1000.0
                    )
                    predictions_out.append({
                        "sample_id": record["sample_id"],
                        "baseline": name,
                        "status": "complete",
                        "predictions": [
                            {"event_id": event_id, **values}
                            for event_id, values in sorted(pred.items())
                        ],
                        "metadata": metadata,
                    })
                    per_sample_out.append({"baseline": name, **metric})
                    sample_metrics.append(metric)
                except BaselineError as exc:
                    failures.append({"sample_id": record["sample_id"], "error": str(exc)})
                    predictions_out.append({
                        "sample_id": record["sample_id"],
                        "baseline": name,
                        "status": "blocked",
                        "error": str(exc),
                        "predictions": [],
                    })
            aggregate = aggregate_metrics(sample_metrics)
            aggregate["failed_samples"] = len(failures)
            aggregate["failure_examples"] = failures[:5]
            summary["baseline_results"][name] = aggregate
            log.write(f"{name}: {json.dumps(aggregate, ensure_ascii=False)}\n")
            log.flush()

    write_jsonl(output_dir / "predictions.jsonl", predictions_out)
    write_jsonl(output_dir / "per_sample_metrics.jsonl", per_sample_out)
    write_json(output_dir / "summary.json", summary)

    csv_path = output_dir / "metrics.csv"
    columns = [
        "baseline", "samples", "total_events", "predicted_events",
        "prediction_coverage", "timestamp_mae_ms", "order_pairs_total",
        "order_pairs_evaluated", "order_pair_coverage", "order_accuracy",
        "relation_pairs_evaluated", "relation_accuracy", "failed_samples",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for name, values in summary["baseline_results"].items():
            writer.writerow({
                "baseline": name,
                **{key: values.get(key) for key in columns if key != "baseline"},
            })
    return summary
