from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import csv

import yaml

from ordercal.evaluation.runner import DEFAULT_BASELINES, run_experiment
from ordercal.io import read_jsonl, write_jsonl
from ordercal.simulation import apply_async_dataset, make_synthetic_clean


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"YAML config must contain a mapping: {path}")
    return value


def cmd_make_synthetic(args: argparse.Namespace) -> None:
    rows = make_synthetic_clean(
        samples=args.samples,
        seed=args.seed,
        events_per_sample=args.events_per_sample,
    )
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} clean synthetic samples to {args.output}")


def cmd_build_async(args: argparse.Namespace) -> None:
    clean = read_jsonl(args.input)
    config = _load_yaml(args.config) if args.config else None
    async_rows = apply_async_dataset(clean, config=config, seed=args.seed)
    write_jsonl(args.output, async_rows)
    received = sum(bool(event["received"]) for row in async_rows for event in row["events"])
    total = sum(len(row["events"]) for row in async_rows)
    print(
        f"Wrote {len(async_rows)} asynchronous samples to {args.output}; "
        f"received={received}/{total} ({received / total:.3%})"
    )


def cmd_run_baselines(args: argparse.Namespace) -> None:
    names = args.baselines.split(",") if args.baselines else DEFAULT_BASELINES
    names = [name.strip() for name in names if name.strip()]
    summary = run_experiment(
        input_path=args.input,
        output_dir=args.output,
        seed=args.seed,
        tolerance_ms=args.tolerance_ms,
        baselines=names,
    )
    print(json.dumps(summary["baseline_results"], indent=2, ensure_ascii=False))


def cmd_convert_csv(args: argparse.Namespace) -> None:
    grouped: dict[str, list[dict[str, Any]]] = {}
    with Path(args.input).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = [
            args.sample_col, args.event_col, args.modality_col, args.start_col, args.end_col
        ]
        missing = [column for column in required if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")
        for row in reader:
            sample_id = row[args.sample_col]
            event = {
                "event_id": row[args.event_col],
                "modality": row[args.modality_col],
                "start_time": float(row[args.start_col]),
                "end_time": float(row[args.end_col]),
            }
            if args.correspondence_col and row.get(args.correspondence_col):
                event["correspondence_id"] = row[args.correspondence_col]
            grouped.setdefault(sample_id, []).append(event)
    records = [
        {
            "schema_version": "ordercal.events.v1",
            "sample_id": sample_id,
            "events": events,
            "metadata": {"source": "user_supplied_csv", "synthetic_only": False},
        }
        for sample_id, events in sorted(grouped.items())
    ]
    write_jsonl(args.output, records)
    print(f"Converted {sum(len(x['events']) for x in records)} events in {len(records)} samples.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ordercal",
        description="OrderCal asynchronous multimodal event-stream baseline toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    synthetic = sub.add_parser("make-synthetic", help="Create clean synthetic event intervals.")
    synthetic.add_argument("--output", required=True)
    synthetic.add_argument("--samples", type=int, default=100)
    synthetic.add_argument("--events-per-sample", type=int, default=8)
    synthetic.add_argument("--seed", type=int, default=42)
    synthetic.set_defaults(func=cmd_make_synthetic)

    async_parser = sub.add_parser("build-async", help="Apply controlled async corruption.")
    async_parser.add_argument("--input", required=True)
    async_parser.add_argument("--config", required=True)
    async_parser.add_argument("--output", required=True)
    async_parser.add_argument("--seed", type=int, default=42)
    async_parser.set_defaults(func=cmd_build_async)

    run_parser = sub.add_parser("run-baselines", help="Run Phase-1 temporal baselines.")
    run_parser.add_argument("--input", required=True)
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--tolerance-ms", type=float, default=50.0)
    run_parser.add_argument("--baselines", default=",".join(DEFAULT_BASELINES))
    run_parser.set_defaults(func=cmd_run_baselines)

    convert = sub.add_parser("convert-csv", help="Convert curated event CSV to clean JSONL.")
    convert.add_argument("--input", required=True)
    convert.add_argument("--output", required=True)
    convert.add_argument("--sample-col", default="sample_id")
    convert.add_argument("--event-col", default="event_id")
    convert.add_argument("--modality-col", default="modality")
    convert.add_argument("--start-col", default="start_time")
    convert.add_argument("--end-col", default="end_time")
    convert.add_argument("--correspondence-col", default="correspondence_id")
    convert.set_defaults(func=cmd_convert_csv)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
