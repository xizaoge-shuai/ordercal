from __future__ import annotations

from typing import Any

SCHEMA_VERSION = "ordercal.events.v1"


class SchemaError(ValueError):
    """Raised when an input record does not satisfy the OrderCal data contract."""


def validate_clean_record(record: dict[str, Any]) -> None:
    if not isinstance(record, dict):
        raise SchemaError("Each JSONL row must be an object.")
    if not record.get("sample_id"):
        raise SchemaError("Missing non-empty sample_id.")
    events = record.get("events")
    if not isinstance(events, list) or not events:
        raise SchemaError(f"{record.get('sample_id')}: events must be a non-empty list.")

    seen = set()
    for event in events:
        for key in ("event_id", "modality", "start_time", "end_time"):
            if key not in event:
                raise SchemaError(f"{record['sample_id']}: event missing {key}.")
        event_id = str(event["event_id"])
        if event_id in seen:
            raise SchemaError(f"{record['sample_id']}: duplicate event_id={event_id}.")
        seen.add(event_id)
        start, end = float(event["start_time"]), float(event["end_time"])
        if end < start:
            raise SchemaError(f"{record['sample_id']}: end_time < start_time for {event_id}.")
        if not str(event["modality"]).strip():
            raise SchemaError(f"{record['sample_id']}: empty modality for {event_id}.")


def validate_async_record(record: dict[str, Any]) -> None:
    if not isinstance(record, dict) or not record.get("sample_id"):
        raise SchemaError("Async record must contain sample_id.")
    events = record.get("events")
    if not isinstance(events, list) or not events:
        raise SchemaError(f"{record.get('sample_id')}: events must be a non-empty list.")
    seen = set()
    for event in events:
        required = (
            "event_id", "modality", "true_start_time", "true_end_time",
            "local_start_time", "local_end_time", "received",
        )
        for key in required:
            if key not in event:
                raise SchemaError(f"{record['sample_id']}: async event missing {key}.")
        event_id = str(event["event_id"])
        if event_id in seen:
            raise SchemaError(f"{record['sample_id']}: duplicate event_id={event_id}.")
        seen.add(event_id)
        if event["received"] and (
            event.get("arrival_start_time") is None or event.get("arrival_end_time") is None
        ):
            raise SchemaError(f"{record['sample_id']}: received event lacks arrival timestamps.")
    if not isinstance(record.get("calibration_anchors", {}), dict):
        raise SchemaError(f"{record['sample_id']}: calibration_anchors must be an object.")
