from __future__ import annotations

from itertools import combinations
from typing import Any


def interval_relation(
    a_start: float, a_end: float, b_start: float, b_end: float, tolerance_s: float
) -> str:
    if a_end + tolerance_s < b_start:
        return "BEFORE"
    if b_end + tolerance_s < a_start:
        return "AFTER"
    return "OVERLAP"


def evaluate_sample(
    record: dict[str, Any],
    predictions: dict[str, dict[str, float]],
    tolerance_s: float = 0.05,
) -> dict[str, Any]:
    events = record["events"]
    received = [event for event in events if event.get("received", False)]
    valid_ids = set(predictions)
    true_events = {event["event_id"]: event for event in events}

    timestamp_abs_errors = []
    for event_id, pred in predictions.items():
        event = true_events[event_id]
        true_center = (float(event["true_start_time"]) + float(event["true_end_time"])) / 2
        pred_center = (float(pred["start_time"]) + float(pred["end_time"])) / 2
        timestamp_abs_errors.append(abs(pred_center - true_center))

    order_total = order_correct = 0
    relation_total = relation_correct = 0
    for left, right in combinations(received, 2):
        left_id, right_id = left["event_id"], right["event_id"]
        true_rel = interval_relation(
            float(left["true_start_time"]), float(left["true_end_time"]),
            float(right["true_start_time"]), float(right["true_end_time"]),
            tolerance_s,
        )
        if left_id not in valid_ids or right_id not in valid_ids:
            continue
        pred_left, pred_right = predictions[left_id], predictions[right_id]
        pred_rel = interval_relation(
            float(pred_left["start_time"]), float(pred_left["end_time"]),
            float(pred_right["start_time"]), float(pred_right["end_time"]),
            tolerance_s,
        )
        relation_total += 1
        relation_correct += int(pred_rel == true_rel)
        if true_rel in {"BEFORE", "AFTER"}:
            order_total += 1
            order_correct += int(pred_rel == true_rel)

    total_events = len(events)
    observed_events = len(received)
    expected_order_pairs = 0
    for left, right in combinations(received, 2):
        rel = interval_relation(
            float(left["true_start_time"]), float(left["true_end_time"]),
            float(right["true_start_time"]), float(right["true_end_time"]),
            tolerance_s,
        )
        expected_order_pairs += int(rel in {"BEFORE", "AFTER"})

    return {
        "sample_id": record["sample_id"],
        "total_events": total_events,
        "received_events": observed_events,
        "predicted_events": len(valid_ids),
        "prediction_coverage": len(valid_ids) / total_events if total_events else 0.0,
        "timestamp_count": len(timestamp_abs_errors),
        "timestamp_abs_error_sum_s": sum(timestamp_abs_errors),
        "timestamp_mae_ms": (
            1000.0 * sum(timestamp_abs_errors) / len(timestamp_abs_errors)
            if timestamp_abs_errors else None
        ),
        "order_pairs_total": expected_order_pairs,
        "order_pairs_evaluated": order_total,
        "order_pairs_correct": order_correct,
        "order_pair_coverage": (
            order_total / expected_order_pairs if expected_order_pairs else None
        ),
        "order_accuracy": order_correct / order_total if order_total else None,
        "relation_pairs_evaluated": relation_total,
        "relation_pairs_correct": relation_correct,
        "relation_accuracy": (
            relation_correct / relation_total if relation_total else None
        ),
    }


def aggregate_metrics(sample_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    timestamp_count = sum(int(x["timestamp_count"]) for x in sample_metrics)
    timestamp_error = sum(float(x["timestamp_abs_error_sum_s"]) for x in sample_metrics)
    order_total = sum(int(x["order_pairs_total"]) for x in sample_metrics)
    order_evaluated = sum(int(x["order_pairs_evaluated"]) for x in sample_metrics)
    order_correct = sum(int(x["order_pairs_correct"]) for x in sample_metrics)
    relation_evaluated = sum(int(x["relation_pairs_evaluated"]) for x in sample_metrics)
    relation_correct = sum(int(x["relation_pairs_correct"]) for x in sample_metrics)
    total_events = sum(int(x["total_events"]) for x in sample_metrics)
    predicted_events = sum(int(x["predicted_events"]) for x in sample_metrics)

    return {
        "samples": len(sample_metrics),
        "total_events": total_events,
        "predicted_events": predicted_events,
        "prediction_coverage": predicted_events / total_events if total_events else 0.0,
        "timestamp_count": timestamp_count,
        "timestamp_mae_ms": (
            1000.0 * timestamp_error / timestamp_count if timestamp_count else None
        ),
        "order_pairs_total": order_total,
        "order_pairs_evaluated": order_evaluated,
        "order_pair_coverage": order_evaluated / order_total if order_total else None,
        "order_accuracy": order_correct / order_evaluated if order_evaluated else None,
        "relation_pairs_evaluated": relation_evaluated,
        "relation_accuracy": (
            relation_correct / relation_evaluated if relation_evaluated else None
        ),
    }
