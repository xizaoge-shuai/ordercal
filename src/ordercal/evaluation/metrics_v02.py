from __future__ import annotations

from itertools import combinations
from typing import Any


def interval_relation(
    a_start: float, a_end: float,
    b_start: float, b_end: float,
    tolerance_s: float,
) -> str:
    if a_end + tolerance_s < b_start:
        return "BEFORE"
    if b_end + tolerance_s < a_start:
        return "AFTER"
    return "OVERLAP"


def ratio(a: int, b: int):
    return a / b if b else None


def evaluate_sample_v02(
    record: dict[str, Any],
    predictions: dict[str, dict[str, float]],
    tolerance_s: float = 0.05,
) -> dict[str, Any]:

    events = record["events"]
    event_map = {str(e["event_id"]): e for e in events}

    unknown = set(predictions) - set(event_map)
    if unknown:
        raise ValueError(f"Predictions contain unknown events: {sorted(unknown)}")

    received_ids = {
        str(e["event_id"]) for e in events if e.get("received", False)
    }

    # Only received events can contribute predictions.
    valid_predictions = {
        eid: pred for eid, pred in predictions.items()
        if eid in received_ids
    }

    errors = []
    for eid, pred in valid_predictions.items():
        event = event_map[eid]
        true_center = (
            float(event["true_start_time"])
            + float(event["true_end_time"])
        ) / 2
        pred_center = (
            float(pred["start_time"]) + float(pred["end_time"])
        ) / 2
        errors.append(abs(pred_center - true_center))

    order_total = order_eval = order_correct = 0
    relation_total = relation_eval = relation_correct = 0

    cross_order_total = cross_order_eval = cross_order_correct = 0
    cross_relation_total = cross_relation_eval = cross_relation_correct = 0

    # Crucial: iterate over ALL ground-truth events, not received events.
    for left, right in combinations(events, 2):

        lid = str(left["event_id"])
        rid = str(right["event_id"])

        true_rel = interval_relation(
            float(left["true_start_time"]),
            float(left["true_end_time"]),
            float(right["true_start_time"]),
            float(right["true_end_time"]),
            tolerance_s,
        )

        cross = str(left["modality"]) != str(right["modality"])
        is_order = true_rel in ("BEFORE", "AFTER")

        relation_total += 1
        if cross:
            cross_relation_total += 1

        if is_order:
            order_total += 1
            if cross:
                cross_order_total += 1

        # A pair is evaluable only if both events were received
        # and both received events have valid predictions.
        if lid not in valid_predictions or rid not in valid_predictions:
            continue

        pl = valid_predictions[lid]
        pr = valid_predictions[rid]

        pred_rel = interval_relation(
            float(pl["start_time"]),
            float(pl["end_time"]),
            float(pr["start_time"]),
            float(pr["end_time"]),
            tolerance_s,
        )

        relation_eval += 1
        relation_correct += int(pred_rel == true_rel)

        if cross:
            cross_relation_eval += 1
            cross_relation_correct += int(pred_rel == true_rel)

        if is_order:
            order_eval += 1
            order_correct += int(pred_rel == true_rel)

            if cross:
                cross_order_eval += 1
                cross_order_correct += int(pred_rel == true_rel)

    total_events = len(events)
    received_events = len(received_ids)
    predicted_events = len(valid_predictions)

    return {
        "sample_id": record["sample_id"],
        "total_events": total_events,
        "received_events": received_events,
        "predicted_events": predicted_events,
        "prediction_coverage": ratio(predicted_events, total_events),

        "timestamp_count": len(errors),
        "timestamp_abs_error_sum_s": sum(errors),
        "timestamp_mae_ms": (
            1000 * sum(errors) / len(errors) if errors else None
        ),

        "order_pairs_total": order_total,
        "order_pairs_evaluated": order_eval,
        "order_pairs_correct": order_correct,
        "order_pair_coverage": ratio(order_eval, order_total),
        "order_accuracy": ratio(order_correct, order_eval),

        "relation_pairs_total": relation_total,
        "relation_pairs_evaluated": relation_eval,
        "relation_pairs_correct": relation_correct,
        "relation_pair_coverage": ratio(relation_eval, relation_total),
        "relation_accuracy": ratio(relation_correct, relation_eval),

        "cross_modal_order_pairs_total": cross_order_total,
        "cross_modal_order_pairs_evaluated": cross_order_eval,
        "cross_modal_order_pairs_correct": cross_order_correct,
        "cross_modal_order_pair_coverage": ratio(
            cross_order_eval, cross_order_total
        ),
        "cross_modal_order_accuracy": ratio(
            cross_order_correct, cross_order_eval
        ),

        "cross_modal_relation_pairs_total": cross_relation_total,
        "cross_modal_relation_pairs_evaluated": cross_relation_eval,
        "cross_modal_relation_pairs_correct": cross_relation_correct,
        "cross_modal_relation_pair_coverage": ratio(
            cross_relation_eval, cross_relation_total
        ),
        "cross_modal_relation_accuracy": ratio(
            cross_relation_correct, cross_relation_eval
        ),
    }


def aggregate_metrics_v02(rows: list[dict[str, Any]]) -> dict[str, Any]:

    def total(key):
        return sum(int(x.get(key, 0)) for x in rows)

    events = total("total_events")
    received = total("received_events")
    predicted = total("predicted_events")
    timestamp_count = total("timestamp_count")
    timestamp_error = sum(
        float(x["timestamp_abs_error_sum_s"]) for x in rows
    )

    result = {
        "samples": len(rows),
        "total_events": events,
        "received_events": received,
        "predicted_events": predicted,
        "prediction_coverage": ratio(predicted, events),
        "timestamp_count": timestamp_count,
        "timestamp_mae_ms": (
            1000 * timestamp_error / timestamp_count
            if timestamp_count else None
        ),
    }

    metric_groups = [
        ("order", "order_pairs"),
        ("relation", "relation_pairs"),
        ("cross_modal_order", "cross_modal_order_pairs"),
        ("cross_modal_relation", "cross_modal_relation_pairs"),
    ]

    for prefix, key in metric_groups:
        t = total(f"{key}_total")
        e = total(f"{key}_evaluated")
        c = total(f"{key}_correct")

        if prefix == "order":
            result["order_pair_coverage"] = ratio(e, t)
            result["order_accuracy"] = ratio(c, e)
        elif prefix == "relation":
            result["relation_pair_coverage"] = ratio(e, t)
            result["relation_accuracy"] = ratio(c, e)
        elif prefix == "cross_modal_order":
            result["cross_modal_order_pair_coverage"] = ratio(e, t)
            result["cross_modal_order_accuracy"] = ratio(c, e)
        else:
            result["cross_modal_relation_pair_coverage"] = ratio(e, t)
            result["cross_modal_relation_accuracy"] = ratio(c, e)

        result[f"{key}_total"] = t
        result[f"{key}_evaluated"] = e
        result[f"{key}_correct"] = c

    return result
