from __future__ import annotations

from typing import Any

import numpy as np


class BaselineError(RuntimeError):
    pass


def _received(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if bool(event.get("received", False))]


def _identity_prediction(event: dict[str, Any], start_key: str, end_key: str) -> dict[str, float]:
    return {
        "start_time": float(event[start_key]),
        "end_time": float(event[end_key]),
    }


def _fit_affine(anchors: list[dict[str, float]], robust: bool = False) -> tuple[float, float]:
    if len(anchors) < 2:
        raise BaselineError(f"Need at least two calibration anchors; got {len(anchors)}.")
    x = np.asarray([float(a["reference_time"]) for a in anchors], dtype=float)
    y = np.asarray([float(a["local_time"]) for a in anchors], dtype=float)
    if np.ptp(x) < 1e-9:
        raise BaselineError("Calibration anchors must span at least two reference times.")

    design = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    if not robust:
        slope, intercept = float(coef[0]), float(coef[1])
        if abs(slope) < 1e-10:
            raise BaselineError("Degenerate affine clock slope.")
        return slope, intercept

    # Huber IRLS. The robust fit is deterministic and uses only the supplied anchors.
    for _ in range(50):
        residual = y - design @ coef
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        scale = max(1.4826 * mad, 1e-6)
        threshold = 1.345 * scale
        abs_residual = np.abs(residual)
        weights = np.ones_like(abs_residual)
        mask = abs_residual > threshold
        weights[mask] = threshold / abs_residual[mask]
        weighted_design = design * np.sqrt(weights[:, None])
        weighted_y = y * np.sqrt(weights)
        new_coef, *_ = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)
        if np.linalg.norm(new_coef - coef) < 1e-10:
            coef = new_coef
            break
        coef = new_coef

    slope, intercept = float(coef[0]), float(coef[1])
    if abs(slope) < 1e-10:
        raise BaselineError("Degenerate robust affine clock slope.")
    return slope, intercept


def _run_event_time_oracle(record: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    predictions = {}
    for event in _received(record["events"]):
        predictions[event["event_id"]] = _identity_prediction(
            event, "true_start_time", "true_end_time"
        )
    return predictions, {"information": "ground_truth_event_time", "is_oracle": True}


def _run_arrival_order(record: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    predictions = {}
    for event in _received(record["events"]):
        predictions[event["event_id"]] = _identity_prediction(
            event, "arrival_start_time", "arrival_end_time"
        )
    return predictions, {"information": "server_arrival_timestamp", "is_oracle": False}


def _run_local_timestamp(record: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    predictions = {}
    for event in _received(record["events"]):
        predictions[event["event_id"]] = _identity_prediction(
            event, "local_start_time", "local_end_time"
        )
    return predictions, {"information": "uncalibrated_device_local_timestamp", "is_oracle": False}


def _run_affine(
    record: dict[str, Any], robust: bool
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    predictions = {}
    parameters = {}
    anchors_by_modality = record.get("calibration_anchors", {})
    events_by_modality: dict[str, list[dict[str, Any]]] = {}
    for event in _received(record["events"]):
        events_by_modality.setdefault(str(event["modality"]), []).append(event)

    for modality, modality_events in events_by_modality.items():
        anchors = anchors_by_modality.get(modality, [])
        slope, intercept = _fit_affine(anchors, robust=robust)
        parameters[modality] = {"slope": slope, "intercept": intercept, "anchors": len(anchors)}
        for event in modality_events:
            start = (float(event["local_start_time"]) - intercept) / slope
            end = (float(event["local_end_time"]) - intercept) / slope
            predictions[event["event_id"]] = {
                "start_time": min(start, end),
                "end_time": max(start, end),
            }
    return predictions, {
        "information": "local_timestamp_plus_calibration_anchors",
        "is_oracle": False,
        "clock_parameters": parameters,
    }


BASELINE_REGISTRY = {
    "event_time_oracle": _run_event_time_oracle,
    "arrival_order": _run_arrival_order,
    "local_timestamp": _run_local_timestamp,
    "affine_ols": lambda record: _run_affine(record, robust=False),
    "robust_affine": lambda record: _run_affine(record, robust=True),
}


def run_baseline(name: str, record: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    if name not in BASELINE_REGISTRY:
        raise BaselineError(f"Unknown baseline '{name}'. Available: {sorted(BASELINE_REGISTRY)}")
    return BASELINE_REGISTRY[name](record)
