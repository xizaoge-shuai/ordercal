from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ordercal.schema import SCHEMA_VERSION, validate_clean_record


DEFAULT_CONFIG: dict[str, Any] = {
    "clock": {
        "offset_ms": [-500.0, 500.0],
        "drift_ppm": [-300.0, 300.0],
        "noise_ms": 2.0,
    },
    "network": {
        "base_delay_ms": 100.0,
        "jitter_ms": 50.0,
        "dropout_rate": 0.0,
    },
    "anchors": {
        "count": 6,
        "noise_ms": 2.0,
        "outlier_rate": 0.0,
        "outlier_scale_ms": 250.0,
    },
}


def _merge_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_CONFIG)
    if config:
        for section, values in config.items():
            if section not in merged or not isinstance(values, dict):
                raise ValueError(f"Unknown or invalid simulation config section: {section}")
            merged[section].update(values)
    _validate_config(merged)
    return merged


def _validate_config(config: dict[str, Any]) -> None:
    for section, key in (("clock", "offset_ms"), ("clock", "drift_ppm")):
        bounds = config[section][key]
        if len(bounds) != 2 or float(bounds[1]) < float(bounds[0]):
            raise ValueError(f"{section}.{key} must be [min, max].")
    if not 0 <= float(config["network"]["dropout_rate"]) < 1:
        raise ValueError("network.dropout_rate must be in [0, 1).")
    if int(config["anchors"]["count"]) < 2:
        raise ValueError("anchors.count must be >= 2 for affine calibration.")
    if not 0 <= float(config["anchors"]["outlier_rate"]) < 1:
        raise ValueError("anchors.outlier_rate must be in [0, 1).")


def make_synthetic_clean(
    samples: int = 100,
    seed: int = 42,
    modalities: tuple[str, ...] = ("video", "audio", "imu"),
    events_per_sample: int = 8,
) -> list[dict[str, Any]]:
    """Create clean interval events for pipeline tests; not a substitute for real data."""
    if samples < 1 or events_per_sample < 3:
        raise ValueError("samples must be >=1 and events_per_sample must be >=3.")
    rng = np.random.default_rng(seed)
    output = []
    durations = {"video": (0.08, 0.18), "audio": (0.06, 0.14), "imu": (0.02, 0.06)}
    modality_offsets = {name: idx * 0.035 for idx, name in enumerate(modalities)}

    for sample_idx in range(samples):
        events = []
        base = float(rng.uniform(0.0, 2.0))
        for event_idx in range(events_per_sample):
            latent_center = base + event_idx * 0.45 + float(rng.normal(0, 0.015))
            correspondence_id = f"latent_{event_idx:03d}"
            for modality in modalities:
                low, high = durations.get(modality, (0.1, 0.4))
                duration = float(rng.uniform(low, high))
                center = latent_center + modality_offsets.get(modality, 0.0)
                center += float(rng.normal(0, 0.015))
                events.append({
                    "event_id": f"{modality}_{event_idx:03d}",
                    "modality": modality,
                    "start_time": center - duration / 2,
                    "end_time": center + duration / 2,
                    "correspondence_id": correspondence_id,
                    "label": f"synthetic_event_{event_idx:03d}",
                })
        output.append({
            "schema_version": SCHEMA_VERSION,
            "sample_id": f"synthetic_{sample_idx:05d}",
            "events": events,
            "metadata": {
                "source": "ordercal_synthetic_generator",
                "seed": seed,
                "synthetic_only": True,
            },
        })
    return output


def apply_async_corruption(
    clean_record: dict[str, Any],
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply independent affine device clocks and per-event network delay/dropout."""
    validate_clean_record(clean_record)
    cfg = _merge_config(config)
    rng = np.random.default_rng(seed)

    modalities = sorted({str(e["modality"]) for e in clean_record["events"]})
    clock_params: dict[str, dict[str, float]] = {}
    for modality in modalities:
        offset_ms = float(rng.uniform(*cfg["clock"]["offset_ms"]))
        drift_ppm = float(rng.uniform(*cfg["clock"]["drift_ppm"]))
        clock_params[modality] = {
            "offset_s": offset_ms / 1000.0,
            "slope": 1.0 + drift_ppm * 1e-6,
            "drift_ppm": drift_ppm,
        }

    events = []
    for raw in clean_record["events"]:
        event = copy.deepcopy(raw)
        modality = str(event["modality"])
        params = clock_params[modality]
        true_start = float(event["start_time"])
        true_end = float(event["end_time"])
        clock_noise = float(cfg["clock"]["noise_ms"]) / 1000.0
        local_start = params["slope"] * true_start + params["offset_s"] + float(rng.normal(0, clock_noise))
        local_end = params["slope"] * true_end + params["offset_s"] + float(rng.normal(0, clock_noise))

        jitter = float(cfg["network"]["jitter_ms"]) / 1000.0
        base_delay = float(cfg["network"]["base_delay_ms"]) / 1000.0
        delay = max(0.0, base_delay + float(rng.normal(0, jitter)))
        received = bool(rng.random() >= float(cfg["network"]["dropout_rate"]))

        events.append({
            "event_id": str(event["event_id"]),
            "modality": modality,
            "correspondence_id": event.get("correspondence_id"),
            "label": event.get("label"),
            "true_start_time": true_start,
            "true_end_time": true_end,
            "local_start_time": local_start,
            "local_end_time": local_end,
            "arrival_start_time": true_start + delay if received else None,
            "arrival_end_time": true_end + delay if received else None,
            "network_delay_s": delay if received else None,
            "received": received,
        })

    anchors: dict[str, list[dict[str, float]]] = {}
    start = min(float(e["start_time"]) for e in clean_record["events"])
    end = max(float(e["end_time"]) for e in clean_record["events"])
    count = int(cfg["anchors"]["count"])
    anchor_refs = np.linspace(start, end, count)
    for modality in modalities:
        params = clock_params[modality]
        modality_anchors = []
        for reference_time in anchor_refs:
            noise = float(cfg["anchors"]["noise_ms"]) / 1000.0
            local_time = params["slope"] * float(reference_time) + params["offset_s"]
            local_time += float(rng.normal(0, noise))
            if rng.random() < float(cfg["anchors"]["outlier_rate"]):
                local_time += float(rng.normal(
                    0, float(cfg["anchors"]["outlier_scale_ms"]) / 1000.0
                ))
            modality_anchors.append({
                "local_time": local_time,
                "reference_time": float(reference_time),
            })
        anchors[modality] = modality_anchors

    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": clean_record["sample_id"],
        "events": events,
        "calibration_anchors": anchors,
        "simulation": {
            "config": cfg,
            "clock_ground_truth": clock_params,
            "seed": seed,
            "source": clean_record.get("metadata", {}).get("source", "external_clean_annotations"),
        },
        "metadata": copy.deepcopy(clean_record.get("metadata", {})),
    }


def apply_async_dataset(
    clean_records: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    return [
        apply_async_corruption(record, config=config, seed=seed + idx)
        for idx, record in enumerate(clean_records)
    ]
