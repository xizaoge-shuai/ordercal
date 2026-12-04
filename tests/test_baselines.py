from ordercal.baselines import run_baseline
from ordercal.simulation import apply_async_corruption, make_synthetic_clean


def _record():
    clean = make_synthetic_clean(samples=1, seed=1, events_per_sample=5)[0]
    cfg = {
        "clock": {"offset_ms": [0, 0], "drift_ppm": [0, 0], "noise_ms": 0},
        "network": {"base_delay_ms": 0, "jitter_ms": 0, "dropout_rate": 0},
        "anchors": {"count": 5, "noise_ms": 0, "outlier_rate": 0, "outlier_scale_ms": 0},
    }
    return apply_async_corruption(clean, config=cfg, seed=2)


def test_oracle_uses_ground_truth():
    record = _record()
    predictions, meta = run_baseline("event_time_oracle", record)
    assert meta["is_oracle"] is True
    event = record["events"][0]
    assert predictions[event["event_id"]]["start_time"] == event["true_start_time"]


def test_affine_recovers_identity_clock():
    record = _record()
    for name in ("affine_ols", "robust_affine"):
        predictions, _ = run_baseline(name, record)
        event = next(e for e in record["events"] if e["received"])
        assert abs(predictions[event["event_id"]]["start_time"] - event["true_start_time"]) < 1e-8


def test_non_oracle_view_hides_evaluator_fields():
    from ordercal.evaluation.runner import baseline_input_view

    record = _record()
    view = baseline_input_view(record, "arrival_order")
    assert "true_start_time" not in view["events"][0]
    assert "correspondence_id" not in view["events"][0]
    assert "simulation" not in view
    assert "calibration_anchors" in view

    oracle_view = baseline_input_view(record, "event_time_oracle")
    assert "true_start_time" in oracle_view["events"][0]
    assert "local_start_time" not in oracle_view["events"][0]
