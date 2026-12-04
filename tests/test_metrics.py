from ordercal.evaluation.metrics import evaluate_sample


def test_perfect_prediction_has_perfect_order():
    events = [
        {"event_id": "a", "true_start_time": 0.0, "true_end_time": 0.2, "received": True},
        {"event_id": "b", "true_start_time": 1.0, "true_end_time": 1.2, "received": True},
        {"event_id": "c", "true_start_time": 2.0, "true_end_time": 2.2, "received": True},
    ]
    record = {"sample_id": "s", "events": events}
    predictions = {
        "a": {"start_time": 0.0, "end_time": 0.2},
        "b": {"start_time": 1.0, "end_time": 1.2},
        "c": {"start_time": 2.0, "end_time": 2.2},
    }
    result = evaluate_sample(record, predictions, tolerance_s=0.01)
    assert result["order_accuracy"] == 1.0
    assert result["relation_accuracy"] == 1.0
    assert result["timestamp_mae_ms"] == 0.0
