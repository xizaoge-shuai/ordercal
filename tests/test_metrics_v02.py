from ordercal.evaluation.metrics_v02 import (
    evaluate_sample_v02,
    aggregate_metrics_v02,
)


def test_full_ground_truth_pair_coverage_with_dropout():
    record = {
        "sample_id": "dropout_test",
        "events": [
            {
                "event_id": "a",
                "modality": "video",
                "true_start_time": 0.0,
                "true_end_time": 0.1,
                "received": True,
            },
            {
                "event_id": "b",
                "modality": "audio",
                "true_start_time": 1.0,
                "true_end_time": 1.1,
                "received": False,
            },
            {
                "event_id": "c",
                "modality": "audio",
                "true_start_time": 2.0,
                "true_end_time": 2.1,
                "received": True,
            },
        ],
    }

    predictions = {
        "a": {"start_time": 0.0, "end_time": 0.1},
        "c": {"start_time": 2.0, "end_time": 2.1},
    }

    result = evaluate_sample_v02(
        record, predictions, tolerance_s=0.01
    )

    assert result["order_pairs_total"] == 3
    assert result["order_pairs_evaluated"] == 1
    assert abs(result["order_pair_coverage"] - 1 / 3) < 1e-9

    assert result["cross_modal_order_pairs_total"] == 2
    assert result["cross_modal_order_pairs_evaluated"] == 1
    assert result["cross_modal_order_accuracy"] == 1.0
    assert result["cross_modal_order_pair_coverage"] == 0.5

    assert result["relation_pairs_total"] == 3
    assert result["relation_pairs_evaluated"] == 1

    assert abs(result["prediction_coverage"] - 2 / 3) < 1e-9


def test_failed_sample_is_not_removed_from_denominator():
    record = {
        "sample_id": "failed_test",
        "events": [
            {
                "event_id": "a",
                "modality": "video",
                "true_start_time": 0.0,
                "true_end_time": 0.1,
                "received": True,
            },
            {
                "event_id": "b",
                "modality": "audio",
                "true_start_time": 1.0,
                "true_end_time": 1.1,
                "received": True,
            },
        ],
    }

    metric = evaluate_sample_v02(record, {})
    result = aggregate_metrics_v02([metric])

    assert result["samples"] == 1
    assert result["total_events"] == 2
    assert result["predicted_events"] == 0
    assert result["prediction_coverage"] == 0.0
    assert result["order_pairs_total"] == 1
    assert result["order_pair_coverage"] == 0.0
