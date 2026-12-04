from ordercal.simulation import apply_async_corruption, make_synthetic_clean


def test_synthetic_and_async_schema():
    clean = make_synthetic_clean(samples=2, seed=7, events_per_sample=4)
    async_record = apply_async_corruption(clean[0], seed=9)
    assert async_record["sample_id"] == clean[0]["sample_id"]
    assert len(async_record["events"]) == len(clean[0]["events"])
    assert set(async_record["calibration_anchors"]) == {"audio", "imu", "video"}
    assert all("local_start_time" in event for event in async_record["events"])
