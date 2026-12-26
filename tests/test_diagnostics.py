"""Unit tests for the counters in DiagnosticsManager.

No hardware is used. Time is controlled by setting the rate window start.
"""

import threading
import time

import pytest

from EdgeSyncDAQ.core.diagnostics import DiagnosticsManager


def test_increment_adds_one_by_default():
    diag = DiagnosticsManager()

    diag.increment("imu_count")
    diag.increment("imu_count")

    assert diag.data["imu_count"] == 2


def test_increment_accepts_an_amount():
    diag = DiagnosticsManager()

    diag.increment("frames_dropped", 3)

    assert diag.data["frames_dropped"] == 3


def test_increment_creates_an_unknown_key():
    diag = DiagnosticsManager()

    diag.increment("new_counter")

    assert diag.data["new_counter"] == 1


def test_add_error_keeps_only_the_newest_errors():
    diag = DiagnosticsManager()

    for i in range(250):
        diag.add_error(f"e{i}")

    assert len(diag.data["errors"]) == 200
    assert list(diag.data["errors"])[0] == "e50"
    assert list(diag.data["errors"])[-1] == "e249"


def test_increment_is_thread_safe():
    diag = DiagnosticsManager()
    threads = [
        threading.Thread(target=lambda: [diag.increment("imu_count") for _ in range(1000)])
        for _ in range(8)
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert diag.data["imu_count"] == 8000


def test_update_rates_uses_the_elapsed_window():
    diag = DiagnosticsManager()
    diag.data["imu_count"] = 2000
    diag.data["frame_m_count"] = 60
    diag._last_rate_calc_time = time.monotonic() - 2.0

    diag.update_rates()

    assert diag.data["imu_rate"] == pytest.approx(1000, rel=0.15)
    assert diag.data["camera1_enqueue_fps"] == pytest.approx(30, rel=0.15)
    assert diag.data["overall_enqueue_fps"] == pytest.approx(30, rel=0.15)


def test_update_rates_keeps_the_last_counts():
    diag = DiagnosticsManager()
    diag.data["imu_count"] = 2000
    diag._last_rate_calc_time = time.monotonic() - 2.0
    diag.update_rates()

    assert diag._last_imu_count == 2000
    assert diag._last_rate_calc_time > time.monotonic() - 1.0


def test_update_rates_does_nothing_inside_one_second():
    diag = DiagnosticsManager()
    diag._last_rate_calc_time = time.monotonic()
    diag.data["imu_count"] = 5000

    diag.update_rates()

    assert diag.data["imu_rate"] == 0
    assert diag._last_imu_count == 0


def test_rate_window_uses_only_new_samples():
    diag = DiagnosticsManager()
    diag.data["imu_count"] = 1000
    diag._last_rate_calc_time = time.monotonic() - 1.0
    diag.update_rates()

    diag.data["imu_count"] = 1500
    diag._last_rate_calc_time = time.monotonic() - 1.0
    diag.update_rates()

    # 500 new samples in about one second, not 1500.
    assert diag.data["imu_rate"] == pytest.approx(500, rel=0.2)


def test_reset_zeroes_counters_and_histories():
    diag = DiagnosticsManager()
    diag.increment("imu_count", 7)
    diag.increment("sensors_dropped", 2)
    diag.data["elapsed_time"] = 12.5
    diag.data["errors"].append("boom")
    diag.data["sensor_queue_size_history"].append({"timestamp": 1, "size": 3})
    diag.data["start_timestamp"] = 99
    diag._last_imu_count = 5

    diag.reset()

    assert diag.data["imu_count"] == 0
    assert diag.data["sensors_dropped"] == 0
    assert diag.data["elapsed_time"] == 0.0
    assert list(diag.data["errors"]) == []
    assert list(diag.data["sensor_queue_size_history"]) == []
    assert diag.data["start_timestamp"] is None
    assert diag._last_imu_count == 0


def test_get_snapshot_without_record_does_not_touch_histories():
    diag = DiagnosticsManager()
    diag.increment("imu_count", 4)

    snap = diag.get_snapshot(
        sensor_q_size=1,
        frame_q_size=2,
        thread_status={"imu": {"is_alive": True}},
        start_time=None,
        record=False,
    )

    assert snap["imu_count"] == 4
    assert list(diag.data["sensor_queue_size_history"]) == []
    assert diag.data["thread_status"] == {}


def test_get_snapshot_returns_a_copy():
    diag = DiagnosticsManager()
    diag.data["errors"].append("first")

    snap = diag.get_snapshot(0, 0, {}, None, record=False)
    snap["errors"].append("second")

    assert list(diag.data["errors"]) == ["first"]


def test_get_snapshot_with_record_adds_one_history_sample():
    diag = DiagnosticsManager()
    start = time.time() - 5.0

    snap = diag.get_snapshot(
        sensor_q_size=3,
        frame_q_size=1,
        thread_status={"imu": {"is_alive": True}},
        start_time=start,
        record=True,
    )

    assert len(diag.data["sensor_queue_size_history"]) == 1
    assert diag.data["sensor_queue_size_history"][-1]["size"] == 3
    assert len(diag.data["frame_queue_size_history"]) == 1
    assert len(diag.data["frame_write_fps_history"]) == 1
    assert len(diag.data["overall_enqueue_fps_history"]) == 1
    assert diag.data["thread_status"] == {"imu": {"is_alive": True}}
    assert snap["elapsed_time"] == pytest.approx(5.0, abs=2.0)


def test_record_board_temperature_keeps_full_run_stats():
    diag = DiagnosticsManager()

    diag.record_board_temperature(1, 40.0)
    diag.record_board_temperature(2, 50.0)
    diag.record_board_temperature(3, None)

    assert len(diag.data["board_temperature_history"]) == 2
    assert diag._temp_first == 40.0
    assert diag._temp_count == 2
    assert diag._temp_sum == 90.0


def test_build_record_summary_counts():
    diag = DiagnosticsManager()
    diag.data["frame_m_count"] = 10
    diag.data["frame_t_count"] = 5
    diag.data["imu_count"] = 1000
    diag.data["sensors_dropped"] = 3
    diag.record_board_temperature(1, 40.0)
    diag.record_board_temperature(2, 50.0)

    summary = diag.build_record_summary(end_timestamp=10.0, elapsed_time=10.0)

    assert summary["record"]["duration_seconds"] == 10.0
    assert summary["frames"]["total_enqueued"] == 15
    assert summary["sensors"]["imu_count"] == 1000
    assert summary["data_quality"]["sensors_dropped"] == 3
    assert summary["temperature"]["start"] == 40.0
    assert summary["temperature"]["end"] == 50.0
    assert summary["temperature"]["avg"] == pytest.approx(45.0)


def test_set_start_board_temperature_accepts_a_tuple():
    diag = DiagnosticsManager()

    diag.set_start_board_temperature((1, 42.5, 7.0))

    assert diag.data["start_board_temperature_c"] == 42.5


def test_set_start_board_temperature_ignores_bad_input():
    diag = DiagnosticsManager()

    diag.set_start_board_temperature(None)
    diag.set_start_board_temperature(5)

    assert diag.data["start_board_temperature_c"] is None
