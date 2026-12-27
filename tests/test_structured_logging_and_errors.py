"""Tests for summary error tables and structured JSON logging."""

import io
import json
import logging
import queue
import threading

from edgesyncdaq.core.data_collector import DataCollector
from edgesyncdaq.core.data_writer import DataWriter
from edgesyncdaq.core.diagnostics import DiagnosticsManager
from edgesyncdaq.utils.structured_log import (
    JsonLogFormatter,
    log_event,
    set_log_session_id,
)


def test_error_table_lists_nonzero_loss_sources():
    diag = DiagnosticsManager()
    assert diag.build_record_summary(10.0, 10.0)["error_table"] == []

    diag.data.update({
        "frame_m_write_failures": 2,
        "frame_t_write_failures": 1,
        "frames_drain_dropped": 1,
        "csv_write_failures": 1,
        "csv_rows_dropped": 4,
        "frames_queue_dropped": 3,
        "sensor_queue_dropped": 5,
        "imu_overflow_samples": 6,
    })
    table = diag.build_record_summary(10.0, 10.0)["error_table"]
    rows = {(row["category"], row["source"]): row["count"] for row in table}

    assert rows[("dropped_frames", "basler_frames")] == 2
    assert rows[("dropped_frames", "thermal_frames")] == 1
    assert rows[("dropped_frames", "frame_queue_drain")] == 1
    assert rows[("failed_csv_write", "csv")] == 4
    assert rows[("queue_overflow", "frame_queue")] == 3
    assert rows[("queue_overflow", "sensor_queue")] == 5
    assert rows[("queue_overflow", "imu_fifo")] == 6
    assert all(row["count"] > 0 and row["detail"] for row in table)


def test_sync_csv_write_failure_updates_error_counters(tmp_path):
    diag = {"errors": []}
    writer = DataWriter(
        data_dir=str(tmp_path),
        sensor_q=None,
        frame_q=None,
        diagnostics=diag,
        sensor_write_buffer_size=10,
    )
    writer.open_sync_files()

    class FailingHandle:
        def write(self, _text):
            raise OSError("disk full")

        def flush(self):
            pass

        def close(self):
            pass

    original = writer.sync_files["imu"]
    writer.sync_files["imu"] = FailingHandle()
    try:
        assert writer.save_sensor_synchronously(
            "imu", (10, 1, 2, 3, 4, 5, 6, 0.25)
        ) is False
    finally:
        writer.sync_files["imu"] = original
        writer.close_sync_files()

    assert diag["sensors_dropped"] == 1
    assert diag["csv_write_failures"] == 1
    assert diag["csv_rows_dropped"] == 1


def test_sensor_queue_overflow_counter_records_dropped_samples():
    collector = object.__new__(DataCollector)
    collector.sensor_q = queue.Queue(maxsize=1)
    collector.diag = DiagnosticsManager()
    collector.writer = None
    collector.dry_run = False
    collector.sensor_q.put_nowait(("imu", [0]))

    batch = [(1, 0, 0, 1, 0, 0, 0, 0.0)] * 4
    collector._save_sensor_procedure("imu_batch", batch)

    assert collector.diag.data["sensors_dropped"] == 4
    assert collector.diag.data["sensor_queue_dropped"] == 4


def test_json_formatter_includes_session_thread_and_event_type():
    previous = set_log_session_id("session-123")
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    logger = logging.getLogger("edgesyncdaq.test.structured")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)
    try:
        log_event(
            logger, logging.WARNING, "queue_overflow", "queue full",
            source="sensor_queue", count=2,
        )
    finally:
        logger.handlers = []
        set_log_session_id(previous)

    payload = json.loads(stream.getvalue().strip())
    assert payload["session_id"] == "session-123"
    assert payload["thread"] == threading.current_thread().name
    assert payload["event_type"] == "queue_overflow"
    assert payload["level"] == "WARNING"
    assert payload["message"] == "queue full"
    assert payload["fields"] == {"source": "sensor_queue", "count": 2}
