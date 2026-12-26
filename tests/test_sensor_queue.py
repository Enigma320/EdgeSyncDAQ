"""Unit tests for the sensor queue path of DataCollector.

These tests build a DataCollector object without its constructor. The queue
logic does not open cameras, SPI or GPS, so no hardware is needed.
"""

import queue
import time
from unittest import mock

import pytest

from EdgeSyncDAQ.core.data_collector import DataCollector
from EdgeSyncDAQ.core.diagnostics import DiagnosticsManager


def make_collector(queue_maxsize=1, use_queue=True):
    collector = object.__new__(DataCollector)
    collector.sensor_q = (
        queue.Queue(maxsize=queue_maxsize) if use_queue else None
    )
    collector.diag = DiagnosticsManager()
    collector.writer = mock.Mock()
    return collector


def test_sample_goes_into_the_queue():
    collector = make_collector(queue_maxsize=4)

    collector._save_sensor_procedure("imu", [1, 2, 3])

    assert collector.sensor_q.qsize() == 1
    assert collector.sensor_q.get_nowait() == ("imu", [1, 2, 3])
    assert collector.diag.data["imu_count"] == 1


def test_full_queue_drops_the_sample_and_sets_the_counter():
    collector = make_collector(queue_maxsize=1)
    collector.sensor_q.put_nowait(("imu", [0]))

    collector._save_sensor_procedure("imu", [1])

    assert collector.sensor_q.qsize() == 1
    assert collector.diag.data["sensors_dropped"] == 1
    assert collector.diag.data["imu_count"] == 0


def test_full_queue_does_not_block_the_reader_thread():
    collector = make_collector(queue_maxsize=1)
    collector.sensor_q.put_nowait(("imu", [0]))

    start = time.perf_counter()
    for i in range(50):
        collector._save_sensor_procedure("imu", [i])
    elapsed = time.perf_counter() - start

    # The old code waited 0.1 s per put, so 50 puts took at least 5 s.
    assert elapsed < 0.5
    assert collector.diag.data["sensors_dropped"] == 50


def test_count_false_skips_the_counter():
    collector = make_collector(queue_maxsize=4)

    collector._save_sensor_procedure("imu", [1], count=False)

    assert collector.sensor_q.qsize() == 1
    assert collector.diag.data["imu_count"] == 0


def test_no_queue_writes_synchronously():
    collector = make_collector(use_queue=False)

    collector._save_sensor_procedure("mag", [1, 2, 3])

    collector.writer.save_sensor_synchronously.assert_called_once_with(
        "mag", [1, 2, 3]
    )
    assert collector.diag.data["mag_count"] == 1
