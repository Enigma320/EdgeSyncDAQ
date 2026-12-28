"""Regression tests for the bug-audit fixes.

These tests use no hardware. They cover exact offset precision, re-anchoring
under jitter, IMU overflow accounting, AK8963 data-ready gating, deferred
camera.csv logging, and command archiving.
"""

import json
import queue
import threading

import numpy as np
import pytest

from edgesyncdaq.core.data_writer import DataWriter
from edgesyncdaq.core.hardware.sensor_handler import SensorHandler
from edgesyncdaq.core.post_processor import PostProcessor
from edgesyncdaq.core.state_manager import StateManager
from edgesyncdaq.utils import file_lock as file_lock_module
from edgesyncdaq.utils.common import MovingAverageWithOutlierRejection


def test_lower_envelope_mean_ns_is_exact_at_epoch_scale():
    avg = MovingAverageWithOutlierRejection(
        size=20, use_lower_envelope=True, min_skew_span_s=0.05
    )
    # Non-round epoch nanoseconds: float64 cannot represent the low bits.
    base = 1_700_000_000_123_456_789
    for i in range(10):
        avg.update(base + i * 100, t_cam=base + i * 10_000_000)

    value = avg.mean_ns(t_cam=base + 90_000_000)

    assert isinstance(value, int)
    assert abs(value - (base + 900)) <= 1


def test_lower_envelope_accepts_negative_clock_step():
    # Negative residuals within max_negative_residual_ns are accepted, so a
    # first-frame delay spike cannot poison the envelope.
    avg = MovingAverageWithOutlierRejection(
        size=20,
        use_lower_envelope=True,
        min_skew_span_s=0.05,
        max_consecutive_rejections=10,
    )
    base = 1_700_000_000_123_456_789
    for i in range(10):
        avg.update(base + i * 100, t_cam=base + i * 10_000_000)

    # A downward step inside the negative limit is accepted at once.
    assert avg.update(
        base + 900 - 5_000_000,
        t_cam=base + 100_000_000,
    ) is True
    assert avg.reanchor_count == 0


def test_lower_envelope_reanchors_on_large_downward_clock_step():
    # A downward step below -max_negative_residual_ns is rejected and
    # re-anchors after the rejection cluster completes.
    avg = MovingAverageWithOutlierRejection(
        size=20,
        use_lower_envelope=True,
        min_skew_span_s=0.05,
        max_consecutive_rejections=10,
        max_negative_residual_ns=1_000_000,
    )
    base = 1_700_000_000_123_456_789
    for i in range(10):
        avg.update(base + i * 100, t_cam=base + i * 10_000_000)

    for i in range(9):
        assert avg.update(
            base + 900 - 5_000_000 + i * 100,
            t_cam=base + (100 + i * 10) * 1_000_000,
        ) is False
    assert avg.reanchor_count == 0
    assert avg.update(
        base + 900 - 5_000_000 + 900,
        t_cam=base + 190_000_000,
    ) is True
    assert avg.reanchor_count == 1


def test_lower_envelope_unstable_jitter_does_not_reanchor():
    avg = MovingAverageWithOutlierRejection(
        size=20,
        use_lower_envelope=True,
        min_skew_span_s=0.05,
        max_consecutive_rejections=10,
    )
    base = 1_700_000_000_123_456_789
    for i in range(10):
        avg.update(base + i * 100, t_cam=base + i * 10_000_000)

    # Wide, alternating positive jitter has a large internal MAD, so it
    # must not look like a new stable clock level.
    for i in range(10):
        jitter = 1_000_000 if i % 2 == 0 else 20_000_000
        assert avg.update(
            base + 900 + (i + 1) * 100 + jitter,
            t_cam=base + (100 + i * 10) * 1_000_000,
        ) is False
    assert avg.reanchor_count == 0


def test_post_processor_bias_only_for_comparable_semantics(tmp_path):
    def run(basler_sem, lwir_sem):
        pp = PostProcessor(data_dir=str(tmp_path))
        pp.process_delta = lambda: None
        pp.delivery = {
            0: {"mean_ns": 100.0},
            1: {"mean_ns": 250.0},
        }
        summary = {
            "delta": {"avg": {}, "std": {}},
            "timestamping": {
                "camera_sync": {
                    "basler": {"delivery_semantics": basler_sem},
                    "lwir": {"delivery_semantics": lwir_sem},
                }
            },
        }
        pp.write_record_summary(summary)
        return summary["timestamping"]["delivery"]

    incompatible = run(
        "residual_around_filtered_offset",
        "kernel_capture_to_userspace_latency",
    )
    assert incompatible["inter_camera_latency_bias_ns"] is None
    assert incompatible["inter_camera_latency_bias_comparable"] is False

    compatible = run(
        "kernel_capture_to_userspace_latency",
        "kernel_capture_to_userspace_latency",
    )
    assert compatible["inter_camera_latency_bias_ns"] == 150.0
    assert compatible["inter_camera_latency_bias_comparable"] is True


def test_record_summary_pairs_imu_skew_with_board_temperature(tmp_path):
    pp = PostProcessor(data_dir=str(tmp_path))
    pp.process_delta = lambda: None
    summary = {
        "temperature": {"start": 40.0, "end": 45.0, "avg": 42.5},
        "monitoring": {
            "board_temperature_history": [
                {"timestamp": 100.0, "temp": 40.0},
                {"timestamp": 102.0, "temp": 44.0},
            ]
        },
        "timestamping": {
            "imu": {
                "skew_ppm": 500.0,
                "skew_ppm_history": [
                    {"ts_ns": 100_000_000_000, "skew_ppm": 480.0},
                    {"ts_ns": 102_000_000_000, "skew_ppm": 510.0},
                ],
            }
        },
        "delta": {"avg": {}, "std": {}},
    }

    pp.write_record_summary(summary)

    saved = json.loads(
        (tmp_path / "record_summary.json").read_text(encoding="utf-8")
    )
    imu = saved["timestamping"]["imu"]
    assert imu["skew_ppm"] == 500.0
    assert imu["board_temperature_c"] == {
        "start": 40.0, "end": 45.0, "avg": 42.5,
    }
    paired = imu["skew_ppm_vs_board_temperature"]
    assert paired[0]["temp_c"] == 40.0
    assert paired[0]["skew_ppm"] == 480.0
    assert paired[1]["temp_c"] == 44.0


def test_atomic_write_fsync_is_optional(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        file_lock_module.os,
        "fsync",
        lambda fd: calls.append(fd),
    )
    target = tmp_path / "state.json"
    file_lock_module.atomic_write(str(target), "{}", fsync=False)
    assert calls == []
    file_lock_module.atomic_write(str(target), "{}")
    assert len(calls) == 1


def test_reanchor_survives_jitter_on_the_new_level():
    avg = MovingAverageWithOutlierRejection(
        size=50, max_consecutive_rejections=10
    )
    for i in range(100):
        avg.update(1_000_000_000 + (i % 3))

    new_level = 1_000_000_000 + 5_000_000
    results = [
        avg.update(new_level + (i % 2) * 3_000_000) for i in range(10)
    ]

    assert results[:9] == [False] * 9
    assert results[9] is True
    assert avg.reanchor_count == 1


class FakeFifoSpi:
    def __init__(self, samples_available=0):
        self.samples_available = samples_available

    def xfer2(self, out):
        reg = out[0] & 0x7F
        n = len(out) - 1
        if reg == 0x72:  # FIFO_COUNT_H
            count = self.samples_available * 12
            return [0, (count >> 8) & 0xFF, count & 0xFF]
        if reg == 0x3A:  # INT_STATUS
            return [0, 0]
        return [0] * (n + 1)


def make_bare_sensor(spi):
    sens = object.__new__(SensorHandler)
    sens.use_fifo = True
    sens._lock = threading.Lock()
    sens._mag_lock = threading.Lock()
    sens.bytes_per_sample = 12
    sens.fifo_max_samples = 40
    sens.accel_scale = 2048.0
    sens.gyro_scale = 16.4
    sens.dt_nominal = 0.001
    sens._dt_est = 0.001
    sens._last_sample_ts = None
    sens._last_burst_ts = None
    sens._fifo_grid_last_ns = None
    sens._fifo_phase_ns = 0
    from collections import deque
    sens._fifo_phase_obs = deque(maxlen=sens.PHASE_WINDOW)
    sens.fifo_overflow_count = 0
    sens.last_overflow_samples = 0
    sens.mag_scale = (1.0, 1.0, 1.0)
    sens.spi = spi
    return sens


def test_fifo_overflow_reports_exact_lost_samples():
    sens = make_bare_sensor(FakeFifoSpi(samples_available=43))

    samples = sens.read_fifo()

    assert samples == []
    assert sens.fifo_overflow_count == 1
    # 43 * 12 = 516 bytes, capped to the 512-byte FIFO: 42 samples lost.
    assert sens.last_overflow_samples == 42


class FakeMagSpi:
    def __init__(self, st1):
        self.st1 = st1

    def xfer2(self, out):
        reg = out[0] & 0x7F
        n = len(out) - 1
        if reg == 0x49:  # EXT_SENS_DATA_00
            data = [self.st1, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00]
            return [0] + data[:n]
        return [0] * (n + 1)


def test_magnetometer_requires_data_ready_and_returns_ns_timestamp():
    no_data = make_bare_sensor(FakeMagSpi(st1=0))
    assert no_data.read_mag() is None
    assert no_data.mag_no_data_count == 1

    ready = make_bare_sensor(FakeMagSpi(st1=0x01))
    sample = ready.read_mag()
    assert sample is not None
    ts_ns, mx, my, mz, latency = sample
    assert isinstance(ts_ns, int)
    assert mx == pytest.approx(0.15)
    assert my == pytest.approx(0.30)
    assert mz == pytest.approx(0.45)
    assert latency >= 0.0


def test_frame_saver_logs_camera_row_only_after_frame_write(tmp_path):
    frame_q = queue.Queue()
    sensor_q = queue.Queue()
    writer = DataWriter(
        data_dir=str(tmp_path),
        sensor_q=sensor_q,
        frame_q=frame_q,
        diagnostics={"errors": []},
        sensor_write_buffer_size=10,
    )
    (tmp_path / "frame_m").mkdir(parents=True, exist_ok=True)
    stop_event = threading.Event()
    worker = threading.Thread(
        target=writer.frame_saver_loop, args=(stop_event,), daemon=True
    )
    worker.start()

    payload = (0, 100, 5, False, 2)
    frame_q.put(("frame_m", np.zeros((4, 4), dtype=np.uint8), 100, payload))
    frame_q.put(None)
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert (tmp_path / "frame_m" / "100.jpg").exists()
    item = sensor_q.get(timeout=1.0)
    assert item == ("camera", payload)

    sensor_q.put(item)
    sensor_q.put(None)
    writer.sensor_saver_loop(stop_event)
    line = (tmp_path / "camera.csv").read_text(encoding="utf-8").splitlines()[1]
    assert line == "0,100,5,0,2"


def test_processed_commands_are_archived_not_lost(tmp_path):
    manager = StateManager(state_dir=tmp_path)

    command = manager.save_command("stop")
    commands = manager.get_pending_commands()

    assert len(commands) == 1
    assert commands[0]["id"] == command["id"]
    assert list((manager.commands_dir).glob("cmd_*.json")) == []
    archived = list((manager.commands_dir / "processed").glob("cmd_*.json"))
    assert len(archived) == 1
