"""Unit tests for the IMU FIFO and LWIR timestamp fixes.

No hardware is used. SPI and camera handlers are small stand-ins.
"""

import threading
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from edgesyncdaq.core.data_collector import DataCollector
from edgesyncdaq.core.diagnostics import DiagnosticsManager
from edgesyncdaq.core.hardware import sensor_handler
from edgesyncdaq.core.hardware.lwir_handler_v4l2 import LwirCameraHandler
from edgesyncdaq.core.hardware.sensor_handler import SensorHandler
from edgesyncdaq.utils.common import (
    MovingAverageWithOutlierRejection,
    TimeKeeper,
)

# ----------------------------------------------------------------- IMU FIFO


class FakeSpi:
    """SPI stand-in that returns a chosen number of FIFO samples."""

    def __init__(self):
        self.samples_available = 0

    def set_samples(self, n):
        self.samples_available = n

    def xfer2(self, out):
        reg = out[0] & 0x7F
        n = len(out) - 1
        if reg == sensor_handler.REG_FIFO_COUNT_H:
            count = self.samples_available * 12
            return [0, (count >> 8) & 0xFF, count & 0xFF]
        if reg == sensor_handler.REG_INT_STATUS:
            return [0, 0]
        if reg == sensor_handler.REG_FIFO_R_W:
            return [0] + [0] * n
        return [0] * (n + 1)


def make_fifo_sensor(dt_nominal):
    sens = object.__new__(SensorHandler)
    sens.use_fifo = True
    sens._lock = threading.Lock()
    sens.bytes_per_sample = 12
    sens.fifo_max_samples = 40
    sens.accel_scale = 2048.0
    sens.gyro_scale = 16.4
    sens.dt_nominal = dt_nominal
    sens._dt_est = dt_nominal
    sens.actual_imu_rate = 1.0 / dt_nominal
    sens._last_sample_ts = None
    sens._last_burst_ts = None
    sens._fifo_grid_last_ns = None
    sens._fifo_phase_ns = 0
    from collections import deque
    sens._fifo_phase_obs = deque(maxlen=sens.PHASE_WINDOW)
    sens.spi = FakeSpi()
    return sens


def test_fifo_bursts_follow_a_faster_imu_clock_without_forward_ratchet():
    dt_nominal = 0.003
    real_dt = dt_nominal * 0.96  # IMU clock runs 4% faster than the Pi clock
    sens = make_fifo_sensor(dt_nominal)
    fake_now_ns = [1_000 * 1_000_000_000]
    newest = []
    last_samples = []

    with mock.patch.object(
        sensor_handler.TimeKeeper,
        "get_time_ns",
        side_effect=lambda: fake_now_ns[0],
    ):
        for _ in range(400):
            fake_now_ns[0] += int(round(10 * real_dt * 1e9))
            sens.spi.set_samples(10)
            samples = sens.read_fifo()
            assert len(samples) == 10
            assert all(isinstance(s[0], int) for s in samples)
            # No sample may be stamped after the read time.
            assert all(s[7] >= 0 for s in samples)
            assert samples[-1][0] <= fake_now_ns[0]
            newest.append(samples[-1][0])
            last_samples = samples

    # The tracked period follows the real IMU clock.
    assert sens._dt_est == pytest.approx(real_dt, rel=0.01)
    spacing_ns = last_samples[1][0] - last_samples[0][0]
    assert spacing_ns == pytest.approx(real_dt * 1e9, rel=0.01)
    # The newest sample stays anchored near the arrival time; it does not
    # drift ahead of the Pi clock.
    age_ns = fake_now_ns[0] - newest[-1]
    assert 0 <= age_ns <= 2.0 * dt_nominal * 1e9


def test_imu_clock_skew_lower_envelope_rejects_spi_spikes():
    dt_nominal = 0.001
    expected_skew_ppm = 800.0
    real_dt = dt_nominal * (1.0 + expected_skew_ppm * 1e-6)
    sens = make_fifo_sensor(dt_nominal)
    start_ns = 1_000 * 1_000_000_000
    fake_now_ns = [start_ns]

    with mock.patch.object(
        sensor_handler.TimeKeeper,
        "get_time_ns",
        side_effect=lambda: fake_now_ns[0],
    ):
        for i in range(400):
            # Transient 20 ms SPI preemption spike on every sixth burst.
            spike_ns = 20_000_000 if i % 6 == 5 else 0
            fake_now_ns[0] = (
                start_ns + int(round((i + 1) * 10 * real_dt * 1e9))
                + spike_ns
            )
            sens.spi.set_samples(10)
            samples = sens.read_fifo()
            assert len(samples) == 10

    metadata = sens.get_imu_clock_metadata()
    assert metadata["locked"] is True
    assert metadata["estimated_period_ns"] == pytest.approx(
        real_dt * 1e9, abs=200.0
    )
    assert metadata["skew_ppm"] == pytest.approx(expected_skew_ppm, abs=20.0)
    assert metadata["skew_ppm_history"]


def test_grey16_frame_uses_the_16_bit_path():
    handler = object.__new__(LwirCameraHandler)
    handler._width = 2
    handler._height = 2
    handler._pixelformat = "GREY16"
    handler._format = SimpleNamespace(bytesperline=4)
    data = np.array(
        [[0x34, 0x12, 0x78, 0x56], [0xBC, 0x9A, 0xF0, 0xDE]],
        dtype=np.uint8,
    ).tobytes()

    image = handler._frame_to_numpy(SimpleNamespace(data=data))

    assert image.shape == (2, 2)
    assert image.dtype == np.uint16
    assert image[0].tolist() == [0x1234, 0x5678]
    assert image[1].tolist() == [0x9ABC, 0xDEF0]


def test_fifo_overlap_keeps_timestamps_inside_read_window():
    sens = make_fifo_sensor(0.003)
    now_ns = 10_000_000_000
    previous_ts = now_ns - 2_000_000
    sens._last_sample_ts = previous_ts
    sens._last_burst_ts = now_ns - 10_000_000
    sens._fifo_grid_last_ns = previous_ts
    sens.spi = FakeSpi()
    sens.spi.set_samples(5)

    with mock.patch.object(
        sensor_handler.TimeKeeper,
        "get_time_ns",
        side_effect=lambda: now_ns,
    ):
        samples = sens.read_fifo()

    timestamps = [sample[0] for sample in samples]
    assert all(ts > previous_ts for ts in timestamps)
    assert all(ts <= now_ns for ts in timestamps)
    assert timestamps == sorted(timestamps)


def test_first_burst_spacing_uses_actual_divider_rate():
    actual_rate = 1000.0 / 3  # requested 300 Hz -> smplrt_div 2
    sens = make_fifo_sensor(1.0 / actual_rate)
    sens.spi.set_samples(5)

    with mock.patch.object(
        sensor_handler.TimeKeeper,
        "get_time_ns",
        side_effect=lambda: 10_000_000_000,
    ):
        samples = sens.read_fifo()

    assert all(isinstance(s[0], int) for s in samples)
    spacing = samples[1][0] - samples[0][0]
    assert spacing == pytest.approx(3_000_000, rel=1e-9)


def test_fifo_phase_lock_keeps_spacing_smooth_with_read_jitter():
    dt_nominal = 0.003
    sens = make_fifo_sensor(dt_nominal)
    dt_ns = 3_000_000
    base_delay_ns = 500_000
    true_ts = 100 * 10**9
    now_ns = true_ts + base_delay_ns
    stamps = []

    def fake_now():
        return now_ns

    with mock.patch.object(
        sensor_handler.TimeKeeper, "get_time_ns", side_effect=fake_now
    ):
        for i in range(120):
            jitter = 5_000_000 if i % 2 else 0
            now_ns = true_ts + base_delay_ns + jitter
            sens.spi.set_samples(1)
            samples = sens.read_fifo()
            assert samples[-1][0] <= now_ns
            assert samples[0][7] >= 0
            stamps.append(samples[0][0])
            true_ts += dt_ns

    # Lower-envelope phase lock rejects the upward read jitter: the
    # inter-burst spacing stays near the IMU period.
    diffs = [stamps[i + 1] - stamps[i] for i in range(30, 119)]
    assert max(diffs) - min(diffs) <= 0.01 * dt_ns


class WriteOnlySpi:
    def xfer2(self, out):
        return [0] * len(out)


def test_init_mpu_uses_the_real_divider_rate():
    sens = object.__new__(SensorHandler)
    sens.imu_rate = 300
    sens.use_fifo = True
    sens.spi = WriteOnlySpi()

    with mock.patch.object(sensor_handler.time, "sleep"):
        sens._init_mpu()

    assert sens.smplrt_div == 2
    assert sens.actual_imu_rate == pytest.approx(1000.0 / 3, rel=1e-6)
    assert sens._dt_est == pytest.approx(0.003, rel=1e-6)


# -------------------------------------------------------------------- LWIR


class FakeLwirCam:
    def __init__(self, timestamps, stop_event, **attrs):
        self._timestamps = list(timestamps)
        self._stop_event = stop_event
        self.last_timestamp_ns = None
        self.offset_avg = MovingAverageWithOutlierRejection(size=10)
        self.closed = False
        for key, value in attrs.items():
            setattr(self, key, value)

    def read(self):
        if not self._timestamps:
            self._stop_event.set()
            return False, None
        self.last_timestamp_ns = self._timestamps.pop(0)
        return True, "frame"

    def close(self):
        self.closed = True


def make_lwir_collector(cam, stop_event):
    collector = object.__new__(DataCollector)
    collector.cam2 = cam
    collector.cam2_fps_limit = None
    collector.use_cam2_moving_average = True
    collector.stop_event = stop_event
    collector.diag = DiagnosticsManager()
    collector.lwir_backend = "v4l2"
    calls = []
    collector._save_sensor_procedure = (
        lambda name, data, count=True: calls.append((name, data))
    )
    def _save_frame(typ, img, ts, camera_row=None):
        calls.append((typ, img, ts))
        if camera_row is not None:
            calls.append(("camera", camera_row))
        return True

    collector._save_frame_procedure = _save_frame
    return collector, calls


def test_v4l2_lwir_loop_keeps_capture_time_and_logs_delivery_latency():
    stop_event = threading.Event()
    cam_ns = 5_000_000_000
    delivery = 20_000_000
    cam = FakeLwirCam(
        [cam_ns],
        stop_event,
        timestamps_pre_synced=True,
        arrival_time_stamping=False,
        timestamp_domain="v4l2_epoch",
        timestamp_source="v4l2_capture_timestamp",
    )
    collector, calls = make_lwir_collector(cam, stop_event)

    with mock.patch.object(
        TimeKeeper,
        "get_time_ns",
        side_effect=lambda: cam_ns + delivery,
    ):
        collector.lwir_loop()

    camera = [c for c in calls if c[0] == "camera"][0][1]
    frame = [c for c in calls if c[0] == "frame_t"][0]
    assert camera[1] == cam_ns
    assert frame[2] == cam_ns
    assert not any(c[0] == "latency" for c in calls)
    # LWIR delivery latency is already in camera.csv (delta and delivery).
    assert camera[2] == delivery
    assert camera[4] == delivery
    # The loop no longer closes the camera; close_hardware owns teardown.
    assert not cam.closed


def test_opencv_monotonic_lwir_loop_marks_arrival_time_as_outlier():
    stop_event = threading.Event()
    cam = FakeLwirCam(
        [1_000_000],
        stop_event,
        timestamps_pre_synced=False,
        arrival_time_stamping=True,
        timestamp_domain="monotonic",
        timestamp_source="arrival_time",
    )
    collector, calls = make_lwir_collector(cam, stop_event)
    arrival = 7_000_000_000

    with mock.patch.object(
        TimeKeeper, "get_time_ns", side_effect=lambda: arrival
    ):
        collector.lwir_loop()

    camera = [c for c in calls if c[0] == "camera"][0][1]
    frame = [c for c in calls if c[0] == "frame_t"][0]
    assert camera[1] == arrival
    assert camera[3] is True
    assert frame[2] == arrival
    assert not any(c[0] == "latency" for c in calls)


def test_opencv_pos_msec_lwir_loop_still_adds_the_offset():
    stop_event = threading.Event()
    cam_ns = 2_000_000_000
    sys_ns = 2_000_500_000
    cam = FakeLwirCam(
        [cam_ns],
        stop_event,
        timestamps_pre_synced=False,
        arrival_time_stamping=False,
        timestamp_domain="pos_msec",
        timestamp_source="camera_stream_clock",
    )
    collector, calls = make_lwir_collector(cam, stop_event)

    with mock.patch.object(
        TimeKeeper, "get_time_ns", side_effect=lambda: sys_ns
    ):
        collector.lwir_loop()

    camera = [c for c in calls if c[0] == "camera"][0][1]
    assert camera[1] == sys_ns
    assert camera[3] is False


def test_close_hardware_closes_lwir_camera():
    collector = object.__new__(DataCollector)
    collector.cam = None
    collector.sens = None
    collector.gps = None
    collector.board = None
    collector._alive_threads = set()
    cam = FakeLwirCam([], threading.Event())
    collector.cam2 = cam

    collector.close_hardware()

    assert cam.closed
