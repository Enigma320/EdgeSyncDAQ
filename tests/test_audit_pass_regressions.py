"""Regression tests for audit passes: config, storage, and fault checks."""

import gc
import importlib.util
import io
import json
import queue
import threading
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from edgesyncdaq.core.config import CollectorConfig
from edgesyncdaq.core.data_writer import DataWriter
from edgesyncdaq.core.frame_storage import ShmFramePipeline, _SequentialStore
from edgesyncdaq.core.gc_controller import GCController
from edgesyncdaq.core.hardware import ubx_protocol as ubx
from edgesyncdaq.core.hil_simulator import HILSimulator
from edgesyncdaq.core.preflight import _preflight_config
from edgesyncdaq.core.state_manager import StateManager
from edgesyncdaq.dataset import SensorTable
from edgesyncdaq.utils.common import (
    MovingAverage,
    MovingAverageWithOutlierRejection,
    read_last_line_from,
)
from edgesyncdaq.utils.connectivity_check import _resolve_config_dict


def test_preflight_preserves_device_routing_settings():
    adapted = _preflight_config(
        {
            "enable_gps": True,
            "gps_port": "/dev/ttyUSB0",
            "gps_baudrate": 115200,
            "lwir_device": "/dev/video2",
            "lwir_backend": "v4l2",
        }
    )
    assert adapted["gps_port"] == "/dev/ttyUSB0"
    assert adapted["gps_baudrate"] == 115200
    assert adapted["lwir_device"] == "/dev/video2"
    assert adapted["lwir_backend"] == "v4l2"


def test_connectivity_dict_override_keeps_collector_defaults():
    base = _resolve_config_dict(None)
    overridden = _resolve_config_dict({"gps_timeout_s": 1.5})
    assert overridden["lwir_backend"] == base["lwir_backend"]
    assert overridden["gps_baudrate"] == base["gps_baudrate"]
    assert overridden["gps_timeout_s"] == 1.5


def test_hil_uses_active_gps_rate_setting(tmp_path):
    config = CollectorConfig(duration=1.0, gps_rate_hz=5, hil_seed=7)
    simulator = HILSimulator(tmp_path / "session", config)
    assert simulator.config.gps_rate_hz == 5.0


def test_hil_dict_falls_back_to_target_gps_rate(tmp_path):
    simulator = HILSimulator(
        tmp_path / "session",
        {"duration": 1.0, "target_gps_rate": 5, "usb_stall_prob": 0.0},
    )
    assert simulator.config.gps_rate_hz == 5.0


def test_hil_dict_prefers_explicit_gps_rate(tmp_path):
    simulator = HILSimulator(
        tmp_path / "session",
        {
            "duration": 1.0,
            "gps_rate_hz": 2,
            "target_gps_rate": 5,
            "usb_stall_prob": 0.0,
        },
    )
    assert simulator.config.gps_rate_hz == 2.0


@pytest.mark.parametrize("block_size", [0, -10, True, 1.5])
def test_read_last_line_rejects_invalid_block_size(block_size):
    with pytest.raises(ValueError, match="block_size"):
        read_last_line_from(io.BytesIO(b"a\nb\n"), block_size=block_size)


def test_moving_average_rejects_non_positive_size():
    with pytest.raises(ValueError, match="size"):
        MovingAverage(0)
    with pytest.raises(ValueError, match="size"):
        MovingAverageWithOutlierRejection(size=0)


def test_frame_store_close_continues_after_error(tmp_path):
    closed = []

    class Handle:
        def __init__(self, fail=False):
            self.fail = fail

        def flush(self):
            if self.fail:
                raise OSError("flush failed")

        def close(self):
            closed.append(self.fail)

    store = _SequentialStore(tmp_path)
    store._handles = {
        "frame_m": Handle(fail=True),
        "frame_t": Handle(fail=False),
    }
    store.close()
    assert sorted(closed) == [False, True]
    assert store._handles == {}


def test_shm_pipeline_close_clears_pending(tmp_path):
    pipeline = ShmFramePipeline(tmp_path)
    pipeline.pending = 3
    pipeline.close()
    assert pipeline.pending == 0
    assert not pipeline.has_pending()


def test_blob_check_flags_missing_container(tmp_path):
    module_path = Path(__file__).resolve().parents[1] / "benchmarks" / "run_fault_tests.py"
    spec = importlib.util.spec_from_file_location("run_fault_tests", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "camera.csv").write_text(
        "cam_id,ts_ns,byte_offset,byte_length\n0,1,0,4\n", encoding="utf-8"
    )
    result = module._blob_readable(tmp_path)
    assert result["bad_bounds"] == 1
    assert result["readable_sample"] == 0


def test_sensor_table_keeps_exact_text_timestamp():
    table = SensorTable(
        "camera", ["cam_id", "ts_ns", "delta"],
        [{"cam_id": "0", "ts_ns": "1700000000000000001", "delta": "5"}],
    )
    assert table._as_int_ns("1700000000000000001") == 1700000000000000001
    row = table.nearest("1700000000000000001")
    assert row is not None and row["ts_ns"] == 1700000000000000001


@pytest.mark.parametrize("name", ["duration", "gps_lock_timeout_s", "cam1_gain"])
def test_config_rejects_non_finite_values(name):
    with pytest.raises(ValueError, match="finite"):
        CollectorConfig(**{name: float("nan")})


def test_gps_flush_clears_partial_ubx_buffer():
    from edgesyncdaq.core.hardware.gps_handler import GPSHandler

    gps = object.__new__(GPSHandler)
    gps._pending_data = {"x": 1}
    gps._rx_buffer = b"\xb5\x62partial"
    gps.serial_conn = None
    gps.flush_buffer()
    assert gps._pending_data is None
    assert gps._rx_buffer == b""


def test_imu_calibration_writes_missing_column_report(tmp_path):
    from edgesyncdaq.core.imu_calibration import calibrate_imu_session

    (tmp_path / "imu.csv").write_text("ts_ns,ax\n1,0.0\n", encoding="utf-8")
    result = calibrate_imu_session(tmp_path)
    assert result is not None and result["ok"] is False
    saved = json.loads((tmp_path / "imu_calibration.json").read_text(encoding="utf-8"))
    assert saved["reason"] == "missing_columns"


def test_state_manager_rejects_wrong_json_type(tmp_path):
    manager = StateManager(tmp_path / "state")
    manager.pid_file.write_text("[1, 2]", encoding="utf-8")
    assert manager.load_pid() is None
    manager.history_file.write_text("{}", encoding="utf-8")
    assert manager.load_history() == []


def test_gc_finish_restores_disabled_state():
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        controller = GCController("freeze_disable", log_events=False)
        controller.start()
        controller.finish()
        assert gc.isenabled() is False
    finally:
        if was_enabled:
            gc.enable()


def test_verify_welch_psd_is_one_sided():
    from edgesyncdaq.verify import welch_psd

    fs = 100.0
    t = np.arange(1000) / fs
    signal = np.sin(2.0 * np.pi * 10.0 * t)
    freqs, psd = welch_psd(signal, fs, nperseg=256)
    df = freqs[1] - freqs[0]
    total_power = float(np.sum(psd) * df)
    assert total_power == pytest.approx(0.5, abs=0.1)


def test_camera_handler_validates_before_hardware_open():
    from edgesyncdaq.core.hardware.camera_handler import CameraHandler

    with pytest.raises(ValueError, match="offset_avg_size"):
        CameraHandler(10, offset_avg_size=0)
    with pytest.raises(ValueError, match="calibration_frames"):
        CameraHandler(10, calibration_frames=0)


def test_camera_timestamp_to_ns_keeps_integer_ticks_exact():
    from edgesyncdaq.core.hardware.camera_handler import CameraHandler

    handler = object.__new__(CameraHandler)
    handler.timestamp_tick_hz = 1e9
    exact = 1_700_000_000_000_000_001
    assert handler.timestamp_to_ns(exact) == exact
    handler.timestamp_tick_hz = 125_000_000.0
    ticks = 212_500_000_000_000_000
    assert handler.timestamp_to_ns(ticks) == 1_700_000_000_000_000_000


def test_verify_session_rejects_non_object_summary(tmp_path):
    module_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "verify_session.py"
    )
    spec = importlib.util.spec_from_file_location(
        "verify_session_non_object", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "record_summary.json").write_text("[1, 2]", encoding="utf-8")
    report = module.verify_session(tmp_path)
    assert report["passed"] is False
    assert any(
        item["name"] == "summary" and item["status"] == "FAIL"
        for item in report["checks"]
    )


def test_hil_summary_uses_duration_seconds(tmp_path):
    from edgesyncdaq.core.hil_simulator import HILSimulationConfig, HILSimulator

    config = HILSimulationConfig(duration=0.2, camera_fps=5.0, imu_rate_hz=50.0,
                                  mag_rate_hz=10.0, bmp_rate_hz=5.0,
                                  gps_rate_hz=1.0, board_rate_hz=1.0)
    HILSimulator(tmp_path / "hil", config).run()
    summary = json.loads((tmp_path / "hil" / "record_summary.json").read_text(encoding="utf-8"))
    assert summary["record"]["duration_seconds"] == pytest.approx(0.2)


def test_collector_config_keys_match_init_signature():
    import inspect

    from edgesyncdaq.core.data_collector import DataCollector

    params = set(inspect.signature(DataCollector.__init__).parameters)
    missing = set(CollectorConfig().to_dict()) - params
    assert missing == set()


# --- Pass 1: correctness, concurrency, and resource safety ---


def test_sensor_fifo_short_spi_response_returns_empty():
    from edgesyncdaq.core.hardware.sensor_handler import SensorHandler

    class ShortFifoSpi:
        def xfer2(self, out):
            reg = out[0] & 0x7F
            if reg == 0x72:  # FIFO_COUNT_H
                return [0, 0, 24]
            if reg == 0x3A:  # INT_STATUS
                return [0, 0]
            if reg == 0x74:  # FIFO_R_W: short response
                return [0, 1, 2, 3]
            return [0] * len(out)

    sens = object.__new__(SensorHandler)
    sens.use_fifo = True
    sens._lock = threading.Lock()
    sens.bytes_per_sample = 12
    sens.fifo_max_samples = 40
    sens.fifo_min_samples = 1
    sens.spi = ShortFifoSpi()
    assert sens.read_fifo() == []


def test_sequential_store_rolls_back_partial_append(tmp_path):
    class FailingHandle:
        def __init__(self):
            self.buf = bytearray(b"good")

        def tell(self):
            return len(self.buf)

        def write(self, data):
            self.buf.extend(data[:2])
            raise OSError("disk full")

        def seek(self, offset):
            return offset

        def truncate(self, size):
            del self.buf[size:]
            return size

        def flush(self):
            pass

    store = _SequentialStore(tmp_path)
    handle = FailingHandle()
    store._handles["frame_m"] = handle
    with pytest.raises(OSError, match="disk full"):
        store.append("frame_m", 1, b"payload", ".jpg")
    assert bytes(handle.buf) == b"good"


def test_pipeline_worker_error_counts_dropped_frame(tmp_path):
    class FakePipeline:
        def __init__(self):
            self.calls = 0

        def get_result(self, timeout=0.05):
            self.calls += 1
            if self.calls == 1:
                return (
                    "frame_m", 0, "frame_m", 100,
                    (0, 100, 0, 0, 0), "RuntimeError: boom", None,
                )
            return None

        def has_pending(self):
            return False

    writer = DataWriter(
        data_dir=str(tmp_path),
        sensor_q=None,
        frame_q=queue.Queue(),
        diagnostics={"errors": []},
        sensor_write_buffer_size=10,
    )
    pipeline = FakePipeline()
    writer.frame_producers_done.set()
    writer._pipeline_saver_loop(threading.Event(), pipeline)
    assert writer.diag["frames_dropped"] == 1
    assert writer.diag["frame_m_write_failures"] == 1


def test_camera_close_keeps_live_worker_reference():
    from edgesyncdaq.core.hardware.camera_handler import CameraHandler

    class FakeWorker:
        def __init__(self):
            self.alive = True
            self.joined = 0

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            self.joined += 1

    class FakeCamera:
        def __init__(self):
            self.closed = False

        def StopGrabbing(self):
            pass

        def Close(self):
            self.closed = True

    handler = object.__new__(CameraHandler)
    handler._exposure_stop = threading.Event()
    handler._exposure_queue = queue.Queue(maxsize=1)
    worker = FakeWorker()
    handler._exposure_worker = worker
    handler.camera = FakeCamera()

    handler.close()
    assert handler._exposure_worker is worker
    assert handler.camera.closed is False

    worker.alive = False
    handler.close()
    assert handler.camera.closed is True


def test_collector_start_failure_closes_writer():
    from edgesyncdaq.core.data_collector import DataCollector

    config = CollectorConfig(
        duration=1.0,
        enable_basler_cam=False,
        enable_thermal_cam=False,
        enable_imu=False,
        enable_mag=False,
        enable_bmp=False,
        enable_gps=False,
        enable_board_temperature=False,
        enable_cpu_monitor=False,
        safe_mode=False,
        pin_threads=False,
    )
    collector = DataCollector(config=config)
    collector.open()
    writer = collector.writer
    collector._prepare_start = lambda: False
    try:
        assert collector.start_async() is False
        assert writer._store_closed is True
        assert collector._opened is False
    finally:
        collector.close_hardware()


def test_state_manager_creates_nested_state_directory(tmp_path):
    manager = StateManager(tmp_path / "a" / "b" / "state")
    assert manager.state_file.is_file()
    assert manager.commands_dir.is_dir()


def test_gps_ubx_fix_resyncs_after_false_sync():
    from edgesyncdaq.core.hardware.gps_handler import GPSHandler

    class FakeSerial:
        is_open = True
        timeout = 0.2

        def __init__(self, data):
            self.data = data
            self.pos = 0

        def read(self, n):
            out = self.data[self.pos:self.pos + n]
            self.pos += len(out)
            return out

    payload = b"\x00" * ubx.UBX_NAV_PVT_LENGTH
    valid = ubx.build_frame(ubx.CLASS_NAV, ubx.NAV_PVT, payload)
    false_header = bytes((ubx.SYNC1, ubx.SYNC2, 0x99, 0x99, 0x00, 0x00))

    gps = object.__new__(GPSHandler)
    gps.timeout = 0.2
    gps.serial_conn = FakeSerial(false_header + valid)
    gps.checksum_errors = 0
    gps.ubx_frame_count = 0
    gps.fixes_parsed = 0
    gps._rx_ts_samples_ns = deque(maxlen=10)
    gps._latency_samples_ns = deque(maxlen=10)
    gps.nmea_latency_offset_s = 0.0

    fix = gps._read_ubx_fix()
    assert fix is not None
    assert fix["protocol"] == "ubx"
    assert gps.ubx_frame_count == 1


def test_ubx_find_frames_resyncs_after_implausible_length():
    payload = b"\x00" * ubx.UBX_NAV_PVT_LENGTH
    valid = ubx.build_frame(ubx.CLASS_NAV, ubx.NAV_PVT, payload)
    stream = bytes((ubx.SYNC1, ubx.SYNC2, 0x01, 0x07, 0xFF, 0xFF)) + valid
    frames, remainder = ubx.find_frames(stream)
    assert len(frames) == 1
    assert frames[0][0] == ubx.CLASS_NAV
    assert frames[0][1] == ubx.NAV_PVT
    assert remainder == b""


def test_gps_close_clears_serial_connection():
    from edgesyncdaq.core.hardware.gps_handler import GPSHandler

    class FakeSerial:
        is_open = True

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
            self.is_open = False

    gps = object.__new__(GPSHandler)
    conn = FakeSerial()
    gps.serial_conn = conn
    gps.close()
    assert conn.closed is True
    assert gps.serial_conn is None


def test_shm_pipeline_start_failure_stops_started_workers(tmp_path):
    pipeline = ShmFramePipeline(tmp_path, workers=2)
    started = []

    class FakeProc:
        def __init__(self, fail=False):
            self.fail = fail
            self.terminated = False

        def start(self):
            if self.fail:
                raise OSError("spawn failed")
            started.append(self)

        def terminate(self):
            self.terminated = True

        def join(self, timeout=None):
            pass

    class FakeCtx:
        def Process(self, **_kwargs):
            return FakeProc(fail=bool(started))

    pipeline._ctx = FakeCtx()
    try:
        with pytest.raises(OSError, match="spawn failed"):
            pipeline.start()
        assert pipeline.processes == []
        assert pipeline._started is False
        assert started and started[0].terminated is True
    finally:
        pipeline.close()


def test_refine_camera_csv_keeps_epoch_delta_precision(tmp_path):
    import csv

    from edgesyncdaq.core.offline_refine import refine_camera_csv

    delta = 1_699_999_999_123_456_789
    header = [
        "cam_id", "ts_ns", "delta", "is_outlier", "delivery_ns",
    ]
    rows = []
    expected = []
    base_ts = 1_700_000_000_000_000_000
    for index in range(5):
        ts_ns = base_ts + index * 10_000_000
        delivery = 5_000
        sys_ns = ts_ns + delivery
        rows.append(["0", str(ts_ns), str(delta), "0", str(delivery)])
        expected.append(sys_ns)
    path = tmp_path / "camera.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    result = refine_camera_csv(tmp_path, method="sliding_hull")
    assert result is not None
    assert "0" in result["cameras"]
    with path.open("r", newline="", encoding="utf-8") as handle:
        out_rows = list(csv.DictReader(handle))
    assert [int(row["ts_refined_ns"]) for row in out_rows] == expected


def test_verify_parse_int_rejects_non_finite_values():
    from edgesyncdaq.verify import _parse_int

    assert _parse_int("inf") is None
    assert _parse_int("-inf") is None
    assert _parse_int("nan") is None


def test_post_processor_survives_malformed_inputs(tmp_path):
    from edgesyncdaq.core.post_processor import PostProcessor

    (tmp_path / "camera.csv").write_text(
        "cam_id,ts_ns,delta,is_outlier,delivery_ns\n"
        "0,1700000000000000000,inf,0,\n",
        encoding="utf-8",
    )
    (tmp_path / "gps.csv").write_bytes(b"utc_ns,ts_ns\n\xff\xfe\n")
    processor = PostProcessor(str(tmp_path))
    summary = {
        "delta": {"avg": {}, "std": {}},
        "timestamping": {},
    }
    assert processor.write_record_summary(summary) is True
    assert processor.delta_avg_basler is None
    saved = json.loads(
        (tmp_path / "record_summary.json").read_text(encoding="utf-8")
    )
    assert saved["delta"]["avg"]["basler"] is None


def test_imu_calibration_survives_invalid_utf8(tmp_path):
    from edgesyncdaq.core.imu_calibration import calibrate_imu_session

    (tmp_path / "imu.csv").write_bytes(
        b"ts_ns,ax,ay,az,gx,gy,gz\n\xff\xfe\n"
    )
    assert calibrate_imu_session(tmp_path) is None


def test_state_manager_recovers_from_corrupt_ipc_files(tmp_path):
    manager = StateManager(tmp_path)
    for path in (
        manager.state_file,
        manager.pid_file,
        manager.config_file,
        manager.history_file,
    ):
        path.write_text("{not valid json", encoding="utf-8")
    corrupt_cmd = manager.commands_dir / "cmd_1_corrupt.json"
    corrupt_cmd.write_text("{broken", encoding="utf-8")

    assert manager.load_state()["status"] == "idle"
    assert manager.load_pid() is None
    assert manager.load_config() is None
    assert manager.load_history() == []
    assert manager.get_pending_commands() == []
    assert not corrupt_cmd.exists()


def test_data_writer_close_is_idempotent(tmp_path):
    writer = DataWriter(str(tmp_path), None, None, {"errors": []}, 100)
    assert writer.close() is True
    assert writer.close() is True


def test_refine_camera_csv_ignores_extra_csv_columns(tmp_path):
    from edgesyncdaq.core.offline_refine import refine_camera_csv

    lines = ["cam_id,ts_ns,delta,is_outlier,delivery_ns,extra"]
    base_ts = 1_700_000_000_000_000_000
    for index in range(4):
        lines.append(
            f"0,{base_ts + index * 1000},1000,0,50,unexpected"
        )
    (tmp_path / "camera.csv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    assert refine_camera_csv(tmp_path, method="sliding_hull") is not None


def test_ubx_short_payload_and_partial_frame_edges():
    with pytest.raises(ValueError, match="short"):
        ubx.nav_pvt_fix_to_dict(b"\x00" * 10, rx_ts_ns=1)
    frame = ubx.build_frame(
        ubx.CLASS_NAV, ubx.NAV_PVT, b"\x00" * ubx.UBX_NAV_PVT_LENGTH
    )
    frames, remainder = ubx.find_frames(frame[:-3])
    assert frames == []
    assert remainder == frame[:-3]


def test_gps_close_is_idempotent():
    from edgesyncdaq.core.hardware.gps_handler import GPSHandler

    gps = object.__new__(GPSHandler)
    gps.serial_conn = None
    gps.close()
    gps.close()
    assert gps.serial_conn is None


def test_data_writer_format_sensor_rows_rejects_unknown_type():
    assert DataWriter._format_sensor_rows("imu_batch", []) == []
    with pytest.raises(ValueError, match="Unknown sensor type"):
        DataWriter._format_sensor_rows("unknown", ())
