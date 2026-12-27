"""Regression tests for audit passes: config, storage, and fault checks."""

import gc
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest

from edgesyncdaq.core.config import CollectorConfig
from edgesyncdaq.core.frame_storage import ShmFramePipeline, _SequentialStore
from edgesyncdaq.core.gc_controller import GCController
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
