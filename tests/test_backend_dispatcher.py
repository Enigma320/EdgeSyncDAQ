r"""Tests for backend selection, CPU presets, and the native launcher."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import pytest

from edgesyncdaq.core import backend_dispatch
from edgesyncdaq.core.backend_dispatch import (
    NativeDaemonProcess,
    prepare_native_config_payload,
    record_native_history,
    resolve_native_binary,
    run_native_oneshot,
)
from edgesyncdaq.core.config import (
    CPU_SCHEDULING_HANDLERS,
    CollectorConfig,
    CpuSchedulingConfig,
    HandlerAffinityConfig,
    build_cpu_scheduling_preset,
)
from edgesyncdaq.utils import process_check

EXPECTED_PRESETS = {
    "hybrid_recommended": {
        "board": ([0], "OTHER", 0), "state_ipc": ([0], "OTHER", 0),
        "imu": ([1], "FIFO", 80), "mag": ([1], "FIFO", 80),
        "bmp": ([1], "FIFO", 80), "gps": ([1], "FIFO", 70),
        "basler_grab": ([2], "FIFO", 75), "lwir_grab": ([2], "FIFO", 72),
        "basler_encode": ([3], "RR", 55), "lwir_encode": ([3], "RR", 55),
        "sensor_writer": ([3], "OTHER", 0), "frame_writer": ([3], "OTHER", 0),
    },
    "subsystem": {
        "board": ([0], "OTHER", 0), "state_ipc": ([0], "OTHER", 0),
        "imu": ([1], "FIFO", 80), "mag": ([1], "FIFO", 80),
        "bmp": ([1], "FIFO", 80), "gps": ([1], "FIFO", 70),
        "basler_grab": ([2], "FIFO", 75), "lwir_grab": ([2], "FIFO", 72),
        "basler_encode": ([2], "RR", 55), "lwir_encode": ([2], "RR", 55),
        "sensor_writer": ([3], "OTHER", 0), "frame_writer": ([3], "OTHER", 0),
    },
    "pipeline": {
        "board": ([0], "OTHER", 0), "state_ipc": ([0], "OTHER", 0),
        "imu": ([1], "FIFO", 80), "mag": ([1], "FIFO", 80),
        "bmp": ([1], "FIFO", 80), "gps": ([1], "FIFO", 70),
        "basler_grab": ([1], "FIFO", 75), "lwir_grab": ([1], "FIFO", 72),
        "basler_encode": ([2], "RR", 55), "lwir_encode": ([2], "RR", 55),
        "sensor_writer": ([3], "OTHER", 0), "frame_writer": ([3], "OTHER", 0),
    },
}


def test_cpu_scheduling_handlers_exact_names():
    assert CPU_SCHEDULING_HANDLERS == (
        "board", "state_ipc", "imu", "mag", "bmp", "gps",
        "basler_grab", "lwir_grab", "basler_encode", "lwir_encode",
        "sensor_writer", "frame_writer",
    )


@pytest.mark.parametrize("preset", sorted(EXPECTED_PRESETS))
def test_cpu_scheduling_expected_presets(preset):
    config = build_cpu_scheduling_preset(preset)
    assert config.preset == preset
    assert set(config.handlers) == set(CPU_SCHEDULING_HANDLERS)
    for name, (cores, policy, priority) in EXPECTED_PRESETS[preset].items():
        handler = config.handlers[name]
        assert handler.cores == cores
        assert handler.policy == policy
        assert handler.priority == priority


def test_unpinned_and_custom_presets():
    unpinned = build_cpu_scheduling_preset("unpinned")
    for name in CPU_SCHEDULING_HANDLERS:
        handler = unpinned.handlers[name]
        assert handler.cores == [0, 1, 2, 3]
        assert handler.policy == "OTHER"
        assert handler.priority == 0
    custom = CpuSchedulingConfig(
        preset="custom", mlock_ram=False,
        handlers={"imu": {"cores": [2], "policy": "RR", "priority": 40}},
    )
    assert custom.handlers["imu"].cores == [2]
    assert custom.handlers["imu"].policy == "RR"
    assert custom.mlock_ram is False
    assert set(custom.handlers) == set(CPU_SCHEDULING_HANDLERS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cores": []}, {"cores": [4]}, {"cores": [-1]}, {"cores": [True]},
        {"cores": [0], "policy": "BATCH"},
        {"cores": [0], "policy": "OTHER", "priority": 5},
        {"cores": [0], "policy": "FIFO", "priority": 0},
        {"cores": [0], "policy": "RR", "priority": 100},
    ],
)
def test_handler_affinity_validation(kwargs):
    with pytest.raises(ValueError):
        HandlerAffinityConfig(**kwargs)


def test_cpu_scheduling_unknown_preset_and_handler():
    with pytest.raises(ValueError):
        build_cpu_scheduling_preset("turbo")
    with pytest.raises(ValueError):
        CpuSchedulingConfig(handlers={"unknown": {"cores": [0]}})
    with pytest.raises(ValueError):
        CpuSchedulingConfig(preset="turbo")


def test_collector_config_roundtrip_and_legacy_defaults():
    legacy = CollectorConfig.from_dict({"duration": 2.0, "frame_storage": "blob"})
    assert legacy.backend == "python"
    assert legacy.native_binary_path is None
    assert legacy.resolved_cpu_scheduling().preset == "hybrid_recommended"
    cfg = CollectorConfig(
        backend="rust", native_binary_path="/opt/edgesyncdaq-rs",
        cpu_scheduling={"preset": "pipeline"},
    )
    restored = CollectorConfig.from_dict(cfg.to_dict())
    assert restored.backend == "rust"
    assert restored.native_binary_path == "/opt/edgesyncdaq-rs"
    assert restored.resolved_cpu_scheduling().to_dict() == (
        cfg.resolved_cpu_scheduling().to_dict()
    )
    with pytest.raises(ValueError):
        CollectorConfig(backend="java")


def test_prepare_native_config_payload_expands_handlers():
    cfg = CollectorConfig(backend="cpp", cpu_scheduling={"preset": "subsystem"})
    payload = prepare_native_config_payload(cfg)
    assert payload["backend"] == "cpp"
    scheduling = payload["cpu_scheduling"]
    assert scheduling["preset"] == "subsystem"
    assert set(scheduling["handlers"]) == set(CPU_SCHEDULING_HANDLERS)
    json.dumps(payload)


def test_resolve_native_binary_priority_and_missing(tmp_path):
    cpp = tmp_path / "src/native/cpp/build/edgesyncdaqd"
    cpp.parent.mkdir(parents=True)
    cpp.write_bytes(b"bin")
    assert resolve_native_binary("cpp", repo_root=tmp_path) == cpp
    rust = tmp_path / "src/native/rust/target/release/edgesyncdaq-rs"
    rust.parent.mkdir(parents=True)
    rust.write_bytes(b"bin")
    assert resolve_native_binary("rust", repo_root=tmp_path) == rust
    explicit = tmp_path / "custom"
    explicit.write_bytes(b"bin")
    assert resolve_native_binary("cpp", str(explicit), tmp_path) == explicit
    with pytest.raises(FileNotFoundError, match="--build-cpp"):
        resolve_native_binary("cpp", repo_root=tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="--build-rust"):
        resolve_native_binary("rust", repo_root=tmp_path / "empty")
    with pytest.raises(ValueError):
        resolve_native_binary("python", repo_root=tmp_path)


class _FakeProc:
    def __init__(self, *_args, **_kwargs):
        self.pid = 4321
        self.returncode = None
        self.signals = []
        self.args = _args[0] if _args else []

    def poll(self):
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)
        self.returncode = 0

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.returncode = -9


def test_data_collector_rejects_non_bool_safe_mode():
    from edgesyncdaq.core.data_collector import DataCollector

    with pytest.raises(ValueError):
        DataCollector(safe_mode=1, enable_basler_cam=False,
                      enable_thermal_cam=False, enable_imu=False,
                      enable_mag=False, enable_bmp=False,
                      enable_gps=False, enable_board_temperature=False,
                      enable_cpu_monitor=False)


def test_native_daemon_writes_atomic_config_and_command(tmp_path, monkeypatch):
    binary = tmp_path / "edgesyncdaqd"
    binary.write_bytes(b"bin")
    created = {}

    def fake_popen(args, **kwargs):
        proc = _FakeProc(args, **kwargs)
        created["proc"] = proc
        return proc

    monkeypatch.setattr(backend_dispatch.subprocess, "Popen", fake_popen)
    cfg = CollectorConfig(backend="cpp", hil_simulate=True, duration=1.0)
    daemon = NativeDaemonProcess(
        "cpp", cfg, state_dir=tmp_path / "state", data_dir=tmp_path / "data",
        explicit_path=str(binary),
    )
    daemon.start()
    assert created["proc"].args[:1] == [str(binary)]
    assert "--hil" in created["proc"].args
    assert "--config" in created["proc"].args
    config_path = tmp_path / "state" / "native_config.json"
    assert config_path.is_file()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert payload["backend"] == "cpp"
    assert len(payload["cpu_scheduling"]["handlers"]) == 12
    args = created["proc"].args
    state_arg = args[args.index("--state-dir") + 1]
    Path(state_arg).resolve().relative_to(
        (tmp_path / "state" / "native").resolve()
    )
    assert daemon.native_state_dir == Path(state_arg)
    assert daemon.pid == 4321
    assert daemon.terminate() == 0
    assert created["proc"].signals == []
    commands = list((daemon.native_state_dir / "commands").glob("cmd_*.json"))
    assert len(commands) == 1
    assert json.loads(commands[0].read_text(encoding="utf-8"))["type"] == "stop"


def test_run_native_oneshot_stop_event_terminates(tmp_path, monkeypatch):
    binary = tmp_path / "edgesyncdaq-rs"
    binary.write_bytes(b"bin")
    created = {}

    def fake_popen(args, **kwargs):
        proc = _FakeProc(args, **kwargs)
        proc.poll = lambda: None
        created["proc"] = proc
        return proc

    monkeypatch.setattr(backend_dispatch.subprocess, "Popen", fake_popen)
    stop = threading.Event()
    stop.set()
    seen = []
    rc = run_native_oneshot(
        {"backend": "rust", "duration": 1.0},
        backend="rust", state_dir=tmp_path / "state",
        data_dir=tmp_path / "data", hil=True,
        explicit_path=str(binary), stop_event=stop,
        on_process=seen.append,
    )
    assert rc == 0
    assert seen and created["proc"].signals == []
    commands = list((seen[0].native_state_dir / "commands").glob("cmd_*.json"))
    assert len(commands) == 1
    assert json.loads(commands[0].read_text(encoding="utf-8"))["type"] == "stop"


def test_collector_config_strict_validation_and_legacy_defaults(caplog):
    with pytest.raises(ValueError):
        CollectorConfig.from_dict({"unknown_key": 1}, strict=True)
    with caplog.at_level("WARNING"):
        config = CollectorConfig.from_dict({"unknown_key": 1})
    assert config.cpu_scheduling is None
    assert any("unknown_key" in record.message for record in caplog.records)
    for value in (["python"], {"python"}, 7):
        with pytest.raises(ValueError):
            CollectorConfig(backend=value)
    for field in ("enable_imu", "hil_simulate", "dry_run", "safe_mode"):
        with pytest.raises(ValueError):
            CollectorConfig(**{field: 1})
    with pytest.raises(ValueError):
        CollectorConfig(hil_seed=-1)
    with pytest.raises(ValueError):
        CollectorConfig(hil_seed=True)
    with pytest.raises(ValueError):
        CpuSchedulingConfig(mlock_ram=1)
    with pytest.raises(ValueError):
        CollectorConfig(duration="1.0")
    with pytest.raises(ValueError):
        CollectorConfig(target_imu_rate=1000.0)
    with pytest.raises(ValueError):
        CollectorConfig(target_imu_rate=True)
    with pytest.raises(ValueError):
        CollectorConfig(hil_jitter_ns=True)
    with pytest.raises(ValueError):
        CollectorConfig(gc_thresholds=(700, 10, True))
    with pytest.raises(ValueError):
        CollectorConfig(acquisition_cores=("0",))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frame_storage": "memory"},
        {"dry_run": True},
        {"gc_mode": "disabled"},
        {"imu_calibration": True},
        {"offline_refine_method": "sliding_hull"},
        {"compress_frames": False},
        {"fsync_mode": "none"},
        {"frame_worker_backend": "shm_process"},
        {"jpeg_encoder": "raw_npy"},
        {"background_save_mode": "disabled"},
        {"starting_delay": 1.0},
        {"enable_sensor_queue": False},
        {"storage_buffer_bytes": 8192},
    ],
)
def test_native_daemon_rejects_unsupported_settings(tmp_path, kwargs):
    binary = tmp_path / "edgesyncdaqd"
    binary.write_bytes(b"bin")
    with pytest.raises(ValueError):
        NativeDaemonProcess(
            "cpp", kwargs, state_dir=tmp_path / "state",
            explicit_path=str(binary),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hil_jitter_ns": 1000},
        {"hil_clock_drift_ppm": 10.0},
        {"hil_usb_stall_prob": 0.1},
        {"hil_usb_stall_ms": 100.0},
        {"hil_disk_latency_ms": 1.0},
    ],
)
def test_native_daemon_rejects_non_default_hil_effects(tmp_path, kwargs):
    binary = tmp_path / "edgesyncdaqd"
    binary.write_bytes(b"bin")
    config = {"hil_simulate": True, "duration": 1.0, **kwargs}
    with pytest.raises(ValueError, match="native HIL|Native HIL"):
        NativeDaemonProcess(
            "cpp", config, state_dir=tmp_path / "state",
            explicit_path=str(binary),
        )


def test_record_native_history_uses_record_summary(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    summary = {
        "backend": "rust",
        "record": {"elapsed_time": 2.5},
        "frames": {"basler_written": 12, "thermal_written": 8},
        "sensors": {"imu_count": 100, "gps_count": 3},
        "data_quality": {
            "sensors_dropped": 2, "frames_dropped": 1,
            "frames_queue_dropped": 4,
        },
    }
    summary_path = data_dir / "record_summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    state_dir = tmp_path / "state"
    record = record_native_history(state_dir, "cpp", data_dir)
    assert record is not None
    assert record["Backend"] == "rust"
    assert record["Duration"] == "2.5s"
    assert record["Frames"] == 20
    assert record["IMU Samples"] == 100
    assert record["GPS Points"] == 3
    assert record["Sensors Dropped"] == 2
    assert record["Frames Dropped"] == 5
    assert len(record["Summary SHA256"]) == 64
    history = json.loads(
        (state_dir / "run_history.json").read_text(encoding="utf-8")
    )
    assert history == [record]
    assert record_native_history(state_dir, "cpp", tmp_path / "missing") is None


def test_process_check_detects_native_names(monkeypatch):
    for name in ("edgesyncdaqd", "edgesyncdaq-rs", "collector_daemon.py"):
        monkeypatch.setattr(
            process_check, "open",
            lambda *_a, _n=name, **_k: io.BytesIO(
                f"/usr/bin/{_n}".encode("utf-8") + b"\x00--hil\x00"
            ),
            raising=False,
        )
        assert process_check.pid_looks_like_daemon(123)
    monkeypatch.setattr(
        process_check, "open",
        lambda *_a, **_k: io.BytesIO(b"python\x00unrelated.py\x00"),
        raising=False,
    )
    assert not process_check.pid_looks_like_daemon(123)
