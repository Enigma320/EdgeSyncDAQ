"""Tests for the v5 dataset API, QA figures, and deterministic HIL simulator."""

import csv
import importlib.util
import json
import pathlib

import pytest

from edgesyncdaq.core.config import CollectorConfig
from edgesyncdaq.core.hil_simulator import (
    HILSimulationConfig,
    HILSimulator,
    simulate_session,
)
from edgesyncdaq.dataset import (
    SessionDataset,
    export_hdf5,
    export_mcap,
    export_parquet,
    export_session,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_hil(tmp_path, *, duration=1.0, seed=7, **kwargs):
    out = tmp_path / f"hil_{seed}_{len(list(tmp_path.iterdir()))}"
    cfg = HILSimulationConfig(duration=duration, seed=seed, **kwargs)
    result = HILSimulator(out, cfg).run()
    return out, result


# --------------------------------------------------------------- dataset API

def test_session_dataset_queries_and_frames(tmp_path):
    session, result = _make_hil(tmp_path, duration=1.0, seed=3, camera_fps=10.0,
                               jitter_ns=10_000, clock_drift_ppm=5.0)
    ds = SessionDataset(session)
    try:
        assert "imu" in ds.sensor_names
        assert "camera" in ds.sensor_names
        imu_ts = ds.timestamps("imu")
        assert len(imu_ts) == result["rows"]["imu"]
        t = int(imu_ts[len(imu_ts) // 2]) + 250_000
        nearest = ds.nearest("imu", t)
        assert nearest is not None and "ax" in nearest
        lin = ds.interpolate("imu", t)
        assert lin is not None
        assert lin["ts_ns"] == t
        # Linear interpolation between two known points.
        imu = ds.table("imu")
        i0 = len(imu) // 2
        t0 = int(imu.ts_ns[i0])
        t1 = int(imu.ts_ns[i0 + 1])
        mid = (t0 + t1) // 2
        interp = ds.interpolate("imu", mid)
        r0, r1 = imu.row(i0), imu.row(i0 + 1)
        expected = (r0["ax"] + r1["ax"]) / 2.0
        assert abs(interp["ax"] - expected) < 1e-3
        # Error on unknown sensor and method.
        with pytest.raises(KeyError):
            ds.query("missing", t)
        with pytest.raises(ValueError):
            ds.query("imu", t, "cubic")
        # Camera table and frame bytes.
        frames = ds.frames(0)
        assert frames
        payload = ds.frame_bytes(0, frames[0])
        assert payload is not None and payload.startswith(b"\x89PNG")
        image = ds.frame_image(0, frames[0])
        # On the stub cv2 used by tests PIL may still decode PNG.
        assert image is None or getattr(image, "ndim", 0) >= 2
        all_rows = ds.query_all(t)
        assert "imu" in all_rows and "camera_0" in all_rows
        win = ds.window("imu", int(imu_ts[0]), int(imu_ts[0]) + 50_000_000)
        assert len(win["ts_ns"]) > 0
    finally:
        ds.close()


def test_export_mcap_and_cli(tmp_path):
    session, result = _make_hil(tmp_path, duration=0.5, seed=4, camera_fps=5.0)
    out = tmp_path / "out.mcap"
    path = export_session(session, out, "mcap")
    assert path == out
    raw = out.read_bytes()
    assert raw.startswith(b"\x89MCAP0\r\n")
    assert raw.endswith(b"\x89MCAP0\r\n")
    assert b"/edgesyncdaq/imu" in raw
    assert b"/edgesyncdaq/frame_m" in raw
    # No-frame export.
    out2 = tmp_path / "meta.mcap"
    export_mcap(session, out2, include_frames=False)
    raw2 = out2.read_bytes()
    assert b"/edgesyncdaq/frame_m" not in raw2
    # CLI.
    verify = importlib.import_module("edgesyncdaq.verify")
    code = verify.main(["export", str(session), str(tmp_path / "cli.mcap"),
                        "--format", "mcap", "--json"])
    assert code == 0


def test_export_hdf5_and_parquet_require_optional_deps(tmp_path):
    session, _ = _make_hil(tmp_path, duration=0.2, seed=5, camera_fps=5.0)
    for fn, suffix in ((export_hdf5, "h5"), (export_parquet, "parquet")):
        try:
            __import__("h5py" if suffix == "h5" else "pyarrow")
        except Exception:
            with pytest.raises(ImportError):
                fn(session, tmp_path / f"out.{suffix}")
        else:
            result = fn(session, tmp_path / f"out.{suffix}")
            assert result is not None


# ------------------------------------------------------------- QA figures

def test_verify_session_cli_generates_figures(tmp_path):
    session, _ = _make_hil(tmp_path, duration=2.0, seed=6, camera_fps=10.0)
    verify = _load_script("verify_session_v5", "verify_session.py")
    figs = verify.generate_diagnostic_figures(session)
    expected = {
        "interframe_intervals", "imu_jitter_cdf", "clock_drift",
        "throttle_cpu_timeline", "drop_map",
    }
    assert expected <= set(figs)
    for key in expected:
        path = pathlib.Path(figs[key])
        assert path.is_file() and path.suffix == ".svg"
        text = path.read_text(encoding="utf-8")
        assert "<svg" in text and "</svg>" in text
        assert "No data available" not in text
    # Reported by verify_session CLI and JSON.
    code = verify.main([str(session), "--json"])
    assert code == 0, "verify_session should pass the clean synthetic session"
    # Run with --no-figures uses custom folder guard.
    out_dir = tmp_path / "custom_figures"
    code = verify.main([str(session), "--json", "--figures-dir", str(out_dir)])
    assert code == 0
    assert (out_dir / "01_interframe_intervals.svg").is_file()
    assert (out_dir / "figures.json").is_file()


# ------------------------------------------------------------ HIL simulator

def test_hil_config_fields_and_determinism(tmp_path):
    cfg = CollectorConfig(duration=0.5, hil_simulate=True, hil_seed=99,
                          hil_jitter_ns=1000, hil_usb_stall_prob=0.1,
                          hil_usb_stall_ms=50, hil_disk_latency_ms=2.0)
    assert cfg.hil_seed == 99
    with pytest.raises(ValueError):
        CollectorConfig(hil_usb_stall_prob=2.0)
    with pytest.raises(ValueError):
        CollectorConfig(hil_disk_latency_ms=-1)
    a, ra = _make_hil(tmp_path, duration=2.0, seed=11, camera_fps=10.0,
                      usb_stall_prob=0.2, usb_stall_ms=40, disk_latency_ms=2.0)
    b, rb = _make_hil(tmp_path, duration=2.0, seed=11, camera_fps=10.0,
                      usb_stall_prob=0.2, usb_stall_ms=40, disk_latency_ms=2.0)
    assert ra["rows"] == rb["rows"]
    for filename in ("imu.csv", "mag.csv", "bmp.csv", "gps.csv", "board.csv",
                     "camera.csv"):
        assert (a / filename).read_text() == (b / filename).read_text()
    # Stalls cause drops; disk latency is visible in delivery_ns.
    assert ra["frames_dropped"] + ra["sensors_dropped"] > 0
    with open(a / "camera.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    deliveries = [int(row["delivery_ns"]) for row in rows]
    assert deliveries and min(deliveries) >= 2_000_000


def test_hil_storage_modes_and_verify(tmp_path):
    verify = _load_script("verify_session_v5b", "verify_session.py")
    for storage in ("directory", "blob", "tar", "mcap"):
        session, result = _make_hil(tmp_path, duration=0.5, seed=12,
                                    camera_fps=10.0, frame_storage=storage)
        assert result["frames_written"] > 0
        ds = SessionDataset(session)
        try:
            assert ds.storage == storage
            frames = ds.frames(0)
            assert frames
            assert ds.frame_bytes(0, frames[0]).startswith(b"\x89PNG")
        finally:
            ds.close()
        if storage == "directory":
            report = verify.verify_session(session)
            assert report["passed"] is True, report["checks"]


def test_data_collector_dry_run_hil_generates_session(tmp_path, monkeypatch):
    import edgesyncdaq.core.data_collector as dc
    monkeypatch.setattr(dc, "DATA_DIR", str(tmp_path / "data"))
    collector = dc.DataCollector(
        duration=0.5,
        dry_run=True,
        hil_simulate=True,
        hil_seed=21,
        safe_mode=True,
        enable_basler_cam=False,
        enable_thermal_cam=False,
        enable_imu=False,
        enable_mag=False,
        enable_bmp=False,
        enable_gps=False,
        enable_board_temperature=False,
        enable_cpu_monitor=False,
    )
    assert collector.start() is None
    summary_path = pathlib.Path(collector.data_dir) / "record_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["hil_simulation"]["seed"] == 21
    assert summary["dry_run"]["simulated"] is True
    assert (pathlib.Path(collector.data_dir) / "imu.csv").is_file()
    assert (pathlib.Path(collector.data_dir) / "camera.csv").is_file()
    # Calling stop after the synchronous HIL run must be a safe no-op.
    collector.stop_async()


def test_hil_cli_wrapper(tmp_path):
    script = _load_script("hil_simulate_v5", "hil_simulate.py")
    out = tmp_path / "cli_hil"
    code = script.main([
        str(out), "--duration", "0.4", "--seed", "8", "--camera-fps", "10",
        "--jitter-ns", "1000", "--quiet",
    ])
    assert code == 0
    assert (out / "record_summary.json").is_file()
    assert (out / "imu.csv").is_file()
    result = simulate_session(tmp_path / "helper", duration=0.2, seed=8,
                              camera_fps=5.0)
    assert result["frames_written"] > 0
