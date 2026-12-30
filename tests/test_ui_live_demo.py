r"""Regression tests for live_demo and the native UI state bridge."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np

import live_demo


def _write_imu(path):
    path.write_text(
        "ts_ns,ax,ay,az,gx,gy,gz,latency_s\n"
        "1700000000000000000,1,2,3,4,5,6,0.001\n",
        encoding="utf-8",
    )


def test_incremental_csv_reads_complete_rows_only(tmp_path):
    path = tmp_path / "imu.csv"
    _write_imu(path)
    reader = live_demo.IncrementalCSV(
        str(path),
        live_demo.IMU_COLUMNS,
        ("ax", "ay", "az", "gx", "gy", "gz", "time"),
        ("ax", "ay", "az", "gx", "gy", "gz", "time"),
    )
    data = reader.read()
    assert data is not None
    assert data["ax"] == [1.0]
    assert data["time"] == [0.0]
    assert reader.total == 1

    # A partial line without a newline must wait.
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("1700000001000000000,7,8,9,10,11,12,0.002")
    assert reader.read()["ax"] == [1.0]
    assert reader.total == 1

    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n")
    data = reader.read()
    assert data["ax"] == [1.0, 7.0]
    assert data["time"] == [0.0, 1.0]
    assert reader.total == 2


def test_frame_stream_uses_latest_camera_csv_frame(tmp_path):
    folder = tmp_path / "frame_m"
    folder.mkdir()
    first = np.full((8, 8, 3), 10, dtype=np.uint8)
    second = np.full((8, 8, 3), 200, dtype=np.uint8)
    (folder / "100.png").write_bytes(
        __import__("cv2").imencode(".png", first)[1].tobytes()
    )
    (folder / "200.png").write_bytes(
        __import__("cv2").imencode(".png", second)[1].tobytes()
    )
    (tmp_path / "camera.csv").write_text(
        "cam_id,ts_ns,delta,is_outlier,delivery_ns\n"
        "0,100,0,0,0\n"
        "1,150,0,0,0\n"
        "0,200,100,0,0\n",
        encoding="utf-8",
    )
    stream = live_demo.FrameStream(str(folder), "Mono", thermal=False, camera_id=0)
    result = stream.latest()
    assert result is not None
    image, name = result
    assert name == "200.png"
    assert stream.count == 1
    assert int(image[0, 0, 0]) == 200
    # No new frame yet.
    assert stream.latest() is None
    stream.reset()
    assert stream.latest() is not None


def test_session_frame_counts_directory(tmp_path):
    session = tmp_path / "session"
    (session / "frame_m").mkdir(parents=True)
    (session / "frame_t").mkdir(parents=True)
    for name in ("1.png", "2.png"):
        (session / "frame_m" / name).write_bytes(b"x")
    (session / "frame_t" / "1.jpg").write_bytes(b"y")
    assert live_demo.session_frame_counts(str(session)) == (2, 1)
    assert live_demo.count_frames(str(session / "frame_m")) == 2


def test_latest_session_survives_mtime_error(monkeypatch, tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    monkeypatch.setattr(
        live_demo,
        "get_sessions",
        lambda _path: [str(first), str(second)],
    )
    real_mtime = os.path.getmtime

    def fake_mtime(path):
        if path == str(first):
            raise OSError("permission denied")
        return real_mtime(path)

    monkeypatch.setattr(live_demo.os.path, "getmtime", fake_mtime)
    assert live_demo.latest_session(str(tmp_path)) == str(second)


def test_native_state_diagnostics_are_read_and_filtered(tmp_path):
    import collector_daemon

    state_dir = tmp_path / "native"
    state_dir.mkdir()
    (state_dir / "collector_state.json").write_text(
        json.dumps({
            "status": "running",
            "backend": "cpp",
            "frame_m_count": 42,
            "frame_t_count": 41,
            "imu_count": 1000,
            "frames_dropped": 2,
            "errors": [],
            "data_dir": "/tmp/session",
            "command_id": "abc",
        }),
        encoding="utf-8",
    )
    process = SimpleNamespace(native_state_dir=state_dir)
    diagnostics = collector_daemon._read_native_diagnostics(process)
    assert diagnostics["frame_m_count"] == 42
    assert diagnostics["frame_t_count"] == 41
    assert diagnostics["imu_count"] == 1000
    assert diagnostics["frames_dropped"] == 2
    assert "status" not in diagnostics
    assert "command_id" not in diagnostics
    assert collector_daemon._read_native_diagnostics(
        SimpleNamespace(native_state_dir=tmp_path / "missing")
    ) == {}
    assert collector_daemon._read_native_diagnostics(object()) == {}
