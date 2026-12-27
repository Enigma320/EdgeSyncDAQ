"""Focused regression tests for IMU calibration and dataset exporters."""

import csv
import math

import pytest

from edgesyncdaq.core.imu_calibration import calibrate_imu_session
from edgesyncdaq.dataset import export_euroc, export_mcap, export_tum


def _write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def test_imu_calibration_removes_gyro_bias_and_thermal_slope(tmp_path):
    base_ns = 1_700_000_000_000_000_000
    step_ns = 100_000_000
    imu_rows = []
    board_rows = []
    for index in range(40):
        ts_ns = base_ns + index * step_ns
        temp_c = 25.0 if index < 20 else 35.0
        delta_t = temp_c - 25.0
        # Static signals with a constant gyro bias plus thermal slopes.
        gx = 0.5 + 0.01 * delta_t
        gz = -0.25 + 0.004 * delta_t
        ax = 0.03 * delta_t
        imu_rows.append([ts_ns, ax, 0.0, 1.0, gx, 0.0, gz])
        board_rows.append([ts_ns, temp_c])
    _write_csv(
        tmp_path / "imu.csv",
        ["ts_ns", "ax", "ay", "az", "gx", "gy", "gz"],
        imu_rows,
    )
    _write_csv(tmp_path / "board.csv", ["ts_ns", "temp"], board_rows)

    result = calibrate_imu_session(tmp_path, window_s=0.5, min_window_samples=5)

    assert result is not None and result["ok"] is True
    assert result["thermal_slope_fitted"] is True
    assert result["window_count"] == 8
    with (tmp_path / "imu.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 40
    # Raw columns stay intact.
    assert rows[0]["gx"] == "0.5"
    assert rows[19]["gx"] == "0.5"
    assert rows[20]["gx"] == "0.6"
    assert rows[40 // 2]["ax"] == "0.3"
    for row in rows:
        assert abs(float(row["gx_cal"])) < 1e-6
        assert abs(float(row["gz_cal"])) < 1e-6
        # Accel keeps its constant offset at the reference temperature
        # (median 30 C), but the thermal slope is removed.
        assert abs(float(row["ax_cal"]) - 0.15) < 1e-6
    assert (tmp_path / "imu_calibration.json").is_file()


def test_export_tum_keeps_exact_nanosecond_text(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    ts_ns = 1_700_000_000_123_456_789
    _write_csv(
        session / "imu.csv",
        ["ts_ns", "ax", "ay", "az", "gx", "gy", "gz"],
        [[ts_ns, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]],
    )
    _write_csv(
        session / "camera.csv",
        ["cam_id", "ts_ns", "width", "height"],
        [[0, ts_ns, 64, 64]],
    )

    out = export_tum(session, tmp_path / "tum", include_frames=False)

    imu_line = (out / "imu.txt").read_text(encoding="utf-8").splitlines()[0]
    assert imu_line.startswith("1700000000.123456789 ")
    times_line = (out / "cam0" / "times.txt").read_text(encoding="utf-8")
    assert times_line.startswith("1700000000.123456789 ")


def test_exporters_keep_euroc_layout_and_both_cameras(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    base = 1_700_000_000_000_000_000
    _write_csv(
        session / "imu.csv",
        [
            "ts_ns", "ax", "ay", "az", "gx", "gy", "gz",
            "ax_cal", "ay_cal", "az_cal", "gx_cal", "gy_cal", "gz_cal",
        ],
        [[
            base + 1, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]],
    )
    _write_csv(
        session / "camera.csv",
        ["cam_id", "ts_ns", "width", "height"],
        [[0, base + 1_000, 4, 4], [1, base + 2_000, 4, 4]],
    )

    euroc = export_euroc(session, tmp_path / "euroc", include_frames=False)
    mav = euroc / "mav0"
    assert (mav / "cam0" / "data.csv").is_file()
    assert (mav / "cam1" / "data.csv").is_file()
    assert not (mav / "cam0" / "images").exists()
    calibrated = (mav / "imu0" / "data.csv").read_text(
        encoding="utf-8"
    ).splitlines()[1].split(",")
    assert float(calibrated[1]) == pytest.approx(0.0)
    assert float(calibrated[4]) == pytest.approx(0.0)

    raw = export_euroc(
        session, tmp_path / "euroc_raw", include_frames=False,
        use_calibrated=False,
    )
    raw_line = (raw / "mav0" / "imu0" / "data.csv").read_text(
        encoding="utf-8"
    ).splitlines()[1].split(",")
    assert float(raw_line[1]) == pytest.approx(10.0 * math.pi / 180.0)

    tum = export_tum(session, tmp_path / "tum", include_frames=False)
    assert (tum / "cam0" / "times.txt").is_file()
    assert (tum / "cam1" / "times.txt").is_file()
    first = (tum / "cam0" / "times.txt").read_text(
        encoding="utf-8"
    ).splitlines()[0]
    assert first.startswith("1700000000.000001000 ")


def test_export_mcap_directory_output_returns_file(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    ts_ns = 1_700_000_000_000_000_000
    _write_csv(
        session / "imu.csv",
        ["ts_ns", "ax", "ay", "az", "gx", "gy", "gz"],
        [[ts_ns, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]],
    )
    out_dir = tmp_path / "mcap_out"
    out_dir.mkdir()

    path = export_mcap(session, out_dir, include_frames=False)

    assert path == out_dir / "dataset.mcap"
    assert path.is_file()
