"""Tests for the software-only hardware/driver unlocks and QA command."""
from __future__ import annotations

import calendar
import csv
import datetime
import json
import struct
import time

import numpy as np
import pytest

from edgesyncdaq.core.config import CollectorConfig
from edgesyncdaq.core.data_writer import DataWriter
from edgesyncdaq.core.frame_storage import (
    FrameEncoder,
    ShmFramePipeline,
    open_frame_store,
)
from edgesyncdaq.core.gc_controller import GCController
from edgesyncdaq.core.hardware import gps_handler as gps_module
from edgesyncdaq.core.hardware import ubx_protocol as ubx
from edgesyncdaq.core.hardware.gps_handler import GPSHandler
from edgesyncdaq.core.offline_refine import refine_session_files
from edgesyncdaq.verify import run_qa


def _make_nav_pvt_payload(
    year=2026, month=12, day=27, hour=5, minute=0, second=1,
    valid=0x07, t_acc=5_000, nano=123_456_789, fix_type=3,
    num_sv=12, lon=1_234_567, lat=5_432_100, height=1000,
    hmsl=500, h_acc=1500, v_acc=2000,
    vel_n=100, vel_e=-200, vel_d=300, pdop=123,
):
    payload = struct.pack(
        "<IHBBBBBBIiBBBBiiiiIIiiiiiIIH",
        0, year, month, day, hour, minute, second, valid,
        t_acc, nano, fix_type, 0, 0, num_sv,
        lon, lat, height, hmsl, h_acc, v_acc,
        vel_n, vel_e, vel_d, 0, 0, 0, 0, pdop,
    )
    return payload + b"\x00" * (ubx.UBX_NAV_PVT_LENGTH - len(payload))


def _utc_base_ns():
    return calendar.timegm(
        datetime.datetime(
            2026, 12, 27, 5, 0, 1, tzinfo=datetime.timezone.utc
        ).utctimetuple()
    ) * 1_000_000_000


def test_ubx_frame_checksum_and_nav_pvt_exact_utc_ns():
    payload = _make_nav_pvt_payload()
    frame = ubx.build_frame(ubx.CLASS_NAV, ubx.NAV_PVT, payload)
    frames, rest = ubx.find_frames(b"\x00junk" + frame + b"\xB5")
    assert rest == b"\xB5"
    assert len(frames) == 1
    cls, mid, parsed, _, _ = frames[0]
    assert (cls, mid) == (ubx.CLASS_NAV, ubx.NAV_PVT)
    assert parsed == payload

    bad = bytearray(frame)
    bad[-1] ^= 0xFF
    with pytest.raises(ValueError):
        ubx.parse_frame(bytes(bad))

    rx_ns = _utc_base_ns() + 100_000_000
    fix = ubx.nav_pvt_fix_to_dict(payload, rx_ns)
    expected_utc = _utc_base_ns() + 123_456_789
    assert fix["utc_ns"] == expected_utc
    assert fix["rx_ts_ns"] == rx_ns
    assert fix["latitude"] == pytest.approx(0.54321)
    assert fix["longitude"] == pytest.approx(0.1234567)
    assert fix["t_acc_ns"] == 5_000
    assert fix["h_acc_mm"] == 1500
    assert fix["v_acc_mm"] == 2000
    assert fix["pdop"] == pytest.approx(1.23)
    assert fix["vel_n_mps"] == pytest.approx(0.1)
    assert fix["vel_e_mps"] == pytest.approx(-0.2)
    assert fix["vel_d_mps"] == pytest.approx(0.3)
    assert fix["protocol"] == "ubx"


def test_ubx_cfg_payloads_and_downgrade_constants():
    prt = ubx.cfg_prt_payload(115200, 0x03, 0x01)
    assert len(prt) == 20
    assert struct.unpack_from("<I", prt, 8)[0] == 115200
    rate = ubx.cfg_rate_payload(10)
    assert struct.unpack("<HHH", rate) == (100, 1, 0)
    msg = ubx.cfg_msg_payload(ubx.CLASS_NAV, ubx.NAV_PVT, 1)
    assert msg[0] == 0x01 and msg[1] == 0x07
    nav5 = ubx.cfg_nav5_payload("automotive")
    assert len(nav5) == 36 and nav5[2] == 4
    gnss = ubx.cfg_gnss_payload("gps_glonass")
    assert gnss is not None and gnss[3] == 7
    assert ubx.cfg_gnss_payload("default") is None


class _FakeSerialConn:
    def __init__(self, data: bytes):
        self._data = bytearray(data)
        self.timeout = 0.1
        self.is_open = True

    def read(self, n=1):
        if not self._data:
            return b""
        out = bytes(self._data[:n])
        del self._data[:n]
        return out

    def close(self):
        self.is_open = False

    def flush(self):
        pass


def test_gps_handler_reads_ubx_fix_and_stamps_sync_header(monkeypatch):
    payload = _make_nav_pvt_payload(nano=0)
    frame = ubx.build_frame(ubx.CLASS_NAV, ubx.NAV_PVT, payload)
    gps = object.__new__(GPSHandler)
    gps.serial_conn = _FakeSerialConn(b"\x00\xB5\x99" + frame)
    gps.timeout = 0.2
    gps.gps_protocol = "ubx"
    gps.gps_rate_hz = 5
    gps.baudrate = 115200
    gps.nmea_latency_offset_s = 0.0
    gps.checksum_errors = 0
    gps.ubx_frame_count = 0
    gps.fixes_parsed = 0
    gps._rx_ts_samples_ns = __import__("collections").deque(maxlen=10)
    gps._latency_samples_ns = __import__("collections").deque(maxlen=10)
    rx_ns = _utc_base_ns() + 100_000_000
    monkeypatch.setattr(
        gps_module.TimeKeeper, "get_time_ns", staticmethod(lambda: rx_ns)
    )
    fix = gps._read_ubx_fix()
    assert fix is not None
    assert fix["rx_ts_ns"] == rx_ns
    assert fix["utc_ns"] == _utc_base_ns()
    assert gps.fixes_parsed == 1
    assert len(gps._latency_samples_ns) == 1
    assert list(gps._latency_samples_ns)[0] == rx_ns - fix["utc_ns"]


def test_new_config_options_validate():
    cfg = CollectorConfig(
        gps_protocol="ubx",
        gps_baudrate=115200,
        gps_rate_hz=10,
        gps_gnss_profile="gps_glonass",
        gps_dynamic_model="automotive",
        gc_mode="freeze_disable",
        gc_thresholds=(50000, 50, 50),
        log_gc_events=True,
        frame_storage="mcap",
        storage_buffer_bytes=65536,
        fsync_mode="periodic",
        frame_worker_backend="shm_process",
        jpeg_encoder="raw_npy",
        shm_ring_slots=16,
        camera_sync_mode="lower_envelope",
        offline_refine_method="piecewise_lp",
        offline_knot_interval_s=15.0,
        offline_quantile=0.01,
    )
    data = cfg.to_dict()
    assert data["gps_rate_hz"] == 10
    assert data["frame_storage"] == "mcap"
    with pytest.raises(ValueError):
        CollectorConfig(gps_protocol="bad")
    with pytest.raises(ValueError):
        CollectorConfig(gps_rate_hz=7)
    with pytest.raises(ValueError):
        CollectorConfig(frame_storage="hdf5")


def test_gc_controller_tuned_and_freeze_modes(tmp_path):
    import gc

    original_thresholds = gc.get_threshold()
    tuned = GCController("tuned", (50000, 50, 50), True)
    tuned.start()
    assert gc.get_threshold() == (50000, 50, 50)
    gc.collect()
    stats = tuned.finish()
    assert stats["pause_count"] >= 1
    assert stats["max_pause_ns"] >= 0
    assert gc.get_threshold() == original_thresholds

    frozen = GCController("freeze_disable", (700, 10, 10), True)
    frozen.start()
    assert not gc.isenabled()
    _stats2 = frozen.finish()
    assert gc.isenabled()
    events_path = tmp_path / "gc_events.csv"
    assert frozen.write_events_csv(events_path)
    assert events_path.read_text(encoding="utf-8").startswith("start_ns,stop_ns")


def test_frame_store_backends_blob_tar_mcap(tmp_path):
    payload = b"\xff\xd8" + b"abc" * 100
    for mode, suffix in (("blob", ".bin"), ("tar", ".tar"), ("mcap", ".mcap")):
        folder = tmp_path / mode
        store = open_frame_store(mode, folder, 4096, "end")
        off1, len1 = store.append("frame_m", 1000, payload, ".jpg")
        off2, len2 = store.append("frame_m", 2000, payload + b"z", ".jpg")
        store.close()
        base = folder / ("basler_frames" + suffix)
        assert base.is_file()
        assert len1 == len(payload)
        assert len2 == len(payload) + 1
        assert off2 > off1
        reader = open_frame_store(mode, folder)
        assert reader.read_bytes("frame_m", off1, len1) == payload
        assert reader.read_bytes("frame_m", off2, len2) == payload + b"z"
        reader.close()
    dir_store = open_frame_store("directory", tmp_path / "dir")
    off, length = dir_store.append("frame_t", 3000, payload, ".jpg")
    assert (tmp_path / "dir" / "frame_t" / "3000.jpg").read_bytes() == payload
    assert off == 0 and length == len(payload)


def test_encoder_raw_npy_and_data_writer_blob_camera_columns(tmp_path):
    arr = np.arange(16, dtype=np.uint8).reshape(4, 4)
    enc = FrameEncoder(True, 70, "raw_npy")
    payload, ext = enc.encode(arr)
    assert ext == ".npy" and payload.startswith(b"\x93NUMPY")

    writer = DataWriter(
        data_dir=str(tmp_path),
        sensor_q=None,
        frame_q=None,
        diagnostics={"errors": []},
        sensor_write_buffer_size=10,
        frame_storage="blob",
        storage_buffer_bytes=4096,
        fsync_mode="end",
    )
    writer.open_sync_files()
    assert writer.save_frame_synchronously(
        "frame_m", arr, 500,
        camera_row=(0, 500, 10, False, 20),
    )
    writer.close_sync_files()
    lines = (tmp_path / "camera.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == (
        "cam_id,ts_ns,delta,is_outlier,delivery_ns,byte_offset,byte_length"
    )
    offset, length = int(lines[1].split(",")[-2]), int(lines[1].split(",")[-1])
    blob = (tmp_path / "basler_frames.bin").read_bytes()
    assert blob[offset:offset + length].startswith(b"\xff\xd8")


def test_shm_pipeline_encodes_frame_in_worker(tmp_path):
    pipeline = ShmFramePipeline(
        tmp_path, slots=2, workers=1, jpeg_encoder="opencv",
        compress_frames=True, compression_quality=60, worker_cores=(),
    )
    try:
        pipeline.start()
        arr = np.zeros((32, 32), dtype=np.uint8)
        assert pipeline.submit("frame_m", arr, 12345, (0, 12345, 1, 0, 2))
        result = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            result = pipeline.get_result(timeout=0.2)
            if result is not None:
                break
        assert result is not None
        cam_key, slot_idx, typ, ts, camera_row, payload, ext = result
        assert cam_key == "frame_m"
        assert typ == "frame_m" and ts == 12345 and ext == ".jpg"
        assert isinstance(payload, bytes) and payload.startswith(b"\xff\xd8")
        assert not pipeline.has_pending()
    finally:
        pipeline.close()


def _write_synthetic_camera(path):
    base = 1_700_000_000_123_456_789
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "cam_id", "ts_ns", "delta", "is_outlier", "delivery_ns",
        ])
        for i in range(120):
            delta = 2_000_000 + i * 100 + (i % 5) * 500_000
            sys_ns = base + i * 10_000_000 + 3_000_000
            online_ts = sys_ns - 2_000_000
            writer.writerow([
                0, online_ts, delta, 0, sys_ns - online_ts,
            ])


def test_offline_refinement_adds_columns_and_preserves_raw(tmp_path):
    camera_path = tmp_path / "camera.csv"
    _write_synthetic_camera(camera_path)
    raw_before = camera_path.read_text(encoding="utf-8").splitlines()[1].split(",")
    base = 1_700_000_000_000_000_000
    with (tmp_path / "imu.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ts_ns", "ax", "ay", "az", "gx", "gy", "gz", "latency_s"])
        for i in range(300):
            arrival = base + i * 1_000_000 + (i % 3) * 50_000
            writer.writerow([
                arrival - 2_000_000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.002,
            ])
    result = refine_session_files(str(tmp_path), "piecewise_lp", 1.0, 0.01)
    assert result is not None
    lines = camera_path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    assert "ts_refined_ns" in header and "delivery_latency_ns" in header
    first = lines[1].split(",")
    assert first[:5] == raw_before
    assert first[header.index("ts_refined_ns")] != ""
    assert first[header.index("delivery_latency_ns")] != ""
    imu_lines = (tmp_path / "imu.csv").read_text(encoding="utf-8").splitlines()
    imu_header = imu_lines[0].split(",")
    assert "ts_refined_ns" in imu_header
    assert "delivery_latency_ns" in imu_header
    assert result["imu"]["samples"] == 300
    assert result["camera"]["0"]["segments"] >= 1


def test_verify_qa_report_and_flat_metrics(tmp_path):
    session = tmp_path / "session"
    (session / "frame_m").mkdir(parents=True)
    (session / "frame_t").mkdir(parents=True)
    base = 1_700_000_000_000_000_000
    with (session / "imu.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["ts_ns", "ax", "ay", "az", "gx", "gy", "gz", "latency_s"]
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i in range(1200):
            jitter = ((i * 37) % 11 - 5) * 20.0
            writer.writerow([
                base + i * 1_000_000, jitter, jitter, 9.81 + jitter,
                0.01, 0.02, 0.03, 0.001,
            ])
    with (session / "camera.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cam_id", "ts_ns", "delta", "is_outlier", "delivery_ns"])
        writer.writerow([0, base + 1_000_000, 100, 0, 2000])
        writer.writerow([1, base + 2_000_000, 100, 0, 3000])
    (session / "frame_m" / f"{base + 1_000_000}.jpg").write_bytes(b"\xff\xd8x")
    (session / "frame_t" / f"{base + 2_000_000}.jpg").write_bytes(b"\xff\xd8x")
    with (session / "gps.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "ts_ns", "latitude", "longitude", "altitude", "altitude_units",
            "num_sats", "gps_qual", "horizontal_dil", "rx_ts_ns", "utc_ns",
            "t_acc_ns", "h_acc_mm", "v_acc_mm", "pdop",
            "vel_n_mps", "vel_e_mps", "vel_d_mps",
        ]
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerow([
            base, 1, 2, 3, "M", 10, 3, 1.1, base, base,
            1000, 1500, 2000, 1.1, 0, 0, 0,
        ])
    with (session / "board.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "ts_ns", "temp", "cpu_util", "cpu_per_core", "cpu_freq_mhz",
            "throttled", "iowait", "dirty_kb", "writeback_kb",
        ]
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerow([base, 48.0, 10.0, "5;6", 2400, 0, 0, 0, 0])
    (session / "record_summary.json").write_text(
        json.dumps({"manifest": {"config": {"frame_storage": "directory"}}}),
        encoding="utf-8",
    )
    report = run_qa(session, decode_sample_n=2)
    assert (session / "qa_report.json").is_file()
    assert report["passed"] is True, report["checks"]
    assert report["metrics"]["gps_3d_fix_coverage_percent"] == 100.0
    assert report["metrics"]["thermal_peak_c"] == 48.0
    assert "allan_ax_min_adev" in report["metrics"]
    assert report["checks"]
