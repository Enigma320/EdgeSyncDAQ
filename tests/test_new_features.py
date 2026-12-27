"""Tests for the manifest, dry-run/preflight, verify_session, and paper scripts."""

import csv
import hashlib
import importlib.util
import json
import pathlib
import sys
from unittest import mock

import pytest

import edgesyncdaq.core.data_collector as dc_module
from edgesyncdaq.core.data_writer import _SENSOR_FILES, DataWriter
from edgesyncdaq.core.manifest import MANIFEST_SCHEMA_VERSION, build_session_manifest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE_NS = 1_700_000_000_000_000_000


# ----------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------

def test_build_session_manifest_has_required_fields():
    manifest = build_session_manifest(
        config={"duration": 5, "safe_mode": True},
        hardware={"basler": {"serial": "123", "timestamp_tick_frequency_hz": 1e8}},
        preflight={"all_passed": True, "results": []},
        summary={"temperature": {"start": 40.0, "end": 45.0, "avg": 42.0}},
        data_dir="/tmp/session",
    )
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["config"]["duration"] == 5
    assert manifest["hardware"]["basler"]["serial"] == "123"
    assert manifest["preflight"]["all_passed"] is True
    assert manifest["temperature"]["soc_start_c"] == 40.0
    assert manifest["temperature"]["soc_end_c"] == 45.0
    assert "git" in manifest["software"]
    assert "packages" in manifest["software"]
    assert "python" in manifest["host"]
    assert "sd_card" in manifest["storage"]
    json.dumps(manifest)


# ----------------------------------------------------------------------
# Safe mode, preflight, dry run, manifest in record_summary
# ----------------------------------------------------------------------

def _off_config(tmp_path, **overrides):
    cfg = {
        "duration": 0.1,
        "enable_basler_cam": False,
        "enable_thermal_cam": False,
        "enable_imu": False,
        "enable_mag": False,
        "enable_bmp": False,
        "enable_gps": False,
        "enable_board_temperature": False,
        "enable_cpu_monitor": False,
        "ensure_gps_lock": False,
        "starting_delay": 0,
        "safe_mode": True,
        "dry_run": False,
        "background_save_mode": "enabled",
        "max_flush_interval": None,
    }
    cfg.update(overrides)
    return cfg


def test_preflight_passes_and_manifest_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(dc_module, "DATA_DIR", str(tmp_path / "data"))
    report = {
        "all_passed": True,
        "has_failures": False,
        "failures": [],
        "warnings": [],
        "counts": {"PASS": 7, "WARN": 0, "FAIL": 0, "SKIP": 0},
        "results": [],
    }
    preflight = mock.Mock(return_value=report)
    monkeypatch.setattr(
        "edgesyncdaq.core.preflight.run_preflight_check", preflight
    )
    collector = dc_module.DataCollector(**_off_config(tmp_path))
    collector.open()
    assert preflight.call_count == 1
    assert collector.safe_mode is True
    assert collector.start_async() is True
    collector.stop_async()

    summary_path = pathlib.Path(collector.data_dir) / "record_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert summary["preflight"]["all_passed"] is True
    assert summary["manifest"]["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert summary["manifest"]["preflight"]["all_passed"] is True
    assert summary["manifest"]["config"]["safe_mode"] is True
    assert "git" in summary["manifest"]["software"]
    assert "packages" in summary["manifest"]["software"]
    rec = summary["frames"]["reconciliation"]
    assert rec["ok"] is True
    assert "basler_write_failures" in summary["frames"]
    assert "imu_partial_drain_bursts" in summary["sensors"]


def test_preflight_failure_blocks_start(tmp_path, monkeypatch):
    monkeypatch.setattr(dc_module, "DATA_DIR", str(tmp_path / "data"))
    report = {
        "all_passed": False,
        "has_failures": True,
        "failures": [
            {
                "device": "basler",
                "label": "Basler",
                "summary": "camera not found",
            }
        ],
        "warnings": [],
        "results": [],
        "counts": {"PASS": 0, "WARN": 0, "FAIL": 1, "SKIP": 0},
    }
    monkeypatch.setattr(
        "edgesyncdaq.core.preflight.run_preflight_check",
        lambda cfg: report,
    )
    with pytest.raises(RuntimeError, match="Preflight check failed"):
        dc_module.DataCollector(**_off_config(tmp_path)).open()


def test_dry_run_writes_summary_but_no_payload_files(tmp_path, monkeypatch):
    monkeypatch.setattr(dc_module, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(
        "edgesyncdaq.core.preflight.run_preflight_check",
        lambda cfg: {
            "all_passed": True,
            "has_failures": False,
            "failures": [],
            "warnings": [],
            "results": [],
        },
    )
    collector = dc_module.DataCollector(
        **_off_config(tmp_path, dry_run=True)
    )
    collector.open()

    # Feed frames and sensors without starting producer threads.
    collector.dry_run = True
    collector.background_save_mode = "enabled"
    collector.frame_q = collector.frame_q or None
    image = mock.Mock()
    image.nbytes = 1000
    assert collector._save_frame_procedure("frame_m", image, 123) is True
    collector._save_sensor_procedure("imu_batch", [(1, 2, 3, 4, 5, 6, 7, 0)])
    assert collector.dry_run is True
    assert collector.diag.data["frame_m_count"] == 1
    assert collector.diag.data["dry_run_frame_m_bytes"] == 1000
    assert collector.diag.data["imu_count"] == 1

    # Run the real start/stop with the dry-run count calls stubbed above.
    assert collector.start_async() is True
    collector.stop_async()

    session = pathlib.Path(collector.data_dir)
    summary = json.loads((session / "record_summary.json").read_text(encoding="utf-8"))
    assert summary["dry_run"]["enabled"] is True
    # No payload files or frame folders were written.
    assert not (session / "imu.csv").exists()
    assert not (session / "camera.csv").exists()
    assert not (session / "frame_m").exists()
    assert not (session / "frame_t").exists()


# ----------------------------------------------------------------------
# Integrity counters
# ----------------------------------------------------------------------

def test_frame_write_failure_counted_per_camera(tmp_path):
    diag = {
        "errors": [],
        "frames_dropped": 0,
        "frame_m_write_failures": 0,
        "frame_t_write_failures": 0,
        "write_count": 0,
        "frame_m_written": 0,
        "frame_t_written": 0,
    }
    frame_q = __import__("queue").Queue()
    writer = DataWriter(
        data_dir=str(tmp_path),
        sensor_q=None,
        frame_q=frame_q,
        diagnostics=diag,
        sensor_write_buffer_size=10,
    )

    def fail(typ, data, ts):
        raise OSError("disk full")

    writer._save_frame = fail
    frame_q.put(("frame_m", object(), 1, None))
    frame_q.put(None)
    writer.producers_done.set()
    writer.frame_saver_loop(__import__("threading").Event())

    assert diag["frames_dropped"] == 1
    assert diag["frame_m_write_failures"] == 1
    assert diag["frame_t_write_failures"] == 0


# ----------------------------------------------------------------------
# verify_session.py
# ----------------------------------------------------------------------

def _load_script(name, filename):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_session(session: pathlib.Path, start_s: float, end_s: float):
    session.mkdir(parents=True, exist_ok=True)
    (session / "frame_m").mkdir()
    (session / "frame_t").mkdir()
    (session / "frame_m" / "1.jpg").write_bytes(b"x")
    (session / "frame_m" / "2.jpg").write_bytes(b"x")
    (session / "frame_t" / "3.jpg").write_bytes(b"x")
    summary = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "manifest": {"schema_version": MANIFEST_SCHEMA_VERSION},
        "dry_run": {"enabled": False},
        "record": {"start_timestamp": start_s, "end_timestamp": end_s},
        "frames": {
            "basler_enqueued": 2,
            "thermal_enqueued": 1,
            "basler_written": 2,
            "thermal_written": 1,
            "written_total": 3,
            "reconciliation": {
                "save_mode": "enabled",
                "enqueued": 3,
                "written": 3,
                "ok": True,
            },
        },
        "sensors": {
            "imu_count": 2,
            "mag_count": 1,
            "bmp_count": 1,
            "gps_count": 1,
            "board_count": 1,
        },
    }
    (session / "record_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    base = int(start_s * 1e9)
    rows = {
        "camera": [
            [0, base + 1_000_000, 10, 0, 20],
            [0, base + 2_000_000, 10, 0, 20],
            [1, base + 3_000_000, 10, 0, 20],
        ],
        "imu": [
            [base + 1_000_000, 0, 0, 1, 0, 0, 0, 0.001],
            [base + 2_000_000, 0, 0, 1, 0, 0, 0, 0.001],
        ],
        "mag": [[base + 1_500_000, 1, 2, 3, 0.001]],
        "bmp": [[base + 1_600_000, 20.0, 1013.0, 100.0]],
        "gps": [[base + 1_700_000, 35.0, 51.0, 120.0, "M", 8, 1, 0.9,
                 base + 1_700_000, base + 700_000]],
        "board": [[base + 1_800_000, 45.0, 10.0, "5;6", 1500.0, "0x0", 0.1,
                   0, 0]],
    }
    for typ, (filename, header) in _SENSOR_FILES.items():
        with open(session / filename, "w", encoding="utf-8", newline="") as handle:
            handle.write(header)
            writer = csv.writer(handle, lineterminator="\n")
            for row in rows[typ]:
                writer.writerow(row)


def test_verify_session_passes_and_detects_duplicate_timestamps(tmp_path):
    verify = _load_script("verify_session", "verify_session.py")
    session = tmp_path / "session"
    _make_session(session, BASE_NS / 1e9, BASE_NS / 1e9 + 5.0)

    report = verify.verify_session(session)
    assert report["passed"] is True, report["checks"]

    # Duplicate IMU timestamp must fail.
    imu_path = session / "imu.csv"
    lines = imu_path.read_text(encoding="utf-8").splitlines()
    parts = lines[2].split(",")
    parts[0] = lines[1].split(",")[0]
    lines[2] = ",".join(parts)
    imu_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = verify.verify_session(session)
    assert report["passed"] is False
    failed = {c["name"] for c in report["checks"] if c["status"] == "FAIL"}
    assert "duplicate_ts_imu" in failed

    # Frame mismatch must fail.
    (session / "frame_m" / "extra.jpg").write_bytes(b"x")
    report = verify.verify_session(session)
    failed = {c["name"] for c in report["checks"] if c["status"] == "FAIL"}
    assert "frame_m_frame_match" in failed


def test_verify_session_cli_json(tmp_path, capsys):
    verify = _load_script("verify_session", "verify_session.py")
    session = tmp_path / "session"
    _make_session(session, BASE_NS / 1e9, BASE_NS / 1e9 + 5.0)
    code = verify.main([str(session), "--json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["passed"] is True


# ----------------------------------------------------------------------
# Daemon history hash
# ----------------------------------------------------------------------

def test_history_record_includes_data_dir_and_summary_hash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("collector_daemon", None)
    import collector_daemon
    daemon = object.__new__(collector_daemon.PersistentCollector)
    session = tmp_path / "session"
    session.mkdir()
    summary = session / "record_summary.json"
    summary.write_text('{"ok": true}', encoding="utf-8")
    daemon.collector = mock.Mock()
    daemon.collector.data_dir = str(session)

    record = daemon._history_record({"frame_m_count": 2, "elapsed_time": 1.0})

    assert record["Data Dir"] == str(session)
    assert record["Summary SHA256"] == hashlib.sha256(
        summary.read_bytes()
    ).hexdigest()
    sys.modules.pop("collector_daemon", None)


# ----------------------------------------------------------------------
# Paper analysis
# ----------------------------------------------------------------------

def test_paper_stats_functions():
    paper = _load_script("paper_analysis", "../benchmarks/paper_analysis.py")
    assert paper.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx(
        [0.03, 0.06, 0.06]
    )
    assert paper.cliffs_delta([3, 4, 5], [1, 2, 3]) == pytest.approx(8 / 9)
    result = paper.mann_whitney_u([10, 11, 12, 13], [1, 2, 3, 4])
    assert result["p"] < 0.05
    ci = paper.median_ci([1, 2, 3, 4, 5, 6], n_boot=200, seed=1)
    assert ci[0] <= 3.5 <= ci[1]
    desc = paper.descriptive([1, 2, 3, 4], n_boot=100)
    assert desc["median"] == 2.5
    assert desc["iqr"] == 1.5


def test_paper_analysis_cli_writes_tables(tmp_path):
    paper = _load_script("paper_analysis", "../benchmarks/paper_analysis.py")
    input_csv = tmp_path / "results.csv"
    fields = [
        "profile", "variant", "trial", "status", "mean_write_fps",
        "drop_rate_percent", "effective_output_mib_s", "data_dir",
    ]
    rows = []
    for trial in range(4):
        rows.append([ "sync-estimator", "raw", trial, "ok",
                      10 + trial, 5 - trial * 0.5, 20 + trial, str(tmp_path) ])
        rows.append([ "sync-estimator", "ma", trial, "ok",
                      12 + trial, 1 - trial * 0.1, 24 + trial, str(tmp_path) ])
    with open(input_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)

    output = tmp_path / "out"
    code = paper.main([
        "--input", str(input_csv), "--output", str(output),
        "--bootstrap", "100",
    ])
    assert code == 0
    assert (output / "paper_summary.csv").is_file()
    assert (output / "paper_comparisons.csv").is_file()
    assert (output / "paper_tables.md").is_file()
    assert (output / "paper_comparisons.md").is_file()
    assert (output / "session_index.csv").is_file()
    manifest = json.loads((output / "analysis_manifest.json").read_text())
    assert manifest["rows"] == 8
    assert manifest["profiles"] == ["sync-estimator"]
    # Figures are generated when matplotlib is available.
    try:
        import matplotlib  # noqa: F401
        assert len(manifest["figures"]) >= 1
        for figure in manifest["figures"]:
            assert pathlib.Path(figure).is_file()
    except ImportError:
        assert manifest["figures"] == []

    with open(output / "paper_comparisons.csv", encoding="utf-8") as handle:
        comparisons = list(csv.DictReader(handle))
    assert len(comparisons) >= 1
    assert comparisons[0]["variant"] == "ma"
    assert comparisons[0]["control"] == "raw"
    assert float(comparisons[0]["p_holm"]) <= 1.0
