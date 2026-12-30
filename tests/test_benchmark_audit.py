r"""Regression tests for benchmark fairness and paper-analysis controls."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
if str(BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS))

import paper_analysis as pa  # noqa: E402
import run_ablation  # noqa: E402
import run_ros2_comparison  # noqa: E402


def test_ablation_baseline_rates_match_study_protocol():
    assert run_ablation.ABLATION_CONFIG["target_imu_rate"] == 1000
    assert run_ablation.ABLATION_CONFIG["target_mag_rate"] == 100
    assert run_ablation.ABLATION_CONFIG["target_bmp_rate"] == 25
    assert run_ablation.ABLATION_CONFIG["target_gps_rate"] == 5
    assert run_ablation.ABLATION_CONFIG["gps_rate_hz"] == 5
    assert run_ablation.ABLATION_CONFIG["cam1_fps_limit"] == 30
    assert run_ablation.ABLATION_CONFIG["cam2_fps_limit"] == 30


def test_ros2_trial_dispatches_to_real_bridge_runner(monkeypatch, tmp_path):
    seen = {}

    def fake_run_condition(
        condition, target_fps, trial, duration, data_root, results_dir,
        python_exe, config_override=None,
    ):
        seen["condition"] = condition
        seen["duration"] = duration
        seen["override"] = config_override
        return {
            "status": "ok", "error": "", "duration_s": duration,
            "flush_seconds": 0.1, "disk_sync_seconds": 0.2,
            "payload_bytes": 2048, "cpu_mean_percent": 12.5,
            "cpu_p95_percent": 18.0, "rss_mean_mb": 40.0,
            "rss_max_mb": 45.0, "soc_temp_mean_c": 50.0,
            "soc_temp_max_c": 55.0, "published_basler_frames": 10,
            "published_lwir_frames": 9, "basler_frames": 9,
            "lwir_frames": 9, "frames_dropped": 1,
            "frames_queue_dropped": 0, "imu_mean_hz": 999.0,
            "imu_p50_jitter_ns": 1_000_000.0,
            "imu_p95_jitter_ns": 2_000_000.0,
            "imu_p99_jitter_ns": 2_500_000.0,
            "imu_p999_jitter_ns": 3_000_000.0,
            "frame_jitter_p50_ns": 500_000.0,
            "frame_jitter_p95_ns": 900_000.0,
            "frame_jitter_p99_ns": 1_000_000.0,
            "sensors_dropped": 3, "cam1_grab_failures": 2,
        }

    monkeypatch.setattr(run_ablation.shutil, "which", lambda _name: "/usr/bin/ros2")
    monkeypatch.setattr(
        run_ablation.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(run_ros2_comparison, "run_condition", fake_run_condition)
    monkeypatch.setattr(
        run_ablation.tempfile, "mkdtemp",
        lambda **_kwargs: str(tmp_path / "ros2_root"),
    )

    config = dict(run_ablation.ABLATION_CONFIG)
    config.update({"backend": "ros2", "duration": 2.0})
    result = {field: None for field in run_ablation.FIELDS}
    row = run_ablation._run_ros2_trial(result, config, trial=1)

    assert seen["condition"]["system"] == "ros2"
    assert seen["condition"]["storage"] == "sqlite3"
    assert seen["override"]["target_bmp_rate"] == 25
    assert seen["override"]["gps_rate_hz"] == 5
    assert row["status"] == "ok"
    assert row["backend"] == "ros2"
    assert row["frame_m_enqueued"] == 10
    assert row["frame_t_enqueued"] == 9
    assert row["frames_dropped"] == 1
    assert math.isclose(row["jitter_p50_ms"], 1.0)
    assert math.isclose(row["jitter_p95_ms"], 2.0)
    assert math.isclose(row["jitter_p99_ms"], 2.5)
    assert math.isclose(row["jitter_p999_ms"], 3.0)
    assert math.isclose(row["frame_jitter_p99_ns"], 1_000_000.0)
    assert row["sensors_dropped"] == 3
    assert row["cam1_grab_failures"] == 2
    assert row["total_bytes_saved"] == 2048
    assert math.isclose(row["effective_output_mib_s"], 2048 / 1024 ** 2 / 2.0)


def test_ros2_hil_trial_is_skipped_without_hardware(monkeypatch):
    monkeypatch.setattr(run_ablation.shutil, "which", lambda _name: "/usr/bin/ros2")
    monkeypatch.setattr(
        run_ablation.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=0),
    )
    result = {field: None for field in run_ablation.FIELDS}
    config = dict(run_ablation.ABLATION_CONFIG)
    config.update({"backend": "ros2", "hil_simulate": True, "duration": 1.0})
    row = run_ablation._run_ros2_trial(result, config, trial=1)
    assert row["status"] == "skipped"
    assert "--hil" in row["error"]


def test_control_resolution_for_grouped_variants():
    colon = {
        "unpinned:cpp": [1.0, 2.0, 3.0],
        "pipeline:cpp": [2.0, 3.0, 4.0],
        "unpinned:rust": [1.0, 1.0, 1.0],
        "pipeline:rust": [1.0, 1.0, 1.0],
    }
    assert pa._resolve_control("pipeline:cpp", "unpinned", colon) == "unpinned:cpp"
    assert pa._resolve_control("pipeline:rust", "unpinned", colon) == "unpinned:rust"
    assert pa._resolve_control("unpinned:cpp", "unpinned", colon) is None
    underscore = {
        "cpp_unpinned": [1.0, 2.0, 3.0],
        "cpp_pipeline": [2.0, 3.0, 4.0],
        "unpinned_rust": [1.0, 2.0, 2.0],
        "pipeline_rust": [2.0, 2.0, 3.0],
    }
    assert pa._resolve_control("cpp_pipeline", "unpinned", underscore) == "cpp_unpinned"
    assert (
        pa._resolve_control("pipeline_rust", "unpinned", underscore)
        == "unpinned_rust"
    )


def test_paper_analysis_handles_zero_variance_and_cpp_rust_pairing(tmp_path):
    rows = []
    for variant in ("python", "cpp", "rust"):
        for trial in (1, 2, 3):
            rows.append({
                "profile": "runtime-backend",
                "variant": variant,
                "status": "ok",
                "trial": trial,
                "drop_rate_percent": 0.0,
                "mean_cpu_percent": 10.0 if variant == "python" else 20.0 + trial,
            })
    for variant in ("unpinned:cpp", "pipeline:cpp", "unpinned:rust", "pipeline:rust"):
        for trial in (1, 2, 3):
            rows.append({
                "profile": "cpu-pinning",
                "variant": variant,
                "status": "ok",
                "trial": trial,
                "drop_rate_percent": 0.0,
                "mean_cpu_percent": 15.0 if "unpinned" in variant else 25.0 + trial,
            })
    analysis = pa.analyze(
        rows, fields=list(rows[0].keys()), controls=pa.DEFAULT_CONTROLS,
        n_boot=50,
    )
    for comparison in analysis["comparisons"]:
        assert math.isfinite(comparison["p_raw"])
        assert math.isfinite(comparison["p_holm"])
        assert math.isfinite(comparison["cliffs_delta"])
        assert comparison["control"] != comparison["variant"]
    runtime = {
        (c["variant"], c["control"])
        for c in analysis["comparisons"]
        if c["profile"] == "runtime-backend"
    }
    assert ("cpp", "python") in runtime
    assert ("rust", "python") in runtime
    assert ("rust", "cpp") in runtime
    pinning = {
        (c["variant"], c["control"])
        for c in analysis["comparisons"]
        if c["profile"] == "cpu-pinning"
    }
    assert ("pipeline:cpp", "unpinned:cpp") in pinning
    assert ("pipeline:rust", "unpinned:rust") in pinning

    out = tmp_path / "paper"
    pa.write_tables(analysis, out)
    tex = (out / "paper_tables.tex").read_text(encoding="utf-8")
    assert "nan" not in tex.lower()
    assert "None" not in tex
    assert r"\toprule" in tex and r"\bottomrule" in tex
    assert "Mean CPU (\\%)" in tex
    assert r"\label{tab:ablation_cpu_pinning}" in tex


def test_camera_delta_std_uses_detrended_jitter(tmp_path, monkeypatch):
    session = tmp_path / "session"
    (session / "frame_m").mkdir(parents=True)
    (session / "frame_t").mkdir(parents=True)
    rows = ["cam_id,ts_ns,delta,is_outlier,delivery_ns"]
    base = 1_700_000_000_000_000_000
    for i in range(20):
        ts = base + i * 33_333_333
        delta = 1_000_000 + i * 50_000 + (i % 2) * 2_000
        rows.append(f"0,{ts},{delta},0,0")
    (session / "camera.csv").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )
    (session / "record_summary.json").write_text(
        json.dumps({
            "frames": {
                "basler_enqueued": 0, "thermal_enqueued": 0,
                "basler_written": 0, "thermal_written": 0,
            },
            "sensors": {},
            "data_quality": {},
        }),
        encoding="utf-8",
    )
    stats = run_ablation.camera_delta_stats(session, cam_id=0)
    assert stats["jitter_std"] < stats["std"]
    monkeypatch.setattr(
        run_ablation, "verify_session_result", lambda _dir: (True, 0, 0)
    )
    result = {field: None for field in run_ablation.FIELDS}
    run_ablation.apply_session_metrics(
        result, session, 1.0, {"frame_storage": "directory"}
    )
    assert result["camera_delta_std_ns"] == stats["jitter_std"]
    assert result["camera_delta_std_raw_ns"] == stats["std"]


def test_paper_analysis_keeps_rust_cpp_and_rust_python_comparisons():
    rows = []
    for variant in ("python", "cpp", "rust"):
        for trial in (1, 2, 3):
            rows.append({
                "profile": "runtime-backend",
                "variant": variant,
                "status": "ok",
                "trial": trial,
                "mean_cpu_percent": 10.0 + trial,
            })
    analysis = pa.analyze(
        rows, metrics=["mean_cpu_percent"],
        controls={"runtime-backend": "python"}, n_boot=50,
    )
    pairs = [
        (item["variant"], item["control"])
        for item in analysis["comparisons"]
        if item["profile"] == "runtime-backend"
    ]
    assert ("rust", "cpp") in pairs
    assert ("rust", "python") in pairs
    assert pairs.index(("rust", "cpp")) < pairs.index(("rust", "python"))


def test_ros2_analyze_session_metric_parity(tmp_path):
    session = tmp_path / "ros2"
    (session / "bag").mkdir(parents=True)
    (session / "record_summary.json").write_text(
        json.dumps({
            "frames": {
                "basler_captured": 10, "thermal_captured": 9,
                "basler_written": 8, "thermal_written": 8,
                "dropped": 3, "queue_dropped": 1,
                "basler_grab_failures": 2,
            },
            "sensors": {
                "imu_count": 100, "sensors_dropped": 4,
                "imu_write_drops": 1,
            },
        }),
        encoding="utf-8",
    )
    base = 1_700_000_000_000_000_000
    stamps = [
        base + i * 1_000_000 + (50_000 if i % 5 == 0 else 0)
        for i in range(30)
    ]
    lines = ["ts_ns,ax,ay,az,gx,gy,gz,latency_s"]
    lines.extend(f"{ts},0,0,1,0,0,0,0.001" for ts in stamps)
    (session / "imu.csv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    result = run_ros2_comparison.analyze_session(session)
    assert result["published_basler_frames"] == 10
    assert result["published_lwir_frames"] == 9
    assert result["frames_dropped"] == 3
    assert result["frames_queue_dropped"] == 1
    assert result["sensors_dropped"] == 4
    assert result["cam1_grab_failures"] == 2
    for key in (
        "imu_p50_jitter_ns", "imu_p95_jitter_ns", "imu_p99_jitter_ns",
        "imu_p999_jitter_ns", "imu_mean_hz",
    ):
        assert key in result and result[key] is not None, key
    jitter = run_ros2_comparison._frame_interval_jitter_ns({
        "/camera/frame_m": [0, 33_000_000, 68_000_000],
        "/camera/frame_t": [0, 34_000_000, 67_000_000],
    })
    assert jitter["p50"] > 0
    assert jitter["p99"] >= jitter["p50"]
