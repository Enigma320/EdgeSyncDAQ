r"""End-to-end HIL and ablation integration tests for native backends.

The tests execute the compiled C++20 ``edgesyncdaqd`` and Rust
``edgesyncdaq-rs`` daemons in deterministic HIL mode for both ``directory``
and ``blob`` frame storage, validate every session with the authoritative
``scripts/verify_session.py`` tool, run offline refinement and session
readers on those sessions, exercise ``run_ablation.py --hil`` across the
three new profiles, and validate ``paper_analysis.py`` outputs.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pytest

from edgesyncdaq.core.backend_dispatch import (
    run_native_oneshot,
    wsl_command_available,
)
from edgesyncdaq.core.offline_refine import refine_session_files
from edgesyncdaq.utils.session_reader import (
    get_latest_sensor_data,
    latest_frame_path,
    read_csv_tail,
)

ROOT = Path(__file__).resolve().parents[1]
VERIFY_SCRIPT = ROOT / "scripts" / "verify_session.py"
ABLATION_SCRIPT = ROOT / "benchmarks" / "run_ablation.py"
PAPER_SCRIPT = ROOT / "benchmarks" / "paper_analysis.py"

EXPECTED_HEADERS = {
    "imu.csv": "ts_ns,ax,ay,az,gx,gy,gz,latency_s",
    "mag.csv": "ts_ns,mx_uT,my_uT,mz_uT,latency_s",
    "bmp.csv": "ts_ns,temp,pressure,latency_s",
    "gps.csv": (
        "ts_ns,latitude,longitude,altitude,altitude_units,num_sats,"
        "gps_qual,horizontal_dil,rx_ts_ns,utc_ns,t_acc_ns,h_acc_mm,"
        "v_acc_mm,pdop,vel_n_mps,vel_e_mps,vel_d_mps"
    ),
    "board.csv": (
        "ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,"
        "iowait,dirty_kb,writeback_kb"
    ),
    "camera.csv": "cam_id,ts_ns,delta,is_outlier,delivery_ns",
}
BLOB_CAMERA_HEADER = (
    "cam_id,ts_ns,delta,is_outlier,delivery_ns,byte_offset,byte_length"
)


def _native_binary(backend: str) -> Path:
    candidates = {
        "cpp": [
            ROOT / "src/native/cpp/build/edgesyncdaqd",
            ROOT / "src/native/cpp/build-release/edgesyncdaqd",
        ],
        "rust": [
            ROOT / "src/native/rust/target/release/edgesyncdaq-rs",
            ROOT / "src/native/rust/target/release/edgesyncdaqd",
        ],
    }[backend]
    for path in candidates:
        if path.is_file():
            return path
    pytest.skip(f"Native {backend} binary is not built")
    raise AssertionError("unreachable")


def _can_execute(path: Path) -> bool:
    if os.name == "nt":
        if path.read_bytes()[:4] == b"\x7fELF":
            return wsl_command_available()
        return True
    return os.access(path, os.X_OK)


def _verify(session: Path) -> Dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            str(session),
            "--json",
            "--no-figures",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(proc.stdout)
    return report


def _assert_verified_21(report: Dict[str, Any], session: Path) -> None:
    assert report["passed"] is True, report
    assert report["failures"] == 0, report
    assert report["warnings"] == 0, report
    checks = report["checks"]
    assert len(checks) == 21, f"{session}: expected 21 checks, got {len(checks)}"
    statuses = [check["status"] for check in checks]
    assert statuses.count("PASS") == 21
    assert "FAIL" not in statuses and "WARN" not in statuses


def _header(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.readline().strip()


def _cleanup_dirs(rows: Iterable[Dict[str, str]]) -> None:
    for row in rows:
        data_dir = str(row.get("data_dir", "") or "").strip()
        if data_dir and data_dir.lower() not in {"none", "null"}:
            shutil.rmtree(data_dir, ignore_errors=True)


@pytest.fixture(scope="module")
def native_sessions(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Path]:
    base = tmp_path_factory.mktemp("native_hil_sessions")
    binaries = {backend: _native_binary(backend) for backend in ("cpp", "rust")}
    for backend, path in binaries.items():
        if not _can_execute(path):
            pytest.skip(f"Cannot execute {backend} ELF binary on this host")
    sessions: Dict[str, Path] = {}
    base_config = {
        "duration": 0.5,
        "hil_simulate": True,
        "hil_seed": 12345,
        "cam1_fps_limit": 30,
        "cam2_fps_limit": 30,
        "compression_quality": 75,
        "target_imu_rate": 1000,
        "target_mag_rate": 100,
        "target_bmp_rate": 10,
        "cpu_scheduling": {"preset": "unpinned", "mlock_ram": False},
    }
    for backend in ("cpp", "rust"):
        for storage in ("directory", "blob"):
            key = f"{backend}_{storage}"
            data_dir = base / key
            config = dict(base_config)
            config["frame_storage"] = storage
            rc = run_native_oneshot(
                config,
                backend=backend,
                state_dir=base / f"state_{key}",
                data_dir=data_dir,
                hil=True,
                explicit_path=str(binaries[backend]),
                timeout=30.0,
            )
            assert rc == 0, f"{key} exited with {rc}"
            sessions[key] = data_dir
    return sessions


def test_native_hil_sessions_verify_schema_and_refinement(
    native_sessions: Dict[str, Path], tmp_path: Path
) -> None:
    for key, session in native_sessions.items():
        backend, storage = key.split("_", 1)
        expected_session_checks = _verify(session)
        _assert_verified_21(expected_session_checks, session)

        summary = json.loads(
            (session / "record_summary.json").read_text(encoding="utf-8")
        )
        assert summary["schema_version"] == "edgesyncdaq.session.v2"
        assert summary["backend"] == backend
        assert summary["cpu_scheduling"]["preset"] == "unpinned"
        assert summary["frames"]["basler_written"] > 0
        assert summary["frames"]["thermal_written"] > 0
        assert summary["sensors"]["imu_count"] > 0

        for filename, expected in EXPECTED_HEADERS.items():
            header = _header(session / filename)
            if filename == "camera.csv" and storage == "blob":
                assert header == BLOB_CAMERA_HEADER
            else:
                assert header == expected

        camera_rows: List[Tuple[int, int]] = []
        with (session / "camera.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            for row in csv.DictReader(handle):
                camera_rows.append((int(row["cam_id"]), int(row["ts_ns"])))
                if storage == "blob":
                    assert int(row["byte_length"]) > 0
        assert camera_rows
        assert camera_rows == sorted(camera_rows)

        # Session reader compatibility on every storage mode.
        imu_last = get_latest_sensor_data(str(session), "imu")
        assert {"ts_ns", "ax", "ay", "az", "gx", "gy", "gz"}.issubset(imu_last)
        gps_last = get_latest_sensor_data(str(session), "gps")
        assert {"ts_ns", "latitude", "longitude"}.issubset(gps_last)
        assert len(read_csv_tail(session / "camera.csv")) >= 2
        if storage == "directory":
            assert latest_frame_path(session / "frame_m") is not None
            assert latest_frame_path(session / "frame_t") is not None
        else:
            assert (session / "basler_frames.bin").is_file()
            assert (session / "lwir_frames.bin").is_file()
            for folder in ("frame_m", "frame_t"):
                folder_path = session / folder
                assert not any(
                    item.is_file()
                    for item in folder_path.rglob("*")
                ) if folder_path.exists() else True

        # Offline refinement compatibility on a copy of the native session.
        refined = tmp_path / f"{key}_refined"
        shutil.copytree(session, refined)
        result = refine_session_files(refined, method="sliding_hull")
        assert result is not None
        assert result["method"] == "sliding_hull"
        camera_header = _header(refined / "camera.csv")
        assert "ts_refined_ns" in camera_header
        assert "delivery_latency_ns" in camera_header
        imu_header = _header(refined / "imu.csv")
        assert "ts_refined_ns" in imu_header
        assert get_latest_sensor_data(str(refined), "imu")


def _run_profile(
    profile: str, output: Path, extra: Iterable[str] = ()
) -> List[Dict[str, str]]:
    env = dict(os.environ)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = (
        src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
    )
    cmd = [
        sys.executable,
        str(ABLATION_SCRIPT),
        "--profile",
        profile,
        "--hil",
        "--duration",
        "0.5",
        "--repetitions",
        "1",
        "--warmup",
        "0",
        "--cooldown",
        "0",
        "--no-randomize",
        "--output",
        str(output),
        *extra,
    ]
    proc = subprocess.run(
        cmd, cwd=str(ROOT), env=env, capture_output=True, text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    return rows


def test_ablation_profiles_hil_and_paper_analysis(tmp_path: Path) -> None:
    if os.name == "nt":
        for backend in ("cpp", "rust"):
            path = _native_binary(backend)
            if not _can_execute(path):
                pytest.skip(f"Cannot execute {backend} ELF binary on this host")
    for backend in ("cpp", "rust"):
        path = _native_binary(backend)
        if not _can_execute(path):
            pytest.skip(f"Cannot execute {backend} ELF binary on this host")

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    all_rows: List[Dict[str, str]] = []
    cleanup_rows: List[Dict[str, str]] = []
    try:
        runtime_rows = _run_profile(
            "runtime-backend", results_dir / "runtime.csv"
        )
        cleanup_rows.extend(runtime_rows)
        runtime_by_variant = {row["variant"]: row for row in runtime_rows}
        assert {"python", "cpp", "rust"}.issubset(runtime_by_variant)
        for variant in ("python", "cpp", "rust"):
            row = runtime_by_variant[variant]
            assert row["status"] == "ok", row
            assert row["backend"] == variant
            assert row["verify_pass"] == "True"
            assert row["verify_failures"] == "0"
            assert row["verify_warnings"] == "0"
            for field in (
                "drop_rate_percent", "jitter_p50_ms", "jitter_p95_ms",
                "jitter_p99_ms", "frame_jitter_p50_ns",
                "frame_jitter_p95_ns", "frame_jitter_p99_ns",
                "mean_cpu_percent", "peak_cpu_percent", "soc_temp_c",
                "cpu_preset", "frame_storage",
            ):
                assert field in row
                assert row[field] != "", (variant, field)
        if shutil.which("ros2") is None:
            assert runtime_by_variant["ros2"]["status"] == "skipped"

        cpu_rows = _run_profile(
            "cpu-pinning", results_dir / "cpu.csv"
        )
        cleanup_rows.extend(cpu_rows)
        assert [row["variant"] for row in cpu_rows] == [
            "unpinned", "subsystem", "hybrid_recommended", "pipeline"
        ]
        for row in cpu_rows:
            assert row["status"] == "ok", row
            assert row["backend"] == "cpp"
            assert row["cpu_preset"] == row["variant"]
            assert row["verify_pass"] == "True"

        storage_rows = _run_profile(
            "storage-backend", results_dir / "storage.csv",
            extra=["--native-backend", "both"],
        )
        cleanup_rows.extend(storage_rows)
        assert [row["variant"] for row in storage_rows] == [
            "directory:cpp", "blob:cpp", "directory:rust", "blob:rust"
        ]
        for row in storage_rows:
            assert row["status"] == "ok", row
            assert row["verify_pass"] == "True"
            variant, backend = row["variant"].split(":", 1)
            assert row["backend"] == backend
            assert row["frame_storage"] == variant
            data_dir = Path(row["data_dir"])
            summary = json.loads(
                (data_dir / "record_summary.json").read_text(encoding="utf-8")
            )
            assert summary["frames"]["basler_written"] > 0
            if variant == "blob":
                assert _header(data_dir / "camera.csv") == BLOB_CAMERA_HEADER
            else:
                assert _header(data_dir / "camera.csv") == EXPECTED_HEADERS["camera.csv"]

        all_rows.extend(runtime_rows)
        all_rows.extend(cpu_rows)
        all_rows.extend(storage_rows)
        combined = results_dir / "combined.csv"
        fieldnames = list(all_rows[0].keys())
        for row in all_rows:
            fieldnames.extend(key for key in row.keys() if key not in fieldnames)
        with combined.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

        paper_dir = tmp_path / "paper"
        env = dict(os.environ)
        src = str(ROOT / "src")
        env["PYTHONPATH"] = (
            src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
        )
        proc = subprocess.run(
            [
                sys.executable, str(PAPER_SCRIPT),
                "--input", str(combined),
                "--output", str(paper_dir),
                "--bootstrap", "50",
            ],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        for name in (
            "paper_summary.csv",
            "paper_comparisons.csv",
            "paper_tables.md",
            "paper_comparisons.md",
            "paper_tables.tex",
            "session_index.csv",
            "analysis_manifest.json",
        ):
            assert (paper_dir / name).is_file(), name
        manifest = json.loads(
            (paper_dir / "analysis_manifest.json").read_text(encoding="utf-8")
        )
        assert set(manifest["profiles"]) == {
            "runtime-backend", "cpu-pinning", "storage-backend"
        }
        assert manifest["descriptors"] > 0
        assert manifest["comparisons"] > 0
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            assert manifest["figures"] == []
        else:
            assert manifest["figures"]
            for figure in manifest["figures"]:
                assert Path(figure).is_file()
        tex = (paper_dir / "paper_tables.tex").read_text(encoding="utf-8")
        for marker in (
            r"\begin{table}", r"\toprule", r"\midrule",
            r"\bottomrule", r"\begin{tabular}", r"\end{tabular}",
            r"\caption{", r"\label{tab:ablation_", r"[95\% CI]",
        ):
            assert marker in tex, marker
        assert "\\\\caption" not in tex
        with (paper_dir / "paper_comparisons.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            comparisons = list(csv.DictReader(handle))
        controls = {
            (row["profile"], row["variant"]): row["control"]
            for row in comparisons
        }
        assert controls.get(("runtime-backend", "cpp")) == "python"
        assert controls.get(("runtime-backend", "rust")) == "python"
        assert any(
            profile == "cpu-pinning" and control == "unpinned"
            for (profile, _variant), control in controls.items()
        )
        assert controls.get(("storage-backend", "blob:cpp")) == "directory:cpp"
        assert controls.get(("storage-backend", "blob:rust")) == "directory:rust"
        assert not any(
            variant.startswith("directory:")
            for (_profile, variant) in controls
        )
    finally:
        _cleanup_dirs(cleanup_rows)


def test_profile_variants_support_native_backend_selection() -> None:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import run_ablation  # type: ignore

    runtime = run_ablation.profile_variants("runtime-backend")
    assert [name for name, _ in runtime] == [
        "python", "cpp", "rust", "ros2"
    ]
    rust_variants = run_ablation.profile_variants("cpu-pinning", "rust")
    assert [name for name, _ in rust_variants] == [
        "unpinned", "subsystem", "hybrid_recommended", "pipeline"
    ]
    for _name, overrides in rust_variants:
        assert overrides["backend"] == "rust"
    both_variants = run_ablation.profile_variants(
        "cpu-pinning", "both"
    )
    assert len(both_variants) == 8
    assert {overrides["backend"] for _name, overrides in both_variants} == {
        "cpp", "rust"
    }
    storage_both = run_ablation.profile_variants(
        "storage-backend", "both"
    )
    assert [name for name, _ in storage_both] == [
        "directory:cpp", "blob:cpp", "directory:rust", "blob:rust"
    ]
