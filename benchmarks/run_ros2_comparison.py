#!/usr/bin/env python3
r"""Controlled EdgeSyncDAQ vs ROS 2 rosbag2 comparison on Raspberry Pi 5.

Runs identical hardware workloads through EdgeSyncDAQ and ROS 2 rosbag2
configurations with external 1 Hz telemetry, thermal preconditioning,
page-cache settling, and interleaved trials.
"""
from __future__ import annotations

import argparse
import csv
import json
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from page_cache import sync_disks, wait_for_page_cache_settle
except Exception:
    def sync_disks():
        return None

    def wait_for_page_cache_settle(*_args, **_kwargs):
        return True

from telemetry_monitor import summarize_telemetry

FIELDS = [
    "timestamp_utc", "trial", "condition", "system", "storage", "qos",
    "compression", "target_fps", "duration_s", "status", "error",
    "cpu_mean_percent", "cpu_p95_percent", "rss_mean_mb", "rss_max_mb",
    "soc_temp_mean_c", "soc_temp_max_c", "throttled_any", "throttled_max",
    "sectors_written_delta", "write_amplification", "payload_bytes",
    "sector_write_mib_s", "disk_sync_seconds", "flush_seconds",
    "cold_start_s", "imu_p50_jitter_ns", "imu_p95_jitter_ns",
    "imu_p99_jitter_ns", "imu_p999_jitter_ns", "imu_mean_hz",
    "imu_count", "frame_jitter_p50_ns", "frame_jitter_p95_ns",
    "frame_jitter_p99_ns", "sensors_dropped", "cam1_grab_failures",
    "published_imu_count", "published_basler_frames",
    "published_lwir_frames", "camera_drops", "frames_dropped",
    "frames_queue_dropped", "basler_frames", "lwir_frames", "data_dir",
]


def _read_temperature() -> Optional[float]:
    try:
        value = float(
            Path("/sys/class/thermal/thermal_zone0/temp")
            .read_text(encoding="ascii").strip()
        )
    except (OSError, ValueError):
        return None
    return value / 1000.0 if value > 1000 else value


def wait_for_cool_start(target_c: float = 45.0, timeout_s: float = 300.0) -> bool:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        temp = _read_temperature()
        if temp is None or temp <= target_c:
            return True
        time.sleep(5.0)
    return False


def base_config(target_fps: float, duration: float, storage: str) -> Dict[str, Any]:
    from edgesyncdaq.core.config import CollectorConfig

    cfg = CollectorConfig().to_dict()
    cfg.update({
        "duration": float(duration),
        "cam1_fps_limit": float(target_fps),
        "cam2_fps_limit": float(target_fps),
        "frame_storage": storage,
        "gc_mode": "freeze_disable",
        "pin_threads": True,
        "frame_worker_backend": "thread",
        "safe_mode": False,
        "ensure_gps_lock": False,
        "target_imu_rate": 1000,
        "target_mag_rate": 100,
        "target_bmp_rate": 25,
        "target_gps_rate": 5,
        "gps_rate_hz": 5,
    })
    return cfg


def edge_conditions(storages: List[str]) -> List[Dict[str, str]]:
    return [
        {"name": f"edgesyncdaq_{storage}", "system": "edgesyncdaq", "storage": storage}
        for storage in storages
    ]


def ros2_conditions(
    storage_ids: List[str],
    qos_modes: List[str],
    compressions: List[str],
) -> List[Dict[str, str]]:
    conditions = []
    for storage in storage_ids:
        for qos in qos_modes:
            for compression in compressions:
                conditions.append({
                    "name": f"ros2_{storage}_{qos}_{compression}",
                    "system": "ros2",
                    "storage": storage,
                    "qos": qos,
                    "compression": compression,
                })
    # Only the uncompressed variant is required for both QoS modes. Keep
    # zstd as an additional comparison option.
    return conditions


def _find_latest_session(data_root: Path, since: float) -> Optional[Path]:
    candidates = []
    if data_root.is_dir():
        for child in data_root.iterdir():
            if child.is_dir() and child.stat().st_mtime >= since - 1.0:
                candidates.append(child)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _gap_jitter_stats_ns(timestamps: List[int]) -> Dict[str, float]:
    """Return gap-deviation percentiles and mean sample rate from stamps."""
    if len(timestamps) < 2:
        return {}
    ordered = sorted(int(ts) for ts in timestamps)
    gaps = [b - a for a, b in zip(ordered, ordered[1:]) if b >= a]
    if not gaps:
        return {}
    median_gap = statistics.median(gaps)
    ordered_dev = sorted(abs(gap - median_gap) for gap in gaps)

    def pct(q: float) -> float:
        pos = (len(ordered_dev) - 1) * q
        lo = int(pos)
        hi = min(len(ordered_dev) - 1, lo + 1)
        frac = pos - lo
        return float(
            ordered_dev[lo] * (1.0 - frac)
            + ordered_dev[hi] * frac
        )

    result = {
        "p50": pct(0.50),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "p999": pct(0.999),
    }
    mean_gap = sum(gaps) / len(gaps)
    if mean_gap > 0:
        result["mean_hz"] = 1e9 / mean_gap
    return result


def _frame_interval_jitter_ns(per_topic: Dict[str, List[int]]) -> Dict[str, float]:
    """Return inter-frame jitter percentiles across camera streams."""
    residuals: List[int] = []
    for stamps in per_topic.values():
        ordered = sorted(int(ts) for ts in stamps)
        intervals = [b - a for a, b in zip(ordered, ordered[1:])]
        if not intervals:
            continue
        reference = statistics.median(intervals)
        residuals.extend(abs(item - reference) for item in intervals)
    if not residuals:
        return {}
    ordered_res = sorted(residuals)

    def pct(q: float) -> float:
        pos = (len(ordered_res) - 1) * q
        lo = int(pos)
        hi = min(len(ordered_res) - 1, lo + 1)
        frac = pos - lo
        return float(
            ordered_res[lo] * (1.0 - frac)
            + ordered_res[hi] * frac
        )

    return {"p50": pct(0.50), "p95": pct(0.95), "p99": pct(0.99)}


def analyze_session(session: Optional[Path]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if session is None or not session.is_dir():
        return result
    payload = 0
    for path in session.rglob("*"):
        if path.is_file():
            try:
                payload += path.stat().st_size
            except OSError:
                pass
    result["payload_bytes"] = payload

    # Locate a rosbag2 directory for ROS 2 sessions.
    bag_dir = None
    if (session / "bag").is_dir():
        bag_dir = session / "bag"
    elif session.name == "bag" and session.is_dir():
        bag_dir = session
    elif (session / "metadata.yaml").is_file():
        bag_dir = session

    summary: Dict[str, Any] = {}
    summary_path = session / "record_summary.json"
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            summary = loaded if isinstance(loaded, dict) else {}
        except Exception:
            summary = {}
    frames = (
        summary.get("frames")
        if isinstance(summary.get("frames"), dict)
        else {}
    )
    if frames:
        result["basler_frames"] = frames.get("basler_written", frames.get("basler_enqueued"))
        result["lwir_frames"] = frames.get("thermal_written", frames.get("thermal_enqueued"))
        result["frames_dropped"] = frames.get(
            "dropped", frames.get("frames_dropped")
        )
        result["frames_queue_dropped"] = frames.get(
            "queue_dropped", frames.get("frames_queue_dropped")
        )
        result["camera_drops"] = (
            (result["frames_dropped"] or 0)
            + (result["frames_queue_dropped"] or 0)
        )
        sensors = (
            summary.get("sensors")
            if isinstance(summary, dict)
            and isinstance(summary.get("sensors"), dict)
            else {}
        )
        result["imu_count"] = sensors.get("imu_count")
        result["sensors_dropped"] = sensors.get(
            "sensors_dropped", sensors.get("imu_write_drops", 0)
        )
        result["cam1_grab_failures"] = frames.get(
            "basler_grab_failures", 0
        )
    imu_path = session / "imu.csv"
    imu_timestamps = []
    try:
        with imu_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                try:
                    imu_timestamps.append(int(row.get("ts_ns")))
                except (TypeError, ValueError):
                    pass
    except OSError:
        pass
    csv_stats = _gap_jitter_stats_ns(imu_timestamps)
    if csv_stats:
        result["imu_p50_jitter_ns"] = csv_stats["p50"]
        result["imu_p95_jitter_ns"] = csv_stats["p95"]
        result["imu_p99_jitter_ns"] = csv_stats["p99"]
        result["imu_p999_jitter_ns"] = csv_stats["p999"]
        if "mean_hz" in csv_stats:
            result["imu_mean_hz"] = csv_stats["mean_hz"]

    # Published counts from the session summary stay visible beside the
    # actual bag-written counts below.
    result["published_imu_count"] = result.get("imu_count")
    result["published_basler_frames"] = frames.get(
        "basler_captured", result.get("basler_frames")
    )
    result["published_lwir_frames"] = frames.get(
        "thermal_captured", result.get("lwir_frames")
    )

    # Parse rosbag2 storage when present (ROS 2 sessions).
    rclpy_available = False
    if bag_dir is not None:
        try:
            import rclpy  # type: ignore  # noqa: F401
            from rclpy.serialization import deserialize_message  # type: ignore  # noqa: F401
            from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions  # type: ignore
            from std_msgs.msg import Float64MultiArray, UInt8MultiArray  # type: ignore  # noqa: F401
            rclpy_available = True
        except Exception:
            rclpy_available = False
        if bag_dir is not None and rclpy_available:
            reader = None
            for storage_id in ("sqlite3", "mcap"):
                try:
                    storage_options = StorageOptions(
                        uri=str(bag_dir),
                        storage_id=storage_id,
                        serialization_format="cdr",
                    )
                    reader = SequentialReader()
                    reader.open(
                        storage_options,
                        ConverterOptions(
                            input_serialization_format="cdr",
                            output_serialization_format="cdr",
                        ),
                    )
                    break
                except Exception:
                    reader = None
                    continue
            counts = {"/imu": 0, "/camera/frame_m": 0, "/camera/frame_t": 0}
            imu_ts = []
            camera_ts: Dict[str, List[int]] = {
                "/camera/frame_m": [], "/camera/frame_t": [],
            }
            if reader is not None:
                try:
                    while reader.has_next():
                        topic, data, timestamp = reader.read_next()
                        counts[topic] = counts.get(topic, 0) + 1
                        if topic == "/imu":
                            imu_ts.append(int(timestamp))
                        elif topic in camera_ts:
                            camera_ts[topic].append(int(timestamp))
                except Exception:
                    pass
            if reader is not None:
                result["imu_count"] = counts.get("/imu")
                result["basler_frames"] = counts.get("/camera/frame_m")
                result["lwir_frames"] = counts.get("/camera/frame_t")
            frame_stats = _frame_interval_jitter_ns(camera_ts)
            if frame_stats:
                result["frame_jitter_p50_ns"] = frame_stats["p50"]
                result["frame_jitter_p95_ns"] = frame_stats["p95"]
                result["frame_jitter_p99_ns"] = frame_stats["p99"]
            # Prefer captured-vs-written counts from the ROS 2 bridge summary.
            summary_path = None
            if bag_dir is not None:
                for candidate in (bag_dir.parent / "record_summary.json", bag_dir / "record_summary.json"):
                    if candidate.is_file():
                        summary_path = candidate
                        break
            ros_camera_drops = 0
            if summary_path is not None:
                try:
                    ros_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    frames = (
                        ros_summary.get("frames")
                        if isinstance(ros_summary, dict)
                        and isinstance(ros_summary.get("frames"), dict)
                        else {}
                    )
                    ros_sensors = (
                        ros_summary.get("sensors")
                        if isinstance(ros_summary, dict)
                        and isinstance(ros_summary.get("sensors"), dict)
                        else {}
                    )
                    result["published_basler_frames"] = frames.get(
                        "basler_captured",
                        frames.get("basler_written", result.get("basler_frames")),
                    )
                    result["published_lwir_frames"] = frames.get(
                        "thermal_captured",
                        frames.get("thermal_written", result.get("lwir_frames")),
                    )
                    result["published_imu_count"] = ros_sensors.get(
                        "imu_count", result.get("imu_count")
                    )
                    result["sensors_dropped"] = ros_sensors.get(
                        "sensors_dropped",
                        ros_sensors.get("imu_write_drops", 0),
                    )
                    result["cam1_grab_failures"] = frames.get(
                        "basler_grab_failures", 0
                    )
                    ros_camera_drops = int(frames.get("dropped", 0) or 0)
                except Exception:
                    ros_camera_drops = 0
            result.setdefault("camera_drops", ros_camera_drops)
            result.setdefault("frames_dropped", ros_camera_drops)
            result.setdefault("frames_queue_dropped", 0)
            bag_stats = _gap_jitter_stats_ns(imu_ts)
            if bag_stats:
                result["imu_p50_jitter_ns"] = bag_stats["p50"]
                result["imu_p95_jitter_ns"] = bag_stats["p95"]
                result["imu_p99_jitter_ns"] = bag_stats["p99"]
                result["imu_p999_jitter_ns"] = bag_stats["p999"]
                if "mean_hz" in bag_stats:
                    result["imu_mean_hz"] = bag_stats["mean_hz"]
    return result


def run_condition(
    condition: Dict[str, str],
    target_fps: float,
    trial: int,
    duration: float,
    data_root: Path,
    results_dir: Path,
    python_exe: str,
    config_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {field: None for field in FIELDS}
    row.update({
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trial": trial,
        "condition": condition["name"],
        "system": condition["system"],
        "storage": condition.get("storage"),
        "qos": condition.get("qos"),
        "compression": condition.get("compression"),
        "target_fps": target_fps,
        "duration_s": duration,
        "status": "failed",
        "error": "",
    })
    run_dir = results_dir / f"{condition['name']}_fps{target_fps}_t{trial}_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # CollectorConfig only accepts EdgeSyncDAQ storage names. ROS 2 storage
    # names (sqlite3/mcap) are passed to ros2_bridge.py on its own flag.
    config_storage = (
        condition.get("storage", "directory")
        if condition.get("system") == "edgesyncdaq"
        else "directory"
    )
    config = base_config(target_fps, duration, config_storage)
    if config_override:
        config.update(
            {k: v for k, v in config_override.items() if k != "data_dir"}
        )
        config["duration"] = float(duration)
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    monitor_dir = Path("/tmp") if Path("/tmp").is_dir() else run_dir
    telemetry_path = monitor_dir / f"{run_dir.name}_telemetry.csv"
    ready_file = monitor_dir / f"{run_dir.name}_telemetry.ready"
    pid_file = monitor_dir / f"{run_dir.name}_worker.pid"
    monitor = subprocess.Popen(
        [
            python_exe, str(HERE / "telemetry_monitor.py"),
            "--output", str(telemetry_path),
            "--ready-file", str(ready_file),
            "--pid-file", str(pid_file),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 5.0
    while not ready_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)

    session_started = time.time()
    proc = None
    stdout_lines = []
    try:
        # Settle the page cache before each run.
        wait_for_page_cache_settle()
        if condition["system"] == "edgesyncdaq":
            proc = subprocess.Popen(
                [
                    python_exe, str(HERE / "session_worker.py"),
                    "--config", str(config_path),
                    "--duration", str(duration),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        else:
            bridge_cmd = [
                python_exe, str(HERE / "ros2_bridge.py"),
                "--config", str(config_path),
                "--duration", str(duration),
                "--storage", condition.get("storage", "sqlite3"),
                "--qos", condition.get("qos", "reliable"),
                "--compression", condition.get("compression", "none"),
                "--output", str(run_dir / "ros2"),
            ]
            test = subprocess.run(
                [python_exe, "-c", "import rclpy, rosbag2_py"],
                capture_output=True,
            )
            if test.returncode != 0:
                row["status"] = "skipped"
                row["error"] = "ROS 2 Python packages are not installed"
                return row
            proc = subprocess.Popen(
                bridge_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        try:
            pid_file.write_text(str(proc.pid), encoding="utf-8")
        except OSError:
            pass
        try:
            output, _ = proc.communicate(timeout=duration + 90.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                output, _ = proc.communicate(timeout=15.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                output, _ = proc.communicate()
        stdout_lines = (output or "").splitlines()
        for line in stdout_lines:
            if line.startswith("STARTED_S="):
                row["cold_start_s"] = float(line.split("=", 1)[1])
            elif line.startswith("FLUSH_S="):
                row["flush_seconds"] = float(line.split("=", 1)[1])
            elif line.startswith("DATA_DIR="):
                row["data_dir"] = line.split("=", 1)[1].strip()
        if proc.returncode == 0:
            row["status"] = "ok"
        else:
            row["status"] = "failed"
            row["error"] = f"returncode={proc.returncode}"
        # Flush dirty pages after the worker exits and before stopping the
        # telemetry monitor, so the sector delta includes all writes.
        t_sync = time.monotonic()
        sync_disks()
        row["disk_sync_seconds"] = time.monotonic() - t_sync
        wait_for_page_cache_settle()
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            monitor.send_signal(signal.SIGINT)
            monitor.wait(timeout=5.0)
        except Exception:
            try:
                monitor.terminate()
            except Exception:
                pass
        try:
            telemetry = summarize_telemetry(str(telemetry_path))
        except Exception:
            telemetry = {}
        for key, value in telemetry.items():
            if key in row:
                row[key] = value
        session = None
        if row.get("data_dir"):
            session = Path(row["data_dir"])
        elif condition["system"] == "edgesyncdaq":
            session = _find_latest_session(data_root, session_started)
        elif condition["system"] == "ros2":
            session = run_dir / "ros2"
        metrics = analyze_session(session)
        for key, value in metrics.items():
            if key in row:
                row[key] = value
        sectors = row.get("sectors_written_delta") or 0
        payload = row.get("payload_bytes") or 0
        if payload > 0:
            row["write_amplification"] = sectors * 512.0 / payload
            elapsed = max(1e-6, float(row.get("duration_s") or duration))
            row["sector_write_mib_s"] = sectors * 512.0 / (1024 ** 2) / elapsed
        # Persist stdout for debugging.
        (run_dir / "session.log").write_text(
            "\n".join(stdout_lines), encoding="utf-8"
        )
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=900.0)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--fps", default="30,60,90")
    parser.add_argument("--edge-storage", default="blob,mcap")
    parser.add_argument("--ros2-storage", default="sqlite3,mcap")
    parser.add_argument("--ros2-qos", default="reliable,best_effort")
    parser.add_argument("--ros2-compression", default="none,zstd")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results" / "ros2_compare")
    parser.add_argument("--cool-target", type=float, default=45.0)
    parser.add_argument("--skip-thermal-check", action="store_true")
    parser.add_argument("--dry-list", action="store_true", help="Print conditions and exit")
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args(argv)

    fps_values = [float(v) for v in args.fps.split(",") if v.strip()]
    conditions = edge_conditions([
        s.strip() for s in args.edge_storage.split(",") if s.strip()
    ]) + ros2_conditions(
        [s.strip() for s in args.ros2_storage.split(",") if s.strip()],
        [s.strip() for s in args.ros2_qos.split(",") if s.strip()],
        [s.strip() for s in args.ros2_compression.split(",") if s.strip()],
    )
    if args.dry_list:
        print(json.dumps({
            "conditions": [c["name"] for c in conditions],
            "fps": fps_values,
            "trials": args.trials,
            "duration": args.duration,
        }, indent=2))
        return 0

    import random
    rng = random.Random(args.seed)
    jobs = [
        (condition, fps, trial)
        for trial in range(1, args.trials + 1)
        for fps in fps_values
        for condition in conditions
    ]
    rng.shuffle(jobs)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / "ros2_comparison.csv"
    jsonl_path = args.results_dir / "ros2_comparison.jsonl"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file, \
         jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()
        for index, (condition, fps, trial) in enumerate(jobs):
            if not args.skip_thermal_check:
                if not wait_for_cool_start(args.cool_target):
                    print("warning: SoC did not cool to target temperature")
            print(
                f"[{index + 1}/{len(jobs)}] {condition['name']} fps={fps} trial={trial}",
                flush=True,
            )
            row = run_condition(
                condition, fps, trial, args.duration,
                args.data_root, args.results_dir, sys.executable,
            )
            writer.writerow(row)
            csv_file.flush()
            jsonl_file.write(json.dumps(row, default=str) + "\n")
            jsonl_file.flush()
            print(f"  status={row['status']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
