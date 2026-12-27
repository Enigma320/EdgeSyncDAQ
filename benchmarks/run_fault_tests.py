#!/usr/bin/env python3
r"""Scripted fault-injection and stress-test runner.

Scenarios:
  1. CPU and disk I/O stress from t=60 s to t=180 s.
  2. Synthetic camera clock jump plus optional wall-clock NTP step.
  3. Software-only USB camera disconnect via sysfs ``authorized``.
  4. Graceful SIGTERM drain versus sudden SIGKILL with blob frames readable.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from edgesyncdaq.core.config import CollectorConfig
from edgesyncdaq.verify import run_qa


def make_config(duration: float, protected: bool, storage: str) -> Dict[str, Any]:
    cfg = CollectorConfig().to_dict()
    cfg.update({
        "duration": float(duration),
        "safe_mode": False,
        "ensure_gps_lock": False,
        "frame_storage": storage,
        "frame_worker_backend": "thread",
        "cam1_fps_limit": 30,
        "cam2_fps_limit": 30,
        "fsync_mode": "end",
    })
    if protected:
        cfg.update({
            "pin_threads": True,
            "gc_mode": "freeze_disable",
            "frame_storage": "blob",
            "storage_buffer_bytes": 4 * 1024 * 1024,
        })
    else:
        cfg.update({
            "pin_threads": False,
            "gc_mode": "default",
            "frame_storage": "directory",
        })
    return cfg


def _latest_session(data_root: Path, since: float) -> Optional[Path]:
    if not data_root.is_dir():
        return None
    dirs = [
        p for p in data_root.iterdir()
        if p.is_dir() and p.stat().st_mtime >= since - 1.0
    ]
    if not dirs:
        return None
    return max(dirs, key=lambda p: p.stat().st_mtime)


class RunningSession:
    def __init__(self, config: Dict[str, Any], duration: float, work_dir: Path):
        self.config = config
        self.duration = duration
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        config_path = work_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                sys.executable, str(HERE / "session_worker.py"),
                "--config", str(config_path),
                "--duration", str(duration),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.data_dir: Optional[Path] = None
        self.output = ""
        self.started_wall = time.time()

    def wait_data_dir(self, timeout: float = 30.0) -> Optional[Path]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline() if self.proc.stdout else ""
            if not line:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            if line.startswith("DATA_DIR="):
                self.data_dir = Path(line.split("=", 1)[1].strip())
                return self.data_dir
        return None

    def finish(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        try:
            output, _ = self.proc.communicate(timeout=timeout)
            self.output += output or ""
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                output, _ = self.proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                output, _ = self.proc.communicate()
            self.output += output or ""
        flush_s = None
        for line in self.output.splitlines():
            if line.startswith("FLUSH_S="):
                try:
                    flush_s = float(line.split("=", 1)[1])
                except ValueError:
                    pass
        return {
            "returncode": self.proc.returncode,
            "flush_seconds": flush_s,
            "output": self.output,
        }


def _run_qa_summary(session: Optional[Path]) -> Dict[str, Any]:
    if session is None or not session.is_dir():
        return {"status": "missing"}
    try:
        report = run_qa(session, decode_sample_n=4)
        return {
            "status": "pass" if report.get("passed") else "fail",
            "failures": report.get("failures"),
            "warnings": report.get("warnings"),
            "report": str(session / "qa_report.json"),
        }
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def scenario_stress(args, results_dir: Path) -> Dict[str, Any]:
    out = {"scenario": "cpu_disk_stress", "profiles": {}}
    for protected in (False, True):
        name = "protected" if protected else "unprotected"
        work = results_dir / f"stress_{name}_{int(time.time())}"
        cfg = make_config(args.duration, protected, "blob" if protected else "directory")
        session = RunningSession(cfg, args.duration, work)
        session.wait_data_dir()
        stressor = None
        # Optional stress-ng process during the fault window.
        if args.stress_start < args.duration:
            stress_cmd = [
                "stress-ng", "--cpu", str(args.stress_cpu),
                "--cpu-load", "80", "--io", str(args.stress_io),
                "--hdd", "1", "--timeout", f"{int(args.stress_duration)}s",
            ]
            stress_start_wall = time.monotonic() + args.stress_start
            while time.monotonic() < stress_start_wall:
                if session.proc.poll() is not None:
                    break
                time.sleep(0.2)
            if session.proc.poll() is None:
                import shutil
                if shutil.which("stress-ng"):
                    stressor = subprocess.Popen(
                        stress_cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    try:
                        from run_ablation import Stressor
                        stressor = Stressor(args.stress_cpu, io=True)
                        stressor.start()
                    except Exception:
                        stressor = None
        info = session.finish(timeout=args.duration + 120.0)
        if stressor is not None:
            try:
                if hasattr(stressor, "stop"):
                    stressor.stop()
                else:
                    stressor.terminate()
            except Exception:
                pass
        summary = {}
        if session.data_dir and (session.data_dir / "record_summary.json").is_file():
            try:
                summary = json.loads(
                    (session.data_dir / "record_summary.json").read_text(encoding="utf-8")
                )
            except Exception:
                summary = {}
        frames = (
            summary.get("frames")
            if isinstance(summary, dict)
            and isinstance(summary.get("frames"), dict)
            else {}
        )
        sensors = (
            summary.get("sensors")
            if isinstance(summary, dict)
            and isinstance(summary.get("sensors"), dict)
            else {}
        )
        data_quality = (
            summary.get("data_quality")
            if isinstance(summary, dict)
            and isinstance(summary.get("data_quality"), dict)
            else {}
        )
        out["profiles"][name] = {
            "session": str(session.data_dir),
            "returncode": info["returncode"],
            "flush_seconds": info["flush_seconds"],
            "frames_dropped": frames.get("dropped", frames.get("frames_dropped")),
            "frames_queue_dropped": frames.get(
                "queue_dropped", frames.get("frames_queue_dropped")
            ),
            "imu_count": sensors.get("imu_count"),
            "imu_dropped": data_quality.get(
                "sensors_dropped", sensors.get("sensors_dropped")
            ),
            "qa": _run_qa_summary(session.data_dir),
        }
    return out


def _synthetic_jump_check() -> Dict[str, Any]:
    from edgesyncdaq.utils.common import MovingAverageWithOutlierRejection

    filt = MovingAverageWithOutlierRejection(
        size=50, max_consecutive_rejections=10
    )
    for i in range(100):
        filt.update(1_000_000_000 + (i % 3))
    before = filt.reanchor_count
    target = 1_000_000_000 + 30_000_000_000
    results = [filt.update(target + (i % 2) * 1000) for i in range(10)]
    return {
        "reanchored": filt.reanchor_count == before + 1,
        "accepted_on_tenth": results[-1] is True,
        "rejections_before": sum(1 for value in results[:9] if not value),
    }


def _timekeeper_monotonic_check() -> Dict[str, Any]:
    from edgesyncdaq.utils.common import TimeKeeper

    stamps = [TimeKeeper.get_time_ns()]
    for _ in range(100):
        stamps.append(TimeKeeper.get_time_ns())
    monotonic = all(b >= a for a, b in zip(stamps, stamps[1:]))
    return {"monotonic": monotonic, "samples": len(stamps)}


def _maybe_step_clock(seconds: float) -> Dict[str, Any]:
    result = {"enabled": False}
    if not os.environ.get("EDGESYNCDAQ_ALLOW_CLOCK_STEP"):
        result["reason"] = "set EDGESYNCDAQ_ALLOW_CLOCK_STEP=1 to permit wall-clock step"
        return result
    if os.geteuid() != 0 if hasattr(os, "geteuid") else True:
        result["reason"] = "root permission is required"
        return result
    import shutil
    if shutil.which("systemctl"):
        subprocess.run(
            ["systemctl", "stop", "systemd-timesyncd"],
            capture_output=True,
        )
    result["enabled"] = True
    try:
        before = time.time()
        subprocess.run(
            ["date", "-s", f"@{before + seconds:.3f}"],
            capture_output=True, check=True,
        )
        result["stepped_seconds"] = seconds
    finally:
        if shutil.which("systemctl"):
            subprocess.run(
                ["systemctl", "start", "systemd-timesyncd"],
                capture_output=True,
            )
    return result


def scenario_ntp(args, results_dir: Path) -> Dict[str, Any]:
    out = {"scenario": "ntp_clock_step"}
    out["synthetic_camera_jump"] = _synthetic_jump_check()
    out["timekeeper"] = _timekeeper_monotonic_check()
    out["wall_clock_step"] = _maybe_step_clock(args.ntp_step)
    if out["synthetic_camera_jump"]["reanchored"]:
        out["status"] = "pass"
    else:
        out["status"] = "fail"
    return out


def _find_usb_authorized(device_path: Optional[str]) -> Optional[Path]:
    if device_path:
        path = Path(device_path)
        if path.name == "authorized":
            return path
        auth = path / "authorized"
        if auth.exists():
            return auth
        return None
    base = Path("/sys/bus/usb/devices")
    if not base.is_dir():
        return None
    # Basler vendor 0x2676; LWIR common UVC devices are found by caller path.
    for dev in base.iterdir():
        vendor_file = dev / "idVendor"
        try:
            vendor = vendor_file.read_text(encoding="ascii").strip().lower()
        except OSError:
            continue
        if vendor in {"2676", "04b4", "2bd7"} or args_usb_all:
            auth = dev / "authorized"
            if auth.exists():
                return auth
    return None


args_usb_all = False


def scenario_usb(args, results_dir: Path) -> Dict[str, Any]:
    out = {"scenario": "usb_disconnect", "profiles": {}}
    auth = _find_usb_authorized(args.usb_device)
    if auth is None:
        out["status"] = "skipped"
        out["reason"] = "no writable USB authorized sysfs path found"
        return out
    out["usb_authorized_path"] = str(auth)
    for protected in (False, True):
        name = "protected" if protected else "unprotected"
        work = results_dir / f"usb_{name}_{int(time.time())}"
        cfg = make_config(args.duration, protected, "blob" if protected else "directory")
        session = RunningSession(cfg, args.duration, work)
        session.wait_data_dir()
        start = time.monotonic() + args.usb_start
        while time.monotonic() < start and session.proc.poll() is None:
            time.sleep(0.1)
        toggled = False
        try:
            auth.write_text("0", encoding="ascii")
            toggled = True
            time.sleep(args.usb_down_seconds)
        finally:
            if toggled:
                try:
                    auth.write_text("1", encoding="ascii")
                except OSError:
                    pass
        info = session.finish(timeout=args.duration + 120.0)
        summary = {}
        if session.data_dir and (session.data_dir / "record_summary.json").is_file():
            try:
                summary = json.loads(
                    (session.data_dir / "record_summary.json").read_text(encoding="utf-8")
                )
            except Exception:
                summary = {}
        out["profiles"][name] = {
            "session": str(session.data_dir),
            "returncode": info["returncode"],
            "alive_through_disconnect": info["returncode"] == 0,
            "frames": summary.get("frames", {}) if summary else {},
            "qa": _run_qa_summary(session.data_dir),
        }
    out["status"] = "pass" if all(
        p["alive_through_disconnect"] for p in out["profiles"].values()
    ) else "fail"
    return out


def _blob_readable(session: Path, sample_n: int = 8) -> Dict[str, Any]:
    camera = session / "camera.csv"
    if not camera.is_file():
        return {"rows": 0, "readable": 0, "bad_bounds": 0}
    with camera.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    readable = 0
    bad = 0
    checked = 0
    for row in rows:
        cam = str(row.get("cam_id", ""))
        typ = "basler_frames.bin" if cam == "0" else "lwir_frames.bin"
        path = session / typ
        try:
            offset = int(row.get("byte_offset", ""))
            length = int(row.get("byte_length", ""))
        except ValueError:
            # A blob session without byte columns is not valid.
            bad += 1
            continue
        if not path.is_file():
            # A row that points at a missing container is bad bounds.
            bad += 1
            continue
        size = path.stat().st_size
        if offset < 0 or length <= 0 or offset + length > size:
            bad += 1
            continue
        checked += 1
        if checked <= sample_n:
            with path.open("rb") as handle:
                handle.seek(offset)
                payload = handle.read(length)
            if payload and (
                payload.startswith(b"\xff\xd8")
                or payload.startswith(b"\x89PNG")
                or payload.startswith(b"\x93NUMPY")
            ):
                readable += 1
    return {
        "rows": len(rows),
        "readable_sample": readable,
        "bad_bounds": bad,
        "frames_with_offsets": checked,
    }


def scenario_signals(args, results_dir: Path) -> Dict[str, Any]:
    out = {"scenario": "sigterm_vs_sigkill", "runs": {}}
    # SIGTERM: graceful drain and complete summary.
    work = results_dir / f"sigterm_{int(time.time())}"
    cfg = make_config(args.duration, True, "blob")
    session = RunningSession(cfg, args.duration, work)
    session.wait_data_dir()
    time.sleep(min(args.signal_after, max(0.5, args.duration - 0.5)))
    session.proc.send_signal(signal.SIGTERM)
    info = session.finish(timeout=90.0)
    summary_path = (
        session.data_dir / "record_summary.json"
        if session.data_dir else None
    )
    out["runs"]["sigterm"] = {
        "session": str(session.data_dir),
        "returncode": info["returncode"],
        "flush_seconds": info["flush_seconds"],
        "summary_written": bool(summary_path and summary_path.is_file()),
        "qa": _run_qa_summary(session.data_dir),
    }
    # SIGKILL: blob storage must keep pre-kill frames readable.
    work = results_dir / f"sigkill_{int(time.time())}"
    cfg = make_config(args.duration, True, "blob")
    session = RunningSession(cfg, args.duration, work)
    session.wait_data_dir()
    time.sleep(min(args.signal_after, max(0.5, args.duration - 0.5)))
    session.proc.kill()
    info = session.finish(timeout=30.0)
    blob_check = (
        _blob_readable(session.data_dir) if session.data_dir else {}
    )
    out["runs"]["sigkill"] = {
        "session": str(session.data_dir),
        "returncode": info["returncode"],
        "blob": blob_check,
    }
    sigterm_ok = out["runs"]["sigterm"]["summary_written"] and out["runs"]["sigterm"]["returncode"] == 0
    sigkill_ok = blob_check.get("bad_bounds", 1) == 0 and (
        blob_check.get("frames_with_offsets", 0) == 0
        or blob_check.get("readable_sample", 0) > 0
    )
    out["status"] = "pass" if sigterm_ok and sigkill_ok else "fail"
    return out


def main(argv=None) -> int:
    global args_usb_all
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["all", "stress", "ntp", "usb", "signals"], default="all")
    parser.add_argument("--duration", type=float, default=210.0)
    parser.add_argument("--signal-after", type=float, default=20.0)
    parser.add_argument("--stress-start", type=float, default=60.0)
    parser.add_argument("--stress-duration", type=float, default=120.0)
    parser.add_argument("--stress-cpu", type=int, default=2)
    parser.add_argument("--stress-io", type=int, default=2)
    parser.add_argument("--ntp-step", type=float, default=30.0)
    parser.add_argument("--usb-device", default=None)
    parser.add_argument("--usb-start", type=float, default=30.0)
    parser.add_argument("--usb-down-seconds", type=float, default=5.0)
    parser.add_argument("--usb-all", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results" / "fault_tests")
    args = parser.parse_args(argv)
    args_usb_all = args.usb_all
    args.results_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    scenarios = ["stress", "ntp", "usb", "signals"] if args.scenario == "all" else [args.scenario]
    for name in scenarios:
        print(f"Running fault scenario: {name}", flush=True)
        if name == "stress":
            report[name] = scenario_stress(args, args.results_dir)
        elif name == "ntp":
            report[name] = scenario_ntp(args, args.results_dir)
        elif name == "usb":
            report[name] = scenario_usb(args, args.results_dir)
        elif name == "signals":
            report[name] = scenario_signals(args, args.results_dir)
        print(json.dumps(report[name], indent=2, default=str), flush=True)
    out_path = args.results_dir / "fault_results.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
