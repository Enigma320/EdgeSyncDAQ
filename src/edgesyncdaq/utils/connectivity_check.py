"""Sequential hardware connectivity diagnostics for EdgeSyncDAQ.

Probes each hardware modality on the Raspberry Pi 5 one by one (open -> probe ->
validate -> close) to verify physical wiring, bus communication, and driver
readiness prior to starting a multimodal recording or ablation run.

This module can be executed directly as a CLI tool or imported into the
Streamlit web UI (``app.py``) for programmatic health checks.

Example::

    python connectivity_check.py
    python connectivity_check.py --only imu,mag,bmp --json
    python connectivity_check.py --lwir-backend v4l2 --gps-timeout 4.0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "ALL_DEVICES",
    "CheckStatus",
    "ConnectivityReport",
    "DeviceCheckResult",
    "check_basler",
    "check_bmp280",
    "check_board",
    "check_daemon_idle",
    "check_gps",
    "check_lwir",
    "check_magnetometer",
    "check_mpu9250",
    "format_report",
    "main",
    "run_connectivity_checks",
]

logger = logging.getLogger("edgesyncdaq.connectivity_check")

ALL_DEVICES: Tuple[str, ...] = (
    "board",
    "basler",
    "lwir",
    "imu",
    "mag",
    "bmp",
    "gps",
)

# MPU-9250 / AK8963 SPI and I2C-master register constants
_SPI_READ_BIT = 0x80
_MPU_REG_WHO_AM_I = 0x75
_MPU_WHO_AM_I_VALID = frozenset({0x71, 0x73})  # MPU-9250 (0x71), MPU-9255 (0x73)
_MPU_REG_PWR_MGMT_1 = 0x6B
_MPU_REG_USER_CTRL = 0x6A
_MPU_REG_I2C_MST_CTRL = 0x24
_MPU_REG_I2C_SLV0_ADDR = 0x25
_MPU_REG_I2C_SLV0_REG = 0x26
_MPU_REG_I2C_SLV0_CTRL = 0x27
_MPU_REG_I2C_SLV0_DO = 0x63
_MPU_REG_ACCEL_XOUT_H = 0x3B
_MPU_REG_EXT_SENS_DATA_00 = 0x49
_MPU_USER_CTRL_FIFO_AND_I2C_MST = 0x60

_AK8963_I2C_ADDR = 0x0C
_AK8963_REG_WIA = 0x00
_AK8963_WIA_EXPECTED = 0x48
_AK8963_REG_CNTL1 = 0x0A
_AK8963_REG_ASAX = 0x10

# BMP280 SPI register constants
_BMP280_REG_ID = 0xD0
_BMP280_ID_EXPECTED = 0x58
_BMP280_REG_CALIB_START = 0x88
_BMP280_REG_CTRL_MEAS = 0xF4
_BMP280_REG_STATUS = 0xF3
_BMP280_REG_PRESS_MSB = 0xF7


class CheckStatus(str, Enum):
    """Outcome severity for an individual connectivity probe."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass(frozen=True)
class DeviceCheckResult:
    """Structured result for a single sensor or camera connectivity probe.

    Attributes:
        device: Short canonical device key (e.g. ``"basler"``, ``"imu"``).
        label: Human-readable hardware name.
        status: Probe outcome (``PASS``, ``WARN``, ``FAIL``, or ``SKIP``).
        summary: One-line diagnostic message suitable for CLI or UI display.
        elapsed_ms: Probe duration in milliseconds.
        metrics: Optional dictionary of structured probe metadata (register IDs,
            frame shapes, temperature, pressure, satellite count, etc.).
    """

    device: str
    label: str
    status: CheckStatus
    summary: str
    elapsed_ms: float
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        r"""Serialize this result into a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Check fields with rounded ``elapsed_ms`` and text status.
        """
        data = asdict(self)
        data["status"] = self.status.value
        data["elapsed_ms"] = round(self.elapsed_ms, 2)
        return data


@dataclass(frozen=True)
class ConnectivityReport:
    """Aggregated outcome of a sequential connectivity check run.

    Attributes:
        results: Ordered list of per-device check results.
        total_elapsed_ms: Total wall-clock duration of all checks in ms.
        daemon_busy: ``True`` if an active EdgeSyncDAQ daemon blocked probing.
    """

    results: List[DeviceCheckResult]
    total_elapsed_ms: float
    daemon_busy: bool = False

    @property
    def has_failures(self) -> bool:
        r"""Return ``True`` if any checked device reported ``FAIL``.

        Returns:
            bool: ``True`` on any failure or when the daemon is busy.
        """
        return self.daemon_busy or any(
            item.status == CheckStatus.FAIL for item in self.results
        )

    @property
    def has_warnings(self) -> bool:
        r"""Return ``True`` if any checked device reported ``WARN``.

        Returns:
            bool: ``True`` when at least one warning exists.
        """
        return any(item.status == CheckStatus.WARN for item in self.results)

    @property
    def all_passed(self) -> bool:
        r"""Return ``True`` when no device failed and the daemon was idle.

        Returns:
            bool: ``True`` when there are no failures.
        """
        return not self.has_failures

    def to_dict(self) -> Dict[str, Any]:
        r"""Serialize the full report into a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Summary flags, counts, and serialized results.
        """
        counts = {status.value: 0 for status in CheckStatus}
        for item in self.results:
            counts[item.status.value] += 1
        return {
            "all_passed": self.all_passed,
            "daemon_busy": self.daemon_busy,
            "total_elapsed_ms": round(self.total_elapsed_ms, 2),
            "counts": counts,
            "results": [item.to_dict() for item in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        r"""Serialize the full report as a formatted JSON string.

        Args:
            indent (int, optional): JSON indentation width. Default: ``2``.

        Returns:
            str: JSON text for :meth:`to_dict`.
        """
        return json.dumps(self.to_dict(), indent=indent)


def _resolve_config_dict(config: Optional[Any] = None) -> Dict[str, Any]:
    """Build a normalized configuration dictionary from ``CollectorConfig`` or defaults.

    Args:
        config: Optional ``CollectorConfig`` instance, mapping, or ``None``.

    Returns:
        A shallow dictionary of hardware settings. ``CollectorConfig`` defaults
        are the base for ``None``, dict, and object inputs, so overrides do
        not change unrelated defaults such as the LWIR backend.
    """
    defaults: Dict[str, Any] = {
        "enable_basler": True,
        "enable_lwir": True,
        "enable_imu": True,
        "enable_mag": True,
        "enable_bmp": True,
        "enable_gps": True,
        "enable_board": True,
        "lwir_backend": "opencv",
        "lwir_device": None,
        "lwir_camera_index": 0,
        "spi_bus": 0,
        "imu_spi_device": 0,
        "imu_spi_speed_hz": 8_000_000,
        "bmp_spi_device": 1,
        "bmp_spi_speed_hz": 500_000,
        "gps_port": "/dev/ttyAMA0",
        "gps_baudrate": 9600,
        "basler_timeout_ms": 3000,
        "lwir_timeout_s": 4.0,
        "gps_timeout_s": 3.0,
        "min_free_disk_gb": 2.0,
    }

    # Use CollectorConfig as the shared base for every input form, so a
    # dict override cannot silently switch an unrelated default (for example
    # lwir_backend from opencv to v4l2).
    try:
        from edgesyncdaq.core.config import CollectorConfig  # type: ignore

        cfg_obj = CollectorConfig()
        if hasattr(cfg_obj, "to_dict"):
            defaults.update(cfg_obj.to_dict())
    except Exception:
        pass

    if config is None:
        return defaults

    if isinstance(config, dict):
        merged = dict(defaults)
        merged.update(config)
        return merged

    if hasattr(config, "to_dict"):
        merged = dict(defaults)
        merged.update(config.to_dict())
        return merged

    raise TypeError(
        "config must be a CollectorConfig instance, a dict, or None; "
        f"got {type(config).__name__}."
    )


def _resolve_state_dir(state_dir: Optional[Path] = None) -> Path:
    """Resolve the EdgeSyncDAQ ``state/`` directory respecting ``EDGESYNCDAQ_HOME``."""
    if state_dir is not None:
        return Path(state_dir)
    env_home = os.environ.get("EDGESYNCDAQ_HOME")
    if env_home:
        return Path(env_home) / "state"
    return Path.cwd() / "state"


def _pid_is_alive(pid: int) -> bool:
    """Return ``True`` if a process with ``pid`` currently exists on POSIX."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def check_daemon_idle(state_dir: Optional[Path] = None) -> Tuple[bool, str]:
    """Verify that the EdgeSyncDAQ background daemon is not actively recording.

    Probing Basler Pylon, V4L2, SPI0, or UART while ``collector_daemon.py`` is
    recording will fail with busy-device errors or corrupt an active session.

    Args:
        state_dir: Optional path to the EdgeSyncDAQ ``state/`` directory.

    Returns:
        Tuple of ``(is_idle, message)``.
    """
    resolved_dir = _resolve_state_dir(state_dir)

    # Prefer EdgeSyncDAQ's StateManager when the package is installed.
    state: Optional[Dict[str, Any]] = None
    source_label = "collector_state.json"
    try:
        from edgesyncdaq.core.state_manager import StateManager  # type: ignore

        manager = StateManager(state_dir=str(resolved_dir))
        loaded = manager.load_state()
        if isinstance(loaded, dict):
            state = loaded
            source_label = "StateManager.load_state()"
            if state.get("pid") is None:
                try:
                    pid = manager.load_pid()
                    if pid is not None:
                        state = dict(state)
                        state["pid"] = pid
                except Exception:
                    pass
    except Exception as exc:
        logger.debug("StateManager check skipped (%s); falling back to state files.", exc)

    # Lightweight fallback inspecting collector_state.json and daemon.pid
    if state is None:
        state_file = resolved_dir / "collector_state.json"
        if state_file.is_file():
            try:
                payload = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    state = payload
                    source_label = str(state_file)
            except Exception as exc:
                logger.debug("Could not parse %s: %s", state_file, exc)
        if state is not None and state.get("pid") is None:
            pid_file = resolved_dir / "collector_pid.txt"
            if pid_file.is_file():
                try:
                    pid_payload = json.loads(
                        pid_file.read_text(encoding="utf-8")
                    )
                    if isinstance(pid_payload, dict) and pid_payload.get("pid") is not None:
                        state = dict(state)
                        state["pid"] = pid_payload.get("pid")
                except Exception:
                    pass

    if isinstance(state, dict):
        state_name = str(state.get("status", "")).lower()
        is_recording = bool(state.get("is_recording", False)) or state_name in {
            "recording",
            "running",
            "starting",
        }
        pid = state.get("pid")
        if is_recording and (pid is None or _pid_is_alive(int(pid))):
            return (
                False,
                f"EdgeSyncDAQ daemon is currently recording "
                f"(status={state_name!r}, pid={pid}, source={source_label}). "
                "Stop the active session before running hardware checks, "
                "or pass --force.",
            )

    return True, "No active recording session detected."


def _timed_check(
    device: str,
    label: str,
    fn: Callable[[], Tuple[CheckStatus, str, Dict[str, Any]]],
) -> DeviceCheckResult:
    """Execute ``fn`` with wall-clock timing and catch unexpected exceptions."""
    t0 = time.perf_counter()
    try:
        status, summary, metrics = fn()
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug("Check '%s' raised unexpected error", device, exc_info=True)
        return DeviceCheckResult(
            device=device,
            label=label,
            status=CheckStatus.FAIL,
            summary=f"{type(exc).__name__}: {exc}",
            elapsed_ms=elapsed_ms,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return DeviceCheckResult(
        device=device,
        label=label,
        status=status,
        summary=summary,
        elapsed_ms=elapsed_ms,
        metrics=metrics,
    )


def check_board(config: Optional[Dict[str, Any]] = None) -> DeviceCheckResult:
    """Check Raspberry Pi 5 host telemetry, storage headroom, and throttle flags.

    Args:
        config: Optional configuration dictionary (uses ``min_free_disk_gb``).

    Returns:
        Structured :class:`DeviceCheckResult` for the host board.
    """
    cfg = _resolve_config_dict(config)
    min_free_gb = float(cfg.get("min_free_disk_gb", 2.0))

    def _probe() -> Tuple[CheckStatus, str, Dict[str, Any]]:
        metrics: Dict[str, Any] = {}
        warnings: List[str] = []

        # 1. SoC thermal sensor
        thermal_path = Path("/sys/class/thermal/thermal_zone0/temp")
        if thermal_path.is_file():
            raw_temp = thermal_path.read_text(encoding="utf-8").strip()
            temp_c = int(raw_temp) / 1000.0
            metrics["soc_temp_c"] = round(temp_c, 1)
            if temp_c >= 80.0:
                warnings.append(f"high SoC temp ({temp_c:.1f} C)")
        else:
            warnings.append("thermal_zone0 unavailable")

        # 2. CPU / RAM telemetry via psutil (optional)
        try:
            import psutil  # type: ignore

            metrics["cpu_percent"] = psutil.cpu_percent(interval=0.1)
            vm = psutil.virtual_memory()
            metrics["ram_used_pct"] = round(vm.percent, 1)
            metrics["ram_avail_mb"] = round(vm.available / (1024 * 1024), 1)
        except ImportError:
            warnings.append("psutil not installed")

        # 3. SD-card free disk space. The preflight check runs before the
        # session folder is created, so walk up to the nearest existing path.
        disk_path = Path(cfg.get("data_dir") or Path.cwd())
        try:
            while not disk_path.exists() and disk_path != disk_path.parent:
                disk_path = disk_path.parent
            disk_usage = shutil.disk_usage(disk_path)
        except OSError as exc:
            disk_usage = shutil.disk_usage(Path.cwd())
            warnings.append(f"disk check fallback: {exc}")
        free_gb = disk_usage.free / (1024**3)
        metrics["disk_free_gb"] = round(free_gb, 2)
        if free_gb < min_free_gb:
            warnings.append(f"low disk space ({free_gb:.2f} GB < {min_free_gb:.1f} GB)")

        # 4. Linux page cache dirty/writeback pages
        meminfo_path = Path("/proc/meminfo")
        if meminfo_path.is_file():
            for line in meminfo_path.read_text(encoding="utf-8").splitlines():
                if line.startswith(("Dirty:", "Writeback:")):
                    key, rest = line.split(":", 1)
                    kb = int(rest.strip().split()[0])
                    metrics[f"meminfo_{key.lower()}_kb"] = kb

        # 5. Raspberry Pi vcgencmd throttle / undervoltage check
        vcgencmd = shutil.which("vcgencmd")
        if vcgencmd:
            try:
                proc = subprocess.run(
                    [vcgencmd, "get_throttled"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                out = proc.stdout.strip()
                if "=" in out:
                    hex_str = out.split("=", 1)[1].strip()
                    flags = int(hex_str, 16)
                    metrics["throttled_hex"] = hex(flags)
                    if flags & 0x1:
                        warnings.append("active undervoltage (0x1)")
                    if flags & 0x4:
                        warnings.append("currently throttled (0x4)")
                    elif flags != 0:
                        warnings.append(f"past throttle/voltage flags ({hex(flags)})")
            except Exception as exc:
                logger.debug("vcgencmd check failed: %s", exc)

        temp_str = (
            f"{metrics['soc_temp_c']:.1f} C"
            if "soc_temp_c" in metrics
            else "N/A"
        )
        base = f"SoC={temp_str}, disk_free={free_gb:.1f} GB"
        if warnings:
            return (
                CheckStatus.WARN,
                f"{base}; warnings: {', '.join(warnings)}",
                metrics,
            )
        return CheckStatus.PASS, f"{base}, no throttling detected", metrics

    return _timed_check("board", "Raspberry Pi 5 Host", _probe)


def check_basler(config: Optional[Dict[str, Any]] = None) -> DeviceCheckResult:
    """Probe the Basler acA1920-155um camera via ``pypylon`` and grab one frame.

    Args:
        config: Optional configuration dictionary (uses ``basler_timeout_ms``).

    Returns:
        Structured :class:`DeviceCheckResult` for the Basler monochrome camera.
    """
    cfg = _resolve_config_dict(config)
    timeout_ms = int(cfg.get("basler_timeout_ms", 3000))

    def _probe() -> Tuple[CheckStatus, str, Dict[str, Any]]:
        try:
            from pypylon import pylon  # type: ignore
        except ImportError:
            return (
                CheckStatus.FAIL,
                "pypylon is not installed (install with `pip install pypylon`).",
                {},
            )

        factory = pylon.TlFactory.GetInstance()
        devices = factory.EnumerateDevices()
        if not devices:
            return (
                CheckStatus.FAIL,
                "No Basler camera detected on USB 3.0 (check cable/udev rules).",
                {"devices_found": 0},
            )

        cam = None
        grab_result = None
        try:
            cam = pylon.InstantCamera(factory.CreateFirstDevice())
            cam.Open()
            info = cam.GetDeviceInfo()
            model = info.GetModelName()
            serial_num = info.GetSerialNumber()

            cam.StartGrabbingMax(1)
            grab_result = cam.RetrieveResult(
                timeout_ms, pylon.TimeoutHandling_ThrowException
            )
            if not grab_result.GrabSucceeded():
                return (
                    CheckStatus.FAIL,
                    f"{model} ({serial_num}) grab failed: "
                    f"{grab_result.ErrorCode} {grab_result.ErrorDescription}",
                    {"model": model, "serial": serial_num},
                )

            frame = grab_result.Array
            ts_ns = int(getattr(grab_result, "TimeStamp", 0))
            if frame is None or frame.size == 0:
                return (
                    CheckStatus.FAIL,
                    f"{model} ({serial_num}) returned an empty frame buffer.",
                    {"model": model, "serial": serial_num},
                )

            metrics = {
                "model": model,
                "serial": serial_num,
                "shape": list(frame.shape),
                "dtype": str(frame.dtype),
                "hw_timestamp": ts_ns,
            }
            if ts_ns <= 0:
                return (
                    CheckStatus.WARN,
                    f"{model} ({serial_num}) grabbed {frame.shape} {frame.dtype}, "
                    "but hardware timestamp was 0.",
                    metrics,
                )
            return (
                CheckStatus.PASS,
                f"{model} ({serial_num}) OK: {frame.shape[1]}x{frame.shape[0]} "
                f"{frame.dtype}, hw_ts={ts_ns}",
                metrics,
            )
        finally:
            if grab_result is not None:
                try:
                    grab_result.Release()
                except Exception:
                    pass
            if cam is not None:
                try:
                    if cam.IsGrabbing():
                        cam.StopGrabbing()
                except Exception:
                    pass
                try:
                    if cam.IsOpen():
                        cam.Close()
                except Exception:
                    pass

    return _timed_check("basler", "Basler Monochrome Camera", _probe)


def check_lwir(config: Optional[Dict[str, Any]] = None) -> DeviceCheckResult:
    """Probe the DatumVision Ivaster LWIR camera via V4L2 or OpenCV.

    Args:
        config: Optional configuration dictionary (uses ``lwir_backend``,
            ``lwir_device``, ``lwir_camera_index``, and ``lwir_timeout_s``).

    Returns:
        Structured :class:`DeviceCheckResult` for the LWIR thermal camera.
    """
    cfg = _resolve_config_dict(config)
    backend = str(cfg.get("lwir_backend", "v4l2")).lower().strip()
    cam_index = int(cfg.get("lwir_camera_index", 0))
    raw_dev = cfg.get("lwir_device", None)
    if raw_dev is None:
        dev_path = f"/dev/video{cam_index}"
    else:
        dev_path = str(raw_dev)
    timeout_s = float(cfg.get("lwir_timeout_s", 4.0))

    def _probe_v4l2() -> Tuple[CheckStatus, str, Dict[str, Any]]:
        if not Path(dev_path).exists():
            return (
                CheckStatus.FAIL,
                f"V4L2 device {dev_path} does not exist (check USB connection).",
                {"backend": "v4l2", "device": dev_path},
            )
        try:
            from linuxpy.video.device import Device  # type: ignore
        except ImportError:
            return (
                CheckStatus.FAIL,
                "linuxpy is not installed (install with `pip install linuxpy` "
                "or use --lwir-backend opencv).",
                {"backend": "v4l2", "device": dev_path},
            )

        dev = None
        try:
            dev = Device(dev_path)
            dev.open()
            card = getattr(getattr(dev, "info", None), "card", "V4L2")
            deadline = time.monotonic() + timeout_s
            frame_obj = None
            import select

            fd = None
            try:
                if hasattr(dev, "fileno"):
                    fd = dev.fileno()
                else:
                    fd = getattr(dev, "fd", None)
            except Exception:
                fd = getattr(dev, "fd", None)
            frame_iter = iter(dev)
            while time.monotonic() < deadline:
                remaining = max(0.0, deadline - time.monotonic())
                if fd is not None:
                    try:
                        ready, _, _ = select.select([fd], [], [], remaining)
                    except (OSError, ValueError):
                        ready = [fd]
                    if not ready:
                        break
                try:
                    frame_obj = next(frame_iter)
                    break
                except StopIteration:
                    break
                except BlockingIOError:
                    time.sleep(0.01)
            if frame_obj is None or time.monotonic() > deadline:
                return (
                    CheckStatus.FAIL,
                    f"{dev_path} ({card}) opened but produced no frames within {timeout_s:.1f}s.",
                    {"backend": "v4l2", "device": dev_path, "card": card},
                )

            raw_bytes = bytes(frame_obj)
            width = getattr(frame_obj, "width", None)
            height = getattr(frame_obj, "height", None)
            pixfmt = str(getattr(frame_obj, "pixel_format", "unknown"))
            ts = getattr(frame_obj, "timestamp", None)
            metrics = {
                "backend": "v4l2",
                "device": dev_path,
                "card": card,
                "width": width,
                "height": height,
                "pixel_format": pixfmt,
                "byte_len": len(raw_bytes),
                "kernel_ts": float(ts) if ts is not None else None,
            }
            if len(raw_bytes) == 0:
                return (
                    CheckStatus.FAIL,
                    f"{dev_path} ({card}) returned a zero-byte V4L2 buffer.",
                    metrics,
                )
            return (
                CheckStatus.PASS,
                f"{card} ({dev_path}) OK: {width}x{height} {pixfmt} ({len(raw_bytes)} B)",
                metrics,
            )
        finally:
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass

    def _probe_opencv() -> Tuple[CheckStatus, str, Dict[str, Any]]:
        try:
            import cv2  # type: ignore
        except ImportError:
            return (
                CheckStatus.FAIL,
                "opencv-python is not installed (install with `pip install opencv-python`).",
                {"backend": "opencv"},
            )

        cap = None
        try:
            target: Any = dev_path if Path(dev_path).exists() else cam_index
            cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
            if not cap.isOpened():
                return (
                    CheckStatus.FAIL,
                    f"OpenCV could not open LWIR camera ({target}).",
                    {"backend": "opencv", "target": str(target)},
                )

            deadline = time.monotonic() + timeout_s
            ok, frame = False, None
            while time.monotonic() < deadline:
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    break
                time.sleep(0.05)

            if not ok or frame is None or frame.size == 0:
                return (
                    CheckStatus.FAIL,
                    f"LWIR camera ({target}) opened but failed to deliver a frame within {timeout_s:.1f}s.",
                    {"backend": "opencv", "target": str(target)},
                )

            metrics = {
                "backend": "opencv",
                "target": str(target),
                "shape": list(frame.shape),
                "dtype": str(frame.dtype),
                "min": float(frame.min()),
                "max": float(frame.max()),
            }
            if metrics["min"] == metrics["max"]:
                return (
                    CheckStatus.WARN,
                    f"LWIR ({target}) grabbed {frame.shape} {frame.dtype}, "
                    "but all pixels are constant (check shutter/lens cap).",
                    metrics,
                )
            return (
                CheckStatus.PASS,
                f"LWIR ({target}) OK: {frame.shape[1]}x{frame.shape[0]} {frame.dtype}",
                metrics,
            )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    probe_fn = _probe_v4l2 if backend == "v4l2" else _probe_opencv
    return _timed_check("lwir", f"LWIR Thermal Camera ({backend})", probe_fn)


def _spi_read_reg(spi: Any, reg: int, length: int = 1) -> List[int]:
    """Read ``length`` bytes starting from SPI register ``reg``."""
    resp = spi.xfer2([reg | _SPI_READ_BIT] + [0x00] * length)
    return list(resp[1:])


def _spi_write_reg(spi: Any, reg: int, value: int) -> None:
    """Write a single byte to SPI register ``reg`` (masking write bit 7)."""
    spi.xfer2([reg & 0x7F, value & 0xFF])


def check_mpu9250(config: Optional[Dict[str, Any]] = None) -> DeviceCheckResult:
    """Probe the MPU-9250 6-DoF IMU on SPI0 CE0.

    Verifies the ``WHO_AM_I`` register (``0x75`` == ``0x71``/``0x73``) and reads
    one raw 12-byte accelerometer/gyroscope burst to detect floating MISO lines.

    Args:
        config: Optional configuration dictionary (uses ``spi_bus``,
            ``imu_spi_device``, and ``imu_spi_speed_hz``).

    Returns:
        Structured :class:`DeviceCheckResult` for the MPU-9250 IMU.
    """
    cfg = _resolve_config_dict(config)
    bus = int(cfg.get("spi_bus", 0))
    dev = int(cfg.get("imu_spi_device", 0))
    speed_hz = int(cfg.get("imu_spi_speed_hz", 8_000_000))

    def _probe() -> Tuple[CheckStatus, str, Dict[str, Any]]:
        try:
            import spidev  # type: ignore
        except ImportError:
            return (
                CheckStatus.FAIL,
                "spidev is not installed (install with `pip install spidev`).",
                {},
            )

        spi = None
        try:
            spi = spidev.SpiDev()
            spi.open(bus, dev)
            spi.max_speed_hz = speed_hz
            spi.mode = 0b00

            who_am_i = _spi_read_reg(spi, _MPU_REG_WHO_AM_I, 1)[0]
            metrics: Dict[str, Any] = {
                "spi": f"/dev/spidev{bus}.{dev}",
                "speed_hz": speed_hz,
                "who_am_i": hex(who_am_i),
            }
            if who_am_i not in _MPU_WHO_AM_I_VALID:
                return (
                    CheckStatus.FAIL,
                    f"Unexpected MPU-9250 WHO_AM_I={hex(who_am_i)} on SPI{bus}.{dev} "
                    "(expected 0x71; check CE0/MISO/MOSI/SCLK wiring).",
                    metrics,
                )

            # Wake device if sleeping, then read accel + temp + gyro (14 bytes)
            _spi_write_reg(spi, _MPU_REG_PWR_MGMT_1, 0x01)
            time.sleep(0.02)
            raw = _spi_read_reg(spi, _MPU_REG_ACCEL_XOUT_H, 14)
            if all(b == 0x00 for b in raw) or all(b == 0xFF for b in raw):
                return (
                    CheckStatus.FAIL,
                    f"MPU-9250 WHO_AM_I={hex(who_am_i)} OK, but sample bytes are "
                    f"stuck at {hex(raw[0])} (check power/SPI integrity).",
                    metrics,
                )

            ax = int.from_bytes(bytes(raw[0:2]), "big", signed=True)
            ay = int.from_bytes(bytes(raw[2:4]), "big", signed=True)
            az = int.from_bytes(bytes(raw[4:6]), "big", signed=True)
            metrics["raw_accel_lsb"] = [ax, ay, az]
            return (
                CheckStatus.PASS,
                f"MPU-9250 OK on SPI{bus}.{dev} (WHO_AM_I={hex(who_am_i)}, "
                f"raw_accel=({ax}, {ay}, {az}))",
                metrics,
            )
        finally:
            if spi is not None:
                try:
                    spi.close()
                except Exception:
                    pass

    return _timed_check("imu", "MPU-9250 6-DoF IMU (SPI0 CE0)", _probe)


def _mpu_i2c_master_read(spi: Any, reg: int, length: int = 1) -> List[int]:
    """Read ``length`` bytes from the AK8963 via MPU-9250 I2C master SLV0."""
    _spi_write_reg(spi, _MPU_REG_I2C_SLV0_ADDR, _AK8963_I2C_ADDR | _SPI_READ_BIT)
    _spi_write_reg(spi, _MPU_REG_I2C_SLV0_REG, reg)
    _spi_write_reg(spi, _MPU_REG_I2C_SLV0_CTRL, 0x80 | (length & 0x0F))
    try:
        time.sleep(0.02)
        return _spi_read_reg(spi, _MPU_REG_EXT_SENS_DATA_00, length)
    finally:
        # Leave SLV0 disabled so a later sensor init starts clean.
        try:
            _spi_write_reg(spi, _MPU_REG_I2C_SLV0_CTRL, 0x00)
        except Exception:
            pass


def _mpu_i2c_master_write(spi: Any, reg: int, value: int) -> None:
    """Write a single byte to the AK8963 via MPU-9250 I2C master SLV0."""
    _spi_write_reg(spi, _MPU_REG_I2C_SLV0_ADDR, _AK8963_I2C_ADDR)
    _spi_write_reg(spi, _MPU_REG_I2C_SLV0_REG, reg)
    _spi_write_reg(spi, _MPU_REG_I2C_SLV0_DO, value & 0xFF)
    _spi_write_reg(spi, _MPU_REG_I2C_SLV0_CTRL, 0x81)
    time.sleep(0.02)
    try:
        _spi_write_reg(spi, _MPU_REG_I2C_SLV0_CTRL, 0x00)
    except Exception:
        pass


def check_magnetometer(config: Optional[Dict[str, Any]] = None) -> DeviceCheckResult:
    """Probe the AK8963 magnetometer via the MPU-9250 internal I2C master.

    Verifies the ``WIA`` register (``0x00`` == ``0x48``) and reads the 3-byte
    factory FUSE ROM sensitivity adjustment (ASA) registers.

    Args:
        config: Optional configuration dictionary (uses ``spi_bus``,
            ``imu_spi_device``, and ``imu_spi_speed_hz``).

    Returns:
        Structured :class:`DeviceCheckResult` for the AK8963 magnetometer.
    """
    cfg = _resolve_config_dict(config)
    bus = int(cfg.get("spi_bus", 0))
    dev = int(cfg.get("imu_spi_device", 0))
    speed_hz = min(int(cfg.get("imu_spi_speed_hz", 8_000_000)), 1_000_000)

    def _probe() -> Tuple[CheckStatus, str, Dict[str, Any]]:
        try:
            import spidev  # type: ignore
        except ImportError:
            return (
                CheckStatus.FAIL,
                "spidev is not installed (install with `pip install spidev`).",
                {},
            )

        spi = None
        try:
            spi = spidev.SpiDev()
            spi.open(bus, dev)
            spi.max_speed_hz = speed_hz
            spi.mode = 0b00

            # Ensure MPU-9250 is awake and I2C master is enabled without clearing FIFO bit
            _spi_write_reg(spi, _MPU_REG_PWR_MGMT_1, 0x01)
            time.sleep(0.01)
            _spi_write_reg(spi, _MPU_REG_USER_CTRL, _MPU_USER_CTRL_FIFO_AND_I2C_MST)
            _spi_write_reg(spi, _MPU_REG_I2C_MST_CTRL, 0x0D)  # 400 kHz I2C master
            time.sleep(0.01)

            wia = _mpu_i2c_master_read(spi, _AK8963_REG_WIA, 1)[0]
            metrics: Dict[str, Any] = {
                "spi": f"/dev/spidev{bus}.{dev}",
                "wia": hex(wia),
            }
            if wia != _AK8963_WIA_EXPECTED:
                return (
                    CheckStatus.FAIL,
                    f"Unexpected AK8963 WIA={hex(wia)} via MPU-9250 I2C master "
                    "(expected 0x48).",
                    metrics,
                )

            # Read FUSE ROM ASA registers (Power-down -> FUSE ROM -> read -> Power-down)
            _mpu_i2c_master_write(spi, _AK8963_REG_CNTL1, 0x00)
            _mpu_i2c_master_write(spi, _AK8963_REG_CNTL1, 0x0F)
            asa = _mpu_i2c_master_read(spi, _AK8963_REG_ASAX, 3)
            _mpu_i2c_master_write(spi, _AK8963_REG_CNTL1, 0x00)

            metrics["asa_raw"] = asa
            if all(v == 0 for v in asa) or all(v == 0xFF for v in asa):
                return (
                    CheckStatus.WARN,
                    f"AK8963 WIA=0x48 OK, but FUSE ROM ASA values look invalid ({asa}).",
                    metrics,
                )
            return (
                CheckStatus.PASS,
                f"AK8963 OK via MPU-9250 SLV0 (WIA=0x48, ASA={asa})",
                metrics,
            )
        finally:
            if spi is not None:
                try:
                    spi.close()
                except Exception:
                    pass

    return _timed_check("mag", "AK8963 Magnetometer (I2C SLV0)", _probe)


def _compensate_bmp280(
    calib: Sequence[int], adc_t: int, adc_p: int
) -> Tuple[float, float]:
    """Compute BMP280 temperature (C) and pressure (hPa) from 24-byte calibration."""
    import struct

    (
        dig_t1,
        dig_t2,
        dig_t3,
        dig_p1,
        dig_p2,
        dig_p3,
        dig_p4,
        dig_p5,
        dig_p6,
        dig_p7,
        dig_p8,
        dig_p9,
    ) = struct.unpack("<HhhHhhhhhhhh", bytes(calib))

    var1 = (((adc_t / 16384.0) - (dig_t1 / 1024.0)) * dig_t2)
    var2 = (
        ((adc_t / 131072.0) - (dig_t1 / 8192.0))
        * ((adc_t / 131072.0) - (dig_t1 / 8192.0))
        * dig_t3
    )
    t_fine = var1 + var2
    temp_c = t_fine / 5120.0

    var1 = (t_fine / 2.0) - 64000.0
    var2 = var1 * var1 * dig_p6 / 32768.0
    var2 = var2 + var1 * dig_p5 * 2.0
    var2 = (var2 / 4.0) + (dig_p4 * 65536.0)
    var1 = (dig_p3 * var1 * var1 / 524288.0 + dig_p2 * var1) / 524288.0
    var1 = (1.0 + var1 / 32768.0) * dig_p1
    if var1 == 0.0:
        return temp_c, 0.0
    p = 1048576.0 - adc_p
    p = (p - (var2 / 4096.0)) * 6250.0 / var1
    var1 = dig_p9 * p * p / 2147483648.0
    var2 = p * dig_p8 / 32768.0
    pressure_pa = p + (var1 + var2 + dig_p7) / 16.0
    return temp_c, pressure_pa / 100.0


def check_bmp280(config: Optional[Dict[str, Any]] = None) -> DeviceCheckResult:
    """Probe the BMP280 barometer on SPI0 CE1 with a forced-mode measurement.

    Verifies chip ID (``0xD0`` == ``0x58``), reads the 24-byte factory
    calibration block, triggers a forced-mode sample, and checks physical bounds.

    Args:
        config: Optional configuration dictionary (uses ``spi_bus``,
            ``bmp_spi_device``, and ``bmp_spi_speed_hz``).

    Returns:
        Structured :class:`DeviceCheckResult` for the BMP280 barometer.
    """
    cfg = _resolve_config_dict(config)
    bus = int(cfg.get("spi_bus", 0))
    dev = int(cfg.get("bmp_spi_device", 1))
    speed_hz = int(cfg.get("bmp_spi_speed_hz", 500_000))

    def _probe() -> Tuple[CheckStatus, str, Dict[str, Any]]:
        try:
            import spidev  # type: ignore
        except ImportError:
            return (
                CheckStatus.FAIL,
                "spidev is not installed (install with `pip install spidev`).",
                {},
            )

        spi = None
        try:
            spi = spidev.SpiDev()
            spi.open(bus, dev)
            spi.max_speed_hz = speed_hz
            spi.mode = 0b00

            chip_id = _spi_read_reg(spi, _BMP280_REG_ID, 1)[0]
            metrics: Dict[str, Any] = {
                "spi": f"/dev/spidev{bus}.{dev}",
                "chip_id": hex(chip_id),
            }
            if chip_id != _BMP280_ID_EXPECTED:
                return (
                    CheckStatus.FAIL,
                    f"Unexpected BMP280 chip_id={hex(chip_id)} on SPI{bus}.{dev} "
                    "(expected 0x58; check CE1 wiring).",
                    metrics,
                )

            calib = _spi_read_reg(spi, _BMP280_REG_CALIB_START, 24)
            # Forced mode: osrs_t=1x (001), osrs_p=1x (001), mode=forced (01) -> 0x25
            _spi_write_reg(spi, _BMP280_REG_CTRL_MEAS, 0x25)
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                status = _spi_read_reg(spi, _BMP280_REG_STATUS, 1)[0]
                if (status & 0x08) == 0:
                    break
                time.sleep(0.005)

            raw = _spi_read_reg(spi, _BMP280_REG_PRESS_MSB, 6)
            adc_p = (raw[0] << 12) | (raw[1] << 4) | (raw[2] >> 4)
            adc_t = (raw[3] << 12) | (raw[4] << 4) | (raw[5] >> 4)
            temp_c, press_hpa = _compensate_bmp280(calib, adc_t, adc_p)
            metrics["temp_c"] = round(temp_c, 2)
            metrics["pressure_hpa"] = round(press_hpa, 2)

            if not (-40.0 <= temp_c <= 85.0 and 300.0 <= press_hpa <= 1100.0):
                return (
                    CheckStatus.WARN,
                    f"BMP280 chip_id=0x58 OK, but reading out of bounds "
                    f"({temp_c:.2f} C, {press_hpa:.2f} hPa).",
                    metrics,
                )
            return (
                CheckStatus.PASS,
                f"BMP280 OK on SPI{bus}.{dev} (id=0x58, {temp_c:.2f} C, {press_hpa:.2f} hPa)",
                metrics,
            )
        finally:
            if spi is not None:
                try:
                    spi.close()
                except Exception:
                    pass

    return _timed_check("bmp", "BMP280 Barometer (SPI0 CE1)", _probe)


def check_gps(config: Optional[Dict[str, Any]] = None) -> DeviceCheckResult:
    """Probe the u-blox NEO-M8N GNSS receiver on UART.

    Distinguishes three operational states:
    - ``PASS``: Valid NMEA stream with an active satellite fix.
    - ``WARN``: Valid NMEA stream detected, but no satellite fix yet (normal indoors).
    - ``FAIL``: UART missing/inaccessible or zero valid NMEA sentences received.

    Args:
        config: Optional configuration dictionary (uses ``gps_port``,
            ``gps_baudrate``, and ``gps_timeout_s``).

    Returns:
        Structured :class:`DeviceCheckResult` for the GNSS receiver.
    """
    cfg = _resolve_config_dict(config)
    port = str(cfg.get("gps_port", "/dev/ttyAMA0"))
    baudrate = int(cfg.get("gps_baudrate", 9600))
    timeout_s = float(cfg.get("gps_timeout_s", 3.0))
    gps_protocol = str(cfg.get("gps_protocol", "nmea")).lower()

    def _probe() -> Tuple[CheckStatus, str, Dict[str, Any]]:
        if not Path(port).exists():
            return (
                CheckStatus.FAIL,
                f"UART device {port} not found (verify dtoverlay/UART config).",
                {"port": port, "baudrate": baudrate},
            )
        try:
            import serial  # type: ignore
        except ImportError:
            return (
                CheckStatus.FAIL,
                "pyserial is not installed (install with `pip install pyserial`).",
                {"port": port},
            )

        try:
            import pynmea2  # type: ignore
        except ImportError:
            pynmea2 = None

        if gps_protocol == "ubx":
            ser = None

            def _count_valid_nmea(raw: bytes) -> int:
                count = 0
                for line in raw.replace(b"\r", b"\n").split(b"\n"):
                    text = line.decode("ascii", errors="ignore").strip()
                    if not text.startswith("$") or "*" not in text:
                        continue
                    if pynmea2 is not None:
                        try:
                            pynmea2.parse(text)
                        except Exception:
                            continue
                    count += 1
                return count

            def _read_window(probe_baud: int) -> bytes:
                nonlocal ser
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass
                ser = serial.Serial(
                    port=port, baudrate=probe_baud, timeout=0.5
                )
                deadline = time.monotonic() + timeout_s
                data = b""
                while time.monotonic() < deadline:
                    chunk = ser.read(64)
                    if not chunk:
                        continue
                    data += chunk
                    if b"\xb5\x62" in data:
                        break
                    if b"$" in data and b"*" in data and b"\n" in data:
                        break
                return data

            try:
                data = _read_window(baudrate)
                metrics = {
                    "port": port,
                    "baudrate": baudrate,
                    "protocol": "ubx",
                    "ubx_frames": int(data.count(b"\xb5\x62")),
                }
                if b"\xb5\x62" in data:
                    return (
                        CheckStatus.PASS,
                        f"GPS OK on {port}@{baudrate}: UBX frames detected",
                        metrics,
                    )
                nmea_count = _count_valid_nmea(data)
                if nmea_count:
                    metrics["valid_sentences"] = nmea_count
                    return (
                        CheckStatus.WARN,
                        f"GPS on {port}@{baudrate} streams NMEA, not UBX; "
                        "the UBX handler will configure it.",
                        metrics,
                    )
                # RAM-only UBX settings reset on power loss. A cold receiver
                # boots at 9600 baud with NMEA output, and a prior session
                # can leave it on another supported rate.
                for fallback_baud in dict.fromkeys((115200, 38400, 9600)):
                    if fallback_baud == baudrate:
                        continue
                    fallback = _read_window(fallback_baud)
                    metrics["fallback_baudrate"] = fallback_baud
                    if b"\xb5\x62" in fallback:
                        metrics["ubx_frames"] = int(
                            fallback.count(b"\xb5\x62")
                        )
                        return (
                            CheckStatus.WARN,
                            f"GPS on {port}@{fallback_baud} uses UBX; the "
                            "handler will switch it to the configured baud "
                            "rate.",
                            metrics,
                        )
                    fallback_nmea = _count_valid_nmea(fallback)
                    if fallback_nmea:
                        metrics["valid_sentences"] = fallback_nmea
                        if fallback_baud == 9600:
                            message = (
                                f"GPS on {port}@9600 streams NMEA (cold-boot "
                                "default); the handler will configure it."
                            )
                        else:
                            message = (
                                f"GPS on {port}@{fallback_baud} streams "
                                "NMEA; the handler will configure it."
                            )
                        return CheckStatus.WARN, message, metrics
                return (
                    CheckStatus.FAIL,
                    f"No UBX sync frames on {port}@{baudrate} within "
                    f"{timeout_s:.1f}s.",
                    metrics,
                )
            except Exception as exc:
                return (
                    CheckStatus.FAIL,
                    f"Could not read UBX stream on {port}: {exc}",
                    {"port": port, "baudrate": baudrate},
                )
            finally:
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass

        ser = None
        try:
            ser = serial.Serial(port=port, baudrate=baudrate, timeout=0.5)
            deadline = time.monotonic() + timeout_s
            valid_sentences = 0
            has_fix = False
            num_sats: Optional[int] = None
            seen_types: List[str] = []

            while time.monotonic() < deadline:
                raw_line = ser.readline()
                if not raw_line:
                    continue
                line = raw_line.decode("ascii", errors="ignore").strip()
                if not line.startswith("$"):
                    continue

                if pynmea2 is not None:
                    try:
                        msg = pynmea2.parse(line)
                    except Exception:
                        continue
                    valid_sentences += 1
                    stype = getattr(msg, "sentence_type", "")
                    if stype and stype not in seen_types:
                        seen_types.append(stype)
                    if stype == "GGA":
                        qual = int(getattr(msg, "gps_qual", 0) or 0)
                        sats_raw = getattr(msg, "num_sats", None)
                        if sats_raw:
                            try:
                                num_sats = int(sats_raw)
                            except ValueError:
                                pass
                        if qual > 0:
                            has_fix = True
                            break
                    elif stype == "RMC" and getattr(msg, "status", "") == "A":
                        has_fix = True
                        break
                else:
                    # Minimal fallback without pynmea2
                    if "*" in line:
                        valid_sentences += 1
                        parts = line.split(",")
                        tag = parts[0][3:] if len(parts[0]) >= 6 else parts[0]
                        if tag and tag not in seen_types:
                            seen_types.append(tag)
                        if tag == "GGA" and len(parts) > 6 and parts[6] not in ("", "0"):
                            has_fix = True
                            break
                        if tag == "RMC" and len(parts) > 2 and parts[2] == "A":
                            has_fix = True
                            break

            metrics: Dict[str, Any] = {
                "port": port,
                "baudrate": baudrate,
                "valid_sentences": valid_sentences,
                "sentence_types": seen_types,
                "has_fix": has_fix,
                "num_sats": num_sats,
            }
            if valid_sentences == 0:
                # The receiver may be in UBX binary mode from a prior session.
                # Probe common baud rates for the UBX sync word (0xB5 0x62).
                for try_baud in dict.fromkeys(
                    (baudrate, 115200, 38400, 9600)
                ):
                    ser2 = None
                    try:
                        ser2 = serial.Serial(
                            port=port, baudrate=try_baud, timeout=0.5
                        )
                        data = ser2.read(64)
                    except Exception:
                        continue
                    finally:
                        if ser2 is not None:
                            try:
                                ser2.close()
                            except Exception:
                                pass
                    if b"\xb5\x62" in (data or b""):
                        metrics["ubx_baudrate"] = try_baud
                        return (
                            CheckStatus.WARN,
                            f"GPS on {port} appears to be in UBX mode at "
                            f"{try_baud} baud (no NMEA at {baudrate}).",
                            metrics,
                        )
                return (
                    CheckStatus.FAIL,
                    f"No valid NMEA sentences on {port}@{baudrate} within {timeout_s:.1f}s "
                    "(check TX/RX wiring and baud rate).",
                    metrics,
                )
            if has_fix:
                sat_str = f", sats={num_sats}" if num_sats is not None else ""
                return (
                    CheckStatus.PASS,
                    f"GPS OK on {port}@{baudrate}: active fix{sat_str} "
                    f"({valid_sentences} NMEA sentences)",
                    metrics,
                )
            return (
                CheckStatus.WARN,
                f"GPS connected on {port}@{baudrate} ({valid_sentences} NMEA sentences: "
                f"{','.join(seen_types) or 'unknown'}), but no satellite fix yet.",
                metrics,
            )
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass

    return _timed_check("gps", "u-blox NEO-M8N GNSS (UART)", _probe)


_CHECK_REGISTRY: Dict[str, Callable[[Optional[Dict[str, Any]]], DeviceCheckResult]] = {
    "board": check_board,
    "basler": check_basler,
    "lwir": check_lwir,
    "imu": check_mpu9250,
    "mag": check_magnetometer,
    "bmp": check_bmp280,
    "gps": check_gps,
}


def run_connectivity_checks(
    devices: Optional[Sequence[str]] = None,
    config: Optional[Any] = None,
    *,
    force: bool = False,
    state_dir: Optional[Path] = None,
    respect_enabled_flags: bool = False,
) -> ConnectivityReport:
    """Run sequential one-by-one connectivity checks across requested devices.

    Args:
        devices: Ordered sequence of device keys from ``ALL_DEVICES``. Defaults
            to checking all devices in order.
        config: Optional ``CollectorConfig`` instance or dict of overrides.
        force: If ``True``, bypass the active-daemon safety lock.
        state_dir: Optional override for the EdgeSyncDAQ ``state/`` directory.
        respect_enabled_flags: If ``True``, mark devices disabled in ``config``
            (e.g. ``enable_gps=False``) as ``SKIP`` instead of probing them.

    Returns:
        A :class:`ConnectivityReport` containing per-device outcomes.

    Raises:
        ValueError: If ``devices`` contains an unknown device name.
    """
    selected = list(ALL_DEVICES) if devices is None else [d.strip().lower() for d in devices]
    unknown = [d for d in selected if d not in _CHECK_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown device(s): {', '.join(unknown)}. "
            f"Valid options: {', '.join(ALL_DEVICES)}."
        )

    cfg = _resolve_config_dict(config)
    t_start = time.perf_counter()

    if not force:
        idle, msg = check_daemon_idle(state_dir=state_dir)
        if not idle:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return ConnectivityReport(
                results=[
                    DeviceCheckResult(
                        device="daemon",
                        label="EdgeSyncDAQ Daemon Lock",
                        status=CheckStatus.FAIL,
                        summary=msg,
                        elapsed_ms=elapsed_ms,
                    )
                ],
                total_elapsed_ms=elapsed_ms,
                daemon_busy=True,
            )

    enable_key_map = {
        "basler": ("enable_basler_cam", "enable_basler"),
        "lwir": ("enable_thermal_cam", "enable_lwir"),
        "board": (
            "enable_board_temperature",
            "enable_cpu_monitor",
            "enable_board",
        ),
    }

    def _device_enabled(dev_key: str) -> Tuple[bool, str]:
        keys = enable_key_map.get(dev_key, (f"enable_{dev_key}",))
        if dev_key == "board":
            # Board check is enabled when either temperature or CPU monitor
            # is enabled; fall back to the legacy enable_board key.
            if "enable_board_temperature" in cfg:
                return (
                    bool(cfg.get("enable_board_temperature"))
                    or bool(cfg.get("enable_cpu_monitor", cfg.get("enable_board_temperature"))),
                    "enable_board_temperature or enable_cpu_monitor",
                )
            if "enable_cpu_monitor" in cfg:
                return (
                    bool(cfg.get("enable_cpu_monitor")),
                    "enable_cpu_monitor",
                )
            return bool(cfg.get("enable_board", True)), "enable_board"
        for key in keys:
            if key in cfg:
                return bool(cfg.get(key)), key
        return True, keys[0]

    results: List[DeviceCheckResult] = []
    for dev_key in selected:
        enabled, enable_key = _device_enabled(dev_key)
        if respect_enabled_flags and not enabled:
            results.append(
                DeviceCheckResult(
                    device=dev_key,
                    label=dev_key.upper(),
                    status=CheckStatus.SKIP,
                    summary=f"Skipped ({enable_key}=False in config).",
                    elapsed_ms=0.0,
                )
            )
            continue
        results.append(_CHECK_REGISTRY[dev_key](cfg))

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return ConnectivityReport(results=results, total_elapsed_ms=total_ms)


def _supports_color(use_color: Optional[bool] = None) -> bool:
    """Return ``True`` if ANSI color codes should be emitted."""
    if use_color is not None:
        return use_color
    if os.environ.get("NO_COLOR") is not None:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def format_report(
    report: ConnectivityReport, *, use_color: Optional[bool] = None
) -> str:
    """Render a :class:`ConnectivityReport` as a clean, aligned text table.

    Args:
        report: Completed connectivity check report.
        use_color: Explicit override for ANSI colors (auto-detects TTY and
            respects ``NO_COLOR`` when ``None``).

    Returns:
        Multi-line human-readable diagnostic summary.
    """
    color = _supports_color(use_color)
    ansi = {
        CheckStatus.PASS: "\033[32m",
        CheckStatus.WARN: "\033[33m",
        CheckStatus.FAIL: "\033[31m",
        CheckStatus.SKIP: "\033[90m",
    }
    reset = "\033[0m" if color else ""

    name_width = max((len(r.label) for r in report.results), default=12)
    lines: List[str] = [
        "EdgeSyncDAQ Sequential Hardware Connectivity Check",
        "=" * 72,
    ]
    for item in report.results:
        badge_raw = f"[{item.status.value:4s}]"
        badge = f"{ansi[item.status]}{badge_raw}{reset}" if color else badge_raw
        lines.append(
            f"{badge} {item.label:<{name_width}}  ({item.elapsed_ms:6.1f} ms)  {item.summary}"
        )

    counts = {s: 0 for s in CheckStatus}
    for item in report.results:
        counts[item.status] += 1
    lines.append("=" * 72)
    lines.append(
        f"Summary: {counts[CheckStatus.PASS]} PASS, "
        f"{counts[CheckStatus.WARN]} WARN, "
        f"{counts[CheckStatus.FAIL]} FAIL, "
        f"{counts[CheckStatus.SKIP]} SKIP  "
        f"(total {report.total_elapsed_ms:.1f} ms)"
    )
    return "\n".join(lines)


def _parse_csv_devices(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [tok.strip().lower() for tok in raw.split(",") if tok.strip()]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sequentially verify EdgeSyncDAQ sensor and camera connections."
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help=f"Comma-separated subset of devices to check ({','.join(ALL_DEVICES)}).",
    )
    parser.add_argument(
        "--skip",
        type=str,
        default=None,
        help="Comma-separated devices to skip.",
    )
    parser.add_argument(
        "--lwir-backend",
        choices=("v4l2", "opencv"),
        default=None,
        help="Override LWIR backend (default: CollectorConfig, opencv).",
    )
    parser.add_argument(
        "--lwir-device",
        type=str,
        default=None,
        help="Override LWIR V4L2 device path (e.g. /dev/video0).",
    )
    parser.add_argument(
        "--gps-port",
        type=str,
        default=None,
        help="Override GNSS UART port (e.g. /dev/ttyAMA0).",
    )
    parser.add_argument(
        "--gps-timeout",
        type=float,
        default=None,
        help="Seconds to wait for NMEA sentences (default: 3.0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run probes even if an EdgeSyncDAQ recording session appears active.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color codes in terminal output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for ``connectivity_check.py``.

    Args:
        argv: Optional command-line argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code ``0`` if no devices failed, or ``1`` if any probe failed.
    """
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    devices: Iterable[str] = _parse_csv_devices(args.only) or list(ALL_DEVICES)
    skip_set = set(_parse_csv_devices(args.skip))
    selected = [d for d in devices if d not in skip_set]

    overrides: Dict[str, Any] = {}
    if args.lwir_backend is not None:
        overrides["lwir_backend"] = args.lwir_backend
    if args.lwir_device is not None:
        overrides["lwir_device"] = args.lwir_device
    if args.gps_port is not None:
        overrides["gps_port"] = args.gps_port
    if args.gps_timeout is not None:
        overrides["gps_timeout_s"] = args.gps_timeout

    cfg = _resolve_config_dict(overrides or None)
    try:
        report = run_connectivity_checks(
            devices=selected,
            config=cfg,
            force=args.force,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.as_json:
        print(report.to_json())
    else:
        print(format_report(report, use_color=False if args.no_color else None))

    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())