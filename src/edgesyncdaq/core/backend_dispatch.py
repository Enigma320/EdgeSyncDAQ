r"""Unified launcher for the C++20 and Rust acquisition daemons.

The Python collector remains the default backend.  Native backends receive
the same expanded configuration through an atomically written public JSON
file in ``state/native_config.json`` and run with a stable command-line
contract. Native PID, state, commands, and history live in a private
``state/native/<session>`` folder so they cannot collide with the Python
collector's public IPC files.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Literal, Optional

from edgesyncdaq.utils.file_lock import (
    atomic_write,
    file_lock,
    read_json_file,
    write_json_file,
)

from .config import CollectorConfig

logger = logging.getLogger(__name__)

NativeBackend = Literal["cpp", "rust"]
_REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_native_binary(
    backend: NativeBackend,
    explicit_path: Optional[str] = None,
    repo_root: Optional[Path] = None,
) -> Path:
    r"""Resolve the executable for a native backend.

    Args:
        backend: Native backend name, ``"cpp"`` or ``"rust"``.
        explicit_path: Optional path that takes priority over the defaults.
        repo_root: Repository root.  Defaults to the checkout that contains
            this package.

    Returns:
        pathlib.Path: Existing native executable path.

    Raises:
        ValueError: If ``backend`` is not a native backend.
        FileNotFoundError: If no executable is found.
    """
    backend_name = str(backend).lower()
    if backend_name not in {"cpp", "rust"}:
        raise ValueError("backend must be 'cpp' or 'rust'")
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    if explicit_path:
        candidate = Path(explicit_path).expanduser()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"Native binary for {backend_name} was not found at {candidate}. "
            f"Run python3 prepare_daq.py --build-{backend_name}."
        )
    if backend_name == "cpp":
        candidates = [
            root / "src" / "native" / "cpp" / "build" / "edgesyncdaqd",
            root / "src" / "native" / "cpp" / "build-release" / "edgesyncdaqd",
            Path(shutil.which("edgesyncdaqd") or ""),
        ]
        build_hint = "python3 prepare_daq.py --build-cpp"
    else:
        candidates = [
            root / "src" / "native" / "rust" / "target" / "release" / "edgesyncdaq-rs",
            root / "src" / "native" / "rust" / "target" / "release" / "edgesyncdaqd",
            Path(shutil.which("edgesyncdaq-rs") or ""),
        ]
        build_hint = "python3 prepare_daq.py --build-rust"
    for candidate in candidates:
        if candidate and str(candidate) != "." and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No {backend_name} native binary found. Run {build_hint} first, "
        "or set native_binary_path."
    )


def prepare_native_config_payload(config: Any) -> Dict[str, Any]:
    r"""Build the JSON payload consumed by both native daemons.

    Args:
        config: A :class:`CollectorConfig` or a mapping accepted by
            :meth:`CollectorConfig.from_dict`.

    Returns:
        dict[str, Any]: All collector fields plus the fully expanded
        ``cpu_scheduling`` object covering all 12 handlers.
    """
    if not isinstance(config, CollectorConfig):
        config = CollectorConfig.from_dict(config)
    payload = config.to_dict()
    payload["cpu_scheduling"] = config.resolved_cpu_scheduling().to_dict()
    return payload


def _is_elf_file(path: Path) -> bool:
    r"""Return ``True`` when ``path`` starts with the ELF magic bytes."""
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"\x7fELF"
    except OSError:
        return False


def _windows_path_to_wsl(value: str) -> str:
    r"""Convert a Windows drive path to its WSL ``/mnt/<drive>`` path."""
    if len(value) >= 2 and value[1] == ":" and value[0].isalpha():
        rest = value[2:].replace("\\", "/")
        if not rest.startswith("/"):
            rest = "/" + rest
        return f"/mnt/{value[0].lower()}{rest}"
    return value


def wsl_command_available(distro: Optional[str] = None) -> bool:
    r"""Return ``True`` when WSL can run a command in the selected distro."""
    if os.name != "nt":
        return False
    if shutil.which("wsl.exe") is None:
        return False
    selected = distro or os.environ.get("EDGESYNCDAQ_WSL_DISTRO", "Ubuntu")
    try:
        completed = subprocess.run(
            ["wsl.exe", "-d", selected, "--", "true"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _wsl_wrapped_command(args: list[str]) -> list[str]:
    r"""Wrap a Linux ELF command in WSL when Python runs on Windows.

    Native daemons are built for the Raspberry Pi 5 (aarch64 Linux).  During
    development and CI on Windows, an x86_64 Linux ELF build in WSL can be
    executed transparently by translating the binary and path arguments.
    The wrapper is a no-op on Linux hosts and for non-ELF targets.

    Args:
        args: Native daemon command line.

    Returns:
        list[str]: Original command, or a ``wsl.exe`` command wrapper.
    """
    if os.name != "nt" or not args:
        return args
    binary = Path(args[0]).resolve()
    if not _is_elf_file(binary):
        return args
    distro = os.environ.get("EDGESYNCDAQ_WSL_DISTRO", "Ubuntu")
    if not wsl_command_available(distro):
        if shutil.which("wsl.exe") is None:
            raise FileNotFoundError(
                "WSL is required to run a Linux native binary on Windows. "
                "Install WSL or build a Windows native binary."
            )
        raise RuntimeError(
            f"WSL distro {distro!r} is not available. Install it or set "
            "EDGESYNCDAQ_WSL_DISTRO to an installed distro."
        )
    converted = []
    for arg in args[1:]:
        if arg.startswith("-"):
            converted.append(arg)
        else:
            converted.append(
                _windows_path_to_wsl(str(Path(arg).resolve()))
            )
    return [
        "wsl.exe", "-d", distro, "--",
        _windows_path_to_wsl(str(binary)), *converted,
    ]


def default_data_dir(repo_root: Optional[Path] = None) -> Path:
    r"""Return the default timestamped session folder under ``data/``."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    home = Path(os.environ.get("EDGESYNCDAQ_HOME", str(root))).expanduser()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    return home / "data" / stamp


def _validate_native_settings(config: CollectorConfig, *, hil: bool) -> None:
    r"""Reject settings that the native daemons cannot honor."""
    if config.frame_storage not in {"directory", "blob"}:
        raise ValueError(
            f"Native backend supports only frame_storage 'directory' or "
            f"'blob', not {config.frame_storage!r}. Use backend='python' "
            "or change frame_storage."
        )
    if config.dry_run:
        raise ValueError(
            "Native backend does not support dry_run=True. Set dry_run=false "
            "or use backend='python'."
        )
    if config.gc_mode != "default":
        raise ValueError(
            "Native backend does not run Python garbage-collector tuning "
            f"(gc_mode={config.gc_mode!r}). Use gc_mode='default' or "
            "backend='python'."
        )
    if config.imu_calibration:
        raise ValueError(
            "Native backend does not support imu_calibration=True. Use "
            "backend='python' or disable imu_calibration."
        )
    if config.offline_refine_method != "none":
        raise ValueError(
            "Native backend does not support offline_refine_method="
            f"{config.offline_refine_method!r}. Use 'none' or backend='python'."
        )
    unsupported_defaults = (
        ("compress_frames", True),
        ("enable_sensor_queue", True),
        ("enable_frame_queue", True),
        ("starting_delay", 0.0),
        ("num_frame_saver_threads", 2),
        ("storage_buffer_bytes", 4 * 1024 * 1024),
        ("shm_ring_slots", 32),
        ("fsync_mode", "end"),
        ("frame_worker_backend", "thread"),
        ("jpeg_encoder", "opencv"),
        ("background_save_mode", "enabled"),
        ("camera_sync_mode", "auto"),
        ("lwir_backend", "opencv"),
    )
    for field_name, expected in unsupported_defaults:
        actual = getattr(config, field_name)
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            differs = float(actual) != float(expected)
        else:
            differs = actual != expected
        if differs:
            raise ValueError(
                f"Native backend does not support {field_name}={actual!r}. "
                f"Use {field_name}={expected!r} or backend='python'."
            )
    if hil and (
        int(config.hil_jitter_ns) != 50_000
        or float(config.hil_clock_drift_ppm) != 5.0
        or float(config.hil_usb_stall_prob) != 0.0
        or float(config.hil_usb_stall_ms) != 120.0
        or float(config.hil_disk_latency_ms) != 0.5
    ):
        raise ValueError(
            "Native HIL does not simulate jitter, clock drift, USB stalls, "
            "or disk latency. Use the default hil_* values or "
            "backend='python'."
        )
    if not hil:
        if config.enable_auto_exposure:
            raise ValueError(
                "Native backend does not support enable_auto_exposure=True."
            )
        if config.lwir_camera_index != 0:
            raise ValueError(
                "Native backend supports only lwir_camera_index=0."
            )
        if config.gps_gnss_profile != "default":
            raise ValueError(
                "Native backend does not support gps_gnss_profile="
                f"{config.gps_gnss_profile!r}."
            )
        if config.gps_dynamic_model != "portable":
            raise ValueError(
                "Native backend does not support gps_dynamic_model="
                f"{config.gps_dynamic_model!r}."
            )
        if config.cam1_exposure is not None and float(config.cam1_exposure) != 5000.0:
            raise ValueError(
                "Native backend does not support custom cam1_exposure."
            )
        if config.cam1_gain is not None and float(config.cam1_gain) != 10.0:
            raise ValueError(
                "Native backend does not support custom cam1_gain."
            )


class NativeDaemonProcess:
    r"""Launch and control one native daemon process.

    Args:
        backend: ``"cpp"`` or ``"rust"``.
        config: Collector settings as a config object or mapping.
        state_dir: Public IPC state folder. Defaults to ``<repo>/state``.
            Native daemon files go under ``state_dir/native/<session>``.
        data_dir: Session output folder.
        hil: Enable deterministic hardware-in-the-loop mode.
        explicit_path: Optional native binary override.
        repo_root: Repository root for default path resolution.
    """

    def __init__(
        self,
        backend: NativeBackend,
        config: Any,
        *,
        state_dir: Optional[os.PathLike[str] | str] = None,
        data_dir: Optional[os.PathLike[str] | str] = None,
        hil: Optional[bool] = None,
        explicit_path: Optional[str] = None,
        repo_root: Optional[Path] = None,
    ) -> None:
        if str(backend).lower() not in {"cpp", "rust"}:
            raise ValueError("backend must be 'cpp' or 'rust'")
        self.backend: NativeBackend = str(backend).lower()  # type: ignore[assignment]
        if not isinstance(config, CollectorConfig):
            self.config = CollectorConfig.from_dict(config)
            raw_config = dict(config) if isinstance(config, dict) else {}
        else:
            self.config = config
            raw_config = {}
        self.repo_root = Path(repo_root) if repo_root is not None else _REPO_ROOT
        self.state_dir = (
            Path(state_dir)
            if state_dir is not None
            else self.repo_root / "state"
        )
        session_id = (
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            + f"_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        )
        # Native daemons write their own PID, state, history, and commands.
        # Keep those files away from the Python daemon's public IPC files.
        self.native_state_dir = self.state_dir / "native" / session_id
        if data_dir is not None:
            self.data_dir = Path(data_dir)
        elif raw_config.get("data_dir"):
            self.data_dir = Path(str(raw_config["data_dir"]))
        else:
            self.data_dir = default_data_dir(self.repo_root)
        self.hil = bool(self.config.hil_simulate if hil is None else hil)
        _validate_native_settings(self.config, hil=self.hil)
        self.explicit_path = explicit_path or self.config.native_binary_path
        self.binary_path: Optional[Path] = None
        self.config_path = self.state_dir / "native_config.json"
        self.process: Optional[subprocess.Popen[Any]] = None
        self._stop_requested = False

    def write_config(self) -> Path:
        r"""Atomically write ``native_config.json`` and return its path."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        payload = prepare_native_config_payload(self.config)
        with file_lock(self.config_path):
            atomic_write(
                self.config_path,
                json.dumps(payload, indent=2),
            )
        return self.config_path

    def command(self) -> list[str]:
        r"""Return the complete native daemon command line."""
        if self.binary_path is None:
            raise RuntimeError("native binary is not resolved")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.native_state_dir.mkdir(parents=True, exist_ok=True)
        args = [
            str(self.binary_path),
            "--config", str(self.config_path),
            "--state-dir", str(self.native_state_dir),
            "--data-dir", str(self.data_dir),
        ]
        if self.hil:
            args.append("--hil")
        return args

    def start(self) -> subprocess.Popen[Any]:
        r"""Write the config and start the daemon process.

        Returns:
            subprocess.Popen: Running process handle.
        """
        self.binary_path = resolve_native_binary(
            self.backend,
            explicit_path=self.explicit_path,
            repo_root=self.repo_root,
        )
        self.write_config()
        if self.config.safe_mode and not self.hil and not self.config.dry_run:
            from .preflight import format_preflight_failure, run_preflight_check

            report = run_preflight_check(self.config.to_dict())
            if not report.get("all_passed", True):
                raise RuntimeError(format_preflight_failure(report))
        logger.info("Starting native backend %s: %s", self.backend, self.binary_path)
        self._stop_requested = False
        self.process = subprocess.Popen(
            _wsl_wrapped_command(self.command()),
            stdin=subprocess.DEVNULL,
        )
        return self.process

    @property
    def pid(self) -> Optional[int]:
        r"""Return the child process ID, or ``None`` before start."""
        return self.process.pid if self.process is not None else None

    def poll(self) -> Optional[int]:
        r"""Return the process exit code, or ``None`` when still running."""
        return None if self.process is None else self.process.poll()

    def request_stop(self) -> bool:
        r"""Write a stop command into the private native state folder."""
        if self.process is None or self.process.poll() is not None:
            return False
        if self._stop_requested:
            return False
        commands_dir = self.native_state_dir / "commands"
        commands_dir.mkdir(parents=True, exist_ok=True)
        command_id = uuid.uuid4().hex[:8]
        command_path = (
            commands_dir / f"cmd_{time.time_ns()}_{command_id}.json"
        )
        payload = {
            "id": command_id,
            "type": "stop",
            "params": {},
            "timestamp": time.time(),
        }
        with file_lock(command_path):
            atomic_write(command_path, json.dumps(payload))
        self._stop_requested = True
        return True

    def terminate(self, timeout: float = 10.0) -> int:
        r"""Request a clean stop, then force termination if needed.

        The stop command lets a native daemon flush its rings even when it
        runs through the WSL wrapper. If it does not exit in time, SIGTERM
        and then a kill are used as fallbacks.

        Args:
            timeout: Seconds to wait before forcing termination.

        Returns:
            int: Child process return code.
        """
        if self.process is None:
            return 0
        if self.process.poll() is None:
            self.request_stop()
            try:
                self.process.wait(timeout=max(0.1, float(timeout)))
            except subprocess.TimeoutExpired:
                logger.warning(
                    "Native daemon did not stop in %.1f s; forcing termination",
                    timeout,
                )
                try:
                    if hasattr(signal, "SIGTERM"):
                        self.process.send_signal(signal.SIGTERM)
                    else:  # pragma: no cover - non-POSIX fallback
                        self.process.terminate()
                except (ProcessLookupError, OSError):
                    pass
                try:
                    self.process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        self.process.kill()
                    except OSError:
                        pass
                    self.process.wait(timeout=5.0)
        code = self.process.returncode
        return 0 if code is None else int(code)

    @contextlib.contextmanager
    def _forward_signals(self) -> Iterator[None]:
        r"""Install temporary SIGTERM/SIGINT forwarders in the main thread."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous: Dict[int, Any] = {}

        def _forward(_signum: int, _frame: Any) -> None:
            if self.process is not None and self.process.poll() is None:
                # Prefer the stop command so a WSL-wrapped daemon receives it.
                try:
                    self.request_stop()
                except OSError:
                    pass
                try:
                    self.process.send_signal(signal.SIGTERM)
                except (ProcessLookupError, OSError):
                    pass

        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                previous[sig] = signal.getsignal(sig)
                signal.signal(sig, _forward)
            except (ValueError, OSError):
                continue
        try:
            yield
        finally:
            for sig, handler in previous.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

    def wait(
        self,
        *,
        stop_event: Optional[threading.Event] = None,
        timeout: Optional[float] = None,
    ) -> int:
        r"""Wait for the daemon and return its exit code.

        Args:
            stop_event: When set, the daemon receives a clean stop request.
            timeout: Optional wall-clock limit in seconds.

        Returns:
            int: Child process return code.
        """
        if self.process is None:
            raise RuntimeError("native process has not been started")
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        with self._forward_signals():
            while self.process.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    return self.terminate()
                if deadline is not None and time.monotonic() >= deadline:
                    logger.warning("Native daemon timeout after %.1f s", timeout)
                    self.terminate()
                    break
                time.sleep(0.05)
        code = self.process.returncode
        return 0 if code is None else int(code)


def record_native_history(
    state_dir: os.PathLike[str] | str,
    backend: str,
    data_dir: os.PathLike[str] | str,
) -> Optional[Dict[str, Any]]:
    r"""Append one run-history record from a native ``record_summary.json``."""
    summary_path = Path(data_dir) / "record_summary.json"
    if not summary_path.is_file():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            return None
        record_info = summary.get("record")
        record_info = record_info if isinstance(record_info, dict) else {}
        frames = summary.get("frames")
        frames = frames if isinstance(frames, dict) else {}
        sensors = summary.get("sensors")
        sensors = sensors if isinstance(sensors, dict) else {}
        quality = summary.get("data_quality")
        quality = quality if isinstance(quality, dict) else {}
        elapsed = float(
            record_info.get(
                "elapsed_time", record_info.get("duration_seconds", 0.0)
            )
            or 0.0
        )
        frames_written = int(frames.get("basler_written", 0) or 0) + int(
            frames.get("thermal_written", 0) or 0
        )
        frames_dropped = int(quality.get("frames_dropped", 0) or 0) + int(
            quality.get("frames_queue_dropped", 0) or 0
        )
        record = {
            "Timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "Duration": f"{elapsed:.1f}s",
            "Frames": frames_written,
            "IMU Samples": int(sensors.get("imu_count", 0) or 0),
            "GPS Points": int(sensors.get("gps_count", 0) or 0),
            "Sensors Dropped": int(quality.get("sensors_dropped", 0) or 0),
            "Frames Dropped": frames_dropped,
            "Data Dir": str(data_dir),
            "Summary SHA256": hashlib.sha256(
                summary_path.read_bytes()
            ).hexdigest(),
            "Summary Path": str(summary_path),
            "Backend": str(summary.get("backend") or backend),
        }
        history_path = Path(state_dir) / "run_history.json"
        with file_lock(history_path):
            history = read_json_file(history_path, [])
            if not isinstance(history, list):
                history = []
            history.append(record)
            write_json_file(history_path, history[-50:])
        return record
    except Exception:
        logger.warning("Could not record native run history", exc_info=True)
        return None


def run_native_oneshot(
    config: Any,
    *,
    backend: Optional[NativeBackend] = None,
    state_dir: Optional[os.PathLike[str] | str] = None,
    data_dir: Optional[os.PathLike[str] | str] = None,
    hil: Optional[bool] = None,
    explicit_path: Optional[str] = None,
    repo_root: Optional[Path] = None,
    timeout: Optional[float] = None,
    stop_event: Optional[threading.Event] = None,
    on_process: Optional[Callable[[NativeDaemonProcess], None]] = None,
    record_history: bool = True,
) -> int:
    r"""Run one native acquisition session and return its exit code.

    Args:
        config: Collector settings object or mapping.  A mapping may also
            carry ``data_dir`` and ``backend`` keys.
        backend: Optional backend override.
        state_dir: Public IPC state folder. Defaults to ``<repo>/state``.
        data_dir: Session output folder.
        hil: Enable HIL mode.  Defaults to ``config.hil_simulate``.
        explicit_path: Optional native binary override.
        repo_root: Repository root for default paths.
        timeout: Optional wall-clock limit in seconds.
        stop_event: Event that requests a clean stop.
        on_process: Callback invoked after the child process starts.
        record_history: Append one history record from the session summary
            when the daemon exits with code zero. Default: ``True``.

    Returns:
        int: Native process exit code.

    Raises:
        ValueError: If the selected backend is not native.
        FileNotFoundError: If the binary is missing.
    """
    raw: Dict[str, Any] = dict(config) if isinstance(config, dict) else {}
    selected = backend or raw.get("backend")
    if isinstance(config, CollectorConfig) and backend is None:
        selected = config.backend
    if selected is None:
        selected = "cpp"
    if str(selected).lower() not in {"cpp", "rust"}:
        raise ValueError("run_native_oneshot requires backend 'cpp' or 'rust'")
    process = NativeDaemonProcess(
        str(selected).lower(),  # type: ignore[arg-type]
        config,
        state_dir=state_dir,
        data_dir=data_dir,
        hil=hil,
        explicit_path=explicit_path,
        repo_root=repo_root,
    )
    process.start()
    if on_process is not None:
        on_process(process)
    rc = process.wait(stop_event=stop_event, timeout=timeout)
    if record_history and rc == 0:
        record_native_history(
            process.state_dir, process.backend, process.data_dir
        )
    return rc


__all__ = [
    "NativeDaemonProcess",
    "NativeBackend",
    "default_data_dir",
    "prepare_native_config_payload",
    "record_native_history",
    "resolve_native_binary",
    "run_native_oneshot",
    "wsl_command_available",
]
