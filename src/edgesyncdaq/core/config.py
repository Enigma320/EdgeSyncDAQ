r"""Typed configuration for :class:`DataCollector`.

The dataclass is the single source of truth for collector settings. It can be
built from a dictionary, validated up front, and passed to ``DataCollector``
as ``config=CollectorConfig(...)``. ``DataCollector(**kwargs)`` remains
supported for backward compatibility.

The module also defines the native runtime settings: ``backend``
(``python``, ``cpp``, or ``rust``), ``native_binary_path``, and
``cpu_scheduling``. :class:`CpuSchedulingConfig` maps the 12 handler names to
cores, policy, and priority, and expands the 5 presets (``unpinned``,
``subsystem``, ``hybrid_recommended``, ``pipeline``, ``custom``).
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Literal, Optional, Tuple, Union

logger = logging.getLogger(__name__)

CPU_SCHEDULING_HANDLERS: tuple[str, ...] = (
    "board",
    "state_ipc",
    "imu",
    "mag",
    "bmp",
    "gps",
    "basler_grab",
    "lwir_grab",
    "basler_encode",
    "lwir_encode",
    "sensor_writer",
    "frame_writer",
)
CPU_SCHEDULING_PRESETS: tuple[str, ...] = (
    "unpinned",
    "subsystem",
    "hybrid_recommended",
    "pipeline",
    "custom",
)


@dataclass
class HandlerAffinityConfig:
    r"""CPU affinity and scheduler policy for one native handler.

    Args:
        cores: Allowed CPU core identifiers in the range 0..3.
        policy: ``"OTHER"``, ``"FIFO"``, or ``"RR"``.
        priority: Scheduler priority. ``0`` for OTHER, ``1..99`` for FIFO/RR.

    Raises:
        ValueError: If a core, policy, or priority is invalid.
    """
    cores: list[int]
    policy: Literal["OTHER", "FIFO", "RR"] = "OTHER"
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.cores, (list, tuple)) or not self.cores:
            raise ValueError("cores must be a non-empty list")
        normalized: list[int] = []
        for core in self.cores:
            if isinstance(core, bool) or not isinstance(core, int):
                raise ValueError("core identifiers must be integers")
            if not 0 <= core <= 3:
                raise ValueError("core identifiers must be in the range 0..3")
            normalized.append(int(core))
        self.cores = sorted(set(normalized))
        policy = str(self.policy).upper()
        if policy not in {"OTHER", "FIFO", "RR"}:
            raise ValueError("policy must be OTHER, FIFO, or RR")
        self.policy = policy  # type: ignore[assignment]
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("priority must be an integer")
        if policy == "OTHER":
            if self.priority != 0:
                raise ValueError("SCHED_OTHER priority must be 0")
        elif not 1 <= self.priority <= 99:
            raise ValueError("SCHED_FIFO/SCHED_RR priority must be in 1..99")

    def to_dict(self) -> Dict[str, Any]:
        r"""Return a JSON-serializable handler affinity dictionary."""
        return {
            "cores": list(self.cores),
            "policy": self.policy,
            "priority": int(self.priority),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HandlerAffinityConfig":
        r"""Build and validate a handler affinity from a mapping."""
        if not isinstance(data, dict):
            raise TypeError("handler affinity must be a dictionary")
        return cls(
            cores=data.get("cores", []),
            policy=data.get("policy", "OTHER"),
            priority=data.get("priority", 0),
        )


def _preset_handlers(preset: str) -> Dict[str, HandlerAffinityConfig]:
    r"""Return the complete 12-handler mapping for a preset."""
    def h(cores: list[int], policy: str = "OTHER", priority: int = 0) -> HandlerAffinityConfig:
        return HandlerAffinityConfig(cores=cores, policy=policy, priority=priority)  # type: ignore[arg-type]

    if preset == "unpinned":
        return {name: h([0, 1, 2, 3]) for name in CPU_SCHEDULING_HANDLERS}
    if preset == "hybrid_recommended":
        return {
            "board": h([0]), "state_ipc": h([0]),
            "imu": h([1], "FIFO", 80), "mag": h([1], "FIFO", 80),
            "bmp": h([1], "FIFO", 80), "gps": h([1], "FIFO", 70),
            "basler_grab": h([2], "FIFO", 75),
            "lwir_grab": h([2], "FIFO", 72),
            "basler_encode": h([3], "RR", 55),
            "lwir_encode": h([3], "RR", 55),
            "sensor_writer": h([3]), "frame_writer": h([3]),
        }
    if preset == "subsystem":
        return {
            "board": h([0]), "state_ipc": h([0]),
            "imu": h([1], "FIFO", 80), "mag": h([1], "FIFO", 80),
            "bmp": h([1], "FIFO", 80), "gps": h([1], "FIFO", 70),
            "basler_grab": h([2], "FIFO", 75),
            "lwir_grab": h([2], "FIFO", 72),
            "basler_encode": h([2], "RR", 55),
            "lwir_encode": h([2], "RR", 55),
            "sensor_writer": h([3]), "frame_writer": h([3]),
        }
    if preset == "pipeline":
        return {
            "board": h([0]), "state_ipc": h([0]),
            "imu": h([1], "FIFO", 80), "mag": h([1], "FIFO", 80),
            "bmp": h([1], "FIFO", 80), "gps": h([1], "FIFO", 70),
            "basler_grab": h([1], "FIFO", 75),
            "lwir_grab": h([1], "FIFO", 72),
            "basler_encode": h([2], "RR", 55),
            "lwir_encode": h([2], "RR", 55),
            "sensor_writer": h([3]), "frame_writer": h([3]),
        }
    if preset == "custom":
        return _preset_handlers("hybrid_recommended")
    raise ValueError(
        f"Unknown CPU scheduling preset: {preset!r}; expected one of "
        + ", ".join(CPU_SCHEDULING_PRESETS)
    )


@dataclass
class CpuSchedulingConfig:
    r"""Declarative 12-handler CPU scheduling configuration.

    Args:
        preset: Scheduling preset name or ``"custom"``.
        mlock_ram: Call ``mlockall`` after native buffers are allocated.
        spi0_shared_thread: Accepted for schema compatibility. Native
            backends always run separate IMU, magnetometer, and barometer
            threads that share one SPI0 bus behind a mutex.
        handlers: Complete mapping from handler name to affinity settings.

    Raises:
        ValueError: If the preset or any handler setting is invalid.
    """
    preset: Literal[
        "unpinned", "subsystem", "hybrid_recommended", "pipeline", "custom"
    ] = "hybrid_recommended"
    mlock_ram: bool = True
    spi0_shared_thread: bool = True
    handlers: Dict[str, HandlerAffinityConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        preset = str(self.preset).lower()
        if preset not in CPU_SCHEDULING_PRESETS:
            raise ValueError(
                f"Unknown CPU scheduling preset: {preset!r}; expected one of "
                + ", ".join(CPU_SCHEDULING_PRESETS)
            )
        self.preset = preset  # type: ignore[assignment]
        if not isinstance(self.mlock_ram, bool):
            raise ValueError("cpu_scheduling.mlock_ram must be a boolean")
        if not isinstance(self.spi0_shared_thread, bool):
            raise ValueError(
                "cpu_scheduling.spi0_shared_thread must be a boolean"
            )
        base = _preset_handlers(preset)
        converted: Dict[str, HandlerAffinityConfig] = {}
        raw = self.handlers
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise TypeError("cpu_scheduling.handlers must be a mapping")
        for name, value in raw.items():
            if name not in CPU_SCHEDULING_HANDLERS:
                raise ValueError(f"Unknown CPU scheduling handler: {name!r}")
            if isinstance(value, HandlerAffinityConfig):
                converted[name] = value
            elif isinstance(value, dict):
                converted[name] = HandlerAffinityConfig.from_dict(value)
            else:
                raise TypeError("handler affinity must be a dict or HandlerAffinityConfig")
        base.update(converted)
        self.handlers = base

    def to_dict(self) -> Dict[str, Any]:
        r"""Return the fully expanded JSON-serializable scheduling config."""
        return {
            "preset": self.preset,
            "mlock_ram": bool(self.mlock_ram),
            "spi0_shared_thread": bool(self.spi0_shared_thread),
            "handlers": {
                name: self.handlers[name].to_dict()
                for name in CPU_SCHEDULING_HANDLERS
            },
        }

    @classmethod
    def from_dict(cls, data: Union["CpuSchedulingConfig", Dict[str, Any]]) -> "CpuSchedulingConfig":
        r"""Build a scheduling config from a mapping or existing object."""
        if isinstance(data, cls):
            return cls.from_dict(data.to_dict())
        if not isinstance(data, dict):
            raise TypeError("cpu_scheduling must be a dictionary")
        handlers = data.get("handlers")
        return cls(
            preset=data.get("preset", "hybrid_recommended"),
            mlock_ram=data.get("mlock_ram", True),
            spi0_shared_thread=data.get("spi0_shared_thread", True),
            handlers={} if handlers is None else handlers,
        )


def build_cpu_scheduling_preset(preset: str) -> CpuSchedulingConfig:
    r"""Build a validated :class:`CpuSchedulingConfig` for a named preset.

    Args:
        preset: One of ``unpinned``, ``subsystem``, ``hybrid_recommended``,
            ``pipeline``, or ``custom``.

    Returns:
        CpuSchedulingConfig: Complete 12-handler configuration.

    Raises:
        ValueError: If ``preset`` is unknown.
    """
    name = str(preset).lower()
    if name not in CPU_SCHEDULING_PRESETS:
        raise ValueError(
            f"Unknown CPU scheduling preset: {preset!r}; expected one of "
            + ", ".join(CPU_SCHEDULING_PRESETS)
        )
    return CpuSchedulingConfig(preset=name)  # type: ignore[arg-type]


@dataclass
class CollectorConfig:
    r"""Validated configuration for one :class:`DataCollector` session.

    Every field has a default. ``__post_init__`` checks ranges and choices
    and raises ``ValueError`` for invalid settings before hardware opens.
    Units follow the field name: durations in seconds, rates in hertz,
    exposure in microseconds, gain in dB, and sizes in bytes or counts.

    ``backend`` selects the Python, C++20, or Rust runtime.
    ``native_binary_path`` overrides the default native executable path.
    ``cpu_scheduling`` is a :class:`CpuSchedulingConfig`, a dictionary, or
    ``None`` for the default ``hybrid_recommended`` preset. The ``hil_*``
    fields control deterministic hardware-in-the-loop simulation.
    """
    duration: float = 60.0
    enable_basler_cam: bool = True
    enable_thermal_cam: bool = True
    enable_imu: bool = True
    enable_mag: bool = True
    enable_bmp: bool = True
    enable_gps: bool = True
    enable_board_temperature: bool = True
    enable_cpu_monitor: bool = True
    target_imu_rate: int = 1000
    target_mag_rate: int = 100
    target_bmp_rate: int = 10
    target_gps_rate: int = 1
    ensure_gps_lock: bool = True
    gps_lock_timeout_s: float = 60.0
    sensor_write_buffer_size: int = 1000
    compression_quality: int = 70
    num_frame_saver_threads: int = 2
    compress_frames: bool = True
    cam1_fps_limit: Optional[float] = None
    cam2_fps_limit: Optional[float] = None
    cam1_exposure: float = 5000.0
    cam1_gain: float = 10.0
    enable_auto_exposure: bool = False
    enable_software_auto_exposure: bool = True
    lwir_backend: str = "opencv"
    use_imu_FIFO: bool = True
    fifo_max_samples: int = 40
    fifo_min_samples: int = 10
    enable_sensor_queue: bool = True
    enable_frame_queue: bool = True
    sensor_queue_maxsize: int = 10000
    frame_queue_maxsize: int = 100
    frame_writer_batch_size: int = 1
    background_save_mode: str = "enabled"
    use_cam1_moving_average: bool = True
    use_cam2_moving_average: bool = True
    cam1_offset_avg_size: int = 200
    cam1_calibration_frames: int = 10
    cam2_offset_avg_size: int = 200
    cam2_calibration_frames: int = 10
    use_cam1_outlier_rejection: bool = True
    use_cam2_outlier_rejection: bool = True
    use_cam1_lower_envelope: bool = False
    use_cam2_lower_envelope: bool = False
    starting_delay: float = 0.0
    exposure_interval: int = 10
    max_flush_interval: Optional[float] = 0.5
    lwir_camera_index: int = 0
    acquisition_cores: Tuple[int, ...] = (0, 1)
    frame_saver_cores: Tuple[int, ...] = (2, 3)
    elevate_imu_priority: bool = True
    pin_threads: bool = True
    monitoring_deque_size: Optional[int] = 600
    safe_mode: bool = True
    dry_run: bool = False
    # GPS protocol and receiver settings (RAM-only, no flash save).
    gps_protocol: str = "nmea"
    gps_baudrate: int = 9600
    gps_rate_hz: int = 1
    gps_gnss_profile: str = "default"
    gps_dynamic_model: str = "portable"
    # Python garbage collector control and pause logging.
    gc_mode: str = "default"
    gc_thresholds: Tuple[int, int, int] = (700, 10, 10)
    log_gc_events: bool = True
    # Frame storage strategy and pipeline.
    frame_storage: str = "directory"
    storage_buffer_bytes: int = 4 * 1024 * 1024
    fsync_mode: str = "end"
    frame_worker_backend: str = "thread"
    jpeg_encoder: str = "opencv"
    shm_ring_slots: int = 32
    # Camera sync selection and offline timestamp refinement.
    camera_sync_mode: str = "auto"
    offline_refine_method: str = "none"
    offline_knot_interval_s: float = 30.0
    offline_quantile: float = 0.005
    # Offline IMU bias and thermal-drift calibration after a session.
    imu_calibration: bool = False
    # Deterministic HIL simulator settings for dry-run CI benchmarks.
    hil_simulate: bool = False
    hil_seed: int = 12345
    hil_jitter_ns: int = 50_000
    hil_clock_drift_ppm: float = 5.0
    hil_usb_stall_prob: float = 0.0
    hil_usb_stall_ms: float = 120.0
    hil_disk_latency_ms: float = 0.5
    # Native backend selection and per-handler CPU scheduling.
    backend: Literal["python", "cpp", "rust"] = "python"
    native_binary_path: Optional[str] = None
    cpu_scheduling: Optional[CpuSchedulingConfig] = None

    def __post_init__(self):
        if not isinstance(self.backend, str) or self.backend not in {
            "python", "cpp", "rust"
        }:
            raise ValueError("backend must be python, cpp, or rust")

        def _is_int(value):
            return isinstance(value, int) and not isinstance(value, bool)

        def _is_number(value):
            return isinstance(value, (int, float)) and not isinstance(
                value, bool
            )

        for name in (
            "target_imu_rate", "target_mag_rate", "target_bmp_rate",
            "target_gps_rate", "sensor_write_buffer_size",
            "compression_quality", "num_frame_saver_threads",
            "cam1_offset_avg_size", "cam1_calibration_frames",
            "cam2_offset_avg_size", "cam2_calibration_frames",
            "fifo_max_samples", "fifo_min_samples", "sensor_queue_maxsize",
            "frame_queue_maxsize", "frame_writer_batch_size",
            "exposure_interval", "lwir_camera_index", "gps_baudrate",
            "gps_rate_hz", "storage_buffer_bytes", "shm_ring_slots",
            "hil_jitter_ns",
        ):
            if not _is_int(getattr(self, name)):
                raise ValueError(f"{name} must be an integer")
        if self.monitoring_deque_size is not None and not _is_int(
            self.monitoring_deque_size
        ):
            raise ValueError("monitoring_deque_size must be an integer or None")
        for name in (
            "duration", "starting_delay", "gps_lock_timeout_s",
            "cam1_exposure", "cam1_gain", "cam1_fps_limit",
            "cam2_fps_limit", "max_flush_interval",
            "offline_knot_interval_s", "offline_quantile",
            "hil_clock_drift_ppm", "hil_usb_stall_ms",
            "hil_disk_latency_ms", "hil_usb_stall_prob",
        ):
            value = getattr(self, name)
            if value is not None and not _is_number(value):
                raise ValueError(f"{name} must be a number")
        if (
            not isinstance(self.gc_thresholds, (tuple, list))
            or len(self.gc_thresholds) != 3
            or any(not _is_int(v) for v in self.gc_thresholds)
        ):
            raise ValueError("gc_thresholds must be three integers")
        for name in ("acquisition_cores", "frame_saver_cores"):
            value = getattr(self, name)
            if not isinstance(value, (tuple, list)) or any(
                not _is_int(v) for v in value
            ):
                raise ValueError(f"{name} must be a sequence of integers")

        for name in (
            "enable_basler_cam", "enable_thermal_cam", "enable_imu",
            "enable_mag", "enable_bmp", "enable_gps",
            "enable_board_temperature", "enable_cpu_monitor",
            "ensure_gps_lock", "compress_frames", "enable_auto_exposure",
            "enable_software_auto_exposure", "use_imu_FIFO",
            "enable_sensor_queue", "enable_frame_queue",
            "use_cam1_moving_average", "use_cam2_moving_average",
            "use_cam1_outlier_rejection", "use_cam2_outlier_rejection",
            "use_cam1_lower_envelope", "use_cam2_lower_envelope",
            "elevate_imu_priority", "pin_threads", "safe_mode", "dry_run",
            "log_gc_events", "imu_calibration", "hil_simulate",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if (
            isinstance(self.hil_seed, bool)
            or not isinstance(self.hil_seed, int)
            or self.hil_seed < 0
        ):
            raise ValueError("hil_seed must be a non-negative integer")
        if self.native_binary_path is not None and not isinstance(self.native_binary_path, str):
            raise ValueError("native_binary_path must be a string or None")
        if isinstance(self.cpu_scheduling, dict):
            self.cpu_scheduling = CpuSchedulingConfig.from_dict(self.cpu_scheduling)
        elif self.cpu_scheduling is not None and not isinstance(self.cpu_scheduling, CpuSchedulingConfig):
            raise ValueError("cpu_scheduling must be a CpuSchedulingConfig, dict, or None")
        # Reject NaN and infinity before any comparison can pass silently.
        for name in (
            "duration", "gps_lock_timeout_s", "cam1_exposure", "cam1_gain",
            "starting_delay", "max_flush_interval", "cam1_fps_limit",
            "cam2_fps_limit", "offline_knot_interval_s", "offline_quantile",
            "hil_clock_drift_ppm", "hil_usb_stall_ms", "hil_disk_latency_ms",
        ):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.duration is not None and self.duration < 0:
            raise ValueError("duration must not be negative")
        if self.target_imu_rate <= 0:
            raise ValueError("target_imu_rate must be greater than 0")
        if self.target_mag_rate <= 0:
            raise ValueError("target_mag_rate must be greater than 0")
        if self.target_bmp_rate <= 0:
            raise ValueError("target_bmp_rate must be greater than 0")
        if self.target_gps_rate <= 0:
            raise ValueError("target_gps_rate must be greater than 0")
        if self.gps_lock_timeout_s < 0:
            raise ValueError("gps_lock_timeout_s must not be negative")
        if self.sensor_write_buffer_size < 1:
            raise ValueError("sensor_write_buffer_size must be at least 1")
        if self.sensor_queue_maxsize < 1:
            raise ValueError("sensor_queue_maxsize must be at least 1")
        if self.frame_queue_maxsize < 1:
            raise ValueError("frame_queue_maxsize must be at least 1")
        if self.num_frame_saver_threads < 1:
            raise ValueError("num_frame_saver_threads must be at least 1")
        if self.frame_writer_batch_size < 1:
            raise ValueError("frame_writer_batch_size must be at least 1")
        if self.cam1_calibration_frames < 1 or self.cam2_calibration_frames < 1:
            raise ValueError("calibration frames must be at least 1")
        if self.exposure_interval <= 0:
            raise ValueError("exposure_interval must be a positive integer")
        if not 0 <= self.compression_quality <= 100:
            raise ValueError("compression_quality must be between 0 and 100")
        if self.starting_delay < 0:
            raise ValueError("starting_delay must not be negative")
        if (
            self.max_flush_interval is not None
            and self.max_flush_interval < 0
        ):
            raise ValueError("max_flush_interval must be None or non-negative")
        for name in ("cam1_fps_limit", "cam2_fps_limit"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be None or greater than 0")
        if self.background_save_mode not in {"enabled", "disabled", "none"}:
            raise ValueError("background_save_mode must be enabled, disabled, or none")
        if self.lwir_backend not in {"opencv", "v4l2"}:
            raise ValueError("lwir_backend must be opencv or v4l2")
        if self.fifo_max_samples < 1:
            raise ValueError("fifo_max_samples must be at least 1")
        if self.fifo_min_samples < 1:
            raise ValueError("fifo_min_samples must be at least 1")
        if self.fifo_min_samples > self.fifo_max_samples:
            self.fifo_min_samples = self.fifo_max_samples
        if self.monitoring_deque_size is not None and self.monitoring_deque_size < 1:
            raise ValueError("monitoring_deque_size must be None or at least 1")
        if self.gps_protocol not in {"nmea", "ubx"}:
            raise ValueError("gps_protocol must be nmea or ubx")
        if self.gps_baudrate not in {9600, 38400, 115200}:
            raise ValueError("gps_baudrate must be 9600, 38400, or 115200")
        if self.gps_rate_hz not in {1, 2, 5, 10}:
            raise ValueError("gps_rate_hz must be 1, 2, 5, or 10")
        if self.gps_gnss_profile not in {
            "default", "gps_glonass", "gps_only"
        }:
            raise ValueError(
                "gps_gnss_profile must be default, gps_glonass, or gps_only"
            )
        if self.gps_dynamic_model not in {
            "portable", "stationary", "pedestrian", "automotive",
            "sea", "airborne_1g", "airborne_2g", "airborne_4g", "wrist",
        }:
            raise ValueError("Unknown gps_dynamic_model")
        if self.gc_mode not in {
            "default", "tuned", "freeze_only", "freeze_disable"
        }:
            raise ValueError(
                "gc_mode must be default, tuned, freeze_only, or freeze_disable"
            )
        if (
            not isinstance(self.gc_thresholds, (tuple, list))
            or len(self.gc_thresholds) != 3
            or any(int(v) < 0 for v in self.gc_thresholds)
        ):
            raise ValueError("gc_thresholds must be three non-negative integers")
        if self.frame_storage not in {"directory", "blob", "tar", "mcap"}:
            raise ValueError(
                "frame_storage must be directory, blob, tar, or mcap"
            )
        if self.storage_buffer_bytes < 4096:
            raise ValueError("storage_buffer_bytes must be at least 4096")
        if self.fsync_mode not in {"none", "end", "periodic"}:
            raise ValueError("fsync_mode must be none, end, or periodic")
        if self.frame_worker_backend not in {"sync", "thread", "shm_process"}:
            raise ValueError(
                "frame_worker_backend must be sync, thread, or shm_process"
            )
        if self.jpeg_encoder not in {"opencv", "turbojpeg", "raw_npy"}:
            raise ValueError(
                "jpeg_encoder must be opencv, turbojpeg, or raw_npy"
            )
        if self.shm_ring_slots < 1:
            raise ValueError("shm_ring_slots must be at least 1")
        if self.camera_sync_mode not in {
            "auto", "raw", "moving_avg", "lower_envelope"
        }:
            raise ValueError(
                "camera_sync_mode must be auto, raw, moving_avg, or lower_envelope"
            )
        if self.offline_refine_method not in {
            "none", "sliding_hull", "piecewise_lp"
        }:
            raise ValueError(
                "offline_refine_method must be none, sliding_hull, or piecewise_lp"
            )
        if self.offline_knot_interval_s <= 0:
            raise ValueError("offline_knot_interval_s must be positive")
        if not 0.0 <= self.offline_quantile <= 0.5:
            raise ValueError("offline_quantile must be between 0 and 0.5")
        if self.hil_jitter_ns < 0:
            raise ValueError("hil_jitter_ns must not be negative")
        if not 0.0 <= self.hil_usb_stall_prob <= 1.0:
            raise ValueError("hil_usb_stall_prob must be between 0 and 1")
        if self.hil_usb_stall_ms < 0:
            raise ValueError("hil_usb_stall_ms must not be negative")
        if self.hil_disk_latency_ms < 0:
            raise ValueError("hil_disk_latency_ms must not be negative")

    @classmethod
    def from_dict(cls, data, *, strict: bool = False):
        r"""Build a config from a mapping.

        Unknown keys are logged as warnings unless ``strict=True``, which
        raises ``ValueError`` for them. ``data_dir`` is accepted as a runtime
        key and is not part of ``CollectorConfig``.

        Args:
            data (dict | None): Raw configuration values.
            strict (bool, optional): Raise on unknown keys. Default: ``False``.

        Returns:
            CollectorConfig: Validated configuration object.

        Raises:
            TypeError: If ``data`` is neither ``None`` nor a dict.
            ValueError: If a known field is invalid, or an unknown key is
                present with ``strict=True``.
        """
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise TypeError("CollectorConfig.from_dict expects a dict")
        known = {f.name for f in fields(cls)}
        unknown = sorted(
            key for key in data if key not in known and key != "data_dir"
        )
        if unknown:
            message = (
                "Unknown collector configuration keys: " + ", ".join(unknown)
            )
            if strict:
                raise ValueError(message)
            logger.warning(message)
        values = {key: value for key, value in data.items() if key in known}
        raw_sched = values.get("cpu_scheduling")
        if isinstance(raw_sched, dict):
            values["cpu_scheduling"] = CpuSchedulingConfig.from_dict(raw_sched)
        return cls(**values)

    def to_dict(self):
        r"""Return a JSON-serializable dict of every configuration field."""
        data = asdict(self)
        if self.cpu_scheduling is None:
            data["cpu_scheduling"] = None
        else:
            data["cpu_scheduling"] = self.cpu_scheduling.to_dict()
        return data

    def resolved_cpu_scheduling(self) -> CpuSchedulingConfig:
        r"""Return the fully expanded CPU scheduling configuration.

        Returns:
            CpuSchedulingConfig: The configured object, or the default
            ``hybrid_recommended`` preset when no custom value is set.
        """
        if self.cpu_scheduling is None:
            return build_cpu_scheduling_preset("hybrid_recommended")
        return CpuSchedulingConfig.from_dict(self.cpu_scheduling)
