r"""Typed configuration for :class:`DataCollector`.

The dataclass is the single source of truth for collector settings. It can be
built from a dictionary, validated up front, and passed to ``DataCollector``
as ``config=CollectorConfig(...)``. ``DataCollector(**kwargs)`` remains
supported for backward compatibility.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Optional, Tuple


@dataclass
class CollectorConfig:
    r"""Validated configuration for one :class:`DataCollector` session.

    Every field has a default. ``__post_init__`` checks ranges and choices
    and raises ``ValueError`` for invalid settings before hardware opens.
    Units follow the field name: durations in seconds, rates in hertz,
    exposure in microseconds, gain in dB, and sizes in bytes or counts.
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

    def __post_init__(self):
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
    def from_dict(cls, data):
        r"""Build a config from a mapping and ignore unknown keys.

        Args:
            data (dict | None): Raw configuration values.

        Returns:
            CollectorConfig: Validated configuration object.

        Raises:
            TypeError: If ``data`` is neither ``None`` nor a dict.
            ValueError: If a known field has an invalid value.
        """
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise TypeError("CollectorConfig.from_dict expects a dict")
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})

    def to_dict(self):
        r"""Return a JSON-serializable dict of every configuration field."""
        return asdict(self)
