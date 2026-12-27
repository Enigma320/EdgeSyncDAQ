r"""Typed configuration for :class:`DataCollector`.

The dataclass is the single source of truth for collector settings. It can be
built from a dictionary, validated up front, and passed to ``DataCollector``
as ``config=CollectorConfig(...)``. ``DataCollector(**kwargs)`` remains
supported for backward compatibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional, Tuple


@dataclass
class CollectorConfig:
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
    max_flush_interval: Optional[float] = None
    lwir_camera_index: int = 0
    acquisition_cores: Tuple[int, ...] = (0, 1)
    frame_saver_cores: Tuple[int, ...] = (2, 3)
    elevate_imu_priority: bool = True
    pin_threads: bool = True
    monitoring_deque_size: Optional[int] = 600

    def __post_init__(self):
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
        if self.monitoring_deque_size is not None and self.monitoring_deque_size < 1:
            raise ValueError("monitoring_deque_size must be None or at least 1")

    @classmethod
    def from_dict(cls, data):
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise TypeError("CollectorConfig.from_dict expects a dict")
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})

    def to_dict(self):
        return asdict(self)
