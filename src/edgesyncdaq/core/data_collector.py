r"""Multi-threaded acquisition pipeline for cameras and sensors.

The :class:`DataCollector` owns the hardware handlers, producer threads,
save queues, diagnostics, and persistence layer. All timestamps use the
:class:`~edgesyncdaq.utils.common.TimeKeeper` session clock. Configuration is
validated through :class:`~edgesyncdaq.core.config.CollectorConfig`. When
``hil_simulate`` is true, the collector writes a deterministic synthetic
session without opening hardware.
"""
from __future__ import annotations

import os
import queue
import threading
import warnings

try:
    from pypylon import pylon
except Exception:  # pragma: no cover - hardware dependency
    pylon = None
import datetime
import logging
import time

from ..utils.common import (
    TimeKeeper,
    elevate_current_thread_priority,
    set_current_thread_affinity,
)
from ..utils.structured_log import log_event, set_log_session_id
from .data_writer import DataWriter
from .diagnostics import DiagnosticsManager
from .hardware import BoardHandler, CameraHandler, GPSHandler, LwirCameraHandler, SensorHandler
from .hardware.sensor_handler import (
    DEFAULT_FIFO_MAX_SAMPLES,
    FIFO_MAX_SAMPLES,
)
from .manifest import MANIFEST_SCHEMA_VERSION, build_session_manifest
from .post_processor import PostProcessor

logger = logging.getLogger(__name__)

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_HOME_DIR = Path(
    os.environ.get("EDGESYNCDAQ_HOME", _PROJECT_ROOT)
).expanduser()
DATA_DIR = str(_HOME_DIR / "data")

__all__ = ["DataCollector"]

_UNSET = object()


class DataCollector:
    r"""Coordinate camera, sensor, GPS, and board acquisition threads.

    The collector creates the enabled hardware handlers, starts one producer
    thread per stream, and passes samples to :class:`DataWriter` through
    queues or direct calls. It also tracks diagnostics and writes the final
    ``record_summary.json`` when the recording stops.

    Args:
        duration (float, optional): Recording length in seconds. Values
            ``<= 0`` run until a manual stop. Default: ``60.0``.
        enable_basler_cam (bool, optional): Enable the Basler camera.
            Default: ``True``.
        enable_thermal_cam (bool, optional): Enable the LWIR camera.
            Default: ``True``.
        enable_imu (bool, optional): Enable the IMU. Default: ``True``.
        enable_mag (bool, optional): Enable the magnetometer.
            Default: ``True``.
        enable_bmp (bool, optional): Enable the barometer. Default: ``True``.
        enable_gps (bool, optional): Enable the GPS receiver.
            Default: ``True``.
        enable_board_temperature (bool, optional): Enable SoC temperature
            logging. Default: ``True``.
        enable_cpu_monitor (bool, optional): Enable CPU logging.
            Default: ``True``.
        target_imu_rate (int, optional): Requested IMU rate in Hz.
            Default: ``1000``.
        target_mag_rate (int, optional): Magnetometer poll rate in Hz.
            Default: ``100``.
        target_bmp_rate (int, optional): Barometer poll rate in Hz.
            Default: ``10``.
        target_gps_rate (int, optional): Reserved GPS rate setting. It is
            stored for configuration but not sent to the NEO-M8N, which
            stays at its configured 1 Hz output. Default: ``1``.
        ensure_gps_lock (bool, optional): Wait for a GPS fix before start.
            Default: ``True``.
        sensor_write_buffer_size (int, optional): Samples per CSV write
            batch. Default: ``1000``.
        compression_quality (int, optional): JPEG quality. Default: ``70``.
        num_frame_saver_threads (int, optional): Number of frame saver
            threads. Default: ``2``.
        compress_frames (bool, optional): Save JPEG frames when ``True``,
            NumPy arrays when ``False``. Default: ``True``.
        cam1_fps_limit (float | None, optional): Basler FPS limit.
            Default: ``None``.
        cam2_fps_limit (float | None, optional): LWIR FPS limit.
            Default: ``None``.
        cam1_exposure (float, optional): Initial Basler exposure in us.
            Default: ``5000``.
        cam1_gain (float, optional): Initial Basler gain in dB.
            Default: ``10``.
        enable_auto_exposure (bool, optional): Enable auto exposure. The
            handler tries Basler hardware auto exposure first and uses
            software ROI control if that fails. Default: ``False``.
        enable_software_auto_exposure (bool, optional): Allow the software
            ROI auto-exposure computation. Set to ``False`` to disable that
            computation. Default: ``True``.
        lwir_backend (str, optional): ``"opencv"`` or ``"v4l2"``.
            Default: ``"opencv"``.
        use_imu_FIFO (bool, optional): Use the IMU hardware FIFO.
            Default: ``True``.
        fifo_max_samples (int, optional): Maximum FIFO burst size.
            Default: ``40``.
        enable_sensor_queue (bool, optional): Use the sensor save queue.
            When ``False``, write synchronously.
            Default: ``True``.
        enable_frame_queue (bool, optional): Deprecated compatibility flag.
            ``False`` maps to ``background_save_mode="disabled"``. The
            ``background_save_mode`` argument is the source of truth.
            Default: ``True``.
        sensor_queue_maxsize (int, optional): Sensor queue capacity.
            Default: ``10000``.
        frame_queue_maxsize (int, optional): Frame queue capacity.
            Default: ``100``.
        frame_writer_batch_size (int, optional): Frames per writer batch.
            Default: ``1``.
        background_save_mode (str, optional): ``"enabled"``,
            ``"disabled"``, or ``"none"``. Default: ``"enabled"``.
        use_cam1_moving_average (bool, optional): Smooth Basler clock
            offset. Default: ``True``.
        use_cam2_moving_average (bool, optional): Smooth LWIR clock offset.
            Default: ``True``.
        cam1_offset_avg_size (int, optional): Basler offset filter size.
            Default: ``200``.
        cam1_calibration_frames (int, optional): Basler calibration frames.
            Default: ``10``.
        cam2_offset_avg_size (int, optional): LWIR offset filter size.
            Default: ``200``.
        cam2_calibration_frames (int, optional): LWIR calibration frames.
            Default: ``10``.
        use_cam1_outlier_rejection (bool, optional): Reject Basler delta
            outliers. Default: ``True``.
        use_cam2_outlier_rejection (bool, optional): Reject LWIR delta
            outliers. Default: ``True``.
        use_cam1_lower_envelope (bool, optional): Use the lower-envelope
            linear clock-skew estimator for the Basler camera instead of the
            moving average. Default: ``False``.
        use_cam2_lower_envelope (bool, optional): Use the lower-envelope
            linear clock-skew estimator for the LWIR camera instead of the
            moving average. Default: ``False``.
        starting_delay (float, optional): Delay before capture starts in
            seconds. Default: ``0``.
        exposure_interval (int, optional): Basler frames per exposure
            update. Default: ``10``.
        pin_threads (bool, optional): Enable core-isolated acquisition.
            When ``True``, low-latency acquisition threads (``imu_fifo``,
            ``basler_loop``, ``lwir_loop``) are pinned to
            ``acquisition_cores`` and frame/sensor saver threads
            (``dsaver_frame_*``, ``dsaver_sensor``) are pinned to
            ``frame_saver_cores``. When ``False``, all threads use the
            default Linux CFS scheduler without pinning. Default: ``True``.
        acquisition_cores (tuple[int, ...], optional): CPU cores for
            low-latency acquisition threads. Default: ``(0, 1)``.
        frame_saver_cores (tuple[int, ...], optional): CPU cores for
            frame and sensor saver threads. Default: ``(2, 3)``.
        elevate_imu_priority (bool, optional): Try real-time or negative
            nice priority for the low-latency acquisition threads when
            ``pin_threads`` is ``True``. Failure is ignored when the user
            does not have permission. Default: ``True``.
        monitoring_deque_size (int | None, optional): Maximum length of
            diagnostics history deques. ``None`` keeps all samples.
            Default: ``600``.
        gps_lock_timeout_s (float, optional): Maximum GPS lock wait in seconds.
            Default: ``60.0``.
        max_flush_interval (float | None, optional): Maximum CSV flush interval
            in seconds. Default: ``0.5``.
        lwir_camera_index (int, optional): LWIR camera index. Default: ``0``.
        safe_mode (bool, optional): Run hardware preflight before opening.
            Default: ``True``.
        dry_run (bool, optional): Count samples without payload writes.
            Default: ``False``.
        preflight_result (dict | None, optional): Reuse a preflight report.
            Default: ``None``.
        gps_protocol (str, optional): ``"nmea"`` or ``"ubx"``. Default: ``"nmea"``.
        gps_baudrate (int, optional): UART baud rate. Default: ``9600``.
        gps_rate_hz (int, optional): UBX rate in Hz (1, 2, 5, or 10). Default: ``1``.
        gps_gnss_profile (str, optional): GNSS profile name. Default: ``"default"``.
        gps_dynamic_model (str, optional): UBX dynamic model. Default: ``"portable"``.
        gc_mode (str, optional): GC policy name. Default: ``"default"``.
        gc_thresholds (tuple[int, int, int], optional): GC thresholds.
            Default: ``(700, 10, 10)``.
        log_gc_events (bool, optional): Record GC pauses. Default: ``True``.
        frame_storage (str, optional): ``directory``, ``blob``, ``tar``, or ``mcap``.
            Default: ``"directory"``.
        storage_buffer_bytes (int, optional): Stream buffer size in bytes.
            Default: ``4 MiB``.
        fsync_mode (str, optional): ``none``, ``end``, or ``periodic``.
            Default: ``"end"``.
        frame_worker_backend (str, optional): ``sync``, ``thread``, or
            ``shm_process``. Default: ``"thread"``.
        jpeg_encoder (str, optional): ``opencv``, ``turbojpeg``, or ``raw_npy``.
            Default: ``"opencv"``.
        shm_ring_slots (int, optional): Shared-memory ring slots. Default: ``32``.
        camera_sync_mode (str, optional): ``auto``, ``raw``, ``moving_avg``, or
            ``lower_envelope``. Default: ``"auto"``.
        offline_refine_method (str, optional): ``none``, ``sliding_hull``, or
            ``piecewise_lp``. Default: ``"none"``.
        offline_knot_interval_s (float, optional): Refinement knot interval in
            seconds. Default: ``30.0``.
        offline_quantile (float, optional): Refinement quantile. Default: ``0.005``.
        imu_calibration (bool, optional): Run offline IMU calibration at stop.
            Default: ``False``.
        hil_simulate (bool, optional): Generate a HIL session in dry-run mode.
            Default: ``False``.
        hil_seed (int, optional): HIL random seed. Default: ``12345``.
        hil_jitter_ns (int, optional): HIL jitter in ns. Default: ``50000``.
        hil_clock_drift_ppm (float, optional): HIL drift in ppm. Default: ``5.0``.
        hil_usb_stall_prob (float, optional): HIL stall probability. Default: ``0.0``.
        hil_usb_stall_ms (float, optional): HIL stall length in ms. Default: ``120.0``.
        hil_disk_latency_ms (float, optional): HIL disk latency in ms. Default: ``0.5``.

    Attributes:
        data_dir (str): Output folder of this recording session.
        diag (DiagnosticsManager): Runtime diagnostics collector.
        writer (DataWriter): Persistence layer.
        post_processor (PostProcessor): Summary statistics writer.

    Example:
        >>> collector = DataCollector(duration=10.0)
        >>> collector.start_async()
        >>> # ... wait for the duration or call stop_async() ...
        >>> collector.stop_async()
    """ 
    def __init__(
            self,
            duration=_UNSET,
            enable_basler_cam=_UNSET,
            enable_thermal_cam=_UNSET,
            enable_imu=_UNSET,
            enable_mag=_UNSET,
            enable_bmp=_UNSET,
            enable_gps=_UNSET,
            enable_board_temperature=_UNSET,
            enable_cpu_monitor=_UNSET,
            target_imu_rate=_UNSET,
            target_mag_rate=_UNSET,
            target_bmp_rate=_UNSET,  # Inside IMU
            target_gps_rate=_UNSET,
            ensure_gps_lock=_UNSET,
            gps_lock_timeout_s=_UNSET,
            sensor_write_buffer_size=_UNSET,
            compression_quality=_UNSET,
            num_frame_saver_threads=_UNSET,
            compress_frames=_UNSET,
            cam1_fps_limit=_UNSET,  # set it to None for max fps
            cam2_fps_limit=_UNSET,
            cam1_exposure=_UNSET,
            cam1_gain=_UNSET,
            enable_auto_exposure=_UNSET,
            enable_software_auto_exposure=_UNSET,
            lwir_backend=_UNSET,  # "opencv" or "v4l2" (linuxpy native)
            use_imu_FIFO=_UNSET,
            fifo_max_samples=_UNSET,
            fifo_min_samples=_UNSET,
            enable_sensor_queue=_UNSET,
            enable_frame_queue=_UNSET,
            sensor_queue_maxsize=_UNSET,
            frame_queue_maxsize=_UNSET,
            frame_writer_batch_size=_UNSET,
            background_save_mode=_UNSET,
            #  Add ablation flags for camera timestamp correction
            use_cam1_moving_average=_UNSET,
            use_cam2_moving_average=_UNSET,
            cam1_offset_avg_size=_UNSET,
            cam1_calibration_frames=_UNSET,
            cam2_offset_avg_size=_UNSET,
            cam2_calibration_frames=_UNSET,
            #  Add outlier rejection flags
            use_cam1_outlier_rejection=_UNSET,
            use_cam2_outlier_rejection=_UNSET,
            use_cam1_lower_envelope=_UNSET,
            use_cam2_lower_envelope=_UNSET,
            starting_delay=_UNSET,  # delay before start in seconds
            exposure_interval=_UNSET,
            max_flush_interval=_UNSET,
            lwir_camera_index=_UNSET,
            acquisition_cores=_UNSET,
            frame_saver_cores=_UNSET,
            elevate_imu_priority=_UNSET,
            pin_threads=_UNSET,
            monitoring_deque_size=_UNSET,
            safe_mode=_UNSET,
            dry_run=_UNSET,
            preflight_result=_UNSET,
            gps_protocol=_UNSET,
            gps_baudrate=_UNSET,
            gps_rate_hz=_UNSET,
            gps_gnss_profile=_UNSET,
            gps_dynamic_model=_UNSET,
            gc_mode=_UNSET,
            gc_thresholds=_UNSET,
            log_gc_events=_UNSET,
            frame_storage=_UNSET,
            storage_buffer_bytes=_UNSET,
            fsync_mode=_UNSET,
            frame_worker_backend=_UNSET,
            jpeg_encoder=_UNSET,
            shm_ring_slots=_UNSET,
            camera_sync_mode=_UNSET,
            offline_refine_method=_UNSET,
            offline_knot_interval_s=_UNSET,
            offline_quantile=_UNSET,
            imu_calibration=_UNSET,
            hil_simulate=_UNSET,
            hil_seed=_UNSET,
            hil_jitter_ns=_UNSET,
            hil_clock_drift_ppm=_UNSET,
            hil_usb_stall_prob=_UNSET,
            hil_usb_stall_ms=_UNSET,
            hil_disk_latency_ms=_UNSET,
            backend=_UNSET,
            native_binary_path=_UNSET,
            cpu_scheduling=_UNSET,
            *,
            config=None,
            ):
        r"""Initialize the collector with validated settings.

        See the class docstring for parameter names, defaults, ranges, and
        units. No hardware is opened until :meth:`open` or :meth:`start`.
        """
        if config is not None:
            from .config import CollectorConfig
            if isinstance(config, dict):
                config = CollectorConfig.from_dict(config)
            kwargs = dict(config.to_dict())
            import inspect

            params = inspect.signature(
                DataCollector.__init__
            ).parameters
            for name in params:
                if name in ("self", "config"):
                    continue
                value = locals().get(name, _UNSET)
                if value is not _UNSET:
                    kwargs[name] = value
            if "preflight_result" not in kwargs:
                kwargs["preflight_result"] = None
            self.__init__(**kwargs)
            return

        # Resolve sentinel defaults only when no config object supplied them.
        if duration is _UNSET: duration = 60.0
        if enable_basler_cam is _UNSET: enable_basler_cam = True
        if enable_thermal_cam is _UNSET: enable_thermal_cam = True
        if enable_imu is _UNSET: enable_imu = True
        if enable_mag is _UNSET: enable_mag = True
        if enable_bmp is _UNSET: enable_bmp = True
        if enable_gps is _UNSET: enable_gps = True
        if enable_board_temperature is _UNSET: enable_board_temperature = True
        if enable_cpu_monitor is _UNSET: enable_cpu_monitor = True
        if target_imu_rate is _UNSET: target_imu_rate = 1000
        if target_mag_rate is _UNSET: target_mag_rate = 100
        if target_bmp_rate is _UNSET: target_bmp_rate = 10
        if target_gps_rate is _UNSET: target_gps_rate = 1
        if ensure_gps_lock is _UNSET: ensure_gps_lock = True
        if gps_lock_timeout_s is _UNSET: gps_lock_timeout_s = 60.0
        if sensor_write_buffer_size is _UNSET: sensor_write_buffer_size = 1000
        if compression_quality is _UNSET: compression_quality = 70
        if num_frame_saver_threads is _UNSET: num_frame_saver_threads = 2
        if compress_frames is _UNSET: compress_frames = True
        if cam1_fps_limit is _UNSET: cam1_fps_limit = None
        if cam2_fps_limit is _UNSET: cam2_fps_limit = None
        if cam1_exposure is _UNSET: cam1_exposure = 5000
        if cam1_gain is _UNSET: cam1_gain = 10
        if enable_auto_exposure is _UNSET: enable_auto_exposure = False
        if enable_software_auto_exposure is _UNSET:
            enable_software_auto_exposure = True
        if lwir_backend is _UNSET: lwir_backend = "opencv"
        if use_imu_FIFO is _UNSET: use_imu_FIFO = True
        if fifo_max_samples is _UNSET:
            fifo_max_samples = DEFAULT_FIFO_MAX_SAMPLES
        if fifo_min_samples is _UNSET:
            fifo_min_samples = 10
        if enable_sensor_queue is _UNSET: enable_sensor_queue = True
        if enable_frame_queue is _UNSET: enable_frame_queue = True
        if sensor_queue_maxsize is _UNSET: sensor_queue_maxsize = 10000
        if frame_queue_maxsize is _UNSET: frame_queue_maxsize = 100
        if frame_writer_batch_size is _UNSET: frame_writer_batch_size = 1
        if background_save_mode is _UNSET: background_save_mode = "enabled"
        if use_cam1_moving_average is _UNSET:
            use_cam1_moving_average = True
        if use_cam2_moving_average is _UNSET:
            use_cam2_moving_average = True
        if cam1_offset_avg_size is _UNSET: cam1_offset_avg_size = 200
        if cam1_calibration_frames is _UNSET:
            cam1_calibration_frames = 10
        if cam2_offset_avg_size is _UNSET: cam2_offset_avg_size = 200
        if cam2_calibration_frames is _UNSET:
            cam2_calibration_frames = 10
        if use_cam1_outlier_rejection is _UNSET:
            use_cam1_outlier_rejection = True
        if use_cam2_outlier_rejection is _UNSET:
            use_cam2_outlier_rejection = True
        if use_cam1_lower_envelope is _UNSET:
            use_cam1_lower_envelope = False
        if use_cam2_lower_envelope is _UNSET:
            use_cam2_lower_envelope = False
        if starting_delay is _UNSET: starting_delay = 0
        if exposure_interval is _UNSET: exposure_interval = 10
        if max_flush_interval is _UNSET: max_flush_interval = 0.5
        if lwir_camera_index is _UNSET: lwir_camera_index = 0
        if acquisition_cores is _UNSET: acquisition_cores = (0, 1)
        if frame_saver_cores is _UNSET: frame_saver_cores = (2, 3)
        if elevate_imu_priority is _UNSET: elevate_imu_priority = True
        if pin_threads is _UNSET: pin_threads = True
        if monitoring_deque_size is _UNSET: monitoring_deque_size = 600
        if safe_mode is _UNSET: safe_mode = True
        if dry_run is _UNSET: dry_run = False
        if preflight_result is _UNSET: preflight_result = None
        if gps_protocol is _UNSET: gps_protocol = "nmea"
        if gps_baudrate is _UNSET: gps_baudrate = 9600
        if gps_rate_hz is _UNSET: gps_rate_hz = 1
        if gps_gnss_profile is _UNSET: gps_gnss_profile = "default"
        if gps_dynamic_model is _UNSET: gps_dynamic_model = "portable"
        if gc_mode is _UNSET: gc_mode = "default"
        if gc_thresholds is _UNSET: gc_thresholds = (700, 10, 10)
        if log_gc_events is _UNSET: log_gc_events = True
        if frame_storage is _UNSET: frame_storage = "directory"
        if storage_buffer_bytes is _UNSET:
            storage_buffer_bytes = 4 * 1024 * 1024
        if fsync_mode is _UNSET: fsync_mode = "end"
        if frame_worker_backend is _UNSET: frame_worker_backend = "thread"
        if jpeg_encoder is _UNSET: jpeg_encoder = "opencv"
        if shm_ring_slots is _UNSET: shm_ring_slots = 32
        if camera_sync_mode is _UNSET: camera_sync_mode = "auto"
        if offline_refine_method is _UNSET:
            offline_refine_method = "none"
        if offline_knot_interval_s is _UNSET:
            offline_knot_interval_s = 30.0
        if offline_quantile is _UNSET: offline_quantile = 0.005
        if imu_calibration is _UNSET: imu_calibration = False
        if hil_simulate is _UNSET: hil_simulate = False
        if hil_seed is _UNSET: hil_seed = 12345
        if hil_jitter_ns is _UNSET: hil_jitter_ns = 50_000
        if hil_clock_drift_ppm is _UNSET: hil_clock_drift_ppm = 5.0
        if hil_usb_stall_prob is _UNSET: hil_usb_stall_prob = 0.0
        if hil_usb_stall_ms is _UNSET: hil_usb_stall_ms = 120.0
        if hil_disk_latency_ms is _UNSET: hil_disk_latency_ms = 0.5
        if backend is _UNSET: backend = "python"
        if native_binary_path is _UNSET: native_binary_path = None
        if cpu_scheduling is _UNSET: cpu_scheduling = None

        # Optional camera_sync_mode maps onto the legacy per-camera flags.
        camera_sync_mode = str(camera_sync_mode or "auto").lower()
        if camera_sync_mode == "raw":
            use_cam1_moving_average = False
            use_cam2_moving_average = False
            use_cam1_lower_envelope = False
            use_cam2_lower_envelope = False
        elif camera_sync_mode == "moving_avg":
            use_cam1_moving_average = True
            use_cam2_moving_average = True
            use_cam1_lower_envelope = False
            use_cam2_lower_envelope = False
        elif camera_sync_mode == "lower_envelope":
            use_cam1_moving_average = True
            use_cam2_moving_average = True
            use_cam1_lower_envelope = True
            use_cam2_lower_envelope = True

        # Backward compatibility: the old flag is not a separate setting.
        # It maps to disabled only when the caller did not choose "none".
        if (
            not bool(enable_frame_queue)
            and str(background_save_mode).lower() == "enabled"
        ):
            background_save_mode = "disabled"

        # Validate every setting up front, before any hardware is opened.
        # CollectorConfig is the single source of truth for legal values.
        from .config import CollectorConfig
        cfg = CollectorConfig(
            duration=duration,
            enable_basler_cam=enable_basler_cam,
            enable_thermal_cam=enable_thermal_cam,
            enable_imu=enable_imu,
            enable_mag=enable_mag,
            enable_bmp=enable_bmp,
            enable_gps=enable_gps,
            enable_board_temperature=enable_board_temperature,
            enable_cpu_monitor=enable_cpu_monitor,
            target_imu_rate=target_imu_rate,
            target_mag_rate=target_mag_rate,
            target_bmp_rate=target_bmp_rate,
            target_gps_rate=target_gps_rate,
            ensure_gps_lock=ensure_gps_lock,
            gps_lock_timeout_s=gps_lock_timeout_s,
            sensor_write_buffer_size=sensor_write_buffer_size,
            compression_quality=compression_quality,
            num_frame_saver_threads=num_frame_saver_threads,
            compress_frames=compress_frames,
            cam1_fps_limit=cam1_fps_limit,
            cam2_fps_limit=cam2_fps_limit,
            cam1_exposure=cam1_exposure,
            cam1_gain=cam1_gain,
            enable_auto_exposure=enable_auto_exposure,
            enable_software_auto_exposure=enable_software_auto_exposure,
            lwir_backend=lwir_backend,
            use_imu_FIFO=use_imu_FIFO,
            fifo_max_samples=fifo_max_samples,
            fifo_min_samples=fifo_min_samples,
            enable_sensor_queue=enable_sensor_queue,
            enable_frame_queue=enable_frame_queue,
            sensor_queue_maxsize=sensor_queue_maxsize,
            frame_queue_maxsize=frame_queue_maxsize,
            frame_writer_batch_size=frame_writer_batch_size,
            background_save_mode=background_save_mode,
            use_cam1_moving_average=use_cam1_moving_average,
            use_cam2_moving_average=use_cam2_moving_average,
            cam1_offset_avg_size=cam1_offset_avg_size,
            cam1_calibration_frames=cam1_calibration_frames,
            cam2_offset_avg_size=cam2_offset_avg_size,
            cam2_calibration_frames=cam2_calibration_frames,
            use_cam1_outlier_rejection=use_cam1_outlier_rejection,
            use_cam2_outlier_rejection=use_cam2_outlier_rejection,
            use_cam1_lower_envelope=use_cam1_lower_envelope,
            use_cam2_lower_envelope=use_cam2_lower_envelope,
            starting_delay=starting_delay,
            exposure_interval=exposure_interval,
            max_flush_interval=max_flush_interval,
            lwir_camera_index=lwir_camera_index,
            acquisition_cores=tuple(acquisition_cores or ()),
            frame_saver_cores=tuple(frame_saver_cores or ()),
            elevate_imu_priority=elevate_imu_priority,
            pin_threads=pin_threads,
            monitoring_deque_size=monitoring_deque_size,
            safe_mode=safe_mode,
            dry_run=dry_run,
            gps_protocol=gps_protocol,
            gps_baudrate=gps_baudrate,
            gps_rate_hz=gps_rate_hz,
            gps_gnss_profile=gps_gnss_profile,
            gps_dynamic_model=gps_dynamic_model,
            gc_mode=gc_mode,
            gc_thresholds=tuple(gc_thresholds),
            log_gc_events=log_gc_events,
            frame_storage=frame_storage,
            storage_buffer_bytes=storage_buffer_bytes,
            fsync_mode=fsync_mode,
            frame_worker_backend=frame_worker_backend,
            jpeg_encoder=jpeg_encoder,
            shm_ring_slots=shm_ring_slots,
            camera_sync_mode=camera_sync_mode,
            offline_refine_method=offline_refine_method,
            offline_knot_interval_s=offline_knot_interval_s,
            offline_quantile=offline_quantile,
            imu_calibration=imu_calibration,
            hil_simulate=hil_simulate,
            hil_seed=hil_seed,
            hil_jitter_ns=hil_jitter_ns,
            hil_clock_drift_ppm=hil_clock_drift_ppm,
            hil_usb_stall_prob=hil_usb_stall_prob,
            hil_usb_stall_ms=hil_usb_stall_ms,
            hil_disk_latency_ms=hil_disk_latency_ms,
            backend=backend,
            native_binary_path=native_binary_path,
            cpu_scheduling=cpu_scheduling,
        )
        self.config = cfg

        self.backend = cfg.backend
        self.native_binary_path = cfg.native_binary_path
        self.cpu_scheduling = cfg.cpu_scheduling
        self._scheduling_lock = threading.Lock()
        self._applied_scheduling = {}
        self.gps_protocol = gps_protocol
        self.gps_baudrate = gps_baudrate
        self.gps_rate_hz = gps_rate_hz
        self.gps_gnss_profile = gps_gnss_profile
        self.gps_dynamic_model = gps_dynamic_model
        self.gc_mode = gc_mode
        self.gc_thresholds = tuple(gc_thresholds)
        self.log_gc_events = bool(log_gc_events)
        self.frame_storage = frame_storage
        self.storage_buffer_bytes = storage_buffer_bytes
        self.fsync_mode = fsync_mode
        self.frame_worker_backend = frame_worker_backend
        self.jpeg_encoder = jpeg_encoder
        self.shm_ring_slots = shm_ring_slots
        self.camera_sync_mode = camera_sync_mode
        self.offline_refine_method = offline_refine_method
        self.offline_knot_interval_s = offline_knot_interval_s
        self.offline_quantile = offline_quantile
        self.imu_calibration = bool(imu_calibration)
        self.hil_simulate = bool(hil_simulate)
        self.hil_seed = int(hil_seed)
        self.hil_jitter_ns = int(hil_jitter_ns)
        self.hil_clock_drift_ppm = float(hil_clock_drift_ppm)
        self.hil_usb_stall_prob = float(hil_usb_stall_prob)
        self.hil_usb_stall_ms = float(hil_usb_stall_ms)
        self.hil_disk_latency_ms = float(hil_disk_latency_ms)

        self.exposure_interval = exposure_interval
        # 2. Add a lock for thread-safe UI access
        self.duration = duration
        self.cam1_exposure = cam1_exposure
        self.cam1_gain = cam1_gain
        self.enable_auto_exposure = bool(enable_auto_exposure)
        self.enable_software_auto_exposure = bool(
            enable_software_auto_exposure
        )
        
        self.data_dir = os.path.join(DATA_DIR,datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f'))
        self.session_id = os.path.basename(self.data_dir.rstrip(os.sep))
        set_log_session_id(self.session_id)

        self.cam1_fps_limit = cam1_fps_limit
        self.cam2_fps_limit = cam2_fps_limit
        
        #  Save ablation flags for moving average
        self.use_cam1_moving_average = use_cam1_moving_average
        self.use_cam2_moving_average = use_cam2_moving_average
        self.use_cam1_outlier_rejection = bool(use_cam1_outlier_rejection)
        self.use_cam2_outlier_rejection = bool(use_cam2_outlier_rejection)
        self.use_cam1_lower_envelope = bool(use_cam1_lower_envelope)
        self.use_cam2_lower_envelope = bool(use_cam2_lower_envelope)
        
        
        
        self.enable_basler_cam=enable_basler_cam
        self.enable_thermal_cam=enable_thermal_cam
        self.enable_imu=enable_imu
        self.enable_mag=enable_mag
        self.enable_bmp=enable_bmp
        self.enable_gps=enable_gps
        self.starting_delay = starting_delay
        self.enable_board_temperature=enable_board_temperature
        self.enable_cpu_monitor = enable_cpu_monitor
        
        self.target_imu_rate = target_imu_rate
        self.target_mag_rate = target_mag_rate
        self.target_bmp_rate = target_bmp_rate
        self.target_board_rate = 1
        self.target_gps_rate = target_gps_rate
        self.ensure_gps_lock = ensure_gps_lock
        self.gps_lock_timeout_s = float(gps_lock_timeout_s)
        # Validate sensor_write_buffer_size.
        if isinstance(sensor_write_buffer_size, bool) or not isinstance(
            sensor_write_buffer_size, int
        ):
            raise ValueError(
                "sensor_write_buffer_size must be an integer"
            )
        if sensor_write_buffer_size < 1:
            raise ValueError(
                "sensor_write_buffer_size must be greater than or equal to 1"
            )
        if enable_sensor_queue:
            if sensor_write_buffer_size > sensor_queue_maxsize:
                raise ValueError(
                    "sensor_write_buffer_size must not exceed "
                    "sensor_queue_maxsize"
                )
            if sensor_write_buffer_size > sensor_queue_maxsize / 2:
                msg = (
                    "sensor_write_buffer_size exceeds half of "
                    "sensor_queue_maxsize"
                )
                warnings.warn(msg, UserWarning, stacklevel=2)
                logger.warning(msg)
        if (
            isinstance(sensor_queue_maxsize, bool)
            or not isinstance(sensor_queue_maxsize, int)
            or sensor_queue_maxsize < 1
        ):
            raise ValueError("sensor_queue_maxsize must be at least 1")
        if (
            isinstance(frame_queue_maxsize, bool)
            or not isinstance(frame_queue_maxsize, int)
            or frame_queue_maxsize < 1
        ):
            raise ValueError("frame_queue_maxsize must be at least 1")
        if (
            isinstance(num_frame_saver_threads, bool)
            or not isinstance(num_frame_saver_threads, int)
            or num_frame_saver_threads < 1
        ):
            raise ValueError("num_frame_saver_threads must be at least 1")
        if (
            isinstance(cam1_calibration_frames, bool)
            or not isinstance(cam1_calibration_frames, int)
            or cam1_calibration_frames < 1
            or isinstance(cam2_calibration_frames, bool)
            or not isinstance(cam2_calibration_frames, int)
            or cam2_calibration_frames < 1
        ):
            raise ValueError("calibration frames must be at least 1")
        if (
            isinstance(frame_writer_batch_size, bool)
            or not isinstance(frame_writer_batch_size, int)
            or frame_writer_batch_size < 1
        ):
            raise ValueError(
                "frame_writer_batch_size must be an integer of at least 1"
            )
        for rate_name, rate_value in (
            ("target_mag_rate", target_mag_rate),
            ("target_bmp_rate", target_bmp_rate),
        ):
            if (
                isinstance(rate_value, bool)
                or not isinstance(rate_value, (int, float))
                or rate_value <= 0
            ):
                raise ValueError(f"{rate_name} must be greater than 0")
        if (
            isinstance(exposure_interval, bool)
            or not isinstance(exposure_interval, int)
            or exposure_interval <= 0
        ):
            raise ValueError("exposure_interval must be a positive integer")
        self.sensor_write_buffer_size = sensor_write_buffer_size
        self.max_flush_interval = max_flush_interval
        self.pin_threads = bool(pin_threads)
        self.acquisition_cores = tuple(acquisition_cores or ())
        self.frame_saver_cores = tuple(frame_saver_cores or ())
        self.elevate_imu_priority = bool(elevate_imu_priority)
        self.compression_quality = compression_quality
        self.num_frame_saver_threads=num_frame_saver_threads
        self.compress_frames = compress_frames

        # Safe mode runs a hardware preflight check before any device opens.
        # The result is stored in the run manifest. Dry run counts frames
        # and sensors without writing payload files to disk.
        self.safe_mode = bool(cfg.safe_mode)
        self.dry_run = bool(cfg.dry_run)
        self.preflight_result = preflight_result
        self.config_snapshot = cfg.to_dict()
        self.config_snapshot["safe_mode"] = self.safe_mode
        self.config_snapshot["dry_run"] = self.dry_run
        self.config_snapshot["data_dir"] = self.data_dir
        self.cam = None
        self.cam2 = None
        self.sens = None
        self.gps = None
        self.board = None
        self._hil_completed = False
        self.lwir_backend = str(lwir_backend).lower()

        # Lightweight construction: no queues, writers, diagnostics, or
        # hardware resources are opened here. Call open() (or start()) to
        # create them.
        self.use_sensor_queue = None
        self.background_save_mode = str(background_save_mode).lower()
        if self.background_save_mode not in {"enabled", "disabled", "none"}:
            self.background_save_mode = "enabled"
        self.use_frame_queue = None
        self.sensor_q = None
        self.frame_q = None
        self.stop_event = threading.Event()
        self._stop_lock = threading.Lock()
        self._starting = False
        self._start_done = threading.Event()
        self._start_done.set()
        self.threads = []
        self._alive_threads = set()
        self.is_running = False
        self.start_time = None
        self.completion_time = None
        self.diag = None
        self.gc_controller = None
        self.post_processor = None
        self.writer = None
        self._opened = False
        self._sessions_started = 0

    def _init_session_paths(self):
        r"""Bind the session output path (no filesystem side effects)."""
        if not hasattr(self, "data_dir") or not self.data_dir:
            self.data_dir = os.path.join(
                DATA_DIR,
                datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f'),
            )

    def _init_hardware_handlers(self):
        r"""Open camera, sensor, GPS, and board handlers."""
        cfg = self.config
        self.lwir_backend = str(cfg.lwir_backend).lower()
        try:
            self.cam = CameraHandler(
                exposure_interval=cfg.exposure_interval,
                max_fps_limit=cfg.cam1_fps_limit,
                offset_avg_size=cfg.cam1_offset_avg_size,
                calibration_frames=cfg.cam1_calibration_frames,
                use_outlier_rejection=cfg.use_cam1_outlier_rejection,
                exposure_us=cfg.cam1_exposure,
                gain=cfg.cam1_gain,
                target_brightness=80,
                exposure_tolerance=10,
                max_exposure_change=2.0,
                use_lower_envelope=cfg.use_cam1_lower_envelope,
                enable_auto_exposure=cfg.enable_auto_exposure,
                enable_software_auto_exposure=(
                    cfg.enable_software_auto_exposure
                ),
            ) if cfg.enable_basler_cam else None

            if cfg.enable_thermal_cam and self.lwir_backend == "v4l2":
                from .hardware.lwir_handler_v4l2 import (
                    LwirCameraHandler as LwirV4L2Handler,
                )
                self.cam2 = LwirV4L2Handler(
                    max_fps_limit=cfg.cam2_fps_limit,
                    offset_avg_size=cfg.cam2_offset_avg_size,
                    calibration_frames=cfg.cam2_calibration_frames,
                    use_outlier_rejection=cfg.use_cam2_outlier_rejection,
                    camera_index=cfg.lwir_camera_index,
                    use_lower_envelope=cfg.use_cam2_lower_envelope,
                )
            elif cfg.enable_thermal_cam:
                self.cam2 = LwirCameraHandler(
                    max_fps_limit=cfg.cam2_fps_limit,
                    offset_avg_size=cfg.cam2_offset_avg_size,
                    calibration_frames=cfg.cam2_calibration_frames,
                    use_outlier_rejection=cfg.use_cam2_outlier_rejection,
                    camera_index=cfg.lwir_camera_index,
                    use_lower_envelope=cfg.use_cam2_lower_envelope,
                )
            else:
                self.cam2 = None

            self.sens = SensorHandler(
                imu_rate=cfg.target_imu_rate,
                use_fifo=(cfg.use_imu_FIFO and cfg.enable_imu),
                fifo_max_samples=cfg.fifo_max_samples,
                fifo_min_samples=cfg.fifo_min_samples,
            ) if (cfg.enable_imu or cfg.enable_mag or cfg.enable_bmp) else None

            self.gps = GPSHandler(
                baudrate=cfg.gps_baudrate,
                gps_protocol=cfg.gps_protocol,
                gps_rate_hz=cfg.gps_rate_hz,
                gps_gnss_profile=cfg.gps_gnss_profile,
                gps_dynamic_model=cfg.gps_dynamic_model,
            ) if cfg.enable_gps else None
            self.board = BoardHandler() if (
                cfg.enable_board_temperature or cfg.enable_cpu_monitor
            ) else None
        except Exception:
            logger.exception("DataCollector hardware initialization failed")
            self.close_hardware()
            raise

    def _init_queues_and_writers(self):
        r"""Create queues, diagnostics, and the persistence layer."""
        cfg = self.config
        self.use_sensor_queue = bool(cfg.enable_sensor_queue)
        self.background_save_mode = str(cfg.background_save_mode).lower()
        if self.background_save_mode not in {"enabled", "disabled", "none"}:
            self.background_save_mode = "enabled"
        self.use_frame_queue = self.background_save_mode == "enabled"
        self.sensor_q = (
            queue.Queue(maxsize=cfg.sensor_queue_maxsize)
            if self.use_sensor_queue else None
        )
        self.frame_q = (
            queue.Queue(maxsize=cfg.frame_queue_maxsize)
            if self.use_frame_queue else None
        )
        if self.stop_event is None:
            self.stop_event = threading.Event()
        if self._stop_lock is None:
            self._stop_lock = threading.Lock()
        if getattr(self, "_start_done", None) is None:
            self._start_done = threading.Event()
            self._start_done.set()
        if not hasattr(self, "_starting"):
            self._starting = False
        self.threads = []
        self._alive_threads = set()
        self.is_running = False
        self.start_time = None
        self.completion_time = None

        self.diag = DiagnosticsManager(
            monitoring_deque_size=cfg.monitoring_deque_size
        )
        self.diag.data['background_save_mode'] = self.background_save_mode
        self.diag.data['dry_run_enabled'] = bool(self.dry_run)
        self.gc_controller = None
        self.post_processor = PostProcessor(
            data_dir=self.data_dir,
            offline_refine_method=cfg.offline_refine_method,
            offline_knot_interval_s=cfg.offline_knot_interval_s,
            offline_quantile=cfg.offline_quantile,
            imu_calibration=cfg.imu_calibration,
        )
        self.writer = DataWriter(
            data_dir=self.data_dir,
            sensor_q=self.sensor_q,
            frame_q=self.frame_q,
            diagnostics=self.diag.data,
            sensor_write_buffer_size=cfg.sensor_write_buffer_size,
            frame_writer_batch_size=cfg.frame_writer_batch_size,
            compress_frames=cfg.compress_frames,
            compression_quality=cfg.compression_quality,
            diag_lock=self.diag.lock,
            max_flush_interval=cfg.max_flush_interval,
            frame_saver_cores=cfg.frame_saver_cores,
            pin_threads=cfg.pin_threads,
            frame_storage=cfg.frame_storage,
            storage_buffer_bytes=cfg.storage_buffer_bytes,
            fsync_mode=cfg.fsync_mode,
            frame_worker_backend=cfg.frame_worker_backend,
            jpeg_encoder=cfg.jpeg_encoder,
            shm_ring_slots=cfg.shm_ring_slots,
            num_frame_saver_threads=cfg.num_frame_saver_threads,
            handler_scheduler=(
                self._apply_handler_scheduling
                if cfg.cpu_scheduling is not None
                else None
            ),
        )

    def _init_sync_estimators(self):
        r"""Initialize camera clock sync estimators (owned by handlers)."""
        # Camera handlers own their MovingAverageWithOutlierRejection filters.
        # This hook exists for focused tests and future estimator setup.
        self._sync_estimators_initialized = True

    def open(self):
        r"""Open resources and prepare the collector for start()."""
        if getattr(self, "_opened", False):
            return self
        if getattr(self, "_sessions_started", 0) > 0:
            # A new session on the same collector gets a fresh folder.
            self.data_dir = os.path.join(
                DATA_DIR,
                datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f'),
            )
            self.config_snapshot["data_dir"] = self.data_dir
            self.session_id = os.path.basename(self.data_dir.rstrip(os.sep))
            set_log_session_id(self.session_id)
        # Preflight runs before any hardware is opened.
        cfg = self.config
        if (
            self.safe_mode and self.preflight_result is None
            and not (self.dry_run and self.hil_simulate)
        ):
            from .preflight import run_preflight_check
            self.preflight_result = run_preflight_check(
                self.config_snapshot
            )
        elif (
            self.preflight_result is None
            and self.dry_run and self.hil_simulate
        ):
            self.preflight_result = {
                "all_passed": True,
                "skipped": "hil_simulator",
                "results": [],
            }
        if (
            isinstance(self.preflight_result, dict)
            and not self.preflight_result.get("all_passed", True)
        ):
            from .preflight import format_preflight_failure
            msg = format_preflight_failure(self.preflight_result)
            logger.error(msg)
            raise RuntimeError(msg)
        if self.dry_run and self.hil_simulate:
            from dataclasses import replace

            cfg = replace(
                cfg,
                enable_basler_cam=False,
                enable_thermal_cam=False,
                enable_imu=False,
                enable_mag=False,
                enable_bmp=False,
                enable_gps=False,
                enable_board_temperature=False,
                enable_cpu_monitor=False,
            )
            self.config = cfg
            self.enable_basler_cam = False
            self.enable_thermal_cam = False
            self.enable_imu = False
            self.enable_mag = False
            self.enable_bmp = False
            self.enable_gps = False
            self.enable_board_temperature = False
            self.enable_cpu_monitor = False
        self._init_session_paths()
        # _init_hardware_handlers() closes any partial hardware set itself.
        self._init_hardware_handlers()
        try:
            self._init_queues_and_writers()
            self._init_sync_estimators()
        except Exception:
            # A later init step failed after hardware opened. Close it so a
            # retry does not leak the handlers.
            self.close_hardware()
            raise
        self._opened = True
        return self

    def get_diagnostics(self):
        r"""Return a snapshot of the current diagnostics.

        Returns:
            dict: Copy of the diagnostics data. When the collector is
            running, the snapshot also records one history sample.
        """
        if self.diag is None:
            return {}
        return self.diag.get_snapshot(
            self.sensor_q_size, self.frame_q_size, self.thread_status,
            self.start_time, record=self.is_running)

    
    def reset_diagnostics(self):
        r"""Clear all counters, histories, and errors."""
        if self.diag is None:
            return
        self.diag.reset()

    def __enter__(self):
        r"""Open the collector and return it for ``with`` use."""
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        r"""Stop and close the collector when a ``with`` block ends."""
        try:
            self.stop_async()
        finally:
            self.close_hardware()
        return False

    def _run_hil_simulation(self):
        r"""Generate a deterministic synthetic session in dry-run HIL mode."""
        from .config import CollectorConfig
        from .hil_simulator import HILSimulator

        self._hil_completed = False
        try:
            cfg = CollectorConfig.from_dict(self.config_snapshot)
            result = HILSimulator(self.data_dir, cfg).run()
            self.start_time = TimeKeeper.get_time()
            self.completion_time = self.start_time
            self.is_running = False
            self._hil_completed = True
            with self.diag.lock:
                self.diag.data["hil_simulation"] = result
                self.diag.data["dry_run_enabled"] = True
            logger.info("HIL simulation written to %s", self.data_dir)
            return True
        except Exception as exc:
            logger.exception("HIL simulation failed")
            self.diag.add_error(f"HIL simulation failed: {exc}")
            return False

    def _ensure_data_dir(self):
        r"""Create the session folder and frame folders on startup."""
        if getattr(self, "dry_run", False):
            # Dry run keeps only the summary file; no frame folders.
            os.makedirs(self.data_dir, exist_ok=True)
            return
        os.makedirs(self.data_dir, exist_ok=True)
        if self.cam:
            os.makedirs(os.path.join(self.data_dir, "frame_m"), exist_ok=True)
        if self.cam2:
            os.makedirs(os.path.join(self.data_dir, "frame_t"), exist_ok=True)
        
    def _prepare_start(self):
        r"""Run startup steps shared by :meth:`start` and :meth:`start_async`.

        Waits for GPS lock, applies the starting delay, calibrates camera
        clocks, flushes pre-session data, and creates the session folder.

        Returns:
            bool: ``True`` when threads may start, else ``False``.
        """
        if not self._wait_for_gps_lock():
            logger.info("Start cancelled while waiting for GPS lock")
            return False
        self.reset_diagnostics()
        if getattr(self, "diag", None) is not None:
            self.diag.data['background_save_mode'] = getattr(
                self, 'background_save_mode', 'enabled'
            )
            self.diag.data['dry_run_enabled'] = bool(
                getattr(self, 'dry_run', False)
            )
        # Interruptible starting delay (seconds).
        deadline = time.monotonic() + max(0.0, float(self.starting_delay or 0))
        while time.monotonic() < deadline:
            if self.stop_event.is_set():
                logger.info("Start cancelled during starting delay")
                return False
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        if self.stop_event.is_set():
            logger.info("Start cancelled during starting delay")
            return False
        # Sample the starting board temperature after the starting delay,
        # so it reflects conditions at the real start of recording.
        if self.board and self.enable_board_temperature:
            self.diag.set_start_board_temperature(
                self.board.read_board_temperature()
            )

        # Anchor the clock and calibrate cameras only now, after the GPS
        # wait and starting delay, so crystal drift cannot bias the offset.
        try:
            self._calibrate_cameras()
        except Exception as e:
            error_msg = f"Failed to calibrate cameras: {e}"
            logger.warning(error_msg)
            self.diag.add_error(error_msg)
            return False
        if self.stop_event.is_set():
            logger.info("Start cancelled during camera calibration")
            return False
        if self.gps is not None:
            self.gps.flush_buffer()
        if self.sens is not None:
            self.sens.flush_fifo()
        self._ensure_data_dir()
        return True

    def start_async(self):
        r"""Start data collection without blocking the caller.

        The method waits for a GPS lock when required, applies
        ``starting_delay``, opens the synchronous files for the ablation
        path, and starts all worker and saver threads.

        Returns:
            bool: ``True`` if the collection started, else ``False``.
        """
        if not getattr(self, "_opened", False):
            self.open()
        if getattr(self, "cpu_scheduling", None) is not None:
            self._apply_handler_scheduling(
                "state_ipc", threading.current_thread().name or "start"
            )
        with self._stop_lock:
            if self.is_running or self._starting:
                logger.warning("Data collector is already running or starting")
                return False
            if getattr(self, "dry_run", False) and getattr(
                self, "hil_simulate", False
            ):
                return self._run_hil_simulation()
            self._starting = True
            self._start_done.clear()
            self.stop_event.clear()
            self.writer.producers_done.clear()
            self.writer.frame_producers_done.clear()
            self.writer.sensor_producers_done.clear()
        try:
            if not self._prepare_start():
                self.close_hardware()
                self._close_writer("start preparation failed")
                self._opened = False
                self.threads = []
                self._alive_threads = set()
                return False
            # Re-check the stop event and set is_running while holding the
            # stop lock, so stop_async cannot observe a half-started run.
            with self._stop_lock:
                if self.stop_event.is_set():
                    logger.info("Start cancelled before threads started")
                    self.close_hardware()
                    self._opened = False
                    return False
                self.start_time = None
                self.is_running = True
                self._sessions_started = getattr(self, "_sessions_started", 0) + 1
                self.start_time = TimeKeeper.get_time()
                self.completion_time = None
                with self.diag.lock:
                    self.diag.data['start_timestamp'] = self.start_time
                self.diag.reset_rate_window()
                log_event(
                    logger, logging.INFO, "session_start",
                    "Starting data collection asynchronously",
                    session_id=self.session_id,
                )
                # Start GC control and shared-memory workers before any
                # acquisition thread runs.
                from .gc_controller import GCController
                self.gc_controller = GCController(
                    self.gc_mode,
                    self.gc_thresholds,
                    self.log_gc_events,
                )
                self.gc_controller.start()
                if (
                    not getattr(self, 'dry_run', False)
                    and self.background_save_mode == "enabled"
                    and self.frame_q is not None
                    and getattr(self.writer, "frame_worker_backend", "thread")
                    == "shm_process"
                ):
                    self.writer.start_frame_pipeline()
                # Open files directly if bypassing queue for ablation
                if self.sensor_q is None and not getattr(self, 'dry_run', False):
                    self.writer.open_sync_files()
                # Spawn threads
                self._spawn_threads()
            return True
        except Exception as e:
            error_msg = f"Failed to start data collector: {e}"
            log_event(
                logger, logging.WARNING, "session_start_failed", error_msg,
                error=str(e),
            )
            self.diag.add_error(error_msg)
            self.stop_event.set()
            try:
                self._join_threads()
            except Exception:
                logger.exception("Error joining threads after start failure")
            self.is_running = False
            self._opened = False
            if getattr(self, 'gc_controller', None) is not None:
                try:
                    self.gc_controller.finish()
                except Exception:
                    pass
                self.gc_controller = None
            self._close_writer("start failed")
            self.close_hardware()
            return False
        finally:
            with self._stop_lock:
                self._starting = False
                self._start_done.set()

    def stop_async(self):
        r"""Stop data collection and write the record summary.

        The method sets the stop event, waits for the threads, closes the
        hardware, and writes ``record_summary.json``.
        """
        # Set the event first so a stop during starting_delay cancels startup.
        self.stop_event.set()
        with self._stop_lock:
            starting = getattr(self, "_starting", False)
            start_done = getattr(self, "_start_done", None)
        if starting and start_done is not None:
            # Wait for startup teardown to finish before stopping.
            start_done.wait(timeout=120.0)
        if getattr(self, "_hil_completed", False):
            # Reset so the same collector can run a new session.
            self._hil_completed = False
            self._opened = False
            self.threads = []
            writer = getattr(self, "writer", None)
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    logger.debug(
                        "Error closing writer after HIL run", exc_info=True
                    )
            return
        with self._stop_lock:
            if not self.is_running:
                logger.info("Data collector is not running")
                return

            log_event(
                logger, logging.INFO, "session_stop",
                "Stopping data collection", session_id=self.session_id,
            )
            try:
                self._join_threads()
                alive_threads = set(getattr(self, '_alive_threads', set()))
                if getattr(self, 'writer', None) is not None:
                    if alive_threads:
                        logger.error(
                            "Threads still alive after join (%s); skipping "
                            "writer close",
                            sorted(str(name) for name in alive_threads),
                        )
                    else:
                        try:
                            self.writer.close()
                        except Exception:
                            logger.exception(
                                "Error closing writer stores"
                            )
                gc_stats = None
                if getattr(self, 'gc_controller', None) is not None:
                    try:
                        gc_stats = self.gc_controller.finish()
                        if (
                            self.log_gc_events
                            and not getattr(self, 'dry_run', False)
                            and os.path.isdir(self.data_dir)
                        ):
                            self.gc_controller.write_events_csv(
                                os.path.join(self.data_dir, 'gc_events.csv')
                            )
                    except Exception:
                        logger.exception("Error finishing GC controller")
                    self.gc_controller = None
                if getattr(self, "sens", None) is not None:
                    try:
                        imu_clock = self.sens.get_imu_clock_metadata()
                    except Exception:
                        logger.debug(
                            "IMU clock metadata failed", exc_info=True
                        )
                        imu_clock = {}
                    with self.diag.lock:
                        self.diag.data['imu_clock'] = imu_clock
                # Capture handler info while hardware handles are still open.
                hardware_manifest = self._hardware_manifest()
                self.close_hardware()

                elapsed_time = (
                    self.completion_time - self.start_time
                    if self.start_time is not None else 0.0
                )
                with self.diag.lock:
                    self.diag.data['elapsed_time'] = elapsed_time
                    self.diag.data['lwir_timestamp'] = self._lwir_timestamp_metadata()
                    self.diag.data['camera_sync'] = self._camera_sync_metadata()
                    self.diag.data['cpu_scheduling'] = (
                        self._cpu_scheduling_metadata()
                    )
                summary = self.diag.build_record_summary(
                    end_timestamp=self.completion_time,
                    elapsed_time=elapsed_time
                )
                dry_run = bool(getattr(self, 'dry_run', False))
                with self.diag.lock:
                    raw_m = int(
                        self.diag.data.get('dry_run_frame_m_bytes', 0) or 0
                    )
                    raw_t = int(
                        self.diag.data.get('dry_run_frame_t_bytes', 0) or 0
                    )
                raw_total = raw_m + raw_t
                gib_per_hour = 0.0
                if elapsed_time and elapsed_time > 0 and raw_total > 0:
                    gib_per_hour = (
                        raw_total / elapsed_time * 3600.0 / (1024 ** 3)
                    )
                summary["dry_run"] = {
                    "enabled": dry_run,
                    "raw_frame_bytes": {
                        "basler": raw_m,
                        "thermal": raw_t,
                        "total": raw_total,
                    },
                    "estimated_raw_gib_per_hour": gib_per_hour,
                }
                summary["preflight"] = self.preflight_result
                summary["schema_version"] = MANIFEST_SCHEMA_VERSION
                if gc_stats is not None:
                    summary["gc"] = gc_stats
                if getattr(self, 'gps', None) is not None:
                    try:
                        summary["gps_stats"] = self.gps.get_stats()
                    except Exception:
                        pass
                snapshot = dict(getattr(self, 'config_snapshot', {}) or {})
                snapshot["lwir_backend"] = getattr(
                    self, 'lwir_backend', snapshot.get('lwir_backend')
                )
                snapshot["background_save_mode"] = getattr(
                    self, 'background_save_mode',
                    snapshot.get('background_save_mode')
                )
                snapshot["data_dir"] = self.data_dir
                summary["manifest"] = build_session_manifest(
                    config=snapshot,
                    hardware=hardware_manifest,
                    preflight=self.preflight_result,
                    summary=summary,
                    data_dir=self.data_dir,
                    dry_run=dry_run,
                )
                self.post_processor.write_record_summary(summary)
            finally:
                self.is_running = False
                # Release the open state so open() can start a new session.
                self._opened = False
                self.threads = []
                self._alive_threads = set()
    
    def _close_writer(self, context):
        r"""Close the writer without hiding the original failure."""
        writer = getattr(self, "writer", None)
        if writer is None:
            return
        try:
            writer.close()
        except Exception:
            logger.exception("Error closing writer (%s)", context)

    def signal_handler(self, sig, frame):
            r"""Handle a stop signal by setting the stop event only.

            Signal handlers must not take locks, log, or join threads. The
            main thread does the cleanup after it sees the event.

            Args:
                sig (int): Signal number.
                frame: Interpreter frame at the signal.
            """
            self.stop_event.set()
    
    
    def close_hardware(self):
        r"""Close every open camera, sensor, GPS, and board handler.

        Errors from one handler are logged and do not stop the other close
        operations.
        """
        # Close hardware resources immediately
        alive = set(getattr(self, '_alive_threads', set()))

        def _owner_alive(*names):
            for name in names:
                if name in alive:
                    return True
            return False

        # Close synchronous CSV files. Only the threads that write sensor
        # rows matter here: one stuck unrelated thread must not cost the
        # buffered CSV tail.
        writer = getattr(self, 'writer', None)
        if writer is not None:
            sensor_writer_threads = (
                "imu_fifo",
                "mag_loop",
                "bmp_loop",
                "gps_loop",
                "board_monitor_loop",
                "basler_loop",
                "lwir_loop",
            ) + tuple(
                name for name in getattr(self, "_alive_threads", set())
                if str(name).startswith("dsaver_frame_")
            )
            if _owner_alive(*sensor_writer_threads):
                logger.error(
                    "Sensor threads still alive; skipping synchronous "
                    "file close"
                )
            else:
                writer.close_sync_files()
        
        try:
            if hasattr(self, 'cam') and self.cam:
                if _owner_alive("basler_loop"):
                    logger.error(
                        "Basler thread did not stop; skipping camera close"
                    )
                else:
                    try:
                        # StopGrabbing runs inside CameraHandler.close(),
                        # after the exposure worker has stopped.
                        self.cam.close()
                        logger.info('basler camera closed')
                    except Exception as e:
                        logger.warning("Error closing basler camera: %s", e)
        except Exception as e:
            logger.warning(f"Error accessing camera: {e}")
        
        try:
            if hasattr(self, 'cam2') and self.cam2:
                if _owner_alive("lwir_loop"):
                    logger.error(
                        "LWIR thread did not stop; skipping camera close"
                    )
                else:
                    try:
                        if hasattr(self.cam2, 'close'):
                            self.cam2.close()
                            logger.info('lwir camera closed')
                        elif hasattr(self.cam2, 'camera') and self.cam2.camera:
                            try:
                                self.cam2.camera.release()
                                logger.info('lwir camera closed')
                            except Exception:
                                logger.debug(
                                    "[DataCollector] LWIR release failed",
                                    exc_info=True,
                                )
                    except Exception as e:
                        logger.warning("Error closing lwir camera: %s", e)
        except Exception as e:
            logger.warning("Error accessing camera: %s", e)
            
        try:
            if hasattr(self, 'sens') and self.sens:
                if _owner_alive("imu_fifo", "mag_loop", "bmp_loop"):
                    logger.error(
                        "Sensor thread did not stop; skipping sensor close"
                    )
                else:
                    self.sens.close()
        except Exception as e:
            logger.warning("Error closing sensors: %s", e)
            
        try:
            if hasattr(self, 'gps') and self.gps:
                if _owner_alive("gps_loop"):
                    logger.error(
                        "GPS thread did not stop; skipping GPS close"
                    )
                else:
                    self.gps.close()
        except Exception as e:
            logger.warning("Error closing GPS: %s", e)
        
        try:
            if hasattr(self, 'board') and self.board:
                if _owner_alive("board_monitor_loop"):
                    logger.error(
                        "Board thread did not stop; skipping board close"
                    )
                else:
                    self.board.close()
        except Exception as e:
            logger.warning("Error closing board handler: %s", e)

    def _hardware_manifest(self):
        r"""Collect stored hardware identities from every handler."""
        def _info(handler):
            if handler is None:
                return None
            fn = getattr(handler, "hardware_info", None)
            if callable(fn):
                try:
                    return fn()
                except Exception:
                    logger.debug(
                        "[DataCollector] hardware_info failed", exc_info=True
                    )
                    return {}
            return {}

        return {
            "basler": _info(getattr(self, "cam", None)),
            "lwir": _info(getattr(self, "cam2", None)),
            "lwir_backend": getattr(self, "lwir_backend", None),
            "gy91_sensors": _info(getattr(self, "sens", None)),
            "gps": _info(getattr(self, "gps", None)),
            "board": _info(getattr(self, "board", None)),
        }

    def is_completed(self):
        r"""Check whether the configured duration has elapsed.

        When the duration is reached, the method calls :meth:`stop_async`.

        Returns:
            bool: ``True`` if the collection has completed.
        """
        if not self.is_running and self.completion_time:
            return True
            
        # Check if duration has elapsed
        if self.is_running and self.duration and self.duration > 0 and self.start_time:
            elapsed = TimeKeeper.get_time() - self.start_time
            if elapsed >= self.duration:
                logger.info(
                    "Data collection completed after %.2f seconds", elapsed
                )
                self.stop_async()
                return True
        return False
        

    def lwir_loop(self):
        r"""Read LWIR frames and queue them with timestamps.

        With an FPS limit, the loop paces reads to a deadline and drains
        frames until the next slot, so the kept frame is the newest frame.
        The timestamp path depends on the LWIR handler: V4L2 capture time,
        OpenCV arrival time, or a camera stream clock plus filtered offset.
        """
        cam = self.cam2

        # Optional FPS limit. Use deadline pacing and drain frames during the
        # wait, so the kept frame is the newest frame, not an old frame from
        # the driver ring buffer.
        period = 0.0
        if self.cam2_fps_limit:
            period = 1.0 / self.cam2_fps_limit
        next_t = time.monotonic()
        ts_is_outlier = False # from cam use_cam2_moving_average
        # The V4L2 handler stamps frames with the kernel capture time in the
        # session epoch clock. Never add the moving average to that time.
        timestamps_pre_synced = bool(getattr(cam, "timestamps_pre_synced", False))
        last_frame_ts_ns = None

        while not self.stop_event.is_set():
            ret, grab = False, None
            try:
                if period > 0:
                    # Drain skipped frames without decoding until the next
                    # capture slot is due.
                    while (
                        not self.stop_event.is_set()
                        and time.monotonic() < next_t
                    ):
                        try:
                            ok, _img = cam.read(decode=False)
                        except TypeError:
                            ok, _img = cam.read()
                        if not ok:
                            time.sleep(0.001)
                    if self.stop_event.is_set():
                        break
                    # Decode the frame for this capture slot.
                    ret, grab = cam.read()
                    if not ret:
                        time.sleep(0.001)
                        continue
                    now = time.monotonic()
                    next_t = max(next_t + period, now)
                else:
                    ret, grab = cam.read()
            except Exception as e:
                # transient camera error
                error_msg = f"[DataCollector] thermal Camera retrieve error: {str(e)}"
                logger.warning(error_msg)
                self.diag.add_error(error_msg)
                time.sleep(0.001)
                continue

            if self.stop_event.is_set():
                break

            if ret:
                img = grab
                cam_ns = cam.last_timestamp_ns
                sys_ns = (
                    getattr(cam, "last_read_sys_ns", None)
                    or TimeKeeper.get_time_ns()
                )
                delta = sys_ns - cam_ns
                ts_is_outlier = False
                arrival_only = bool(getattr(cam, "arrival_time_stamping", False))

                if timestamps_pre_synced:
                    # cam_ns is the V4L2 capture time in epoch ns. Use it as
                    # is. delta is delivery latency (kernel capture to
                    # userspace), not a clock offset.
                    ts_ns = cam_ns
                    if (getattr(self, "use_cam2_lower_envelope", False)
                            or self.use_cam2_moving_average):
                        is_accepted = self.cam2.offset_avg.update(
                            delta, t_cam=cam_ns
                        )
                        if not is_accepted:
                            ts_is_outlier = True
                            self.diag.increment('delta_t_outliers_count')
                elif arrival_only:
                    # OpenCV monotonic domain: the timestamp is the userspace
                    # arrival time, not a hardware camera clock. Do not report
                    # the read overhead as a clock offset.
                    ts_ns = sys_ns
                    ts_is_outlier = True
                else:
                    #  Ablation study - conditionally update the offset filter
                    filter_active = (
                        getattr(self, "use_cam2_lower_envelope", False)
                        or self.use_cam2_moving_average
                    )
                    if filter_active:
                        is_accepted = self.cam2.offset_avg.update(
                            delta, t_cam=cam_ns
                        )
                        if not is_accepted:
                            ts_is_outlier = True
                            self.diag.increment('delta_t_outliers_count')
                        offset_ns = self.cam2.offset_avg.mean_ns(
                            t_cam=cam_ns
                        )
                    else:
                        # Raw mode: use the current unsmoothed delta.
                        offset_ns = delta

                    # Use integer nanoseconds for both camera record and frame filename
                    ts_ns = cam_ns + offset_ns

                # Keep frame filenames strictly increasing so a frame never
                # overwrites an earlier frame with the same timestamp.
                if last_frame_ts_ns is not None and ts_ns <= last_frame_ts_ns:
                    ts_ns = last_frame_ts_ns + 1
                last_frame_ts_ns = ts_ns

                # Delivery latency: host read time minus the mapped capture
                # timestamp. In arrival-only mode the stamp is the read time
                # itself, so no delivery latency is reported.
                delivery_ns = 0 if arrival_only else sys_ns - ts_ns
                payload_data = (
                    1, ts_ns, delta, ts_is_outlier, delivery_ns
                )
                # The camera.csv row is logged only after the frame file is
                # really written (sync path) or by the frame saver worker
                # (queued path), so rows and frame files stay aligned.
                self._save_frame_procedure(
                    'frame_t', img, ts_ns, camera_row=payload_data
                )
            else:
                if self.stop_event.is_set():
                    break
                logger.error("[lwir_loop] : error reading frame (LWIR camera)")
                time.sleep(0.001)
        # Hardware teardown is owned by close_hardware(), not this loop.

    def _camera_sync_metadata(self):
        r"""Describe the active timestamp synchronization estimator."""
        def _mode(use_env, use_ma, use_outlier):
            if use_env:
                return "lower_envelope_linear"
            if not use_ma:
                return "raw"
            if use_outlier:
                return "moving_average_outlier_rejected"
            return "moving_average"

        def _info(name, handler, use_env, use_ma, use_outlier):
            if handler is None:
                return {"enabled": False}
            filt = getattr(handler, "offset_avg", None)
            offset_ns = int(filt.mean_ns()) if filt is not None else None
            if name == "lwir":
                pre_synced = bool(
                    getattr(handler, "timestamps_pre_synced", False)
                )
                arrival = bool(
                    getattr(handler, "arrival_time_stamping", False)
                )
                if pre_synced:
                    return {
                        "enabled": True,
                        "mode": "delivery_latency_only",
                        "semantics": "kernel_capture_timestamp",
                        "delivery_semantics": (
                            "kernel_capture_to_userspace_latency"
                        ),
                        "offset_ns": None,
                        "latency_ns": offset_ns,
                        "skew_ppm": None,
                        "note": (
                            "V4L2 kernel capture timestamps are already in "
                            "the session epoch clock; offset_avg measures "
                            "delivery latency only. camera.csv delivery_ns "
                            "is full kernel-capture-to-userspace latency."
                        ),
                    }
                if arrival:
                    return {
                        "enabled": True,
                        "mode": "arrival_time_only",
                        "semantics": "arrival_time",
                        "delivery_semantics": "constant_zero",
                        "offset_ns": None,
                        "latency_ns": None,
                        "skew_ppm": None,
                        "note": (
                            "OpenCV monotonic arrival timestamps; no camera "
                            "clock offset is estimated. camera.csv "
                            "delivery_ns is fixed to 0 because ts_ns is "
                            "already the read time."
                        ),
                    }
            mode = _mode(use_env, use_ma, use_outlier)
            if mode == "raw":
                delivery_semantics = "zero_raw_offset"
            else:
                delivery_semantics = "residual_around_filtered_offset"
            return {
                "enabled": True,
                "mode": mode,
                "semantics": "capture_timestamp_plus_filtered_offset",
                "delivery_semantics": delivery_semantics,
                "skew_ppm": float(
                    getattr(filt, "skew_ppm", 0.0) or 0.0
                ),
                "offset_ns": offset_ns,
                "note": (
                    "Published ts_ns = camera capture time + filtered "
                    "offset. camera.csv delivery_ns is host read time "
                    "minus published ts_ns, so it is a residual around the "
                    "filtered offset (or zero in raw mode), not full "
                    "capture-to-write latency."
                ),
            }

        return {
            "basler": _info(
                "basler",
                getattr(self, "cam", None),
                getattr(self, "use_cam1_lower_envelope", False),
                getattr(self, "use_cam1_moving_average", True),
                getattr(self, "use_cam1_outlier_rejection", True),
            ),
            "lwir": _info(
                "lwir",
                getattr(self, "cam2", None),
                getattr(self, "use_cam2_lower_envelope", False),
                getattr(self, "use_cam2_moving_average", True),
                getattr(self, "use_cam2_outlier_rejection", True),
            ),
        }

    def _handler_affinity(self, name):
        r"""Return one handler affinity from the unified scheduling config.

        Args:
            name (str): One of the 12 handler names.

        Returns:
            HandlerAffinityConfig | None: Requested mapping, or ``None`` when
            no unified scheduling config is present.
        """
        sched = getattr(self, "cpu_scheduling", None)
        if sched is None:
            return None
        return getattr(sched, "handlers", {}).get(name)

    def _apply_handler_scheduling(self, name, thread_name):
        r"""Apply one handler mapping to the calling thread and record it.

        Args:
            name (str): One of the 12 handler names.
            thread_name (str): Name of the thread that runs this handler.

        Returns:
            dict | None: Applied mapping result, or ``None`` when the handler
            is not configured or no unified scheduling config is present.
        """
        affinity = self._handler_affinity(name)
        if affinity is None:
            return None
        from ..utils.common import apply_current_thread_scheduling

        result = apply_current_thread_scheduling(
            affinity.cores, affinity.policy, affinity.priority
        )
        lock = getattr(self, "_scheduling_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._scheduling_lock = lock
            self._applied_scheduling = {}
        with lock:
            entry = dict(result)
            previous = self._applied_scheduling.get(name, {})
            threads = set(previous.get("threads", []))
            threads.add(str(thread_name))
            entry["threads"] = sorted(threads)
            self._applied_scheduling[name] = entry
        return result

    def _cpu_scheduling_metadata(self):
        r"""Describe the active 12-handler CPU scheduling and applied map.

        Returns:
            dict: Legacy affinity keys used by existing checks, plus
            ``preset``, ``mlock_ram``, ``spi0_shared_thread``, ``handlers``,
            and ``applied`` when the unified scheduling config is present.
        """
        pin = bool(getattr(self, "pin_threads", True))
        metadata = {
            "mode": (
                "core_isolated" if pin else "default_cfs"
            ),
            "pin_threads": pin,
            "acquisition_cores": list(
                getattr(self, "acquisition_cores", (0, 1))
            ) if pin else [],
            "frame_saver_cores": list(
                getattr(self, "frame_saver_cores", (2, 3))
            ) if pin else [],
            "elevate_priority": bool(
                pin and getattr(self, "elevate_imu_priority", True)
            ),
        }
        sched = getattr(self, "cpu_scheduling", None)
        if sched is not None:
            lock = getattr(self, "_scheduling_lock", None)
            if lock is not None:
                with lock:
                    applied = dict(getattr(self, "_applied_scheduling", {}))
            else:
                applied = dict(getattr(self, "_applied_scheduling", {}))
            metadata.update({
                "preset": sched.preset,
                "mlock_ram": bool(sched.mlock_ram),
                "spi0_shared_thread": bool(sched.spi0_shared_thread),
                "handlers": sched.to_dict().get("handlers", {}),
                "applied": applied,
            })
        return metadata

    def _lwir_timestamp_metadata(self):
        r"""Describe how LWIR frame timestamps are made.

        Returns:
            dict: Metadata for ``record_summary.json``. Keys include
            ``enabled``, and also ``backend``, ``domain``, ``source``,
            ``arrival_time_only``, and ``note`` when the LWIR camera is on.
        """
        if not self.cam2:
            return {"enabled": False}
        domain = getattr(self.cam2, "timestamp_domain", None)
        source = getattr(self.cam2, "timestamp_source", "unknown")
        arrival = bool(getattr(self.cam2, "arrival_time_stamping", False))
        pre_synced = bool(getattr(self.cam2, "timestamps_pre_synced", False))
        if arrival:
            note = (
                "Arrival-time stamping (OpenCV monotonic domain). The LWIR "
                "timestamp is the userspace read time, not a hardware camera "
                "clock. delta is read overhead only and is excluded from "
                "clock-delta statistics."
            )
        elif pre_synced:
            note = (
                "V4L2 kernel capture timestamp in epoch ns. delta is delivery "
                "latency (kernel capture to userspace) and is recorded in "
                "camera.csv."
            )
        else:
            note = (
                "Camera stream clock (CAP_PROP_POS_MSEC) with a moving-average "
                "offset to the session clock. delta is the measured clock "
                "offset."
            )
        skew_ppm = None
        if not (arrival or pre_synced):
            skew_ppm = float(
                getattr(self.cam2.offset_avg, "skew_ppm", 0.0) or 0.0
            )
        return {
            "enabled": True,
            "backend": self.lwir_backend,
            "domain": domain,
            "source": source,
            "arrival_time_only": arrival,
            "skew_ppm": skew_ppm,
            "note": note,
        }

    def basler_loop(self):
        r"""Grab Basler frames and queue them with synchronized timestamps.

        Each frame timestamp combines the Pylon camera timestamp with the
        filtered clock offset. Optional auto exposure runs before the frame
        is queued. Grab failures increase ``cam1_grab_failures``.
        """
        # Hardware acquisition rate is set in CameraHandler; do not sleep here.
        cam = self.cam.camera
        ts_is_outlier = False # from cam use_cam2_moving_average   
        last_frame_ts_ns = None
        try:
            # OneByOne returns every frame in order. LatestImageOnly lets the
            # driver drop frames without any count.
            if pylon is None:
                raise ImportError(
                    "pypylon is required for Basler camera support"
                )
            cam.StartGrabbing(pylon.GrabStrategy_OneByOne)
        except Exception as e:
            error_msg = f"[DataCollector] Failed to start camera grabbing: {str(e)}"
            logger.warning(error_msg)
            self.diag.add_error(error_msg)
            return
            
        while not self.stop_event.is_set():
            try:
                grab = cam.RetrieveResult(200, pylon.TimeoutHandling_ThrowException)
            except Exception as e:
                if self.stop_event.is_set():
                    break
                # transient camera error (timeout or acquire failure)
                self.diag.increment('cam1_grab_failures')
                error_msg = f"[DataCollector] Camera retrieve error: {str(e)}"
                logger.warning(error_msg)
                self.diag.add_error(error_msg)
                continue
            if not grab:
                self.diag.increment('cam1_grab_failures')
                continue
            try:
                if grab.GrabSucceeded():
                    # Capture the timestamps before image copy and USB control,
                    # so their latency does not bias the clock delta.
                    ts_is_outlier = False
                    ts_to_ns = getattr(self.cam, "timestamp_to_ns", None)
                    cam_ns = (
                        ts_to_ns(grab.TimeStamp)
                        if callable(ts_to_ns)
                        else grab.TimeStamp
                    )
                    sys_ns = TimeKeeper.get_time_ns()
                    delta = sys_ns - cam_ns
                    img = grab.Array
                    # Pylon returns a view over the grab buffer. Copy it
                    # before grab.Release() returns the buffer to the driver
                    # pool, while the frame may wait in frame_q for a saver.
                    if hasattr(img, "copy"):
                        img = img.copy()
                    if (
                        getattr(self, "enable_auto_exposure", False)
                        and getattr(
                            self, "enable_software_auto_exposure", True
                        )
                        and not getattr(
                            self.cam, 'hardware_auto_exposure', False
                        )
                    ):
                        self.cam.control_exposure(frame=img)
                   
                                        #  Ablation study - conditionally update the offset filter
                    filter_active = (
                        getattr(self, "use_cam1_lower_envelope", False)
                        or self.use_cam1_moving_average
                    )
                    if filter_active:
                        ts_is_outlier = False
                        is_accepted = self.cam.offset_avg.update(
                            delta, t_cam=cam_ns
                        )
                        if not is_accepted:
                            ts_is_outlier = True
                            self.diag.increment('delta_m_outliers_count')
                        offset_ns = self.cam.offset_avg.mean_ns(
                            t_cam=cam_ns
                        )
                    else:
                        # Raw mode: use the current unsmoothed delta.
                        offset_ns = delta
                    ts_ns = cam_ns + offset_ns
                    # Keep frame filenames strictly increasing.
                    if last_frame_ts_ns is not None and ts_ns <= last_frame_ts_ns:
                        ts_ns = last_frame_ts_ns + 1
                    last_frame_ts_ns = ts_ns
                    delivery_ns = sys_ns - ts_ns
                    payload_data = (
                        0, ts_ns, delta, ts_is_outlier, delivery_ns
                    )
                    self._save_frame_procedure(
                        'frame_m', img, ts_ns, camera_row=payload_data
                    )
                else:
                    self.diag.increment('cam1_grab_failures')
                    error_msg = (
                        f"[DataCollector] Camera grab failed: {grab.GetErrorCode()}"
                    )
                    logger.warning(error_msg)
                    self.diag.add_error(error_msg)
            except Exception as e:
                error_msg = f"[DataCollector] Basler frame processing error: {str(e)}"
                logger.warning(error_msg)
                self.diag.add_error(error_msg)
            finally:
                grab.Release()

            
        try:
            cam.StopGrabbing()
        except Exception as e:
            error_msg = f"[DataCollector] Error stopping camera: {str(e)}"
            logger.warning(error_msg)
            self.diag.add_error(error_msg)

    def imu_fifo_loop(self):
        r"""Continuously poll the IMU FIFO and queue accel and gyro samples.

        In direct mode, the loop sleeps briefly when no sample is ready.
        """
        # Direct mode gates on DATA_RDY_INT inside read_direct(); a short backoff
        # in the empty branch avoids tight-spinning without missing 1000 Hz samples.
        while not self.stop_event.is_set():
            overflows_before = getattr(self.sens, "fifo_overflow_count", 0)
            overflow_samples_before = getattr(
                self.sens, "fifo_overflow_samples_total", 0
            )
            partial_before = getattr(
                self.sens, "fifo_partial_drain_bursts", 0
            )
            partial_samples_before = getattr(
                self.sens, "fifo_partial_drain_samples", 0
            )
            clamp_before = getattr(self.sens, "fifo_clamp_count", 0)
            samples = self.sens.read_fifo(max_samples=self.sens.fifo_max_samples if hasattr(self.sens, 'fifo_max_samples') else None)
            new_clamps = (
                getattr(self.sens, "fifo_clamp_count", 0) - clamp_before
            )
            if new_clamps > 0:
                self.diag.increment('imu_fifo_clamp_count', new_clamps)
            new_partial = (
                getattr(self.sens, "fifo_partial_drain_bursts", 0)
                - partial_before
            )
            if new_partial > 0:
                self.diag.increment(
                    'imu_partial_drain_bursts', new_partial
                )
                self.diag.increment(
                    'imu_partial_drain_samples',
                    getattr(self.sens, "fifo_partial_drain_samples", 0)
                    - partial_samples_before,
                )
            new_overflows = (
                getattr(self.sens, "fifo_overflow_count", 0)
                - overflows_before
            )
            if new_overflows > 0:
                self.diag.increment('imu_fifo_overflows', new_overflows)
                # Sum the exact sample counts of every overflow since the
                # last check, not only the most recent one.
                total_samples_after = getattr(
                    self.sens, "fifo_overflow_samples_total", None
                )
                if total_samples_after is not None:
                    dropped = max(
                        0, total_samples_after - overflow_samples_before
                    )
                else:
                    dropped_per_overflow = (
                        getattr(self.sens, 'last_overflow_samples', 0)
                        or FIFO_MAX_SAMPLES
                    )
                    dropped = dropped_per_overflow * new_overflows
                self.diag.increment('sensors_dropped', dropped)
                self.diag.increment('imu_overflow_samples', dropped)
            if samples:
                # Enqueue the whole burst with one queue put and one counter
                # update. The writer formats each sample in the saver loop.
                self._save_sensor_procedure('imu_batch', samples)
            else:
                # Below the FIFO watermark (or no samples yet): sleep briefly
                # instead of busy-spinning. In direct mode (no FIFO) the
                # backoff must be much shorter to avoid dropping 1000 Hz samples.
                if getattr(self.sens, "use_fifo", True):
                    time.sleep(0.008)
                else:
                    time.sleep(0.0005)

    def mag_loop(self):
        r"""Poll the magnetometer at ``target_mag_rate`` and queue samples."""
        logger.info("mag loop running")
        period = 1.0 / self.target_mag_rate
        next_t = time.monotonic()
        while not self.stop_event.is_set():
            mag = self.sens.read_mag()
            if mag:
                self._save_sensor_procedure('mag', mag)
            # Sleep only the remaining part of the period; read_mag() waits
            # for conversion time itself.
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                self.stop_event.wait(delay)
            else:
                next_t = time.monotonic()
            

    def board_loop(self):
        r"""Sample SoC temperature and CPU use once per second and queue them."""
        logger.info("board monitor loop running")
        period = 1.0 / self.target_board_rate
        next_t = time.monotonic()
        
        while not self.stop_event.is_set():
            ts_ns = int(TimeKeeper.get_time_ns())
            ts = ts_ns / 1e9
            temp_c = None
            cpu_p = None
            per_core = None
            cpu_freq_mhz = None
            throttled = None
            iowait = None
            dirty_kb = None
            writeback_kb = None
            
            if self.enable_board_temperature:
                board_temp = self.board.read_board_temperature()
                if board_temp and board_temp[1] is not None:
                    temp_c = board_temp[1]
                    self.diag.record_board_temperature(ts, temp_c)

            if self.enable_cpu_monitor:
                telemetry = self.board.read_cpu_telemetry()
                cpu_p = telemetry.get("cpu_percent")
                per_core = telemetry.get("cpu_per_core")
                cpu_freq_mhz = telemetry.get("cpu_freq_mhz")
                throttled = telemetry.get("throttled")
                iowait = telemetry.get("iowait")
                dirty_kb = telemetry.get("dirty_kb")
                writeback_kb = telemetry.get("writeback_kb")
                if cpu_p is not None:
                    self.diag.record_cpu(ts, cpu_p)

            payload_data = (
                ts_ns, temp_c, cpu_p, per_core, cpu_freq_mhz, throttled,
                iowait, dirty_kb, writeback_kb,
            )
            self._save_sensor_procedure('board', payload_data)
            
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                self.stop_event.wait(delay)
            else:
                next_t = time.monotonic()
            
    def bmp_loop(self):
        r"""Poll the barometer at ``target_bmp_rate`` and queue samples."""
        logger.info("bmp loop running")
        period = 1.0 / self.target_bmp_rate
        next_t = time.monotonic()
        while not self.stop_event.is_set():
            bmp = self.sens.read_bmp()
            if bmp:
                self._save_sensor_procedure('bmp', bmp)
            # Sleep only the remaining part of the period; read_bmp() waits
            # for conversion time itself.
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                self.stop_event.wait(delay)
            else:
                next_t = time.monotonic()
    
    def gps_loop(self):
        r"""Read GPS fixes and queue them until the stop event is set.

        Each valid NMEA fix is sent to the GPS saver. The loop sleeps
        briefly when no fix is available.
        """
        logger.info("GPS loop running")
        while not self.stop_event.is_set():
            gps_data = self.gps.read_gps_data(stop_event=self.stop_event)
            if gps_data:
                self._save_sensor_procedure('gps', gps_data)
                    
            else:
                # read_gps_data() already waited for serial data; brief backoff.
                time.sleep(0.01)

    def start(self):
        r"""Start collection and block for the configured duration.

        When ``duration`` is zero or less, run until ``KeyboardInterrupt``
        or until another caller stops the collector.
        """
        if getattr(self, 'dry_run', False) and getattr(self, 'hil_simulate', False):
            self.start_async()
            return
        if not self.start_async():
            return
        try:
            if self.duration and self.duration > 0:
                self.stop_event.wait(self.duration)
            else:
                while not self.stop_event.wait(1.0):
                    pass
        except KeyboardInterrupt:
            logger.info("Blocking start interrupted; stopping collector")
        finally:
            self.stop_async()

    def stop(self):
        r"""Stop collection; alias for :meth:`stop_async`."""
        self.stop_async()
        
    ACQUISITION_THREADS = (
        "imu_fifo",
        "basler_loop",
        "lwir_loop",
    )

    PYTHON_THREAD_HANDLERS = {
        "imu_fifo": "imu",
        "mag_loop": "mag",
        "bmp_loop": "bmp",
        "gps_loop": "gps",
        "board_monitor_loop": "board",
        "basler_loop": "basler_grab",
        "lwir_loop": "lwir_grab",
        "dsaver_sensor": "sensor_writer",
        "state_ipc": "state_ipc",
    }

    def _thread_handler_name(self, name):
        r"""Return the unified handler name for one Python thread name.

        Args:
            name (str): Thread name such as ``"imu_fifo"`` or
                ``"dsaver_frame_0"``.

        Returns:
            str | None: Handler name, or ``None`` for an unknown thread.
        """
        if name.startswith("dsaver_frame_"):
            return "frame_writer"
        return self.PYTHON_THREAD_HANDLERS.get(name)

    def _thread_entry(self, name, target, *args):
        r"""Apply CPU scheduling for the thread handler, then run the thread.

        When the unified ``cpu_scheduling`` config is present, the thread
        uses the mapping of its handler (one of the 12 names). Without it,
        the legacy ``pin_threads``/``acquisition_cores``/``frame_saver_cores``
        fields are used so older callers keep the same behavior. Affinity and
        priority calls catch errors, so an unsupported or unprivileged system
        continues without them.
        """
        if getattr(self, "cpu_scheduling", None) is not None:
            handler = self._thread_handler_name(name)
            if handler is not None:
                self._apply_handler_scheduling(handler, name)
            return target(*args)
        if getattr(self, "pin_threads", True):
            if name in self.ACQUISITION_THREADS:
                cores = getattr(self, "acquisition_cores", (0, 1))
                if cores:
                    set_current_thread_affinity(cores)
                if getattr(self, "elevate_imu_priority", True):
                    elevate_current_thread_priority()
            elif name.startswith("dsaver_frame_") or name == "dsaver_sensor":
                cores = getattr(self, "frame_saver_cores", (2, 3))
                if cores:
                    set_current_thread_affinity(cores)
        return target(*args)

    def _spawn_threads(self):
        r"""Create and start all producer and saver threads.

        Disabled sensors do not get a thread. Frame saver threads start
        only when a camera is enabled and background saving is active.
        Each thread runs :meth:`_thread_entry` so affinity and priority are
        applied when ``pin_threads`` is ``True``.
        """
        def make_thread(name, target, args=()):
            r"""Create one named daemon thread for a pipeline worker."""
            return threading.Thread(
                target=self._thread_entry,
                args=(name, target, *args),
                name=name,
                daemon=True,
            )

        self.threads = [
            make_thread("basler_loop", self.basler_loop)
            if self.enable_basler_cam else None,

            make_thread("lwir_loop", self.lwir_loop)
            if self.enable_thermal_cam else None,

            make_thread("imu_fifo", self.imu_fifo_loop)
            if self.enable_imu else None,

            make_thread("mag_loop", self.mag_loop)
            if self.enable_mag else None,

            make_thread("bmp_loop", self.bmp_loop)
            if self.enable_bmp else None,

            make_thread("gps_loop", self.gps_loop)
            if self.enable_gps else None,

            make_thread("board_monitor_loop", self.board_loop)
            if self.board else None,

            make_thread(
                "dsaver_sensor",
                self.writer.sensor_saver_loop,
                (self.stop_event,),
            )
            if self.sensor_q and not getattr(self, 'dry_run', False)
            else None,
        ]

        if (
            (self.enable_basler_cam or self.enable_thermal_cam)
            and self.background_save_mode == "enabled"
            and self.frame_q is not None
            and not getattr(self, 'dry_run', False)
            and getattr(self.writer, "frame_worker_backend", "thread") != "sync"
        ):
            self.threads += [
                make_thread(
                    f"dsaver_frame_{i}",
                    self.writer.frame_saver_loop,
                    (self.stop_event,),
                )
                for i in range(self.num_frame_saver_threads)
            ]
                    
        for t in self.threads:
            if t is not None:
                t.start()
                
        logger.info("All threads started successfully")
    
    @staticmethod
    def _drain_queue_as_dropped(q, drop_key, kind, diag):
        r"""Remove items left in a queue and count them as dropped.

        ``None`` EOS sentinels are removed but not counted as data.

        Args:
            q (queue.Queue | None): Queue to drain.
            drop_key (str): Diagnostics counter to increase.
            kind (str): Human-readable item kind for the error message.
            diag (DiagnosticsManager): Diagnostics manager to update.

        Returns:
            int: Number of dropped items.
        """
        if q is None:
            return 0
        missing = 0
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                # EOS sentinel is not data.
                continue
            if isinstance(item, (tuple, list)) and item and item[0] == 'imu_batch' and isinstance(item[1], (list, tuple)):
                missing += len(item[1])
            else:
                missing += 1
        if missing:
            diag.increment(drop_key, missing)
            if kind == "Frame":
                diag.increment("frames_drain_dropped", missing)
            msg = (
                f"[DataCollector] {kind} saver did not write "
                f"{missing} queued items"
            )
            logger.error(msg)
            diag.add_error(msg)
        return missing

    def _put_sentinel(self, q, what):
        try:
            q.put(None, timeout=5.0)
        except Exception as _e:
            msg = f"[DataCollector] Could not enqueue {what} EOS sentinel: {_e}"
            logger.warning(msg)
            self.diag.add_error(msg)

    def _join_threads(self):
        r"""Wait for producer threads and saver threads, then drain queues.

        Saver threads exit only on an end-of-stream (EOS) sentinel, which is
        sent after the producers have stopped. Producer names that are still
        alive are recorded in ``_alive_threads`` so :meth:`close_hardware`
        does not close a hardware handle that a live thread is using. Remaining
        queued frames and sensor samples are counted as dropped.
        """
        self._alive_threads = set()
        # 1. Wait for all producer/reader threads with a deadline loop, so a
        # thread blocked in a short timeout can still exit cleanly.
        join_deadline_s = 5.0
        for t in self.threads:
            if t is not None and not t.name.startswith("dsaver_") and t.is_alive():
                end = time.monotonic() + join_deadline_s
                while t.is_alive() and time.monotonic() < end:
                    t.join(timeout=0.1)
                if t.is_alive():
                    self._alive_threads.add(t.name)
                    msg = (
                        f"[DataCollector] Thread {t.name} did not stop "
                        f"within {join_deadline_s:.0f} s"
                    )
                    log_event(
                        logger, logging.WARNING, "thread_shutdown_timeout",
                        msg, thread=t.name,
                    )
                    self.diag.add_error(msg)
        # Record completion before the saver-thread drain, so a slow flush
        # does not inflate the recorded duration.
        self.completion_time = TimeKeeper.get_time()
        # All producers are joined (or timed out and recorded as errors).
        # 2. Frame savers drain first. They also push final camera.csv rows
        # into the sensor queue, so the sensor saver must stay alive until
        # every frame saver has finished.
        writer = self.writer
        writer.frame_producers_done.set()
        backend = getattr(getattr(self, "writer", None),
                          "frame_worker_backend", "thread")
        if self.frame_q is not None and backend != "shm_process":
            for t in self.threads:
                if (
                    t is not None
                    and t.name.startswith("dsaver_frame_")
                    and t.is_alive()
                ):
                    self._put_sentinel(self.frame_q, f"frame ({t.name})")
        for t in self.threads:
            if (
                t is not None
                and t.name.startswith("dsaver_frame_")
                and t.is_alive()
            ):
                t.join(timeout=60.0)
                if t.is_alive():
                    self._alive_threads.add(t.name)
                    msg = (
                        f"[DataCollector] Saver thread {t.name} did not "
                        "finish within 60 s"
                    )
                    log_event(
                        logger, logging.ERROR, "thread_shutdown_timeout",
                        msg, thread=t.name,
                    )
                    self.diag.add_error(msg)
        # Frames left in the shared-memory pipeline after its workers stop
        # cannot be written. Count them as dropped so reconciliation holds.
        if backend == "shm_process":
            pipeline = getattr(writer, "_pipeline", None)
            pending = (
                int(getattr(pipeline, "pending", 0) or 0)
                if pipeline is not None else 0
            )
            if pending > 0:
                self.diag.increment('frames_dropped', pending)
                self.diag.increment('frames_drain_dropped', pending)
        # 3. Now no more camera rows can arrive. End the sensor saver.
        writer.sensor_producers_done.set()
        if self.sensor_q is not None and any(
            t is not None
            and getattr(t, "name", "") == "dsaver_sensor"
            and t.is_alive()
            for t in self.threads
        ):
            self._put_sentinel(self.sensor_q, "sensor")
        for t in self.threads:
            if (
                t is not None
                and t.name == "dsaver_sensor"
                and t.is_alive()
            ):
                t.join(timeout=60.0)
                if t.is_alive():
                    self._alive_threads.add(t.name)
                    msg = (
                        f"[DataCollector] Saver thread {t.name} did not "
                        "finish within 60 s"
                    )
                    log_event(
                        logger, logging.ERROR, "thread_shutdown_timeout",
                        msg, thread=t.name,
                    )
                    self.diag.add_error(msg)
        # Keep the legacy single flag set for external observers.
        writer.producers_done.set()
        # 4. Count items that no saver thread wrote, so stop never loses data silently.
        self._drain_queue_as_dropped(self.frame_q, 'frames_dropped', 'Frame', self.diag)
        self._drain_queue_as_dropped(self.sensor_q, 'sensors_dropped', 'Sensor', self.diag)
    
    def _calibrate_cameras(self):
        r"""Anchor the session clock and calibrate the camera offsets."""
        TimeKeeper.reset_anchor()
        if self.cam is not None:
            if hasattr(self.cam, "reset_offset"):
                self.cam.reset_offset()
            self.cam.calibrate_offset(
                self.cam.calibration_frames, stop_event=self.stop_event
            )
        if self.cam2 is not None and not self.stop_event.is_set():
            if hasattr(self.cam2, "reset_offset"):
                self.cam2.reset_offset()
            if hasattr(self.cam2, "start"):
                self.cam2.start()
            self.cam2.calibrate_offset(
                self.cam2.calibration_frames, stop_event=self.stop_event
            )

    def _wait_for_gps_lock(self):
        r"""Wait for a GPS fix when ``ensure_gps_lock`` is enabled.

        The wait is bounded by :attr:`gps_lock_timeout_s`. When no valid fix
        arrives in time, an error is recorded and startup returns ``False``.

        Returns:
            bool: ``False`` if the stop event was set, the port is missing,
            or the lock wait timed out; else ``True``.
        """
        if self.gps and self.ensure_gps_lock:
            if self.stop_event.is_set():
                return False
            serial_conn = getattr(self.gps, "serial_conn", None)
            if not serial_conn or not getattr(serial_conn, "is_open", False):
                msg = (
                    "[DataCollector] GPS serial port is not open; "
                    "cannot wait for GPS lock"
                )
                logger.error(msg)
                self.diag.add_error(msg)
                return False
            timeout_s = max(
                0.0, float(getattr(self, "gps_lock_timeout_s", 60.0))
            )
            deadline = time.monotonic() + timeout_s
            remaining = max(0.0, deadline - time.monotonic())
            if not self.gps.has_lock(
                max_wait=remaining, stop_event=self.stop_event
            ):
                if self.stop_event.is_set():
                    logger.info("GPS lock wait cancelled")
                    return False
                logger.info("Waiting for GPS lock...")
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        msg = (
                            "[DataCollector] GPS lock timeout after "
                            f"{timeout_s:.1f} s"
                        )
                        log_event(
                            logger, logging.ERROR, "gps_lock_timeout", msg,
                            timeout_s=timeout_s,
                        )
                        self.diag.add_error(msg)
                        return False
                    if self.gps.has_lock(
                        max_wait=remaining, stop_event=self.stop_event
                    ):
                        break
                    if self.stop_event.is_set():
                        logger.info("GPS lock wait cancelled")
                        return False
                logger.info("GPS lock acquired")
        else:
            logger.info("bypass gps")
        return not self.stop_event.is_set()
            
    def _save_sensor_procedure(self, name, data, count=True):
        r"""Queue or write one sensor sample or IMU burst and update counters.

        ``imu_batch`` data is a list of IMU samples from one FIFO read. It
        goes into the queue as one ``('imu_batch', samples)`` item. The
        ``imu_count`` counter increases once by the batch length. The queue
        path never blocks a reader thread. A full queue drops the item and
        increases ``sensors_dropped`` by the number of samples.

        Args:
            name (str): Sensor type, for example ``"imu"``, ``"imu_batch"``
                or ``"gps"``.
            data: Sensor payload for :class:`DataWriter`.
            count (bool, optional): Increase the counter. For normal sensors
                this is ``<name>_count``; for ``imu_batch`` it is
                ``imu_count``. Default: ``True``.
        """
        is_batch = name == 'imu_batch'
        count_key = 'imu_count' if is_batch else f'{name}_count'
        count_amount = len(data) if is_batch else 1
        if getattr(self, 'dry_run', False):
            # Dry run: count only, no queue and no disk write.
            if count:
                self.diag.increment(count_key, count_amount)
            return
        try:
            if self.sensor_q is not None:
                # Never block the reader thread here. A 100 ms block at 1,000 Hz
                # overflows the 42-sample FIFO. A full queue drops the item.
                self.sensor_q.put_nowait((name, data))
                saved = True
            else:
                saved = self.writer.save_sensor_synchronously(name, data)
                if saved is None:
                    # Write path with no return value (older test doubles).
                    saved = True
            
            if saved and count:
                self.diag.increment(count_key, count_amount)
        except queue.Full:
            dropped = len(data) if is_batch else 1
            self.diag.increment('sensors_dropped', dropped)
            self.diag.increment('sensor_queue_dropped', dropped)
            log_event(
                logger, logging.WARNING, "queue_overflow",
                f"[DataCollector] {name} queue full",
                source='sensor_queue', kind=name, count=dropped,
            )
    
    def _save_frame_procedure(self, imtype, img, ts=None, camera_row=None):
        r"""Queue or write one frame and update its counter.

        Args:
            imtype (str): Frame folder, ``"frame_m"`` or ``"frame_t"``.
            img (numpy.ndarray): Frame image data.
            ts (int | None, optional): Frame timestamp in session epoch
                nanoseconds. Default: ``None``.
            camera_row (tuple | None, optional): ``camera.csv`` payload to
                log only after the frame is written. Default: ``None``.

        Returns:
            bool: ``True`` if the frame was queued or written, ``False`` if
            it was dropped.
        """
        if self.background_save_mode == "none":
            return False
        if getattr(self, 'dry_run', False):
            # Dry run: count frames and their raw size for capacity planning.
            # No frame file and no camera.csv row are written.
            self.diag.increment(f'{imtype}_count')
            try:
                nbytes = int(getattr(img, 'nbytes', 0) or 0)
            except Exception:
                nbytes = 0
            if nbytes:
                self.diag.increment(f'dry_run_{imtype}_bytes', nbytes)
            return True
        
        backend = getattr(self.writer, "frame_worker_backend", "thread")
        if (
            backend == "sync"
            or self.frame_q is None
            or self.background_save_mode == "disabled"
        ):
            # --- ABLATION STUDY LOGIC ---
            if self.writer.save_frame_synchronously(
                imtype, img, ts, camera_row=camera_row
            ):
                self.diag.increment(f'{imtype}_count')
                return True
            return False
        if backend == "shm_process":
            try:
                submitted = self.writer.submit_frame(
                    imtype, img, ts, camera_row
                )
            except Exception as exc:
                log_event(
                    logger, logging.WARNING, "frame_submit_failed",
                    "[DataCollector] Shared-memory submit failed: %s" % exc,
                    imtype=imtype, error=str(exc),
                )
                submitted = False
            if submitted:
                self.diag.increment(f'{imtype}_count')
                return True
            self.diag.increment('frames_queue_dropped')
            log_event(
                logger, logging.WARNING, "queue_overflow",
                f"[DataCollector] Shared-memory ring full - {imtype} dropped",
                source='frame_queue', kind='shm_process',
            )
            return False
        else:
            try:
                self.frame_q.put_nowait((imtype, img, ts, camera_row))
                self.diag.increment(f'{imtype}_count')
                return True
            except queue.Full:
                self.diag.increment('frames_queue_dropped')
                error_msg = f"[DataCollector] Queue full - {imtype} dropped at {str(TimeKeeper.get_time_ns())}"
                log_event(
                    logger, logging.WARNING, "queue_overflow", error_msg,
                    source='frame_queue', kind=imtype,
                )
                #self.diag.add_error(error_msg)
                return False
    
    
    @property
    def sensor_q_size(self) -> int:
        r"""Return the sensor queue size.

        Returns:
            int: Number of queued sensor items, or ``-1`` when the sensor
            queue is disabled.
        """
        return self.sensor_q.qsize() if self.sensor_q is not None else -1

    @property
    def frame_q_size(self) -> int:
        r"""Return the frame queue size.

        Returns:
            int: Number of queued frames, or ``-1`` when the frame queue is
            disabled.
        """
        backend = getattr(
            getattr(self, "writer", None), "frame_worker_backend", None
        )
        if backend is None:
            backend = getattr(self, "frame_worker_backend", None)
        pipeline = getattr(getattr(self, "writer", None), "_pipeline", None)
        if backend == "shm_process" and pipeline is not None and hasattr(
            pipeline, "pending"
        ):
            try:
                return int(pipeline.pending)
            except Exception:
                pass
        if self.frame_q is not None:
            return self.frame_q.qsize()
        if pipeline is not None and hasattr(pipeline, "pending"):
            try:
                return int(pipeline.pending)
            except Exception:
                pass
        return -1
    
    @property
    def thread_status(self) -> dict[str, dict]:
        r"""Return a snapshot of all worker thread states.

        Returns:
            dict[str, dict]: Mapping from thread name to a dictionary with
            ``is_alive`` (bool: the thread is running) and ``ident`` (int |
            None: OS thread identifier, or ``None`` before the thread starts).
        """
        status = {}
        for i, t in enumerate(self.threads):
            if t is None:
                continue
            name = getattr(t, "name", f"thread_{i}")
            status[name] = {
                "is_alive": t.is_alive() if hasattr(t, "is_alive") else False,
                "ident": getattr(t, "ident", None),
            }
        return status