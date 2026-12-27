r"""Multi-threaded acquisition pipeline for cameras and sensors.

The :class:`DataCollector` owns the hardware handlers, producer threads,
save queues, diagnostics, and persistence layer. All timestamps use the
:class:`~edgesyncdaq.utils.common.TimeKeeper` session clock.
"""
from __future__ import annotations

import sys
import warnings
import queue
import os
import threading
try:
    from pypylon import pylon
except Exception:  # pragma: no cover - hardware dependency
    pylon = None
import time
import logging
import datetime
from .hardware import SensorHandler, CameraHandler, LwirCameraHandler, GPSHandler, BoardHandler
from .hardware.sensor_handler import (
    DEFAULT_FIFO_MAX_SAMPLES,
    FIFO_MAX_SAMPLES,
)
from ..utils.common import (
    TimeKeeper,
    set_current_thread_affinity,
    elevate_current_thread_priority,
)
from .diagnostics import DiagnosticsManager
from .data_writer import DataWriter
from .post_processor import PostProcessor
logger = logging.getLogger(__name__)

from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_HOME_DIR = Path(
    os.environ.get("EDGESYNCDAQ_HOME", _PROJECT_ROOT)
).expanduser()
DATA_DIR = str(_HOME_DIR / "data")

__all__ = ["DataCollector"]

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
            duration=60.0,
            enable_basler_cam=True,
            enable_thermal_cam=True,
            enable_imu=True,
            enable_mag=True,
            enable_bmp=True,
            enable_gps=True,
            enable_board_temperature=True,
            enable_cpu_monitor = True,           
            target_imu_rate=1000,
            target_mag_rate=100,
            target_bmp_rate=10, #Inside IMU
            target_gps_rate=1,
            ensure_gps_lock=True,
            sensor_write_buffer_size=1000,
            compression_quality=70,
            num_frame_saver_threads=2,
            compress_frames=True,
            cam1_fps_limit = None, # set it to None for max fps
            cam2_fps_limit = None,
            cam1_exposure = 5000,
            cam1_gain = 10,
            enable_auto_exposure = False,
            enable_software_auto_exposure = True,
            lwir_backend = "opencv", # "opencv" or "v4l2" (linuxpy native timestamps)
            use_imu_FIFO = True,
            fifo_max_samples=DEFAULT_FIFO_MAX_SAMPLES,
            enable_sensor_queue=True,
            enable_frame_queue=True,
            sensor_queue_maxsize=10000,
            frame_queue_maxsize=100,
            frame_writer_batch_size=1,
            background_save_mode="enabled",
            #  Add ablation flags for camera timestamp correction
            use_cam1_moving_average=True,
            use_cam2_moving_average=True,
            cam1_offset_avg_size=200,
            cam1_calibration_frames=10,
            cam2_offset_avg_size=200,
            cam2_calibration_frames=10,
            
            #  Add outlier rejection flags
            use_cam1_outlier_rejection=True,
            use_cam2_outlier_rejection=True,
            use_cam1_lower_envelope=False,
            use_cam2_lower_envelope=False,
            starting_delay = 0, #delay before start in seconds
            #use_cam_delta_outlier_rejection=True,
            exposure_interval = 10,
            max_flush_interval = None,
            lwir_camera_index = 0,
            acquisition_cores = (0, 1),
            frame_saver_cores = (2, 3),
            elevate_imu_priority = True,
            pin_threads = True,
            monitoring_deque_size = 600,
            *,
            config=None,
            ):
        if config is not None:
            from .config import CollectorConfig
            if isinstance(config, dict):
                config = CollectorConfig.from_dict(config)
            kwargs = dict(config.to_dict())
            import inspect

            params = inspect.signature(
                DataCollector.__init__
            ).parameters
            defaults = {
                name: param.default
                for name, param in params.items()
                if name not in ("self", "config")
                and param.default is not inspect.Parameter.empty
            }
            for name, default in defaults.items():
                value = locals().get(name, default)
                if value != default:
                    kwargs[name] = value
            self.__init__(**kwargs)
            return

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
                warnings.warn(msg, UserWarning)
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
        self.cam = None
        self.cam2 = None
        self.sens = None
        self.gps = None
        self.board = None
        try:
            self.cam = CameraHandler(
                exposure_interval=exposure_interval,
                max_fps_limit=cam1_fps_limit,
                offset_avg_size=cam1_offset_avg_size,
                calibration_frames=cam1_calibration_frames,
                use_outlier_rejection=use_cam1_outlier_rejection,
                exposure_us=cam1_exposure,
                gain=cam1_gain,
                target_brightness=80,
                exposure_tolerance=10,
                max_exposure_change=2.0,
                use_lower_envelope=use_cam1_lower_envelope,
                enable_auto_exposure=enable_auto_exposure,
                enable_software_auto_exposure=(
                    enable_software_auto_exposure
                ),
            ) if enable_basler_cam else None
            
            self.lwir_backend = str(lwir_backend).lower()
            if enable_thermal_cam and self.lwir_backend == "v4l2":
                # Import lazily: linuxpy is optional.
                from .hardware.lwir_handler_v4l2 import LwirCameraHandler as LwirV4L2Handler
                self.cam2 = LwirV4L2Handler(
                    max_fps_limit=cam2_fps_limit,
                    offset_avg_size=cam2_offset_avg_size,
                    calibration_frames=cam2_calibration_frames,
                    use_outlier_rejection=use_cam2_outlier_rejection,
                    camera_index=lwir_camera_index,
                    use_lower_envelope=use_cam2_lower_envelope,
                )
            elif enable_thermal_cam:
                self.cam2 = LwirCameraHandler(
                    max_fps_limit=cam2_fps_limit,
                    offset_avg_size=cam2_offset_avg_size,
                    calibration_frames=cam2_calibration_frames,
                    use_outlier_rejection=use_cam2_outlier_rejection,
                    camera_index=lwir_camera_index,
                    use_lower_envelope=use_cam2_lower_envelope,
                )
            else:
                self.cam2 = None
            
            self.sens = SensorHandler(
                imu_rate=target_imu_rate,
                use_fifo=(use_imu_FIFO and enable_imu),
                fifo_max_samples=fifo_max_samples
            ) if (enable_imu or enable_mag or enable_bmp) else None
            
            self.gps = GPSHandler() if enable_gps else None
            self.board = BoardHandler() if (enable_board_temperature or enable_cpu_monitor) else None
        except Exception:
            logger.exception("DataCollector hardware initialization failed")
            self.close_hardware()
            raise
                
        self.use_sensor_queue = bool(enable_sensor_queue)
        self.background_save_mode = str(background_save_mode).lower()
        if self.background_save_mode not in {"enabled", "disabled", "none"}:
            self.background_save_mode = "enabled"
        # Backward compatibility: the old flag is not a separate setting.
        if not bool(enable_frame_queue):
            self.background_save_mode = "disabled"
        self.use_frame_queue = self.background_save_mode == "enabled"
        # Threading
        self.sensor_q = queue.Queue(maxsize=sensor_queue_maxsize) if self.use_sensor_queue else None
        self.frame_q = queue.Queue(maxsize=frame_queue_maxsize) if self.use_frame_queue else None
        self.stop_event = threading.Event()
        self._stop_lock = threading.Lock()
        self.threads = []
        self._alive_threads = set()
        self.is_running = False
        self.start_time = None
        self.completion_time = None
        
        # The session directory is created only when startup succeeds.

        #  Initialize Diagnostics and DataWriter
        self.diag = DiagnosticsManager(
            monitoring_deque_size=monitoring_deque_size
        )
        self.post_processor = PostProcessor(data_dir=self.data_dir)
        self.writer = DataWriter(
            data_dir=self.data_dir, 
            sensor_q=self.sensor_q, 
            frame_q=self.frame_q,
            diagnostics=self.diag.data,
            sensor_write_buffer_size=sensor_write_buffer_size,
            frame_writer_batch_size=frame_writer_batch_size,
            compress_frames=compress_frames,
            compression_quality=compression_quality,
            diag_lock=self.diag.lock,
            max_flush_interval=max_flush_interval,
            frame_saver_cores=self.frame_saver_cores,
            pin_threads=self.pin_threads,
        )
        
        
    def get_diagnostics(self):
        r"""Return a snapshot of the current diagnostics.

        Returns:
            dict: Copy of the diagnostics data. When the collector is
            running, the snapshot also records one history sample.
        """
        return self.diag.get_snapshot(
            self.sensor_q_size, self.frame_q_size, self.thread_status,
            self.start_time, record=self.is_running)

    
    def reset_diagnostics(self):
        r"""Clear all counters, histories, and errors."""
        self.diag.reset()

    def _ensure_data_dir(self):
        r"""Create the session folder and frame folders on startup."""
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
        if self.board and self.enable_board_temperature:
            self.diag.set_start_board_temperature(
                self.board.read_board_temperature()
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
        if self.is_running:
            logger.warning("Data collector is already running")
            return False
            
        try:
            self.stop_event.clear()
            self.writer.producers_done.clear()
            if not self._prepare_start():
                self.close_hardware()
                return False
            self.start_time = None

            # Mark as running only after the delay, so an early stop is a no-op.
            self.is_running = True
            self.start_time = TimeKeeper.get_time()
            self.completion_time = None
            with self.diag.lock:
                self.diag.data['start_timestamp'] = self.start_time
            self.diag.reset_rate_window()
            
            logger.info("Starting data collection asynchronously")
            #  Open files directly if bypassing queue for ablation
            if self.sensor_q is None:
                self.writer.open_sync_files()
            # Spawn threads
            self._spawn_threads()
            return True
        except Exception as e:
            error_msg = f"Failed to start data collector: {e}"
            logger.warning(error_msg)
            self.diag.add_error(error_msg)
            self.stop_event.set()
            try:
                self._join_threads()
            except Exception:
                logger.exception("Error joining threads after start failure")
            self.is_running = False
            self.close_hardware()
            return False

    def stop_async(self):
        r"""Stop data collection and write the record summary.

        The method sets the stop event, waits for the threads, closes the
        hardware, and writes ``record_summary.json``.
        """
        # Set the event first so a stop during starting_delay cancels startup.
        self.stop_event.set()
        with self._stop_lock:
            if not self.is_running:
                logger.info("Data collector is not running")
                return

            logger.info("Stopping data collection")
            try:
                self._join_threads()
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
                self.post_processor.write_record_summary(summary)
            finally:
                self.is_running = False
    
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

        # Close synchronous files if they were opened for ablation
        writer = getattr(self, 'writer', None)
        if writer is not None:
            if alive:
                logger.error(
                    "Producer threads still alive; skipping synchronous "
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
                        logger.warning(f"Error closing basler camera: {e}")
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
                        logger.warning(f"Error closing lwir camera: {e}")
        except Exception as e:
            logger.warning(f"Error accessing camera: {e}")
            
        try:
            if hasattr(self, 'sens') and self.sens:
                if _owner_alive("imu_fifo", "mag_loop", "bmp_loop"):
                    logger.error(
                        "Sensor thread did not stop; skipping sensor close"
                    )
                else:
                    self.sens.close()
        except Exception as e:
            logger.warning(f"Error closing sensors: {e}")
            
        try:
            if hasattr(self, 'gps') and self.gps:
                if _owner_alive("gps_loop"):
                    logger.error(
                        "GPS thread did not stop; skipping GPS close"
                    )
                else:
                    self.gps.close()
        except Exception as e:
            logger.warning(f"Error closing GPS: {e}")
        
        try:
            if hasattr(self, 'board') and self.board:
                if _owner_alive("board_monitor_loop"):
                    logger.error(
                        "Board thread did not stop; skipping board close"
                    )
                else:
                    self.board.close()
        except Exception as e:
            logger.warning(f"Error closing board handler: {e}")

    def is_completed(self):
        r"""Check whether the configured duration has elapsed.

        When the duration is reached, the method calls :meth:`stop_async`.

        Returns:
            bool: ``True`` if the collection has completed.
        """
        if not self.is_running and self.completion_time:
            return True
            
        # Check if duration has elapsed
        if self.is_running and self.duration > 0 and self.start_time:
            elapsed = TimeKeeper.get_time() - self.start_time
            if elapsed >= self.duration:
                logger.info(f"Data collection completed after {elapsed:.2f} seconds")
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
                    while not self.stop_event.is_set():
                        ret, grab = cam.read()
                        if not ret:
                            time.sleep(0.001)
                            continue
                        now = time.monotonic()
                        if now >= next_t:
                            next_t = max(next_t + period, now)
                            break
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

                # Save the frame first. Log the camera.csv row only when the
                # frame was really queued or written, so CSV rows and frame
                # files stay aligned.
                frame_saved = self._save_frame_procedure('frame_t', img, ts_ns)
                if frame_saved:
                    # Log latency and the camera row for saved frames only,
                    # after ts_ns has been clamped for strict monotonicity.
                    # LWIR delivery latency is already in camera.csv (delta).
                    #,camId,ts,delta
                    payload_data = (1, ts_ns, delta, ts_is_outlier)
                    self._save_sensor_procedure('camera',
                            payload_data,                       
                            False,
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

        def _info(handler, use_env, use_ma, use_outlier):
            if handler is None:
                return {"enabled": False}
            filt = getattr(handler, "offset_avg", None)
            return {
                "enabled": True,
                "mode": _mode(use_env, use_ma, use_outlier),
                "skew_ppm": float(
                    getattr(filt, "skew_ppm", 0.0) or 0.0
                ),
                "offset_ns": (
                    int(filt.mean_ns()) if filt is not None else None
                ),
            }

        return {
            "basler": _info(
                getattr(self, "cam", None),
                getattr(self, "use_cam1_lower_envelope", False),
                getattr(self, "use_cam1_moving_average", True),
                getattr(self, "use_cam1_outlier_rejection", True),
            ),
            "lwir": _info(
                getattr(self, "cam2", None),
                getattr(self, "use_cam2_lower_envelope", False),
                getattr(self, "use_cam2_moving_average", True),
                getattr(self, "use_cam2_outlier_rejection", True),
            ),
        }

    def _cpu_scheduling_metadata(self):
        r"""Describe the active CPU affinity and priority configuration."""
        pin = bool(getattr(self, "pin_threads", True))
        return {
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
        return {
            "enabled": True,
            "backend": self.lwir_backend,
            "domain": domain,
            "source": source,
            "arrival_time_only": arrival,
            "skew_ppm": float(
                getattr(self.cam2.offset_avg, "skew_ppm", 0.0) or 0.0
            ),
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
                grab = cam.RetrieveResult(2000, pylon.TimeoutHandling_ThrowException)
            except Exception as e:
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
                    cam_ns = grab.TimeStamp
                    sys_ns = TimeKeeper.get_time_ns()
                    delta = sys_ns - cam_ns
                    img = grab.Array.copy()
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

                    frame_saved = self._save_frame_procedure(
                        'frame_m', img, ts_ns
                    )
                    if frame_saved:
                        payload_data = (0, ts_ns, delta, ts_is_outlier)
                        self._save_sensor_procedure('camera',
                                payload_data,
                                False,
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
            samples = self.sens.read_fifo(max_samples=self.sens.fifo_max_samples if hasattr(self.sens, 'fifo_max_samples') else None)
            new_overflows = (
                getattr(self.sens, "fifo_overflow_count", 0)
                - overflows_before
            )
            if new_overflows > 0:
                self.diag.increment('imu_fifo_overflows', new_overflows)
                self.diag.increment(
                    'sensors_dropped', new_overflows * FIFO_MAX_SAMPLES
                )
            if samples:
                # Enqueue the whole burst with one queue put and one counter
                # update. The writer formats each sample in the saver loop.
                self._save_sensor_procedure('imu_batch', samples)

                """imu_fifo_loop and mag_loop manually update imu_rate and mag_rate.
                DiagnosticsManager.update_rates() already does this every second, leading to inconsistent values.  
                """
                      
                # # Update IMU rate calculation
                # current_time = time.time()
                # window_duration = current_time - self.diag._imu_window_start
                # if window_duration >= 1.0:  # Update rate every second
                #     self.diag.data['imu_rate'] = self.diag._imu_window_count / window_duration
                #     self.diag._imu_window_count = 0
                #     self.diag._imu_window_start = current_time
                    
            else:
                time.sleep(0.0002)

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
            ts = TimeKeeper.get_time()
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
                ts, temp_c, cpu_p, per_core, cpu_freq_mhz, throttled,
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
            logger.debug(gps_data)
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
        if not self.start_async():
            return
        try:
            if self.duration > 0:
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

    def _thread_entry(self, name, target, *args):
        r"""Apply optional CPU affinity and priority, then run the thread.

        When ``pin_threads`` is ``False``, no thread is pinned and all
        threads use the default CFS scheduler. Affinity and priority calls
        catch errors, so an unsupported or unprivileged system continues
        without them.
        """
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
            if self.sensor_q else None,
        ]

        if (
            (self.enable_basler_cam or self.enable_thermal_cam)
            and self.background_save_mode == "enabled"
            and self.frame_q is not None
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
        # 1. Wait for all producer/reader threads (short timeout)
        for t in self.threads:
            if t is not None and not t.name.startswith("dsaver_") and t.is_alive():
                t.join(timeout=2.0)
                if t.is_alive():
                    self._alive_threads.add(t.name)
                    msg = f"[DataCollector] Thread {t.name} did not stop within 2.0 s"
                    logger.warning(msg)
                    self.diag.add_error(msg)
        # Record completion before the saver-thread drain, so a slow flush
        # does not inflate the recorded duration.
        self.completion_time = TimeKeeper.get_time()
        # Producers have stopped. Saver threads may now exit after draining
        # their queue, even if a sentinel cannot be enqueued.
        self.writer.producers_done.set()
        # 2. Send one EOS sentinel to each live saver thread. Each sentinel
        # is consumed by one worker and ends it after earlier items.
        if self.sensor_q is not None and any(
            t is not None
            and getattr(t, "name", "") == "dsaver_sensor"
            and t.is_alive()
            for t in self.threads
        ):
            self._put_sentinel(self.sensor_q, "sensor")
        if self.frame_q is not None:
            for t in self.threads:
                if (
                    t is not None
                    and t.name.startswith("dsaver_frame_")
                    and t.is_alive()
                ):
                    self._put_sentinel(self.frame_q, f"frame ({t.name})")
        # 3. Wait for saver threads to finish flushing the queues
        for t in self.threads:
            if t is not None and t.name.startswith("dsaver_") and t.is_alive():
                t.join(timeout=60.0)  # Give 60 seconds to write remaining images and sensor data
                if t.is_alive():
                    self._alive_threads.add(t.name)
                    msg = f"[DataCollector] Saver thread {t.name} did not finish within 60 s"
                    logger.error(msg)
                    self.diag.add_error(msg)
        # 4. Count items that no saver thread wrote, so stop never loses data silently.
        self._drain_queue_as_dropped(self.frame_q, 'frames_dropped', 'Frame', self.diag)
        self._drain_queue_as_dropped(self.sensor_q, 'sensors_dropped', 'Sensor', self.diag)
    
    def _calibrate_cameras(self):
        r"""Anchor the session clock and calibrate the camera offsets."""
        TimeKeeper.reset_anchor()
        if self.cam is not None:
            self.cam.calibrate_offset(
                self.cam.calibration_frames, stop_event=self.stop_event
            )
        if self.cam2 is not None and not self.stop_event.is_set():
            if hasattr(self.cam2, "start"):
                self.cam2.start()
            self.cam2.calibrate_offset(
                self.cam2.calibration_frames, stop_event=self.stop_event
            )

    def _wait_for_gps_lock(self):
        r"""Wait for a GPS fix when ``ensure_gps_lock`` is enabled.

        Returns:
            bool: ``False`` if the stop event was set during the wait or
            after it, else ``True``.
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
            if not self.gps.has_lock(stop_event=self.stop_event):
                logger.info("Waiting for GPS lock...")
                while not self.gps.has_lock(stop_event=self.stop_event):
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
        try:
            count_amount = len(data) if is_batch else 1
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
            logger.warning(f"[DataCollector] {name} queue full")
    
    def _save_frame_procedure(self, imtype, img, ts=None):
        r"""Queue or write one frame and update its counter.

        Args:
            imtype (str): Frame folder, ``"frame_m"`` or ``"frame_t"``.
            img (numpy.ndarray): Frame image data.
            ts (int | None, optional): Frame timestamp in session epoch
                nanoseconds. Default: ``None``.

        Returns:
            bool: ``True`` if the frame was queued or written, ``False`` if
            it was dropped.
        """
        if self.background_save_mode == "none":
            return False
        
        if self.frame_q is None or self.background_save_mode == "disabled":
            # --- ABLATION STUDY LOGIC ---
            if self.writer.save_frame_synchronously(imtype, img, ts):
                self.diag.increment(f'{imtype}_count')
                return True
            return False
        else:
            try:
                self.frame_q.put_nowait((imtype, img, ts))
                self.diag.increment(f'{imtype}_count')
                return True
            except queue.Full:
                self.diag.increment('frames_queue_dropped')
                error_msg = f"[DataCollector] Queue full - {imtype} dropped at {str(TimeKeeper.get_time_ns())}"
                logger.warning(error_msg)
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
        return self.frame_q.qsize() if self.frame_q is not None else -1
    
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