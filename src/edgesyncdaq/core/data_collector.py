r"""Multi-threaded acquisition pipeline for cameras and sensors.

The :class:`DataCollector` owns the hardware handlers, producer threads,
save queues, diagnostics, and persistence layer. All timestamps use the
:class:`~edgesyncdaq.utils.common.TimeKeeper` session clock.
"""
from __future__ import annotations

import sys
import queue
import os
import threading
from pypylon import pylon
import time
import logging
#from collections import deque
import datetime
import cv2
from .hardware import SensorHandler, CameraHandler, LwirCameraHandler, GPSHandler, BoardHandler
from .hardware.sensor_handler import DEFAULT_FIFO_MAX_SAMPLES
from ..utils.sensory import *
from ..utils.common import TimeKeeper
from .diagnostics import DiagnosticsManager
from .data_writer import DataWriter
from .post_processor import PostProcessor
logger = logging.getLogger(__name__)

DATA_DIR = "data"

###
"""
NOTE:
"""
__all__ = ["DataCollector"]
# QUEUE_TIMEOUT: float = 0.1
# FRAME_PUT_TIMEOUT: float = 1.0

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
        target_gps_rate (int, optional): Reserved GPS rate setting.
            Default: ``1``.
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
        enable_auto_exposure (bool, optional): Enable ROI auto exposure.
            Default: ``False``.
        lwir_backend (str, optional): ``"opencv"`` or ``"v4l2"``.
            Default: ``"opencv"``.
        use_imu_FIFO (bool, optional): Use the IMU hardware FIFO.
            Default: ``True``.
        fifo_max_samples (int, optional): Maximum FIFO burst size.
            Default: ``40``.
        enable_sensor_queue (bool, optional): Use the sensor save queue.
            When ``False``, write synchronously.
            Default: ``True``.
        enable_frame_queue (bool, optional): Use the frame save queue.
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
        starting_delay (float, optional): Delay before capture starts in
            seconds. Default: ``0``.
        exposure_interval (int, optional): Basler frames per exposure
            update. Default: ``10``.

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
            starting_delay = 0, #delay before start in seconds
            #use_cam_delta_outlier_rejection=True,
            exposure_interval = 10
            ):
        # Anchor one session clock before any handler measures a clock offset.
        # All data timestamps then use this anchored clock, so NTP steps
        # cannot move timestamps during the recording.
        TimeKeeper.reset_anchor()
        self.exposure_interval = exposure_interval
        # 2. Add a lock for thread-safe UI access
        self.duration = duration
        self.cam1_exposure = cam1_exposure
        self.cam1_gain = cam1_gain
        self.enable_auto_exposure = bool(enable_auto_exposure)
        
        ### for live demo #TODO
        # self.latest_readings = {
        #     'imu': {'accel': {'x': 0, 'y': 0, 'z': 0}, 'gyro': {'x': 0, 'y': 0, 'z': 0}},
        #     'gps': None,
        #     'mag': None,
        #     'bmp': None
        # }
                
        self.data_dir = os.path.join(DATA_DIR,datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))

        self.cam1_fps_limit = cam1_fps_limit
        self.cam2_fps_limit = cam2_fps_limit
        
        #  Save ablation flags for moving average
        self.use_cam1_moving_average = use_cam1_moving_average
        self.use_cam2_moving_average = use_cam2_moving_average
        
        
        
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
        self.sensor_write_buffer_size = sensor_write_buffer_size
        self.compression_quality = compression_quality
        self.num_frame_saver_threads=num_frame_saver_threads
        self.compress_frames = compress_frames
        self.cam2 = None
        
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
            max_exposure_change=2.0
        ) if enable_basler_cam else None
        
        self.lwir_backend = str(lwir_backend).lower()
        if enable_thermal_cam and self.lwir_backend == "v4l2":
            # Import lazily: linuxpy is optional.
            from .hardware.lwir_handler_v4l2 import LwirCameraHandler as LwirV4L2Handler
            self.cam2 = LwirV4L2Handler(
                max_fps_limit=cam2_fps_limit,
                offset_avg_size=cam2_offset_avg_size,
                calibration_frames=cam2_calibration_frames,
                use_outlier_rejection=use_cam2_outlier_rejection
            )
        elif enable_thermal_cam:
            self.cam2 = LwirCameraHandler(
                max_fps_limit=cam2_fps_limit,
                offset_avg_size=cam2_offset_avg_size,
                calibration_frames=cam2_calibration_frames,
                use_outlier_rejection=use_cam2_outlier_rejection
            )
        else:
            self.cam2 = None
        
        self.sens = SensorHandler(
            imu_rate=target_imu_rate,
            use_fifo=use_imu_FIFO,
            fifo_max_samples=fifo_max_samples
        ) if (enable_imu or enable_mag or enable_bmp) else None
        
        self.gps = GPSHandler() if enable_gps else None
        self.board = BoardHandler() if (enable_board_temperature or enable_cpu_monitor) else None
                
        self.use_sensor_queue = bool(enable_sensor_queue)
        self.use_frame_queue = bool(enable_frame_queue)
        self.background_save_mode = str(background_save_mode).lower()
        if self.background_save_mode not in {"enabled", "disabled", "none"}:
            self.background_save_mode = "enabled"
        #image_shape = (1200, 1920)
        # Threading
        self.sensor_q = queue.Queue(maxsize=sensor_queue_maxsize) if self.use_sensor_queue else None
        self.frame_q = queue.Queue(maxsize=frame_queue_maxsize) if self.use_frame_queue else None
        self.stop_event = threading.Event()
        self.threads = []
        self.is_running = False
        self.start_time = None
        self.completion_time = None
        
        os.makedirs(self.data_dir, exist_ok=True)
        
        if self.cam: os.makedirs(os.path.join(self.data_dir, "frame_m"), exist_ok=True)
        if self.cam2: os.makedirs(os.path.join(self.data_dir, "frame_t"), exist_ok=True)

        #  Initialize Diagnostics and DataWriter
        self.diag = DiagnosticsManager()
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
            diag_lock=self.diag.lock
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
                
            self.stop_event.clear()  # clear stop events from before
            if not self._wait_for_gps_lock():
                logger.info("Start cancelled while waiting for GPS lock")
                return False
            self.reset_diagnostics()
            
            ###TODO
            if self.board and self.enable_board_temperature:
                self.diag.set_start_board_temperature(
                    self.board.read_board_temperature()
                )
                
            self.start_time = None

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

            # Mark as running only after the delay, so an early stop is a no-op.
            self.is_running = True
            self.start_time = TimeKeeper.get_time()
            self.completion_time = None
            self.diag.data['start_timestamp'] = self.start_time
            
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
            self.is_running = False
            return False

    def stop_async(self):
        r"""Stop data collection and write the record summary.

        The method sets the stop event, waits for the threads, closes the
        hardware, and writes ``record_summary.json``.
        """
        # Set the event first so a stop during starting_delay cancels startup.
        self.stop_event.set()
        if not self.is_running:
            logger.info("Data collector is not running")
            return

        logger.info("Stopping data collection")
        self._join_threads()
        self.completion_time = TimeKeeper.get_time()
        self.close_hardware()

        elapsed_time = (
            self.completion_time - self.start_time
            if self.start_time is not None else 0.0
        )
        self.diag.data['lwir_timestamp'] = self._lwir_timestamp_metadata()
        summary = self.diag.build_record_summary(
            end_timestamp=self.completion_time,
            elapsed_time=elapsed_time
        )
        self.post_processor.write_record_summary(summary)
        self.is_running = False
    
    def cleanup(self):
        r"""Release resources after a stop. This implementation is empty."""
        pass
            
    def signal_handler(self, sig, frame):
            r"""Handle a stop signal by stopping the collector.

            Args:
                sig (int): Signal number.
                frame: Interpreter frame at the signal.
            """
            logger.info("\n⚠️ Interrupt received. Cleaning up...")
            self.stop_async()
            self.cleanup()              # for bahar shared memory
    
    
    def close_hardware(self):
        r"""Close every open camera, sensor, GPS, and board handler.

        Errors from one handler are logged and do not stop the other close
        operations.
        """
        # Close hardware resources immediately
        
        
        # Close synchronous files if they were opened for ablation
        self.writer.close_sync_files()
        
        try:
            if hasattr(self, 'cam') and self.cam:
                try:
                    # Stop camera grabbing if active
                    if hasattr(self.cam, 'camera') and self.cam.camera:
                        try:
                            self.cam.camera.StopGrabbing()
                            logger.info("basler camera grabbing stopped")
                        except:
                            pass
                    self.cam.close()
                    logger.info('basler camera closed')
                except Exception as e:
                    logger.warning(f"Error closing basler camera: {e}")
        except Exception as e:
            logger.warning(f"Error accessing camera: {e}")
        
        try:
            if hasattr(self, 'cam2') and self.cam2:
                try:
                    if hasattr(self.cam2, 'close'):
                        self.cam2.close()
                        logger.info('lwir camera closed')
                    elif hasattr(self.cam2, 'camera') and self.cam2.camera:
                        try:
                            self.cam2.camera.release()
                            logger.info('lwir camera closed')
                        except:
                            pass
                except Exception as e:
                    logger.warning(f"Error closing lwir camera: {e}")
        except Exception as e:
            logger.warning(f"Error accessing camera: {e}")
            
        try:
            if hasattr(self, 'sens') and self.sens:
                self.sens.close()
        except Exception as e:
            logger.warning(f"Error closing sensors: {e}")
            
        try:
            if hasattr(self, 'gps') and self.gps:
                self.gps.close()
        except Exception as e:
            logger.warning(f"Error closing GPS: {e}")
        
        try:
            if hasattr(self, 'board') and self.board:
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
        #logger.info("camera loop running")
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

            if ret:
                img = grab
                cam_ns = cam.last_timestamp_ns
                sys_ns = TimeKeeper.get_time_ns()
                delta = sys_ns - cam_ns
                ts_is_outlier = False
                arrival_only = bool(getattr(cam, "arrival_time_stamping", False))

                if timestamps_pre_synced:
                    # cam_ns is the V4L2 capture time in epoch ns. Use it as
                    # is. delta is delivery latency (kernel capture to
                    # userspace), not a clock offset.
                    ts_ns = cam_ns
                    if self.use_cam2_moving_average:
                        is_accepted = self.cam2.offset_avg.update(delta)
                        if not is_accepted:
                            ts_is_outlier = True
                            self.diag.increment('delta_t_outliers_count')
                    self._save_sensor_procedure(
                        'latency', (ts_ns, 'lwir', delta), count=False
                    )
                elif arrival_only:
                    # OpenCV monotonic domain: the timestamp is the userspace
                    # arrival time, not a hardware camera clock. Do not report
                    # the read overhead as a clock offset.
                    ts_ns = sys_ns
                    ts_is_outlier = True
                else:
                    #  Ablation study - conditionally update the moving average
                    if self.use_cam2_moving_average:
                        is_accepted = self.cam2.offset_avg.update(delta)
                        if not is_accepted:
                            ts_is_outlier = True
                            self.diag.increment('delta_t_outliers_count')

                    # Use integer nanoseconds for both camera record and frame filename
                    ts_ns = cam_ns + self.cam2.offset_avg.mean_ns()

                #,camId,ts,delta
                payload_data = (1, ts_ns, delta, ts_is_outlier)
                self._save_sensor_procedure('camera',
                        payload_data,                       
                        False,
                    )
                self._save_frame_procedure('frame_t', img, ts_ns)
            else:
                if self.stop_event.is_set():
                    break
                logger.error("[lwir_loop] : error reading frame (LWIR camera)")
                time.sleep(0.001)

        try:
            if hasattr(cam, 'close'):
                cam.close()
            else:
                cam.release()
        except Exception as e:
            error_msg = f"[DataCollector] Error stopping camera2: {str(e)}"
            logger.warning(error_msg)
            self.diag.add_error(error_msg)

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
                "jitter.csv."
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
        # set_exposure_and_gain(cam, self.cam1_exposure, self.cam1_gain)
        try:
            # OneByOne returns every frame in order. LatestImageOnly lets the
            # driver drop frames without any count.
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
                    img = grab.Array.copy()
                    if self.enable_auto_exposure:
                        self.cam.control_exposure(frame=img)
                    cam_ns = grab.TimeStamp
                    sys_ns = TimeKeeper.get_time_ns()
                    delta = sys_ns - cam_ns
                   
                    #  Ablation study - conditionally update the moving average               
                    if self.use_cam1_moving_average:
                        ts_is_outlier = False
                        is_accepted = self.cam.offset_avg.update(delta)
                        if not is_accepted:
                            ts_is_outlier = True
                            self.diag.increment('delta_m_outliers_count')
                                       
                    # ts = self.cam.get_synced_ts(cam_ns)
                    # self._save_frame_procedure('frame_m', img, ts)                    
                    ts_ns = cam_ns + self.cam.offset_avg.mean_ns()

                    self._save_frame_procedure('frame_m', img, ts_ns)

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
            samples = self.sens.read_fifo(max_samples=self.sens.fifo_max_samples if hasattr(self.sens, 'fifo_max_samples') else None)
            if samples:
                for s in samples:
                    # s: (ts, ax, ay, az, gx, gy, gz, latency?)
                    self._save_sensor_procedure('imu', s)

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
            # for conversion time (~10 ms) itself.
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
            

    def board_loop(self):
        r"""Sample SoC temperature and CPU use once per second and queue them."""
        logger.info("board monitor loop running")
        sleep_t = 1.0 / self.target_board_rate
        
        while not self.stop_event.is_set():
            ts = TimeKeeper.get_time()
            temp_c = None
            cpu_p = None
            
            if self.enable_board_temperature:
                board_temp = self.board.read_board_temperature()
                if board_temp and board_temp[1] is not None:
                    temp_c = board_temp[1]
                    self.diag.record_board_temperature(ts, temp_c)

            if self.enable_cpu_monitor:
                cpu_data = self.board.read_cpu_usage()
                if cpu_data and cpu_data[1] is not None:
                    cpu_p = cpu_data[1]
                    self.diag.data['cpu_history'].append({'timestamp': ts, 'cpu': cpu_p})

            payload_data = (ts, temp_c, cpu_p)
            self._save_sensor_procedure('board', payload_data)
            
            time.sleep(sleep_t)
            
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
            # for conversion time (~50 ms) itself.
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
    
    def gps_loop(self):
        r"""Read GPS fixes and queue them until the stop event is set.

        Each valid NMEA fix is sent to the GPS saver. The loop sleeps
        briefly when no fix is available.
        """
        logger.info("GPS loop running")
        while not self.stop_event.is_set():
            gps_data = self.gps.read_gps_data()
            logger.debug(gps_data)
            if gps_data:
                # Use the system timestamp when the sentence was received for queuing
                #ts = gps_data['sys_timestamp']
                self._save_sensor_procedure('gps', gps_data)
                    
            else:
                # read_gps_data() already waited for serial data; brief backoff.
                time.sleep(0.01)

    def start(self):
        r"""Start collection and block for the configured duration.

        When ``duration`` is zero or less, run until ``KeyboardInterrupt``.
        """
        self.stop_event.clear()
        if not self._wait_for_gps_lock():
            logger.info("Start cancelled while waiting for GPS lock")
            return
        self.reset_diagnostics()
        ###TODO
        if self.board and self.enable_board_temperature:
            self.diag.set_start_board_temperature(
                self.board.read_board_temperature()
            )
        self.is_running = True

        self.start_time = TimeKeeper.get_time()
        self.completion_time = None
        self.diag.data['start_timestamp'] = self.start_time
        
        #  Open files directly if bypassing queue for ablation
        if self.sensor_q is None:
            self.writer.open_sync_files()
        self._spawn_threads()
        # run for duration
        try:
            if self.duration > 0:
                time.sleep(self.duration)
                self.stop()
            else:
                # run until Ctrl-C
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            self.stop()
        
    def stop(self):
        r"""Stop the blocking collection and write the record summary."""
        self.stop_event.set()
        self.completion_time = TimeKeeper.get_time()
        self._join_threads()
        self.close_hardware()        

        self.diag.data['lwir_timestamp'] = self._lwir_timestamp_metadata()
        summary = self.diag.build_record_summary(
            end_timestamp=self.completion_time,
            elapsed_time=self.completion_time - self.start_time
        )
        self.post_processor.write_record_summary(summary)
        self.is_running = False
        
    def _spawn_threads(self):
        r"""Create and start all producer and saver threads.

        Disabled sensors do not get a thread. Frame saver threads start
        only when a camera is enabled and background saving is active.
        """
        self.threads = [
            threading.Thread(
                target=self.basler_loop,
                name="basler_loop",
                daemon=True
            ) if self.enable_basler_cam else None,

            threading.Thread(
                target=self.lwir_loop,
                name="lwir_loop",
                daemon=True
            ) if self.enable_thermal_cam else None,

            threading.Thread(
                target=self.imu_fifo_loop,
                name="imu_fifo",
                daemon=True
            ) if self.enable_imu else None,

            threading.Thread(
                target=self.mag_loop,
                name="mag_loop",
                daemon=True
            ) if self.enable_mag else None,

            threading.Thread(
                target=self.bmp_loop,
                name="bmp_loop",
                daemon=True
            ) if self.enable_bmp else None,

            threading.Thread(
                target=self.gps_loop,
                name="gps_loop",
                daemon=True
            ) if self.enable_gps else None,

            threading.Thread(
                target=self.board_loop,
                name="board_monitor_loop",
                daemon=True
            ) if self.board else None,

            threading.Thread(
                target=self.writer.sensor_saver_loop,
                args=(self.stop_event,),
                name="dsaver_sensor",
                daemon=True
            ) if self.sensor_q else None,
        ]

        if (
            self.enable_basler_cam or self.enable_thermal_cam) and self.background_save_mode != "disabled":
            self.threads += [
                threading.Thread(
                    target=self.writer.frame_saver_loop,
                    args=(self.stop_event,),
                    name=f"dsaver_frame_{i}",
                    daemon=True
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
                q.get_nowait()
                missing += 1
            except queue.Empty:
                break
        if missing:
            diag.increment(drop_key, missing)
            msg = (
                f"[DataCollector] {kind} saver did not write "
                f"{missing} queued items"
            )
            logger.error(msg)
            diag.add_error(msg)
        return missing

    def _join_threads(self):
        r"""Wait for producer threads and saver threads, then drain queues.

        Remaining queued frames and sensor samples are counted as dropped.
        """       
        # 1. Wait for all producer/reader threads (short timeout)
        for t in self.threads:
            if t is not None and not t.name.startswith("dsaver_") and t.is_alive():
                t.join(timeout=2.0)
                if t.is_alive():
                    msg = f"[DataCollector] Thread {t.name} did not stop within 2.0 s"
                    logger.warning(msg)
                    self.diag.add_error(msg)
        # 2. Wait for saver threads to finish flushing the queues
        for t in self.threads:
            if t is not None and t.name.startswith("dsaver_") and t.is_alive():
                t.join(timeout=60.0)  # Give 60 seconds to write remaining images and sensor data
                if t.is_alive():
                    msg = f"[DataCollector] Saver thread {t.name} did not finish within 60 s"
                    logger.error(msg)
                    self.diag.add_error(msg)
        # 3. Count items that no saver thread wrote, so stop never loses data silently.
        self._drain_queue_as_dropped(self.frame_q, 'frames_dropped', 'Frame', self.diag)
        self._drain_queue_as_dropped(self.sensor_q, 'sensors_dropped', 'Sensor', self.diag)
    
    def _wait_for_gps_lock(self):
        r"""Wait for a GPS fix when ``ensure_gps_lock`` is enabled.

        Returns:
            bool: ``False`` if the stop event was set during the wait or
            after it, else ``True``.
        """
        if self.gps and self.ensure_gps_lock:
            if self.stop_event.is_set():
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
        r"""Queue or write one sensor sample and update its counter.

        The queue path never blocks a reader thread. A full queue drops the
        sample and increases ``sensors_dropped``.

        Args:
            name (str): Sensor type, for example ``"imu"`` or ``"gps"``.
            data: Sensor payload for :class:`DataWriter`.
            count (bool, optional): Increase the ``<name>_count`` counter.
                Default: ``True``.
        """
        try:
            if self.sensor_q is not None:
                # Never block the reader thread here. A 100 ms block at 1,000 Hz
                # overflows the 42-sample FIFO. A full queue drops the sample.
                self.sensor_q.put_nowait((name, data))
            else:
                self.writer.save_sensor_synchronously(name, data)
            
            if count:
                self.diag.increment(f'{name}_count')
        except queue.Full:
            self.diag.increment('sensors_dropped')
            logger.warning(f"[DataCollector] {name} queue full")
    
    def _save_frame_procedure(self, imtype, img, ts=None):
        r"""Queue or write one frame and update its counter.

        Args:
            imtype (str): Frame folder, ``"frame_m"`` or ``"frame_t"``.
            img (numpy.ndarray): Frame image data.
            ts (int | None, optional): Frame timestamp in session epoch
                nanoseconds. Default: ``None``.
        """
        
        if self.frame_q is None or self.background_save_mode == "disabled":
            # --- ABLATION STUDY LOGIC ---
            self.writer.save_frame_synchronously(imtype, img, ts)
            self.diag.increment(f'{imtype}_count')
        else:
            try:
                self.frame_q.put((imtype, img, ts), timeout=0.5)
                self.diag.increment(f'{imtype}_count')
            except queue.Full:
                self.diag.increment('frames_dropped')
                error_msg = f"[DataCollector] Queue full - {imtype} dropped at {str(TimeKeeper.get_time_ns())}"
                logger.warning(error_msg)
                #self.diag.add_error(error_msg)
    
    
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