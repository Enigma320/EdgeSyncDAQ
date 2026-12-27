r"""Persistence layer for sensor CSV files, camera frames, and summaries.

:class:`DataWriter` supports an asynchronous queued path for normal runs and
a synchronous path for ablation studies. Sensor rows use integer
nanoseconds (``ts_ns``) on the session clock in every CSV file.
"""
from __future__ import annotations

#data_writer.py (The Persistence Layer)
import os
import contextlib
import queue
import threading
import time
import logging
from collections import deque
try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None
import numpy as np
import json
from typing import Any, Dict, Optional, Tuple
#from .diagnostics import DiagnosticsManager
from ..utils.common import set_current_thread_affinity
from ..utils.file_lock import write_json_file
from .diagnostics import ERROR_LOG_MAXLEN
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["DataWriter"]
'''

queue.qsize() is notoriously unreliable and inefficient.
On macOS, it raises NotImplementedError.
On Linux, it works, but it acquires a mutex lock every single time you call it.
If you call qsize() in a while loop, you are constantly locking and unlocking the queue, which causes high CPU overhead and context switching.
It is much faster to simply try to pull items from the queue using

'''


_SENSOR_FILES: Dict[str, Tuple[str, str]] = {
    'imu':     ('imu.csv',     'ts_ns,ax,ay,az,gx,gy,gz,latency_s\n'),
    'mag':     ('mag.csv',     'ts_ns,mx_uT,my_uT,mz_uT,latency_s\n'),
    'bmp':     ('bmp.csv',     'ts_ns,temp,pressure,latency_s\n'),
    'gps':     ('gps.csv',     'ts_ns,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil,rx_ts_ns\n'),
    'board':   ('board.csv',   'ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,iowait,dirty_kb,writeback_kb\n'),
    'camera':  ('camera.csv',  'cam_id,ts_ns,delta,is_outlier\n'),
}

class DataWriter:
    r"""Save sensor samples, camera frames, and record summaries to disk.

    The writer supports two write paths:

    1. **Asynchronous path (queued):** A background thread pops samples or
       frames from queues and writes them to per-sensor CSV files or image /
       NumPy files. This is the default mode in normal operation.

    2. **Synchronous path (ablation study):** When the queues are disabled,
       the producer threads call :meth:`save_sensor_synchronously` or
       :meth:`save_frame_synchronously` directly. This measures the write
       cost on the calling thread.

    Sensor samples collect in memory buffers up to
    ``sensor_write_buffer_size`` before a write. The code relies on the OS
    page cache to merge small writes. Frames are written one by one or in
    batches of ``frame_writer_batch_size``.

    All CSV timestamp columns are named ``ts_ns`` and hold int64
    nanoseconds on the session clock.     ``camera.csv`` uses this same unit.

    Args:
        data_dir (str | os.PathLike): Output folder of the session.
        sensor_q (queue.Queue | None): Sensor queue, or ``None`` for the
            synchronous path.
        frame_q (queue.Queue | None): Frame queue, or ``None`` for the
            synchronous path.
        diagnostics (dict): Shared :attr:`DiagnosticsManager.data` dict.
        sensor_write_buffer_size (int): Samples per sensor CSV write.
        frame_writer_batch_size (int, optional): Frames per writer batch.
            Default: ``1``.
        compress_frames (bool, optional): Save JPEG frames when ``True``,
            NumPy arrays when ``False``. 16-bit thermal frames always use
            lossless PNG. Default: ``True``.
        compression_quality (int, optional): JPEG quality. Default: ``95``.
        diag_lock (threading.Lock | None, optional): Lock shared with the
            collector for diagnostics updates. Default: ``None``.

    Attributes:
        ext (str): File extension for normal frames, ``".jpg"`` or
            ``".npy"``.
        diag (dict): Reference to the diagnostics data dict.

    Example:
        >>> writer = DataWriter("data/run", None, None, {"errors": []}, 1000)
        >>> writer.open_sync_files()
        >>> writer.save_sensor_synchronously("imu", (10.0, 0, 0, 1, 0, 0, 0, 0.001))
        >>> writer.close_sync_files()
    """
       
    def __init__(
        self,
        data_dir: str,
        sensor_q: Optional[queue.Queue],
        frame_q: Optional[queue.Queue],
        diagnostics: Dict[str, Any],
        sensor_write_buffer_size: int,
        frame_writer_batch_size: int = 1,
        compress_frames: bool = True,
        compression_quality: int = 95,
        diag_lock: Optional[threading.Lock] = None,
        max_flush_interval: Optional[float] = None,
        frame_saver_cores: Optional[Tuple[int, ...]] = (2, 3),
        pin_threads: bool = True,
    ) -> None:
        
        self.data_dir = data_dir
        self.sensor_q = sensor_q
        self.frame_q = frame_q
        self.diag = diagnostics # Reference to DiagnosticsManager.data dict
        # Shared with DataCollector so all threads update counters under one lock.
        self._diag_lock = diag_lock if diag_lock is not None else threading.Lock()
        self.sync_write_lock = threading.Lock()
        self.sync_files = {}
        self.compression_quality = compression_quality#config.get('compression_quality', 70)
        self.compress_frames = compress_frames#config.get('compress_frames', True)
        self.sensor_write_buffer_size = sensor_write_buffer_size
        self.frame_writer_batch_size = frame_writer_batch_size
        self.max_flush_interval = max_flush_interval
        self.frame_saver_cores = frame_saver_cores
        self.pin_threads = bool(pin_threads)
        self.ext = ".jpg" if self.compress_frames else ".npy"
        # Set after all producer threads have stopped. Saver loops may exit
        # when this is set and their queue is empty, even if a sentinel was
        # lost because the queue was full.
        self.producers_done = threading.Event()

    @staticmethod
    def _to_ts_ns(ts):
        r"""Convert a session-clock time to int64 nanoseconds.

        Integer values already in the session epoch nanosecond range
        (absolute value above 1e12, about 1000 s after 1970) pass through
        unchanged. Other values are seconds and are scaled.

        Args:
            ts (float | int): Time in seconds, or integer nanoseconds on
                the session clock.

        Returns:
            int: Time in nanoseconds.
        """
        if (
            isinstance(ts, int)
            and not isinstance(ts, bool)
            and abs(ts) > 1_000_000_000_000
        ):
            return ts
        return int(round(float(ts) * 1_000_000_000))

    @classmethod
    def _gps_ts_ns(cls, data):
        r"""Choose the GPS row timestamp in nanoseconds.

        Args:
            data (dict): GPS fix dictionary.

        Returns:
            int: NMEA UTC fix time in nanoseconds when present, else the
            receive time in nanoseconds.
        """
        utc_ts = data.get('utc_timestamp')
        if utc_ts is not None:
            return cls._to_ts_ns(utc_ts)
        return cls._to_ts_ns(data['sys_timestamp'])

    def open_sync_files(self):
        r"""Open all CSV files and write their ``ts_ns`` headers.

        This method is used for the synchronous ablation path. If one file
        cannot be opened, the files opened before it are closed again.
        """
        self.sync_files = {}
        try:
            for typ, (filename, header) in _SENSOR_FILES.items():
                handle = open(os.path.join(self.data_dir, filename), 'w')
                self.sync_files[typ] = handle
                handle.write(header)
        except Exception:
            self.close_sync_files()
            raise
        
    @staticmethod
    def _csv_text(value):
        r"""Return a CSV cell with ``None`` written as an empty string."""
        return "" if value is None else value

    @classmethod
    def _board_line(cls, data):
        r"""Format one board.csv row from a board telemetry tuple.

        The supported tuple is ``(ts, temp, cpu_util)`` with optional
        extra fields ``(cpu_per_core, cpu_freq_mhz, throttled, iowait,
        dirty_kb, writeback_kb)``. Missing values become empty cells.
        ``cpu_per_core`` can be a list or tuple of percentages.
        """
        ts_ns = cls._to_ts_ns(data[0])
        values = list(data[1:]) + [None] * max(0, 8 - len(data[1:]))
        temp_val, cpu_val = values[0], values[1]
        per_core = values[2]
        if isinstance(per_core, (list, tuple)):
            per_core = ";".join(
                "" if value is None else f"{float(value):.1f}"
                for value in per_core
            )
        fields = [
            "" if value is None else str(value)
            for value in (
                temp_val,
                cpu_val,
                per_core,
                values[3],
                values[4],
                values[5],
                values[6],
                values[7],
            )
        ]
        return ",".join([str(ts_ns)] + fields)

    @classmethod
    def _format_sensor_rows(cls, typ, data):
        r"""Format one sensor payload into ``(target, csv_line)`` rows.

        This is the single source of truth for both the synchronous and the
        queued CSV writers. ``target`` is a key in ``_SENSOR_FILES``.
        """
        rows = []
        if typ == 'imu':
            ts_ns = cls._to_ts_ns(data[0])
            rows.append(('imu', f"{ts_ns},{data[1]},{data[2]},{data[3]},{data[4]},{data[5]},{data[6]},{data[7]}\n"))
        elif typ == 'imu_batch':
            for sample in data:
                ts_ns = cls._to_ts_ns(sample[0])
                rows.append(('imu', f"{ts_ns},{sample[1]},{sample[2]},{sample[3]},{sample[4]},{sample[5]},{sample[6]},{sample[7]}\n"))
        elif typ == 'mag':
            ts_ns = cls._to_ts_ns(data[0])
            rows.append(('mag', f"{ts_ns},{data[1]},{data[2]},{data[3]},{data[4]}\n"))
        elif typ == 'bmp':
            ts_ns = cls._to_ts_ns(data[0])
            rows.append(('bmp', f"{ts_ns},{data[1]},{data[2]},{data[3]}\n"))
        elif typ == 'gps':
            lat = cls._csv_text(data.get('latitude', ''))
            lon = cls._csv_text(data.get('longitude', ''))
            alt = cls._csv_text(data.get('altitude', ''))
            alt_units = cls._csv_text(data.get('altitude_units', ''))
            num_sats = cls._csv_text(data.get('num_sats', ''))
            gps_qual = cls._csv_text(data.get('gps_qual', ''))
            h_dil = cls._csv_text(data.get('horizontal_dil', ''))
            ts_ns = cls._gps_ts_ns(data)
            rx_ts_ns = cls._to_ts_ns(data['sys_timestamp'])
            rows.append(('gps', f"{ts_ns},{lat},{lon},{alt},{alt_units},{num_sats},{gps_qual},{h_dil},{rx_ts_ns}\n"))
        elif typ == 'board':
            rows.append(('board', cls._board_line(data) + "\n"))
        elif typ == 'camera':
            cam_id, cam_ts, delta, is_outlier = data
            rows.append(('camera', f"{cam_id},{int(cam_ts)},{delta},{int(is_outlier)}\n"))
        else:
            raise ValueError(f"Unknown sensor type: {typ}")
        return rows

    def save_sensor_synchronously(self, typ, data):
        r"""Write one sensor sample directly to CSV without a queue.

        This method is used for ablation studies. Timestamps in seconds are
        converted to int64 nanoseconds. IMU, magnetometer, and barometer
        rows also store their per-sample latency in the trailing ``latency_s``
        column. On error, the method
        logs the exception, records it in the diagnostics error deque, and
        counts the sample in ``sensors_dropped``.

        Args:
            typ (str): Sensor type: ``"imu"``, ``"imu_batch"``, ``"mag"``,
                ``"bmp"``, ``"gps"``, ``"board"``, ``"camera"``, or
                ``"latency"``. ``"imu_batch"`` data is a list of IMU sample
                tuples.
            data: Sensor payload. The shape depends on ``typ``.

        Returns:
            bool: ``True`` if the row was written, ``False`` on error.
        """
        try:
            with self.sync_write_lock:
                for target, line in self._format_sensor_rows(typ, data):
                    self.sync_files[target].write(line)
            return True
        except Exception as e:
            error_msg = f"[DataWriter] Synchronous sensor save error: {str(e)}"
            logger.warning(error_msg)
            self._record_error(error_msg)
            dropped = 1
            if typ == 'imu_batch' and isinstance(data, (list, tuple)):
                dropped = len(data)
            self._inc_diag('sensors_dropped', dropped)
            return False

    def save_frame_synchronously(self, typ, data, ts):
        r"""Save one frame directly to disk without a queue.

        This method is used for benchmarking and ablation studies.

        Args:
            typ (str): Frame folder, ``"frame_m"`` or ``"frame_t"``.
            data (numpy.ndarray): Frame image data.
            ts (int): Frame timestamp in nanoseconds, used in the filename.
        """
        try:
            self._save_frame(typ, data, ts)
            return True
        except Exception as save_err:
            self._log_error(f"[DataWriter] Failed to save frame {ts}: {save_err}",
                            drop_key='frames_dropped')
            return False
                

    def sensor_saver_loop(self, stop_event):
        r"""Consume sensor queue items and batch-write CSV rows.

        The loop blocks on the sensor queue and flushes the in-memory
        buffers when the buffer size is reached, when ``max_flush_interval``
        elapses, or when the EOS sentinel (``None``) arrives and the queue is
        drained. Writes rely on the OS page cache without per-batch
        ``flush()``.

        The loop also exits when ``producers_done`` is set and the queue is
        empty. This covers a sentinel that could not be enqueued on a full
        queue.

        Args:
            stop_event (threading.Event): Kept for compatibility. It only
                shortens the queue wait; the loop exits only after the queue
                is drained.
        """
        if self.sensor_q is None:
            return

        sensor_buffers = {
            'imu': [],
            'mag': [],
            'bmp': [],
            'gps': [],
            'board': [],
            'camera': [],
        }

        try:
            with contextlib.ExitStack() as stack:
                _files = {}
                for _typ, (_filename, _header) in _SENSOR_FILES.items():
                    _handle = stack.enter_context(
                        open(
                            os.path.join(self.data_dir, _filename),
                            'w', encoding='utf-8',
                        )
                    )
                    _handle.write(_header)
                    _files[_typ] = _handle
                f_imu = _files['imu']
                f_mag = _files['mag']
                f_bmp = _files['bmp']
                f_gps = _files['gps']
                f_board = _files['board']
                f_camera = _files['camera']

                f_imu.flush(); f_mag.flush(); f_bmp.flush(); f_gps.flush(); f_board.flush(); f_camera.flush()

                buffered_count = 0
                last_flush = time.monotonic()
                eos_received = False
                time_flush_enabled = (
                    self.max_flush_interval is not None
                    and self.max_flush_interval > 0
                )

                def _handle_item(item):
                    nonlocal buffered_count, eos_received
                    if item is None:
                        # The EOS sentinel ends the loop only after all items
                        # queued before it are written.
                        eos_received = True
                        return
                    try:
                        typ, data = item

                        for target, line in self._format_sensor_rows(typ, data):
                            sensor_buffers.setdefault(target, []).append(line)
                        if typ == 'imu_batch':
                            buffered_count += len(data)
                        else:
                            buffered_count += 1
                    except Exception as e:
                        error_msg = f"[DataWriter] Sensor sample error: {str(e)}"
                        logger.warning(error_msg)
                        self._record_error(error_msg)
                        dropped = 1
                        try:
                            if typ == 'imu_batch' and isinstance(
                                data, (list, tuple)
                            ):
                                dropped = len(data)
                        except Exception:
                            dropped = 1
                        self._inc_diag('sensors_dropped', dropped)

                while True:
                    producers_finished = self.producers_done.is_set()
                    queue_empty = self.sensor_q.empty()
                    drained = (
                        (eos_received or producers_finished) and queue_empty
                    )
                    if drained and buffered_count == 0:
                        break

                    if buffered_count > 0 and time_flush_enabled:
                        remaining = max(
                            0.005,
                            self.max_flush_interval
                            - (time.monotonic() - last_flush),
                        )
                    else:
                        remaining = 0.05
                    if stop_event.is_set():
                        remaining = min(remaining, 0.05)

                    try:
                        item = self.sensor_q.get(timeout=remaining)
                    except queue.Empty:
                        item = None
                    else:
                        _handle_item(item)
                        # Greedily pull available items up to the buffer size.
                        while buffered_count < self.sensor_write_buffer_size:
                            try:
                                extra = self.sensor_q.get_nowait()
                            except queue.Empty:
                                break
                            _handle_item(extra)

                    now = time.monotonic()
                    flush_due = (
                        buffered_count >= self.sensor_write_buffer_size
                        or (
                            time_flush_enabled
                            and buffered_count > 0
                            and (now - last_flush) >= self.max_flush_interval
                        )
                        or drained
                    )
                    if not flush_due:
                        continue

                    # Zero-flush batching: rely on the Linux page cache to
                    # merge small CSV updates into sequential block writes.
                    for sensor_type, buffer in sensor_buffers.items():
                        if buffer:
                            try:
                                if sensor_type == 'imu':
                                    f_imu.write(''.join(buffer))
                                    #f_imu.flush()
                                elif sensor_type == 'mag':
                                    f_mag.write(''.join(buffer))
                                    #f_mag.flush()
                                elif sensor_type == 'bmp':
                                    f_bmp.write(''.join(buffer))
                                    #f_bmp.flush()
                                elif sensor_type == 'gps':
                                    f_gps.write(''.join(buffer))
                                    #f_gps.flush()
                                elif sensor_type == 'board':
                                    f_board.write(''.join(buffer))
                                    #f_board.flush()
                                elif sensor_type == 'camera':
                                    f_camera.write(''.join(buffer))
                            except Exception as e:
                                error_msg = f"[DataWriter] {sensor_type} save error: {str(e)}"
                                logger.warning(error_msg)
                                self._record_error(error_msg)
                                self._inc_diag('sensors_dropped', len(buffer))
                    last_flush = time.monotonic()

                    # Clear sensor buffers after write
                    for buffer in sensor_buffers.values():
                        buffer.clear()
                    buffered_count = 0

        except Exception as e:
            error_msg = f"[DataWriter] Sensor saver loop error: {str(e)}"
            logger.warning(error_msg)
            self._record_error(error_msg)
            pass

    def frame_saver_loop(self, stop_event):
        r"""Consume frame queue items and save each frame to disk.

        Each worker waits on the frame queue, then greedily pulls one batch
        of already queued frames without sleeping or checking the queue
        size. The loop exits on the EOS sentinel (``None``), or when
        ``producers_done`` is set and the queue is empty. The second case
        covers a sentinel that could not be enqueued on a full queue.

        Args:
            stop_event (threading.Event): Kept for compatibility. It only
                shortens the queue wait.
        """
        if self.frame_q is None:
            return

        if getattr(self, "pin_threads", True) and self.frame_saver_cores:
            set_current_thread_affinity(self.frame_saver_cores)

        try:
            while True:
                timeout = 0.05 if stop_event.is_set() else 0.1
                try:
                    first = self.frame_q.get(timeout=timeout)
                except queue.Empty:
                    if (
                        self.producers_done.is_set()
                        and self.frame_q.empty()
                    ):
                        break
                    continue
                if first is None:
                    # EOS sentinel: the producer threads have stopped.
                    break

                batch = [first]
                eos = False
                for _ in range(max(0, self.frame_writer_batch_size - 1)):
                    try:
                        extra = self.frame_q.get_nowait()
                    except queue.Empty:
                        break
                    if extra is None:
                        eos = True
                        break
                    batch.append(extra)

                for typ, data, ts in batch:
                    try:
                        self._save_frame(typ, data, ts)
                    except Exception as save_err:
                        self._log_error(
                            f"[DataWriter] Failed to save frame {ts}: {save_err}",
                            drop_key='frames_dropped',
                        )
                if eos:
                    break
        except Exception as e:
            self._log_error(f"[DataWriter] Frame saver loop error: {e}")

    def _save_frame(self, typ, data, ts):
        r"""Save one frame in the selected format.

        16-bit unsigned frames are always saved as lossless 16-bit PNG.
        Other frames are encoded as JPEG by OpenCV (``cv2.imencode``), which
        accepts the OpenCV BGR layout directly without a channel swap.
        When ``compress_frames`` is ``False``, the raw array is saved with
        ``numpy.save``.

        Args:
            typ (str): Frame folder, ``"frame_m"`` or ``"frame_t"``.
            data (numpy.ndarray): Frame image data.
            ts (int): Frame timestamp in nanoseconds, used in the filename.

        Raises:
            OSError: If the image cannot be written.
        """
        if cv2 is None:
            raise ImportError("cv2 is required for frame encoding")
        arr = np.asarray(data)
        if not self.compress_frames:
            fname = os.path.join(self.data_dir, typ, f"{ts}{self.ext}")
            np.save(fname, arr)
        elif arr.dtype == np.uint16:
            # 16-bit thermal data: JPEG cannot store it. Encode with OpenCV
            # for faster lossless PNG output on ARM.
            fname = os.path.join(self.data_dir, typ, f"{ts}.png")
            ok, buf = cv2.imencode(
                ".png", arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
            )
            if not ok:
                raise OSError(f"PNG encoding failed for {fname}")
            with open(fname, "wb") as f:
                f.write(memoryview(buf))
        else:
            fname = os.path.join(self.data_dir, typ, f"{ts}{self.ext}")
            # OpenCV frames are BGR; cv2.imencode expects that layout, so no
            # channel copy is needed. It copies only if a view is not
            # contiguous. Drop an alpha channel if one is present.
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[..., :3]
            arr = np.ascontiguousarray(arr)
            quality = int(min(100, max(0, self.compression_quality)))
            ok, buf = cv2.imencode(
                ".jpg",
                arr,
                [int(cv2.IMWRITE_JPEG_QUALITY), quality],
            )
            if not ok:
                raise OSError(f"JPEG encoding failed for {fname}")
            with open(fname, "wb") as f:
                f.write(memoryview(buf))
        self._inc_diag("write_count") # for write FPS
    
    def _record_error(self, msg: str) -> None:
        r"""Append an error message to the bounded diagnostics error deque.

        Args:
            msg (str): Error message to store.
        """
        with self._diag_lock:
            errors = self.diag.get('errors')
            if not isinstance(errors, deque):
                errors = deque(errors or (), maxlen=ERROR_LOG_MAXLEN)
                self.diag['errors'] = errors
            errors.append(msg)

    def _log_error(self, msg: str, drop_key: Optional[str] = None) -> None:
        r"""Log an error, store it in diagnostics, and count an optional drop.

        Args:
            msg (str): Error message.
            drop_key (str | None, optional): Diagnostics counter to
                increase, for example ``"frames_dropped"``.
                Default: ``None``.
        """
        logger.warning(msg)
        self._record_error(msg)
        if drop_key:
            self._inc_diag(drop_key)

    def _inc_diag(self, key: str, amount: int = 1) -> None:
        r"""Increment a diagnostics counter from several saver threads.

        Args:
            key (str): Diagnostics counter name.
            amount (int, optional): Value to add. Default: ``1``.
        """
        with self._diag_lock:
            self.diag[key] = self.diag.get(key, 0) + amount
    
    def close_sync_files(self):
        r"""Flush and close every file opened for synchronous writing.

        Uses ``sync_write_lock`` so a live synchronous writer thread cannot
        write to a handle while it is closed.
        """
        with self.sync_write_lock:
            for f in list(self.sync_files.values()):
                try:
                    f.flush()
                    f.close()
                except Exception:
                    logger.debug(
                        "[DataWriter] sync file close failed", exc_info=True
                    )
            self.sync_files = {}

    def close(self):
        r"""Close the writer and its synchronous files.

        Returns:
            bool: Always ``True``.
        """
        self.close_sync_files()
        return True
