r"""Persistence layer for sensor CSV files, camera frames, and summaries.

:class:`DataWriter` supports an asynchronous queued path for normal runs and
a synchronous path for ablation studies. Sensor rows use integer
nanoseconds (``ts_ns``) on the session clock in every CSV file.
"""
from __future__ import annotations

import contextlib
import logging
import os
import queue
import threading
import time
from collections import deque

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency
    cv2 = None
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..utils.common import set_current_thread_affinity
from ..utils.structured_log import log_event
from .diagnostics import ERROR_LOG_MAXLEN
from .frame_storage import (
    BlobFrameStore,
    DirectoryFrameStore,
    FrameEncoder,
    FrameStore,
    McapFrameStore,
    ShmFramePipeline,
    TarFrameStore,
    open_frame_store,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DataWriter", "FrameStore", "FrameEncoder", "ShmFramePipeline",
    "DirectoryFrameStore", "BlobFrameStore", "TarFrameStore",
    "McapFrameStore", "open_frame_store",
]
_SENSOR_FILES: Dict[str, Tuple[str, str]] = {
    'imu':     ('imu.csv',     'ts_ns,ax,ay,az,gx,gy,gz,latency_s\n'),
    'mag':     ('mag.csv',     'ts_ns,mx_uT,my_uT,mz_uT,latency_s\n'),
    'bmp':     ('bmp.csv',     'ts_ns,temp,pressure,latency_s\n'),
    'gps':     ('gps.csv',     'ts_ns,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil,rx_ts_ns,utc_ns,t_acc_ns,h_acc_mm,v_acc_mm,pdop,vel_n_mps,vel_e_mps,vel_d_mps\n'),
    'board':   ('board.csv',   'ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,iowait,dirty_kb,writeback_kb\n'),
    'camera':  ('camera.csv',  'cam_id,ts_ns,delta,is_outlier,delivery_ns\n'),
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
    nanoseconds on the session clock. ``camera.csv`` uses this same unit.

    Args:
        max_flush_interval (float | None, optional): Max CSV flush interval in
            seconds. Default: ``None``.
        frame_saver_cores (tuple[int, ...] | None, optional): Legacy CPU cores
            for saver threads when ``handler_scheduler`` is not set.
            Default: ``(2, 3)``.
        pin_threads (bool, optional): Apply legacy thread CPU affinity when
            ``handler_scheduler`` is not set. Default: ``True``.
        handler_scheduler (callable | None, optional): Callback
            ``(handler_name, thread_name)`` supplied by the collector to apply
            the unified 12-handler CPU scheduling config. Default: ``None``.
        frame_storage (str, optional): ``directory``, ``blob``, ``tar``, or
            ``mcap``. Default: ``"directory"``.
        storage_buffer_bytes (int, optional): Stream buffer size in bytes.
            Default: ``4 MiB``.
        fsync_mode (str, optional): ``none``, ``end``, or ``periodic``.
            Default: ``"end"``.
        frame_worker_backend (str, optional): ``sync``, ``thread``, or
            ``shm_process``. Default: ``"thread"``.
        jpeg_encoder (str, optional): ``opencv``, ``turbojpeg``, or ``raw_npy``.
            Default: ``"opencv"``.
        shm_ring_slots (int, optional): Shared-memory ring slots. Default: ``32``.
        num_frame_saver_threads (int, optional): Frame saver thread count.
            Default: ``2``.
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
        frame_storage: str = "directory",
        storage_buffer_bytes: int = 4 * 1024 * 1024,
        fsync_mode: str = "end",
        frame_worker_backend: str = "thread",
        jpeg_encoder: str = "opencv",
        shm_ring_slots: int = 32,
        handler_scheduler: Optional[Any] = None,
        num_frame_saver_threads: int = 2,
    ) -> None:
        r"""Initialize the persistence writer (see class docstring for settings)."""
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
        self.handler_scheduler = handler_scheduler
        self.frame_storage = str(frame_storage or "directory").lower()
        self.storage_buffer_bytes = int(storage_buffer_bytes)
        self.fsync_mode = str(fsync_mode or "end").lower()
        self.frame_worker_backend = str(
            frame_worker_backend or "thread"
        ).lower()
        self.jpeg_encoder = str(jpeg_encoder or "opencv").lower()
        self.shm_ring_slots = max(1, int(shm_ring_slots))
        self.num_frame_saver_threads = max(1, int(num_frame_saver_threads))
        self.encoder = FrameEncoder(
            self.compress_frames, self.compression_quality,
            self.jpeg_encoder,
        )
        self.store = open_frame_store(
            self.frame_storage, self.data_dir,
            self.storage_buffer_bytes, self.fsync_mode,
        )
        self._pipeline = None
        self._pipeline_lock = threading.Lock()
        self._store_closed = False
        self.ext = ".jpg" if self.compress_frames else ".npy"
        # Separate end-of-stream flags. Frame savers push camera.csv rows
        # into the sensor queue, so the sensor saver must stay alive until
        # every frame saver has finished.
        self.producers_done = threading.Event()
        self.frame_producers_done = threading.Event()
        self.sensor_producers_done = threading.Event()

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
        if hasattr(ts, "item") and not isinstance(ts, (int, float)):
            try:
                ts = ts.item()
            except (TypeError, ValueError):
                pass
        if isinstance(ts, int) and abs(ts) > 1_000_000_000_000:
            return int(ts)
        return int(round(float(ts) * 1_000_000_000))

    @classmethod
    def _gps_ts_ns(cls, data):
        r"""Return the GPS row timestamp in session-clock nanoseconds.

        The row timestamp is always the session receive time, so GPS rows
        share one time base with every other sensor CSV. The NMEA UTC fix
        time is written in its own ``utc_ns`` column.

        Args:
            data (dict): GPS fix dictionary.

        Returns:
            int: Receive time in nanoseconds on the session clock.
        """
        if data.get('rx_ts_ns') is not None:
            return int(data['rx_ts_ns'])
        return cls._to_ts_ns(data['sys_timestamp'])

    def open_sync_files(self):
        r"""Open all CSV files and write their ``ts_ns`` headers.

        This method is used for the synchronous ablation path. If one file
        cannot be opened, the files opened before it are closed again.
        """
        self.sync_files = {}
        try:
            for typ, (filename, _header) in _SENSOR_FILES.items():
                handle = open(
                    os.path.join(self.data_dir, filename),
                    'w', encoding='utf-8', newline=''
                )
                self.sync_files[typ] = handle
                handle.write(self._sensor_header(typ))
        except Exception:
            self.close_sync_files()
            raise
        
    def _sensor_header(self, typ):
        filename, header = _SENSOR_FILES[typ]
        if typ == "camera" and getattr(self.store, "has_offsets", False):
            header = (
                "cam_id,ts_ns,delta,is_outlier,delivery_ns,"
                "byte_offset,byte_length\n"
            )
        return header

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
            to_ts_ns = cls._to_ts_ns
            rows = [
                (
                    'imu',
                    f"{to_ts_ns(sample[0])},{sample[1]},{sample[2]},"
                    f"{sample[3]},{sample[4]},{sample[5]},"
                    f"{sample[6]},{sample[7]}\n",
                )
                for sample in data
            ]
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
            rx_ts_ns = (
                int(data['rx_ts_ns'])
                if data.get('rx_ts_ns') is not None
                else cls._to_ts_ns(data['sys_timestamp'])
            )
            utc_ts = data.get('utc_timestamp')
            utc_ns = (
                int(data['utc_ns'])
                if data.get('utc_ns') is not None
                else (cls._to_ts_ns(utc_ts) if utc_ts is not None else '')
            )
            extras = ",".join(
                str(cls._csv_text(data.get(key, '')))
                for key in (
                    't_acc_ns', 'h_acc_mm', 'v_acc_mm', 'pdop',
                    'vel_n_mps', 'vel_e_mps', 'vel_d_mps',
                )
            )
            rows.append(('gps', f"{ts_ns},{lat},{lon},{alt},{alt_units},{num_sats},{gps_qual},{h_dil},{rx_ts_ns},{utc_ns},{extras}\n"))
        elif typ == 'board':
            rows.append(('board', cls._board_line(data) + "\n"))
        elif typ == 'camera':
            cam_id, cam_ts, delta, is_outlier = data[:4]
            delivery = data[4] if len(data) > 4 and data[4] is not None else ''
            if len(data) >= 7:
                byte_offset = data[5]
                byte_length = data[6]
                rows.append((
                    'camera',
                    f"{cam_id},{int(cam_ts)},{delta},{int(is_outlier)},"
                    f"{delivery},{byte_offset},{byte_length}\n",
                ))
            else:
                rows.append(('camera', f"{cam_id},{int(cam_ts)},{delta},{int(is_outlier)},{delivery}\n"))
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
                ``"bmp"``, ``"gps"``, ``"board"``, or ``"camera"``.
                ``"imu_batch"`` data is a list of IMU sample tuples.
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
            dropped = 1
            if typ == 'imu_batch' and isinstance(data, (list, tuple)):
                dropped = len(data)
            log_event(
                logger, logging.WARNING, "csv_write_failed", error_msg,
                sensor=typ, rows=dropped, error=str(e),
            )
            self._record_error(error_msg)
            self._inc_diag('sensors_dropped', dropped)
            self._inc_diag('csv_write_failures', 1)
            self._inc_diag('csv_rows_dropped', dropped)
            return False

    def extend_camera_row(self, camera_row, storage_info):
        r"""Append byte offset and length for container-backed stores.

        Args:
            camera_row (tuple | None): ``(cam_id, ts_ns, delta, outlier,
                delivery_ns)`` row, or ``None``.
            storage_info (tuple | None): ``(byte_offset, byte_length)`` in
                bytes, or ``None``.

        Returns:
            tuple | None: Row with two extra columns, or ``None``.
        """
        if camera_row is None:
            return None
        if not getattr(self.store, "has_offsets", False):
            return camera_row
        base = list(camera_row[:5])
        while len(base) < 5:
            base.append("")
        if storage_info is None:
            offset, length = "", ""
        else:
            offset, length = int(storage_info[0]), int(storage_info[1])
        return tuple(base) + (offset, length)

    def save_frame_synchronously(self, typ, data, ts, camera_row=None):
        r"""Save one frame directly to disk without a queue.

        This method is used for benchmarking and ablation studies.

        Args:
            typ (str): ``"frame_m"`` or ``"frame_t"``.
            data (numpy.ndarray): Frame pixels.
            ts (int): Frame timestamp in ``ns`` on the session clock.
            camera_row (tuple | None, optional): Optional ``camera.csv`` row.
                Default: ``None``.

        Returns:
            bool: ``True`` on success, otherwise ``False``.
        """
        try:
            storage_info = self._save_frame(typ, data, ts)
            if camera_row is not None:
                extended = self.extend_camera_row(camera_row, storage_info)
                if self.sensor_q is not None:
                    self.write_camera_payload(extended)
                else:
                    self.save_sensor_synchronously('camera', extended)
            return True
        except Exception as save_err:
            self._log_error(
                f"[DataWriter] Failed to save frame {ts}: {save_err}",
                drop_key='frames_dropped',
                event_type='frame_write_failed',
                imtype=typ, ts=ts, error=str(save_err),
            )
            self._inc_diag(f'{typ}_write_failures')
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
                    _handle.write(self._sensor_header(_typ))
                    _files[_typ] = _handle
                f_imu = _files['imu']
                f_mag = _files['mag']
                f_bmp = _files['bmp']
                f_gps = _files['gps']
                f_board = _files['board']
                f_camera = _files['camera']
                handles = {
                    'imu': f_imu,
                    'mag': f_mag,
                    'bmp': f_bmp,
                    'gps': f_gps,
                    'board': f_board,
                    'camera': f_camera,
                }

                for _handle in handles.values():
                    _handle.flush()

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
                    typ = None
                    data = None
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
                        dropped = 1
                        try:
                            if typ == 'imu_batch' and isinstance(
                                data, (list, tuple)
                            ):
                                dropped = len(data)
                        except Exception:
                            dropped = 1
                        log_event(
                            logger, logging.WARNING,
                            "sensor_sample_failed", error_msg,
                            sensor=typ, rows=dropped, error=str(e),
                        )
                        self._record_error(error_msg)
                        self._inc_diag('sensors_dropped', dropped)

                while True:
                    producers_finished = (
                        self.sensor_producers_done.is_set()
                        or self.producers_done.is_set()
                    )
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

                    # Re-evaluate drain after pulling items, so the final
                    # batch flushes in this iteration instead of the next.
                    producers_finished = (
                        self.sensor_producers_done.is_set()
                        or self.producers_done.is_set()
                    )
                    drained = (
                        (eos_received or producers_finished)
                        and self.sensor_q.empty()
                    )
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
                                handles[sensor_type].write(''.join(buffer))
                            except Exception as e:
                                error_msg = f"[DataWriter] {sensor_type} save error: {str(e)}"
                                dropped = len(buffer)
                                log_event(
                                    logger, logging.WARNING,
                                    "csv_write_failed", error_msg,
                                    sensor=sensor_type, rows=dropped,
                                    error=str(e),
                                )
                                self._record_error(error_msg)
                                self._inc_diag('sensors_dropped', dropped)
                                self._inc_diag('csv_write_failures', 1)
                                self._inc_diag(
                                    'csv_rows_dropped', dropped
                                )
                    last_flush = time.monotonic()

                    # Clear sensor buffers after write
                    for buffer in sensor_buffers.values():
                        buffer.clear()
                    buffered_count = 0

                # Durable close: push buffered data to the device once at
                # shutdown (not per batch). Page Cache coalescing stays on
                # during the recording.
                for _handle in _files.values():
                    try:
                        _handle.flush()
                        os.fsync(_handle.fileno())
                    except (OSError, ValueError):
                        logger.debug(
                            "[DataWriter] fsync failed at saver shutdown",
                            exc_info=True,
                        )

        except Exception as e:
            error_msg = f"[DataWriter] Sensor saver loop error: {str(e)}"
            log_event(
                logger, logging.WARNING, "sensor_saver_failed",
                error_msg, error=str(e),
            )
            self._record_error(error_msg)
            # Rows already framed in memory will never reach disk after this
            # fatal loop error, so count them as dropped.
            remaining = sum(
                len(buffer) for buffer in sensor_buffers.values()
            )
            if remaining:
                self._inc_diag('sensors_dropped', remaining)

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

        if (
            self.handler_scheduler is None
            and getattr(self, "pin_threads", True)
            and self.frame_saver_cores
        ):
            set_current_thread_affinity(self.frame_saver_cores)

        if self.frame_worker_backend == "shm_process":
            pipeline = self._pipeline
            if pipeline is not None:
                self._pipeline_saver_loop(stop_event, pipeline)
                return

        if self.handler_scheduler is None:
            try:
                while True:
                    timeout = 0.05 if stop_event.is_set() else 0.1
                    try:
                        first = self.frame_q.get(timeout=timeout)
                    except queue.Empty:
                        if (
                            (
                                self.frame_producers_done.is_set()
                                or self.producers_done.is_set()
                            )
                            and self.frame_q.empty()
                        ):
                            break
                        continue
                    if first is None:
                        # EOS sentinel: the producer threads have stopped.
                        break

                    batch = [first]
                    eos = False
                    for _ in range(
                        max(0, self.frame_writer_batch_size - 1)
                    ):
                        try:
                            extra = self.frame_q.get_nowait()
                        except queue.Empty:
                            break
                        if extra is None:
                            eos = True
                            break
                        batch.append(extra)

                    for item in batch:
                        if len(item) == 4:
                            typ, data, ts, camera_row = item
                        else:
                            typ, data, ts = item
                            camera_row = None
                        try:
                            storage_info = self._save_frame(typ, data, ts)
                        except Exception as save_err:
                            self._log_error(
                                f"[DataWriter] Failed to save frame {ts}: "
                                f"{save_err}",
                                drop_key='frames_dropped',
                                event_type='frame_write_failed',
                                imtype=typ, ts=ts, error=str(save_err),
                            )
                            self._inc_diag(f'{typ}_write_failures')
                        else:
                            if camera_row is not None:
                                self.write_camera_payload(
                                    self.extend_camera_row(
                                        camera_row, storage_info
                                    )
                                )
                    if eos:
                        break
            except Exception as e:
                self._log_error(
                    f"[DataWriter] Frame saver loop error: {e}",
                    event_type='frame_saver_failed', error=str(e),
                )
            return

        # Unified scheduling: encode and write run as separate workers so each
        # thread applies its handler mapping once instead of once per frame.
        encoded_q: queue.Queue = queue.Queue(maxsize=16)

        def _writer_worker():
            self.handler_scheduler(
                "frame_writer", threading.current_thread().name
            )
            while True:
                item = encoded_q.get()
                if item is None:
                    return
                kind, typ, ts, camera_row, payload, ext = item
                if kind == "error":
                    self._log_error(
                        f"[DataWriter] Failed to save frame {ts}: {payload}",
                        drop_key='frames_dropped',
                        event_type='frame_write_failed',
                        imtype=typ, ts=ts, error=str(payload),
                    )
                    self._inc_diag(f'{typ}_write_failures')
                    continue
                try:
                    storage_info = self._save_encoded_frame(
                        typ, int(ts), payload, ext
                    )
                except Exception as save_err:
                    self._log_error(
                        f"[DataWriter] Failed to save frame {ts}: {save_err}",
                        drop_key='frames_dropped',
                        event_type='frame_write_failed',
                        imtype=typ, ts=ts, error=str(save_err),
                    )
                    self._inc_diag(f'{typ}_write_failures')
                else:
                    if camera_row is not None:
                        self.write_camera_payload(
                            self.extend_camera_row(
                                camera_row, storage_info
                            )
                        )

        writer_thread = threading.Thread(
            target=_writer_worker,
            name=f"{threading.current_thread().name}_writer",
            daemon=True,
        )
        writer_thread.start()
        last_encode_handler = None
        try:
            while True:
                timeout = 0.05 if stop_event.is_set() else 0.1
                try:
                    first = self.frame_q.get(timeout=timeout)
                except queue.Empty:
                    if (
                        (
                            self.frame_producers_done.is_set()
                            or self.producers_done.is_set()
                        )
                        and self.frame_q.empty()
                    ):
                        break
                    continue
                if first is None:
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

                for item in batch:
                    if len(item) == 4:
                        typ, data, ts, camera_row = item
                    else:
                        typ, data, ts = item
                        camera_row = None
                    encode_handler = (
                        "basler_encode" if typ == "frame_m"
                        else "lwir_encode"
                    )
                    if encode_handler != last_encode_handler:
                        self.handler_scheduler(
                            encode_handler,
                            threading.current_thread().name,
                        )
                        last_encode_handler = encode_handler
                    try:
                        payload, ext = self.encoder.encode(data, typ)
                    except Exception as save_err:
                        encoded_q.put((
                            "error", typ, ts, camera_row,
                            str(save_err), None,
                        ))
                    else:
                        encoded_q.put((
                            "frame", typ, ts, camera_row, payload, ext,
                        ))
                if eos:
                    break
        except Exception as e:
            self._log_error(
                f"[DataWriter] Frame saver loop error: {e}",
                event_type='frame_saver_failed', error=str(e),
            )
        finally:
            encoded_q.put(None)
            writer_thread.join()

    def _pipeline_saver_loop(self, stop_event, pipeline):
        """Consume encoded results from shared-memory worker processes."""
        try:
            while True:
                item = pipeline.get_result(timeout=0.05)
                if item is None:
                    done = (
                        self.frame_producers_done.is_set()
                        or self.producers_done.is_set()
                    )
                    if done and not pipeline.has_pending():
                        item = pipeline.get_result(timeout=0.01)
                        if item is None:
                            break
                    else:
                        continue
                (
                    cam_key, _slot_idx, typ, ts, camera_row, payload, ext,
                ) = item
                if cam_key is None or ext is None or isinstance(payload, str):
                    self._log_error(
                        f"[DataWriter] Shared-memory worker error: {payload}",
                        drop_key='frames_dropped',
                        event_type='frame_worker_failed',
                        imtype=typ, ts=ts, error=str(payload),
                    )
                    self._inc_diag(f'{typ}_write_failures')
                    continue
                try:
                    storage_info = self._save_encoded_frame(
                        typ, int(ts), payload, ext or self.ext
                    )
                except Exception as save_err:
                    self._log_error(
                        f"[DataWriter] Failed to save frame {ts}: {save_err}",
                        drop_key='frames_dropped',
                        event_type='frame_write_failed',
                        imtype=typ, ts=ts, error=str(save_err),
                    )
                    self._inc_diag(f'{typ}_write_failures')
                else:
                    if camera_row is not None:
                        self.write_camera_payload(
                            self.extend_camera_row(camera_row, storage_info)
                        )
        except Exception as exc:
            self._log_error(
                f"[DataWriter] Frame saver loop error: {exc}",
                event_type='frame_saver_failed', error=str(exc),
            )

    def start_frame_pipeline(self):
        r"""Start shared-memory encoder workers for the ``shm_process`` backend."""
        if self.frame_worker_backend != "shm_process":
            return
        with self._pipeline_lock:
            if self._store_closed or self._pipeline is not None:
                return
            self._pipeline = ShmFramePipeline(
                self.data_dir,
                slots=self.shm_ring_slots,
                workers=max(1, int(getattr(self, "num_frame_saver_threads", 2) or 2)),
                jpeg_encoder=self.jpeg_encoder,
                compress_frames=self.compress_frames,
                compression_quality=self.compression_quality,
                worker_cores=self.frame_saver_cores,
            )
            self._pipeline.start()

    def submit_frame(self, typ, data, ts, camera_row=None):
        r"""Submit one raw frame to the shared-memory process pipeline.

        Args:
            typ (str): ``"frame_m"`` or ``"frame_t"``.
            data (numpy.ndarray): Frame pixels.
            ts (int): Frame timestamp in ``ns``.
            camera_row (tuple | None, optional): Optional row metadata.
                Default: ``None``.

        Returns:
            bool: ``True`` when a ring slot accepted the frame.
        """
        self.start_frame_pipeline()
        pipeline = self._pipeline
        if pipeline is None:
            return False
        return pipeline.submit(typ, data, ts, camera_row)

    def write_camera_payload(self, payload):
        r"""Log one camera.csv row after its frame file was written.

        In queued mode the row goes through the sensor queue so the single
        sensor saver owns the camera.csv handle. When the sensor queue is
        disabled, the locked synchronous writer is used instead.

        Args:
            payload (tuple): ``(cam_id, ts_ns, delta, is_outlier, delivery)``.
        """
        if payload is None:
            return True
        if self.sensor_q is None:
            return self.save_sensor_synchronously('camera', payload)
        try:
            # The frame is already persisted. Give the sensor saver a short
            # window to take its metadata row instead of dropping it.
            self.sensor_q.put(('camera', payload), timeout=0.5)
            return True
        except queue.Full:
            self._log_error(
                "[DataWriter] Sensor queue full; camera.csv row dropped",
                drop_key='sensors_dropped',
                event_type='queue_overflow',
                source='sensor_queue', kind='camera_csv',
            )
            self._inc_diag('sensor_queue_dropped', 1)
            return False

    def _save_encoded_frame(self, typ, ts, payload, ext):
        offset, length = self.store.append(typ, int(ts), payload, ext)
        self._inc_diag("write_count")
        self._inc_diag(f"{typ}_written")
        return offset, length

    def _save_frame(self, typ, data, ts):
        r"""Encode one frame and append its bytes to the frame store."""
        payload, ext = self.encoder.encode(data, typ)
        return self._save_encoded_frame(typ, ts, payload, ext)
    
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

    def _log_error(
        self,
        msg: str,
        drop_key: Optional[str] = None,
        event_type: str = "writer_error",
        **fields: Any,
    ) -> None:
        r"""Log an error, store it in diagnostics, and count an optional drop.

        Args:
            msg (str): Error message.
            drop_key (str | None, optional): Diagnostics counter to
                increase, for example ``"frames_dropped"``.
                Default: ``None``.
            event_type (str, optional): Structured event type.
                Default: ``"writer_error"``.
            **fields: Extra values for the structured log line.
        """
        log_event(logger, logging.WARNING, event_type, msg, **fields)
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
                    try:
                        os.fsync(f.fileno())
                    except (OSError, ValueError):
                        logger.debug(
                            "[DataWriter] sync file fsync failed",
                            exc_info=True,
                        )
                    f.close()
                except Exception:
                    logger.debug(
                        "[DataWriter] sync file close failed", exc_info=True
                    )
            self.sync_files = {}
        if not getattr(self, "_store_closed", False):
            try:
                self.store.close()
            except Exception:
                logger.debug("Frame store close failed", exc_info=True)
            self._store_closed = True

    def _sort_camera_csv(self) -> None:
        r"""Sort camera.csv by (cam_id, ts_ns) without loading rows in memory.

        The method keeps only byte offsets and integer sort keys per row.
        It then copies the original lines in sorted order to a temp file
        and replaces the CSV atomically. Malformed rows are kept at the end
        so no recorded line is lost.
        """
        path = Path(self.data_dir) / "camera.csv"
        if not path.is_file():
            return
        tmp = path.with_suffix(".csv.tmp")
        try:
            order = []
            with path.open("rb") as handle:
                header = handle.readline()
                if not header:
                    return
                fieldnames = [
                    field.strip().strip('"')
                    for field in header.decode(
                        "utf-8", errors="replace"
                    ).strip().split(",")
                ]
                if "ts_ns" not in fieldnames or "cam_id" not in fieldnames:
                    return
                cam_index = fieldnames.index("cam_id")
                ts_index = fieldnames.index("ts_ns")
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    parts = line.decode(
                        "utf-8", errors="replace"
                    ).rstrip("\r\n").split(",")
                    try:
                        cam_id = int(parts[cam_index] or 0)
                        ts_ns = int(parts[ts_index] or 0)
                        key = (cam_id, ts_ns)
                    except (IndexError, ValueError):
                        key = (1 << 62, 0)
                    order.append((key, offset))
            if not order:
                return
            order.sort(key=lambda item: item[0])
            with path.open("rb") as src, tmp.open("wb") as dst:
                dst.write(header)
                for _key, offset in order:
                    src.seek(offset)
                    line = src.readline()
                    if not line:
                        continue
                    if not line.endswith(b"\n"):
                        line += b"\n"
                    dst.write(line)
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(tmp, path)
        except Exception as exc:
            logger.warning(
                "Could not sort camera CSV %s; keeping existing order: %s",
                path,
                exc,
            )
            try:
                tmp.unlink()
            except OSError:
                pass

    def close(self):
        r"""Close the writer, frame store, and worker processes."""
        self.close_sync_files()
        self._sort_camera_csv()
        with self._pipeline_lock:
            pipeline = self._pipeline
            self._pipeline = None
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception:
                logger.debug("Frame pipeline close failed", exc_info=True)
        if not self._store_closed:
            try:
                self.store.close()
            except Exception:
                logger.debug("Frame store close failed", exc_info=True)
            self._store_closed = True
        return True
