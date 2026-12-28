r"""Runtime diagnostics: counters, rates, histories, and error records.

The :class:`DiagnosticsManager` keeps a shared ``data`` dictionary that the
collector, saver threads, and UI read. Mutations of shared counters and
error messages use one lock on the manager.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from ..utils.common import TimeKeeper

ERROR_LOG_MAXLEN = 200
__all__ = ["DiagnosticsManager"]

class DiagnosticsManager:
    r"""Collect and expose runtime diagnostics for the pipeline.

    The manager keeps a shared ``data`` dictionary that producer and
    consumer threads update with counters, rates, queue sizes, and error
    messages. It also tracks the state needed to compute per-second rates,
    such as the last observed counts and the last rate time.

    Rolling histories use bounded deques. The error list is a deque with a
    maximum of 200 entries. Use :meth:`increment` and :meth:`add_error` to
    change counters and errors in a thread-safe way. Use
    :meth:`get_snapshot` to read a copy.

    Args:
        monitoring_deque_size (int | None, optional): Maximum length of the
            rolling history deques for queue size, board temperature, and
            CPU history. ``None`` uses an unbounded deque.
            Default: ``None``.

    Attributes:
        data (dict): Shared diagnostics data.
        lock (threading.Lock): Lock for counters and the error deque.

    Note:
        Counter, history, and error updates take the manager lock.

    Example:
        >>> diag = DiagnosticsManager(monitoring_deque_size=60)
        >>> diag.increment("imu_count")
        >>> diag.add_error("camera timeout")
        >>> snapshot = diag.get_snapshot(0, 0, {}, None, record=False)
    """
    
    def __init__(self, monitoring_deque_size=None):
        r"""Initialize the diagnostics manager.

        Args:
            monitoring_deque_size (int | None, optional): Maximum length of
                the rolling history deques (queue sizes, board temperature,
                CPU usage). Older entries are discarded automatically.
                ``None`` uses unbounded deques. Default: ``None``.
        """
        self.data = {
            'sensor_queue_size_history': deque(maxlen=monitoring_deque_size),
            'frame_queue_size_history': deque(maxlen=monitoring_deque_size),
            'board_temperature_history': deque(maxlen=monitoring_deque_size),
            'cpu_history': deque(maxlen=monitoring_deque_size),
            'frame_write_fps_history': deque(maxlen=monitoring_deque_size),
            'overall_enqueue_fps_history': deque(maxlen=monitoring_deque_size),
            'frame_m_count': 0,
            'frame_t_count': 0,
            'frames_dropped': 0,  # frames lost at write time or drained from
            # the queue at stop. Does NOT include frames rejected because the
            # queue was full; those are counted in 'frames_queue_dropped'.
            'frames_queue_dropped': 0,# frames rejected when the queue was full
            'sensors_dropped': 0,# if any sensor_data had dropped
            'sensor_queue_dropped': 0,# sensor samples dropped on a full queue
            'csv_write_failures': 0,# failed CSV write operations
            'csv_rows_dropped': 0,# CSV rows lost in failed writes
            'imu_count': 0,
            'mag_count': 0,
            'bmp_count': 0,
            'gps_count': 0,
            'board_count': 0,          
            'write_count': 0,# number of frames successfully written
            'frame_m_written': 0,
            'frame_t_written': 0,
            'frame_m_write_failures': 0,
            'frame_t_write_failures': 0,
            'frames_drain_dropped': 0,
            'start_timestamp': None,
            
            'start_board_temperature_c': None,# starting temperature of board on start_timestamp
                         
            'elapsed_time': 0.0,
            'camera1_enqueue_fps': 0.0,#basler
            'camera2_enqueue_fps': 0.0,#datumVision
            'overall_enqueue_fps': 0.0, # both cameras
                        'imu_rate': 0,
            'mag_rate': 0,
            'bmp_rate': 0.0,
            'frame_write_fps': 0, 
            'last_update': TimeKeeper.get_time(),
            'errors': deque(maxlen=ERROR_LOG_MAXLEN),
            'thread_status': {},
            'delta_m_outliers_count': 0,
            'delta_t_outliers_count': 0,
            'cam1_grab_failures': 0,
            'imu_fifo_overflows': 0,
            'imu_overflow_samples': 0,
            'imu_partial_drain_bursts': 0,
            'imu_partial_drain_samples': 0,
            'imu_fifo_clamp_count': 0,
            'dry_run_frame_m_bytes': 0,
            'dry_run_frame_t_bytes': 0,
            'background_save_mode': 'enabled',
            'dry_run_enabled': False,
            'lwir_timestamp': {}
        }
         
        # Counters for rate calculation
        
        # Local loop tracking variables


        
        # Running temperature stats across the whole recording (not bounded by deque)
        self._temp_first = None
        self._temp_sum = 0.0
        self._temp_count = 0

        # Camera FPS tracking
        self._last_frame_m_count = 0
        self._last_frame_t_count = 0
        self._last_write_count = 0
        self._last_imu_count = 0
        self._last_mag_count = 0
        self._last_bmp_count = 0
        self._last_rate_calc_time = time.monotonic()
        # One lock for counters that several threads increment.
        self.lock = threading.Lock()

    def increment(self, key, amount=1):
        r"""Add to a numeric counter in a thread-safe way.

        Args:
            key (str): Counter name in :attr:`data`. Missing keys start at
                zero.
            amount (int, optional): Value to add. Default: ``1``.
        """
        with self.lock:
            self.data[key] = self.data.get(key, 0) + amount

    def add_error(self, msg):
        r"""Append an error message to the bounded error history.

        Args:
            msg (str): Error message to store. Only the newest 200 messages
                are kept.
        """
        with self.lock:
            errors = self.data.get('errors')
            if not isinstance(errors, deque):
                errors = deque(errors or (), maxlen=ERROR_LOG_MAXLEN)
                self.data['errors'] = errors
            errors.append(msg)

    def update_rates(self):
        r"""Recompute per-second rates once per second.

        The rates use the elapsed monotonic time since the previous update.
        A call inside the same one-second window does not change the data.
        """
        # Update rates periodically
        with self.lock:
            current_time = time.monotonic()
            if current_time - self._last_rate_calc_time >= 1.0:  # Update rates every second
                elapsed = current_time - self._last_rate_calc_time
                if elapsed > 0:
                    # Calculate rates based on counts over the exact elapsed time
                    self.data['camera1_enqueue_fps'] = (self.data['frame_m_count'] - self._last_frame_m_count) / elapsed #basler
                    self.data['camera2_enqueue_fps'] = (self.data['frame_t_count'] - self._last_frame_t_count) / elapsed #ivaster
                    self.data['frame_write_fps'] = (self.data['write_count'] - self._last_write_count) / elapsed
                    self.data['imu_rate'] = (self.data['imu_count'] - self._last_imu_count) / elapsed
                    self.data['mag_rate'] = (self.data['mag_count'] - self._last_mag_count) / elapsed
                    self.data['bmp_rate'] = (self.data['bmp_count'] - self._last_bmp_count) / elapsed

                # Update last counts to current counts for the next 1-second window
                self._last_frame_m_count = self.data['frame_m_count']
                self._last_frame_t_count = self.data['frame_t_count']
                self._last_write_count = self.data['write_count']
                self._last_imu_count = self.data['imu_count']
                self._last_mag_count = self.data['mag_count']
                self._last_bmp_count = self.data['bmp_count']
                
                self.data['overall_enqueue_fps'] = (
                    self.data['camera1_enqueue_fps'] +
                    self.data['camera2_enqueue_fps']
                )
                self._last_rate_calc_time = current_time
    
    def get_snapshot(self, sensor_q_size, frame_q_size, thread_status, start_time, record=True):
        r"""Return a copy of the diagnostics data.

        When ``record`` is ``True`` (the default while a collection runs),
        rates are recomputed, queue sizes and FPS values are appended to
        the rolling histories, and elapsed time and thread status are
        refreshed. When ``record`` is ``False``, the data is returned
        unchanged, so a post-stop read cannot add a history sample.

        Args:
            sensor_q_size (int): Current sensor queue size.
            frame_q_size (int): Current frame queue size.
            thread_status (dict): Thread status from the collector.
            start_time (float | None): Recording start time in seconds on
                the session clock.
            record (bool, optional): Add one history sample when ``True``.
                Default: ``True``.

        Returns:
            dict: Copy of :attr:`data` with deques converted to lists.
        """
        if record:
            self.update_rates()
            ts_now = TimeKeeper.get_time()
            with self.lock:
                if start_time:
                    self.data['elapsed_time'] = ts_now - start_time
                self.data['sensor_queue_size_history'].append(
                    {'timestamp': ts_now, 'size': sensor_q_size}
                )
                self.data['frame_queue_size_history'].append(
                    {'timestamp': ts_now, 'size': frame_q_size}
                )

                self.data['frame_write_fps_history'].append({
                    'timestamp': ts_now,
                    'value': self.data['frame_write_fps']
                })

                self.data['overall_enqueue_fps_history'].append({
                    'timestamp': ts_now,
                    'value': self.data['overall_enqueue_fps']
                })

                self.data['thread_status'] = thread_status
                self.data['last_update'] = TimeKeeper.get_time()
        return self._snapshot_copy()

    def _snapshot_copy(self):
        r"""Return a copy of ``data`` with deques and lists as lists.

        Returns:
            dict: Copy of the diagnostics data.
        """
        with self.lock:
            out = {}
            for key, value in self.data.items():
                if isinstance(value, deque):
                    out[key] = list(value)
                elif isinstance(value, list):
                    out[key] = list(value)
                elif isinstance(value, dict):
                    out[key] = dict(value)
                else:
                    out[key] = value
            return out
    
    def record_board_temperature(self, timestamp, temp_c):
        r"""Append a board temperature sample and update full-run stats.

        Args:
            timestamp (float): Sample time in seconds on the session clock.
            temp_c (float | None): SoC temperature in Celsius. ``None`` is
                ignored.
        """
        if temp_c is None:
            return
        with self.lock:
            self.data['board_temperature_history'].append({'timestamp': timestamp, 'temp': temp_c})
            if self._temp_first is None:
                self._temp_first = temp_c
            self._temp_sum += temp_c
            self._temp_count += 1

    def record_cpu(self, timestamp, cpu_p):
        r"""Append a CPU usage sample to the bounded history.

        Args:
            timestamp (float): Sample time in seconds on the session clock.
            cpu_p (float | None): CPU usage in percent. ``None`` is ignored.
        """
        if cpu_p is None:
            return
        with self.lock:
            self.data['cpu_history'].append({'timestamp': timestamp, 'cpu': cpu_p})

    def reset_rate_window(self):
        r"""Restart the per-second rate window at the current counts.

        Call this when acquisition really starts, after any GPS wait or
        camera calibration, so the first rate sample is not diluted by the
        startup time.
        """
        with self.lock:
            self._last_frame_m_count = self.data.get('frame_m_count', 0)
            self._last_frame_t_count = self.data.get('frame_t_count', 0)
            self._last_write_count = self.data.get('write_count', 0)
            self._last_imu_count = self.data.get('imu_count', 0)
            self._last_mag_count = self.data.get('mag_count', 0)
            self._last_bmp_count = self.data.get('bmp_count', 0)
            self._last_rate_calc_time = time.monotonic()

    def reset(self):
        r"""Clear all counters, histories, errors, and run statistics."""
        with self.lock:
            for k in self.data.keys():
                value = self.data[k]
                if isinstance(value, deque): value.clear()
                elif isinstance(value, bool): self.data[k] = False
                elif isinstance(value, int): self.data[k] = 0
                elif isinstance(value, float): self.data[k] = 0.0
                elif isinstance(value, list): self.data[k] = []
                elif isinstance(value, dict): self.data[k] = {}
            self.data['background_save_mode'] = 'enabled'
            self.data['start_timestamp'] = None
            self.data['start_board_temperature_c'] = None
            self._temp_first = None
            self._temp_sum = 0.0
            self._temp_count = 0
            
            self._last_frame_m_count = 0
            self._last_frame_t_count = 0
            self._last_write_count = 0
            self._last_imu_count = 0
            self._last_mag_count = 0
            self._last_bmp_count = 0
            self._last_rate_calc_time =  time.monotonic()
    
    def set_start_board_temperature(self, board_reading):
        r"""Store the board temperature measured before acquisition starts.

        Args:
            board_reading (tuple | None): Tuple returned by
                :meth:`BoardHandler.read_board_temperature`, usually
                ``(timestamp, temp_celsius)``. Invalid input stores
                ``None``.
        """
        if board_reading is not None:
            try:
                temperature = board_reading[1]
            except (IndexError, TypeError):
                temperature = None
            with self.lock:
                self.data['start_board_temperature_c'] = temperature
   
    def build_record_summary(self, end_timestamp=None, elapsed_time=None):
        r"""Build a JSON-serializable summary of the recording under the lock.

        Args:
            end_timestamp (float | None, optional): End time in seconds on
                the session clock. ``None`` uses the current time.
                Default: ``None``.
            elapsed_time (float | None, optional): Recording duration in
                seconds. ``None`` uses the stored elapsed time.
                Default: ``None``.

        Returns:
            dict: Summary dictionary.
        """
        with self.lock:
            return self._build_record_summary_unlocked(
                end_timestamp, elapsed_time
            )

    def _build_record_summary_unlocked(self, end_timestamp=None, elapsed_time=None):
        r"""Build a JSON-serializable summary of the recording.

        Args:
            end_timestamp (float | None, optional): End time in seconds on
                the session clock. ``None`` uses the current time.
                Default: ``None``.
            elapsed_time (float | None, optional): Recording duration in
                seconds. ``None`` uses the stored elapsed time.
                Default: ``None``.

        Returns:
            dict: Summary with record times, frame and sensor counts,
            temperature statistics, data quality counters, timestamp
            metadata, monitoring histories, errors, and an ``error_table``
            with nonzero loss and failure rows.
        """

        if end_timestamp is None:
            end_timestamp = TimeKeeper.get_time()

        if elapsed_time is None:
            elapsed_time = self.data.get('elapsed_time', 0.0)

        history = self.data['board_temperature_history']

        if self._temp_count > 0:
            temp_start = self._temp_first
            temp_end = history[-1]['temp'] if history else None
            temp_avg = self._temp_sum / self._temp_count
        else:
            temp_start = None
            temp_end = None
            temp_avg = None

        total_frames_enqueued = (
            self.data['frame_m_count']
            + self.data['frame_t_count']
        )

        # Session-average rates. The stored *_fps fields are the last
        # one-second window and are zero in runs that never poll diagnostics.
        def _avg_rate(count, last_value):
            if elapsed_time and elapsed_time > 0:
                return count / elapsed_time
            return last_value

        camera1_avg = _avg_rate(
            self.data.get('frame_m_count', 0),
            self.data.get('camera1_enqueue_fps', 0.0),
        )
        camera2_avg = _avg_rate(
            self.data.get('frame_t_count', 0),
            self.data.get('camera2_enqueue_fps', 0.0),
        )
        overall_avg = _avg_rate(
            total_frames_enqueued,
            self.data.get('overall_enqueue_fps', 0.0),
        )
        write_avg = _avg_rate(
            self.data.get('write_count', 0),
            self.data.get('frame_write_fps', 0.0),
        )

        written_m = self.data.get('frame_m_written', 0)
        written_t = self.data.get('frame_t_written', 0)
        written_total = written_m + written_t
        fail_m = self.data.get('frame_m_write_failures', 0)
        fail_t = self.data.get('frame_t_write_failures', 0)
        fail_total = fail_m + fail_t
        queue_dropped = self.data.get('frames_queue_dropped', 0)
        drain_dropped = self.data.get('frames_drain_dropped', 0)
        # ``frames_dropped`` is the aggregate of write failures and drain
        # leftovers. Queue rejects are counted only in
        # ``frames_queue_dropped``. ``total_lost`` is the non-overlapping
        # total of all lost frames.
        total_lost = fail_total + drain_dropped + queue_dropped
        save_mode = self.data.get('background_save_mode', 'enabled')
        dry_run = bool(self.data.get('dry_run_enabled', False))
        if dry_run:
            unaccounted = 0
        elif save_mode == 'enabled':
            unaccounted = total_frames_enqueued - (
                written_total + fail_total + drain_dropped
            )
        else:
            unaccounted = total_frames_enqueued - written_total

        return {
            "record": {
                "start_timestamp": self.data.get('start_timestamp'),
                "end_timestamp": end_timestamp,
                "duration_seconds": float(elapsed_time)
            },

            "start_conditions": {
                "board_temperature_c":
                    self.data.get('start_board_temperature_c')
            },

            "frames": {
                "basler_enqueued": self.data.get('frame_m_count', 0),
                "thermal_enqueued": self.data.get('frame_t_count', 0),
                "total_enqueued": total_frames_enqueued,
                "basler_written": written_m,
                "thermal_written": written_t,
                "written_total": written_total,
                "basler_write_failures": fail_m,
                "thermal_write_failures": fail_t,
                "write_failures_total": fail_total,
                "queue_dropped": queue_dropped,
                "drain_dropped": drain_dropped,
                # Aggregate of write failures and drain leftovers.
                "dropped": self.data.get('frames_dropped', 0),
                "total_lost": total_lost,
                "basler_grab_failures": self.data.get('cam1_grab_failures', 0),
                "reconciliation": {
                    "save_mode": save_mode,
                    "dry_run": dry_run,
                    "enqueued": total_frames_enqueued,
                    "written": written_total,
                    "queue_dropped": queue_dropped,
                    "write_failures": fail_total,
                    "drain_dropped": drain_dropped,
                    "unaccounted": unaccounted,
                    "ok": unaccounted == 0,
                },

                "camera1_enqueue_fps": camera1_avg,
                "camera2_enqueue_fps": camera2_avg,
                "overall_enqueue_fps": overall_avg,
                "frame_write_fps": write_avg,
                "camera1_enqueue_fps_last":
                    self.data.get('camera1_enqueue_fps', 0.0),
                "camera2_enqueue_fps_last":
                    self.data.get('camera2_enqueue_fps', 0.0),
                "overall_enqueue_fps_last":
                    self.data.get('overall_enqueue_fps', 0.0),
                "frame_write_fps_last":
                    self.data.get('frame_write_fps', 0.0),
                "write_count":
                    self.data.get('write_count', 0)
            },

            "delta":{
                "avg" : {
                    "basler" : None,
                    "lwir" : None
                },
                "std" : {
                    "basler" : None,
                    "lwir" : None
                }
            }, 

            "temperature": {
                "start": temp_start,
                "end": temp_end,
                "avg": temp_avg
            },

            "sensors": {
                "imu_fifo_overflows":
                    self.data.get('imu_fifo_overflows', 0),
                "imu_overflow_samples":
                    self.data.get('imu_overflow_samples', 0),
                "imu_partial_drain_bursts":
                    self.data.get('imu_partial_drain_bursts', 0),
                "imu_partial_drain_samples":
                    self.data.get('imu_partial_drain_samples', 0),
                "imu_fifo_clamp_count":
                    self.data.get('imu_fifo_clamp_count', 0),
                "imu_count": self.data.get('imu_count', 0),
                "mag_count": self.data.get('mag_count', 0),
                "bmp_count": self.data.get('bmp_count', 0),
                "gps_count": self.data.get('gps_count', 0),
                "board_count": self.data.get('board_count', 0)
            },

            "data_quality": {
                "sensors_dropped":
                    self.data.get('sensors_dropped', 0),
                "sensor_queue_dropped":
                    self.data.get('sensor_queue_dropped', 0),
                "csv_write_failures":
                    self.data.get('csv_write_failures', 0),
                "csv_rows_dropped":
                    self.data.get('csv_rows_dropped', 0),
                "frames_queue_dropped":
                    self.data.get('frames_queue_dropped', 0),
                "frames_dropped":
                    self.data.get('frames_dropped', 0),
                "delta_m_outliers":
                    self.data.get('delta_m_outliers_count', 0),
                "delta_t_outliers":
                    self.data.get('delta_t_outliers_count', 0),
                "imu_fifo_overflows":
                    self.data.get('imu_fifo_overflows', 0),
                "imu_overflow_samples":
                    self.data.get('imu_overflow_samples', 0),
                "imu_partial_drain_bursts":
                    self.data.get('imu_partial_drain_bursts', 0),
                "imu_partial_drain_samples":
                    self.data.get('imu_partial_drain_samples', 0),
                "imu_fifo_clamp_count":
                    self.data.get('imu_fifo_clamp_count', 0),
                "basler_write_failures":
                    self.data.get('frame_m_write_failures', 0),
                "thermal_write_failures":
                    self.data.get('frame_t_write_failures', 0),
                "frames_drain_dropped":
                    self.data.get('frames_drain_dropped', 0)
            },

            "timestamping": {
                "imu": dict(self.data.get('imu_clock', {})),
                "lwir": dict(self.data.get('lwir_timestamp', {})),
                "camera_sync": dict(self.data.get('camera_sync', {})),
            },

            "cpu_scheduling": dict(self.data.get('cpu_scheduling', {})),

            "monitoring": {
                "cpu_history":
                    list(self.data.get('cpu_history', [])),
                "board_temperature_history":
                    list(self.data.get('board_temperature_history', [])),
                "frame_write_fps_history":
                    list(self.data.get('frame_write_fps_history', [])),
                "overall_enqueue_fps_history":
                    list(self.data.get('overall_enqueue_fps_history', []))
            },

            "errors":
                list(self.data.get('errors', [])),

            "error_table": self._build_error_table()
        }

    def _build_error_table(self):
        r"""Return nonzero loss rows for ``record_summary.json``.

        Caller must hold :attr:`lock`. The table has one row per active
        loss source. Each row contains ``category`` (``dropped_frames``,
        ``failed_csv_write``, or ``queue_overflow``), ``source``, ``count``
        (lost frames, CSV rows, or sensor samples), and ``detail`` text.

        Returns:
            list[dict]: Rows with positive ``count`` values. A clean session
            returns an empty list.
        """
        rows = []

        def add(category, source, count, detail):
            r"""Append one non-zero error-table row."""
            try:
                value = int(count or 0)
            except (TypeError, ValueError):
                value = 0
            if value > 0:
                rows.append({
                    "category": category,
                    "source": source,
                    "count": value,
                    "detail": detail,
                })

        add(
            "dropped_frames",
            "basler_frames",
            self.data.get('frame_m_write_failures', 0),
            "Basler frame write failures",
        )
        add(
            "dropped_frames",
            "thermal_frames",
            self.data.get('frame_t_write_failures', 0),
            "Thermal frame write failures",
        )
        add(
            "dropped_frames",
            "frame_queue_drain",
            self.data.get('frames_drain_dropped', 0),
            "Frames still queued at shutdown",
        )
        csv_failures = self.data.get('csv_write_failures', 0)
        csv_rows = self.data.get('csv_rows_dropped', 0)
        add(
            "failed_csv_write",
            "csv",
            csv_rows if csv_rows else csv_failures,
            f"{csv_failures} failed CSV write operations",
        )
        add(
            "queue_overflow",
            "frame_queue",
            self.data.get('frames_queue_dropped', 0),
            "Frames rejected because the frame queue or shared-memory ring "
            "was full",
        )
        add(
            "queue_overflow",
            "sensor_queue",
            self.data.get('sensor_queue_dropped', 0),
            "Sensor samples rejected because the sensor queue was full",
        )
        add(
            "queue_overflow",
            "imu_fifo",
            self.data.get('imu_overflow_samples', 0),
            "IMU samples lost in hardware FIFO overflow",
        )
        return rows
