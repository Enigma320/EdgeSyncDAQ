import time
import threading
from collections import deque
from ..utils.common import TimeKeeper
from typing import Any, Deque, Dict, List, Optional


__all__ = ["DiagnosticsManager"]

class DiagnosticsManager:
    """
    Collects and exposes runtime diagnostics for the data-collection pipeline.

    The manager maintains a shared ``data`` dictionary that producer and
    consumer threads update with counters, rates, queue sizes, and error
    messages. It also tracks internal state needed to compute per-second
    rates (e.g., the last observed counts and the timestamp of the last
    rate calculation).

    The public API consists of :meth:`update_rates`, :meth:`get_snapshot`,
    and :meth:`reset`. The ``data`` dictionary is intended to be read by
    UI/monitoring code via ``get_snapshot``.
    """
    
    def __init__(self, monitoring_deque_size=None):
        """
        Initialize the diagnostics manager.

        Args:
            monitoring_deque_size: Maximum length of the rolling history
                deques (queue sizes, board temperature, CPU usage). Older
                entries are automatically discarded.
        Note:
            monitoring data is approximation due to we don't use threading.Lock() to update dictonary values(because of overheads).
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
            'frames_dropped': 0,# if any frames had dropped
            'sensors_dropped': 0,# if any sensor_data had dropped
            'imu_count': 0,
            'mag_count': 0,
            'bmp_count': 0,
            'gps_count': 0,
            'board_count': 0,          
            'write_count': 0,# number of frames successfully written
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
            'errors': [],
            'thread_status': {},
            'delta_m_outliers_count': 0,
            'delta_t_outliers_count': 0,
            'cam1_grab_failures': 0
        }
         
        # Counters for rate calculation
        
        # Local loop tracking variables
        #self._frame_times = deque(maxlen=30)#TODO FPS calculation
        #self._frame_times2 = deque(maxlen=30)


        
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
        """Add to a numeric counter in a thread-safe way."""
        with self.lock:
            self.data[key] = self.data.get(key, 0) + amount

    def update_rates(self):
        """Return current diagnostic information"""
        # Update rates periodically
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
        """Return a snapshot of the diagnostics data.

        When ``record`` is True (the default, used while monitoring a
        running collection), rates are recomputed, queue sizes and FPS
        values are appended to the rolling histories, and elapsed time /
        thread status are refreshed. When ``record`` is False, the data is
        returned unchanged (a frozen copy), so a post-stop read cannot
        inject an extra sample into the run histories.
        """
        if record:
            self.update_rates()
            ts_now = TimeKeeper.get_time()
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
        """Return a deep-enough copy of ``data`` (deques/lists become lists)."""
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
        """Append a board temperature sample and update full-run stats."""
        if temp_c is None:
            return
        self.data['board_temperature_history'].append({'timestamp': timestamp, 'temp': temp_c})
        if self._temp_first is None:
            self._temp_first = temp_c
        self._temp_sum += temp_c
        self._temp_count += 1

    def reset(self):
        for k in self.data.keys():
            if isinstance(self.data[k], deque): self.data[k].clear()
            elif isinstance(self.data[k], int): self.data[k] = 0
            elif isinstance(self.data[k], float): self.data[k] = 0.0
            elif isinstance(self.data[k], list): self.data[k] = []
            elif isinstance(self.data[k], dict): self.data[k] = {}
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
        """
        Store the board temperature measured immediately before acquisition starts.

        board_reading is expected to be the tuple returned by
        BoardHandler.read_board_temperature().
        """
        if board_reading is not None:
            try:
                temperature = board_reading[1]
            except (IndexError, TypeError):
                temperature = None
            self.data['start_board_temperature_c'] = temperature
   
    def build_record_summary(self, end_timestamp=None, elapsed_time=None):
        """Build a JSON-serializable summary of the completed recording."""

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
                "dropped": self.data.get('frames_dropped', 0),
                "basler_grab_failures": self.data.get('cam1_grab_failures', 0),

                "camera1_enqueue_fps":
                    self.data.get('camera1_enqueue_fps', 0.0),
                "camera2_enqueue_fps":
                    self.data.get('camera2_enqueue_fps', 0.0),
                "overall_enqueue_fps":
                    self.data.get('overall_enqueue_fps', 0.0),
                "frame_write_fps":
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
                "imu_count": self.data.get('imu_count', 0),
                "mag_count": self.data.get('mag_count', 0),
                "bmp_count": self.data.get('bmp_count', 0),
                "gps_count": self.data.get('gps_count', 0),
                "board_count": self.data.get('board_count', 0)
            },

            "data_quality": {
                "sensors_dropped":
                    self.data.get('sensors_dropped', 0),
                "frames_dropped":
                    self.data.get('frames_dropped', 0),
                "delta_m_outliers":
                    self.data.get('delta_m_outliers_count', 0),
                "delta_t_outliers":
                    self.data.get('delta_t_outliers_count', 0)
            },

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
                list(self.data.get('errors', []))
        }