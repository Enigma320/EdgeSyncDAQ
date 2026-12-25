import time
import collections
import math

class TimeKeeper:
    r"""
    To fix the monotonic clock transitions, you need to decouple your data pipeline from the operating system's wall clock,
    which is vulnerable to NTP adjustments. By creating a unified timekeeper, you can anchor your session to a single absolute
    timestamp while using hardware performance counters for all subsequent elapsed time.

    Call reset_anchor() once, before you create the handlers that calibrate their
    clock offsets. Do not call it again while a recording runs. After that, an
    NTP step cannot move the timestamps of the session.
    """
    _wall_anchor_s = time.time()
    _perf_anchor_s = time.perf_counter()
    _wall_anchor_ns = time.time_ns()
    _perf_anchor_ns = time.perf_counter_ns()

    @classmethod
    def reset_anchor(cls):
        """Called exactly once when recording starts."""
        cls._wall_anchor_s = time.time()
        cls._perf_anchor_s = time.perf_counter()
        cls._wall_anchor_ns = time.time_ns()
        cls._perf_anchor_ns = time.perf_counter_ns()

    @classmethod
    def get_time(cls):
        """Returns NTP-safe absolute time in seconds."""
        return cls._wall_anchor_s + (time.perf_counter() - cls._perf_anchor_s)
        
    @classmethod
    def get_time_ns(cls):
        """Returns NTP-safe absolute time in nanoseconds."""
        return cls._wall_anchor_ns + (time.perf_counter_ns() - cls._perf_anchor_ns)

def set_exposure_and_gain(camera, exposure_time_us, gain_db):
    """
    Set exposure time and gain manually.
    """

    # Disable automatic exposure
    try:
        camera.ExposureAuto.SetValue("Off")
        print("ExposureAuto disabled")
    except Exception as e:
        print(f"Could not disable ExposureAuto: {e}")

    # Disable automatic gain
    try:
        camera.GainAuto.SetValue("Off")
        print("GainAuto disabled")
    except Exception as e:
        print(f"Could not disable GainAuto: {e}")

    # Set exposure
    try:
        camera.ExposureTime.SetValue(exposure_time_us)

        actual_exposure = camera.ExposureTime.GetValue()

        print(f"Exposure set to: {actual_exposure} us")

    except Exception as e:
        print(f"Could not set ExposureTime: {e}")

    # Set gain
    try:
        camera.Gain.SetValue(gain_db)

        actual_gain = camera.Gain.GetValue()

        print(f"Gain set to: {actual_gain} dB")

    except Exception as e:
        print(f"Could not set Gain: {e}")
            
def get_all_supported_sensors():
    return ["cam2","cam","imu","mag","bmp2","gps"]

def all_recording_sensors(camera_mode):
    default = ["cam2","cam","imu","mag","bmp"]
    # default = ["cam2","cam","imu","mag","bmp","gps"]
    if camera_mode == "Camera 1 (Basler Mono)":
        default.remove("cam2")
    elif camera_mode == "Camera 2 (LWIR Thermal)":
        default.remove("cam")
    
    return default

class MovingAverage:
    def __init__(self, size=100):
        self.size = size
        self.buf = []
        self.sum = 0

    def update(self, value):
        if len(self.buf) == self.size:
            self.sum -= self.buf.pop(0)
        self.buf.append(value)
        self.sum += value
        return self.mean()

    def mean(self):
        return self.sum / len(self.buf) if self.buf else 0.0


class MovingAverageWithOutlierRejection:
    """
    To increase Robustness of data aqusition to Operating System Jitter
    
    Because Linux is not a real-time OS (RTOS), it schedules threads in time slices. Occasionally,
    the OS will interrupt your camera thread to perform a background task (like flushing the SD card buffer or handling a USB interrupt).
    When this happens, sys_ns gets delayed by 10ms to 50ms.
    
    Instead of a strict statistical Z-score, a more computationally efficient and robust method for real-time systems
    is a Dynamic Threshold (similar to a modified Z-score using Median Absolute Deviation, but simplified for speed).
    """
    def __init__(self, size=200, outlier_threshold=3.0, use_outlier_rejection=True,
                 max_consecutive_rejections=10, reanchor_tolerance_sigma=4.0):
        self.size = size
        self.data = collections.deque(maxlen=size)
        self.outlier_threshold = outlier_threshold
        self.use_outlier_rejection = use_outlier_rejection
        # A run of consistent rejected values means the level moved (e.g. a
        # clock step). Re-anchor to the new level after this many values.
        self.max_consecutive_rejections = max_consecutive_rejections
        self.reanchor_tolerance_sigma = reanchor_tolerance_sigma

        # Running sums of values shifted relative to a baseline (x - x0).
        # The raw delta is ~1.7e18 ns, so squaring it directly would lose all
        # variance in float64. Shifting first keeps the variance accurate.
        self._baseline = None
        self.sum = 0.0
        self.sum_sq = 0.0
        self._since_rebuild = 0
        self._reject_run = 0
        self._reject_ref = None
        self.reanchor_count = 0

    def update(self, value):
        # If we disabled rejection for ablation, just accept everything
        if not self.use_outlier_rejection:
            self._append_value(value)
            return True

        # Need enough data to establish a baseline before rejecting
        if len(self.data) < 10:
            self._append_value(value)
            return True

        # Calculate current stats on baseline-shifted values
        n = len(self.data)
        mean = self.sum / n
        variance = (self.sum_sq / n) - (mean * mean)
        std_dev = math.sqrt(max(0.0, variance))

        if std_dev > 0:
            # Subtract the baseline first to avoid float64 precision loss on ~1.7e18 ns.
            z_score = abs((value - self._baseline) - mean) / std_dev
            if z_score > self.outlier_threshold:
                if self.max_consecutive_rejections and self.max_consecutive_rejections > 0:
                    tolerance = max(self.reanchor_tolerance_sigma * std_dev, 1.0)
                    if self._reject_ref is None or abs(value - self._reject_ref) > tolerance:
                        # This is a different value, start a new run.
                        self._reject_ref = value
                        self._reject_run = 0
                    self._reject_run += 1
                    if self._reject_run >= self.max_consecutive_rejections:
                        # A stable run of rejected values: the level has moved.
                        # Re-anchor the filter to the new level and accept it.
                        self.reset(value)
                        self.reanchor_count += 1
                        return True
                # Outlier detected! Reject it and return False
                return False

        self._reject_run = 0
        self._reject_ref = None
        self._append_value(value)
        return True

    def reset(self, value=None):
        """Drop all history and start a new baseline (use after a clock step)."""
        self.data.clear()
        self._baseline = None
        self.sum = 0.0
        self.sum_sq = 0.0
        self._since_rebuild = 0
        self._reject_run = 0
        self._reject_ref = None
        if value is not None:
            self._append_value(value)

    def _rebuild(self):
        self._baseline = self.data[0] if self.data else None
        if self._baseline is None:
            self.sum = 0.0
            self.sum_sq = 0.0
            self._since_rebuild = 0
            return
        shifted = [x - self._baseline for x in self.data]
        self.sum = sum(shifted)
        self.sum_sq = sum(x * x for x in shifted)
        self._since_rebuild = 0

    def _append_value(self, value):
        if self._baseline is None:
            self._baseline = value

        # If deque is full, subtract the oldest value from running sums
        if len(self.data) == self.size:
            oldest = self.data[0] - self._baseline
            self.sum -= oldest
            self.sum_sq -= (oldest * oldest)

        self.data.append(value)
        shifted = value - self._baseline
        self.sum += shifted
        self.sum_sq += (shifted * shifted)
        self._since_rebuild += 1

        # Periodically rebuild from scratch to prevent baseline drift
        if self._since_rebuild >= 100:
            self._rebuild()

    def mean(self):
        if not self.data:
            return 0.0
        return self._baseline + (self.sum / len(self.data))

    def mean_ns(self):
        """Exact mean rounded to whole nanoseconds (avoids float64 precision loss)."""
        if not self.data:
            return 0
        return self._baseline + round(self.sum / len(self.data))


def precise_sleep(duration, busy_wait_threshold=0.001):
    if duration <= 0:
        return
    end = time.perf_counter() + duration
    # Sleep for the bulk using OS scheduler
    if duration > busy_wait_threshold:
        time.sleep(duration - busy_wait_threshold)
    # Fine-tune with busy-wait
    while time.perf_counter() < end:
        pass

def to_int16(high, low):
    v = (high << 8) | low
    return v if v < 32768 else v - 65536



def time_stamp_verification(data_path=""):
    pass
