r"""Shared timing, filtering, and low-level helper utilities.

This module contains the session clock (:class:`TimeKeeper`), running-sum
moving averages used for camera clock-offset synchronization, sleep and bit
helpers, and the tail reader for live CSV files.
"""

import time
import collections
import math


class TimeKeeper:
    r"""Session clock that is safe against wall-clock steps.

    The class samples the wall clock once as an anchor. All later timestamps
    come from the monotonic hardware counter relative to that anchor. An NTP
    step during a recording can therefore not move any session timestamp.

    Call :meth:`reset_anchor` once at the start of a recording, before the
    hardware handlers measure their clock offsets. Do not call it again
    while the recording runs.

    Attributes:
        _wall_anchor_ns (int): Wall-clock anchor in Unix epoch nanoseconds.
        _perf_anchor_ns (int): Monotonic counter anchor in nanoseconds.

    Example:
        >>> TimeKeeper.reset_anchor()
        >>> ts_ns = TimeKeeper.get_time_ns()
        >>> ts_s = TimeKeeper.get_time()
    """
    _wall_anchor_ns = time.time_ns()
    _perf_anchor_ns = time.perf_counter_ns()

    @classmethod
    def reset_anchor(cls):
        r"""Anchor the session clock to the current wall time.

        Sample ``time.time_ns()`` and ``time.perf_counter_ns()`` once. After
        this call, :meth:`get_time` and :meth:`get_time_ns` stay consistent
        with each other and ignore later wall-clock steps.
        """
        cls._wall_anchor_ns = time.time_ns()
        cls._perf_anchor_ns = time.perf_counter_ns()

    @classmethod
    def get_time(cls):
        r"""Return the anchored session time in seconds.

        Returns:
            float: Session time in Unix epoch seconds. This value is
            always ``get_time_ns() / 1e9`` for the same instant.
        """
        return cls.get_time_ns() / 1e9

    @classmethod
    def get_time_ns(cls):
        r"""Return the anchored session time in nanoseconds.

        Returns:
            int: Session time in Unix epoch nanoseconds.
        """
        return cls._wall_anchor_ns + (time.perf_counter_ns() - cls._perf_anchor_ns)


def set_exposure_and_gain(camera, exposure_time_us, gain_db):
    r"""Set manual exposure time and gain on a Basler camera.

    Args:
        camera: An open ``pypylon`` ``InstantCamera`` object.
        exposure_time_us (float): Exposure time in microseconds.
        gain_db (float): Analog gain in decibels.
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
    r"""Return the sensor names that the UI can enable.

    Returns:
        list[str]: Supported sensor identifiers.
    """
    return ["cam2", "cam", "imu", "mag", "bmp2", "gps"]


def all_recording_sensors(camera_mode):
    r"""Return the default sensor set for a camera mode.

    Args:
        camera_mode (str): Camera selection label, for example
            ``"Camera 1 (Basler Mono)"`` or
            ``"Camera 2 (LWIR Thermal)"``.

    Returns:
        list[str]: Sensor identifiers recorded for this camera mode.
    """
    default = ["cam2", "cam", "imu", "mag", "bmp"]
    # default = ["cam2", "cam", "imu", "mag", "bmp", "gps"]
    if camera_mode == "Camera 1 (Basler Mono)":
        default.remove("cam2")
    elif camera_mode == "Camera 2 (LWIR Thermal)":
        default.remove("cam")

    return default


class MovingAverage:
    r"""Simple fixed-size moving average.

    Args:
        size (int, optional): Maximum number of samples in the window.
            Default: ``100``.

    Attributes:
        size (int): Maximum number of samples in the window.
        buf (list): Current window of samples.
        sum (float): Running sum of the window.
    """

    def __init__(self, size=100):
        self.size = size
        self.buf = []
        self.sum = 0

    def update(self, value):
        r"""Add a value and return the new mean.

        Args:
            value (float): New sample.

        Returns:
            float: Mean of the current window.
        """
        if len(self.buf) == self.size:
            self.sum -= self.buf.pop(0)
        self.buf.append(value)
        self.sum += value
        return self.mean()

    def mean(self):
        r"""Return the mean of the current window.

        Returns:
            float: Window mean, or ``0.0`` when the window is empty.
        """
        return self.sum / len(self.buf) if self.buf else 0.0


class MovingAverageWithOutlierRejection:
    r"""Moving average that rejects OS scheduling outliers.

    Linux is not a real-time system, so a camera thread can be delayed by
    10 ms to 50 ms while the OS runs another task. This filter keeps camera
    clock deltas stable without a costly full statistical pass.

    The class uses a running-sum mean and standard deviation over a fixed
    window. A new value with a z-score above ``outlier_threshold`` is
    rejected. If values keep arriving at a new level for
    ``max_consecutive_rejections`` samples, the filter re-anchors to that
    level. This handles a real clock step without losing data.

    Values are shifted by the first window value before summation. This
    keeps float64 precision when the deltas are near ``1.7e18`` ns.

    Args:
        size (int, optional): Maximum number of samples in the window.
            Default: ``200``.
        outlier_threshold (float, optional): Maximum accepted z-score before
            a value is rejected. Default: ``3.0``.
        use_outlier_rejection (bool, optional): If ``False``, accept every
            value. Default: ``True``.
        max_consecutive_rejections (int, optional): Number of rejected
            values in a row that triggers a re-anchor. Set to ``0`` to
            disable re-anchoring. Default: ``10``.
        reanchor_tolerance_sigma (float, optional): A new rejected value
            must stay within this many standard deviations of the previous
            rejected value to extend the rejection run. Default: ``4.0``.

    Attributes:
        data (collections.deque): Current window of accepted values.
        reanchor_count (int): Number of re-anchors done so far.

    Example:
        >>> avg = MovingAverageWithOutlierRejection(size=50)
        >>> for delta in [100, 101, 100, 102]:
        ...     accepted = avg.update(delta)
        >>> avg.mean()
        100.75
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
        r"""Add a sample and apply outlier rejection.

        Args:
            value (float): New value, usually a clock delta in nanoseconds.

        Returns:
            bool: ``True`` if the value was accepted, ``False`` if it was
            rejected as an outlier.
        """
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
        r"""Drop all history and start a new baseline.

        Use this after a clock step. When ``value`` is given, the filter
        immediately accepts that value as the first sample of the new level.

        Args:
            value (float, optional): First value of the new baseline.
                Default: ``None``.
        """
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
        r"""Rebuild the running sums from the current window."""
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
        r"""Add a value to the window and update the running sums.

        Args:
            value (float): Sample to add.
        """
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
        r"""Return the mean of the current window as a float.

        Returns:
            float: Window mean, or ``0.0`` when the window is empty.
        """
        if not self.data:
            return 0.0
        return self._baseline + (self.sum / len(self.data))

    def mean_ns(self):
        r"""Return the mean of the current window rounded to nanoseconds.

        Integer rounding avoids the float64 precision loss at epoch-sized
        nanosecond values.

        Returns:
            int: Window mean rounded to whole nanoseconds.
        """
        if not self.data:
            return 0
        return self._baseline + round(self.sum / len(self.data))


def precise_sleep(duration, busy_wait_threshold=0.001):
    r"""Sleep for a duration with a short busy-wait at the end.

    Args:
        duration (float): Total sleep time in seconds. Values ``<= 0``
            return immediately.
        busy_wait_threshold (float, optional): When the duration is above
            this value, sleep with the OS and busy-wait for the last part.
            Default: ``0.001`` seconds.
    """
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
    r"""Combine two bytes into a signed 16-bit integer.

    Args:
        high (int): Most significant byte.
        low (int): Least significant byte.

    Returns:
        int: Signed value in the range ``-32768`` to ``32767``.
    """
    v = (high << 8) | low
    return v if v < 32768 else v - 65536


def read_last_line_from(f, block_size=8192):
    r"""Return the last complete line of an open binary file.

    The recorder appends lines while a reader opens the same file. This
    function reads only the end of the file, so a fast growing CSV file (for
    example ``imu.csv`` at 1,000 Hz) is not read in full. A last line without
    a trailing newline is still being written, so it is skipped.

    Args:
        f: File object opened in binary mode (``"rb"``).
        block_size (int, optional): Bytes to read per step from the end of
            the file. Default: ``8192``.

    Returns:
        str: The last complete line, without the newline.

    Raises:
        IndexError: The file is empty or has no complete line.

    Example:
        >>> with open("data/session/imu.csv", "rb") as f:
        ...     line = read_last_line_from(f)
    """
    f.seek(0, 2)  # 2 is SEEK_END
    pos = f.tell()
    if pos == 0:
        raise IndexError("file is empty")

    data = b""
    while pos > 0:
        step = min(block_size, pos)
        pos -= step
        f.seek(pos)
        data = f.read(step) + data
        if pos == 0 or data.count(b"\n") > 1:
            break

    if not data.endswith(b"\n"):
        cut = data.rfind(b"\n", 0, max(len(data) - 1, 0))
        if cut < 0:
            raise IndexError("no complete line in file")
        data = data[:cut + 1]

    lines = data.splitlines()
    if not lines:
        raise IndexError("no complete line in file")
    return lines[-1].decode("utf-8", errors="replace")


def time_stamp_verification(data_path=""):
    r"""Reserved placeholder for timestamp verification.

    Args:
        data_path (str, optional): Path to a recording folder.
            Default: ``""``.
    """
    pass
