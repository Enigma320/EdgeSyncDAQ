r"""Shared timing, filtering, and low-level helper utilities.

This module contains the session clock (:class:`TimeKeeper`), running-sum
moving averages used for camera clock-offset synchronization, sleep and bit
helpers, and the tail reader for live CSV files.
"""
from __future__ import annotations

import time
import os
import logging
import collections
import threading

logger = logging.getLogger(__name__)


class SessionClock:
    r"""Lock-protected session clock state.

    ``TimeKeeper`` keeps one shared instance of this class. Tests and
    standalone code may create their own instance for isolated sessions.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._wall_anchor_ns = time.time_ns()
        self._perf_anchor_ns = time.perf_counter_ns()

    def reset_anchor(self):
        best = None
        for _ in range(7):
            perf_before = time.perf_counter_ns()
            wall = time.time_ns()
            perf_after = time.perf_counter_ns()
            span = perf_after - perf_before
            if best is None or span < best[0]:
                best = (span, wall, (perf_before + perf_after) // 2)
        with self._lock:
            self._wall_anchor_ns = best[1]
            self._perf_anchor_ns = best[2]

    def get_time_ns(self):
        with self._lock:
            wall_anchor = self._wall_anchor_ns
            perf_anchor = self._perf_anchor_ns
        return wall_anchor + (time.perf_counter_ns() - perf_anchor)

    def get_time(self):
        return self.get_time_ns() / 1e9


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
    _clock = SessionClock()

    @classmethod
    def reset_anchor(cls):
        r"""Anchor the shared session clock to the current wall time."""
        cls._clock.reset_anchor()

    @classmethod
    def get_time(cls):
        r"""Return the anchored session time in seconds."""
        return cls._clock.get_time()

    @classmethod
    def get_time_ns(cls):
        r"""Return the anchored session time in nanoseconds."""
        return cls._clock.get_time_ns()

    @classmethod
    def anchor_id(cls):
        r"""Return a stable id for the current time anchor."""
        with cls._clock._lock:
            return cls._clock._perf_anchor_ns


def set_current_thread_affinity(cores):
    r"""Pin the calling thread to the given CPU cores (Linux only).

    Uses ``os.sched_setaffinity`` with the calling thread ID, so only this
    thread moves and other threads keep their own affinity. Exceptions are
    caught: on systems without thread affinity the function returns
    ``False`` and the caller continues without pinning.

    Args:
        cores (iterable[int]): CPU core numbers to allow.

    Returns:
        bool: ``True`` if the affinity was set, else ``False``.
    """
    if not hasattr(os, "sched_setaffinity"):
        return False
    try:
        core_set = {int(core) for core in cores}
        if not core_set:
            return False
        # In Linux, a thread can set its own affinity with pid 0.
        os.sched_setaffinity(0, core_set)
        return True
    except (OSError, ValueError, TypeError) as e:
        logger.warning("[CPU] Could not set thread affinity %s: %s", cores, e)
        return False


def elevate_current_thread_priority(priority=1, nice_value=-5):
    r"""Try to give the calling thread a higher scheduling priority.

    First tries ``SCHED_RR`` with the given real-time priority, then a
    negative nice value for the calling thread. Both need privileges on
    Linux, so failure is expected for normal users; the function then
    returns ``False`` and the thread keeps the default policy.

    Args:
        priority (int, optional): Real-time priority for ``SCHED_RR``.
            Default: ``1``.
        nice_value (int, optional): Nice value to try when real-time policy
            is not available. Default: ``-5``.

    Returns:
        bool: ``True`` if a higher priority was applied, else ``False``.
    """
    if hasattr(os, "sched_setscheduler") and hasattr(os, "SCHED_RR"):
        try:
            os.sched_setscheduler(
                0, os.SCHED_RR, os.sched_param(int(priority))
            )
            return True
        except (OSError, ValueError):
            pass
    if hasattr(os, "setpriority") and hasattr(os, "PRIO_PROCESS"):
        try:
            tid = threading.get_native_id() if hasattr(
                threading, "get_native_id"
            ) else 0
            os.setpriority(os.PRIO_PROCESS, tid, int(nice_value))
            return True
        except (OSError, ValueError):
            pass
    return False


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

    The class gates each new value with a rolling median and median
    absolute deviation (MAD) over the accepted window. The robust sigma is
    ``1.4826 * MAD``, and the threshold is
    ``outlier_threshold * max(robust_sigma, min_std_ns)``. Median and MAD
    need no warm-up estimate and are not pulled by a few large OS delays,
    so gating works from the first samples. A value above the threshold is
    rejected. If values keep arriving at a new level for
    ``max_consecutive_rejections`` samples, the filter re-anchors to that
    level. This handles a real clock step without losing data.

    The accepted window also keeps a running sum for :meth:`mean`. Values
    are shifted by the first window value before summation. This keeps
    float64 precision when the deltas are near ``1.7e18`` ns.

    Args:
        size (int, optional): Maximum number of samples in the window.
            Default: ``200``.
        outlier_threshold (float, optional): Threshold in robust sigma
            units before a value is rejected. Default: ``3.0``.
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
                 max_consecutive_rejections=10, reanchor_tolerance_sigma=4.0,
                 min_std_ns=1e5, use_lower_envelope=False,
                 min_envelope_points=3, min_skew_span_s=0.5,
                 max_skew_ppm=5000.0):
        self.size = size
        self.data = collections.deque(maxlen=size)
        self.outlier_threshold = outlier_threshold
        self.use_outlier_rejection = use_outlier_rejection
        # Minimum standard deviation floor in nanoseconds. Without it, a
        # window of identical deltas has std_dev == 0 and no value is ever
        # rejected.
        self.min_std_ns = min_std_ns
        # A run of consistent rejected values means the level moved (e.g. a
        # clock step). Re-anchor to the new level after this many values.
        self.max_consecutive_rejections = max_consecutive_rejections
        self.reanchor_tolerance_sigma = reanchor_tolerance_sigma

        # Running sum of values shifted relative to a baseline (x - x0).
        # The raw delta is ~1.7e18 ns, so shifting first keeps sum precision.
        self._baseline = None
        self.sum = 0.0
        self._since_rebuild = 0
        self._reject_run = 0
        self._reject_ref = None
        self.reanchor_count = 0

        # Optional sliding lower-envelope linear skew estimator:
        # delta(t_cam) = theta0 + alpha * t_cam. High-delay samples (OS
        # jitter) sit above the lower envelope and do not pull the line.
        self.use_lower_envelope = bool(use_lower_envelope)
        self.min_envelope_points = max(2, int(min_envelope_points))
        self.min_skew_span_s = max(0.0, float(min_skew_span_s))
        self.max_skew_ppm = float(max_skew_ppm)
        self._envelope_points = collections.deque(maxlen=size)
        self._env_t_ref = None
        self._env_y_ref = 0.0
        self._env_intercept = 0.0
        self._env_slope_ns_per_s = 0.0
        self._env_last_t = None
        self._env_seq = 0
        # Residual of the last lower-envelope sample above the fitted line.
        self.last_residual_ns = 0.0
        self._env_reject_run = 0
        self._env_reject_ref = None

    @property
    def skew(self):
        r"""Return the relative clock skew alpha (delta_ns per t_ns)."""
        if not self.use_lower_envelope:
            return 0.0
        return self._env_slope_ns_per_s / 1e9

    @property
    def skew_ppm(self):
        r"""Return the estimated relative clock skew in parts per million."""
        if not self.use_lower_envelope:
            return 0.0
        return self._env_slope_ns_per_s / 1e3

    def estimate_ns(self, t_cam=None):
        r"""Return the estimated offset in ns at camera time ``t_cam``."""
        if not self.use_lower_envelope or self._env_t_ref is None:
            return 0.0
        query_t = self._env_last_t if t_cam is None else t_cam
        x_s = (query_t - self._env_t_ref) / 1e9
        return (
            self._env_y_ref
            + self._env_intercept
            + self._env_slope_ns_per_s * x_s
        )

    def _fit_lower_envelope(self):
        r"""Build the lower convex hull and fit a line to its vertices."""
        pts = sorted(self._envelope_points, key=lambda point: point[0])
        if not pts:
            self._env_t_ref = None
            self._env_intercept = 0.0
            self._env_slope_ns_per_s = 0.0
            return

        hull = []
        for t, y in pts:
            if hull and t == hull[-1][0]:
                if y >= hull[-1][1]:
                    continue
                hull.pop()
            while len(hull) >= 2:
                t1, y1 = hull[-2]
                t2, y2 = hull[-1]
                # Lower hull keeps increasing slopes. Remove the middle
                # point when the new slope is not larger.
                if (y2 - y1) * (t - t2) >= (y - y2) * (t2 - t1):
                    hull.pop()
                else:
                    break
            hull.append((t, y))

        t_ref, y_ref = hull[0]
        t_last = hull[-1][0]
        span_s = (t_last - t_ref) / 1e9
        self._env_t_ref = t_ref
        self._env_y_ref = y_ref

        if (
            len(pts) < self.min_envelope_points
            or span_s < self.min_skew_span_s
            or len(hull) < 2
        ):
            # Too little time span for a stable slope: use a constant
            # lower-envelope level (mean of hull points).
            self._env_slope_ns_per_s = 0.0
            self._env_intercept = sum(
                float(y - y_ref) for _, y in hull
            ) / len(hull)
            return

        xs = [(t - t_ref) / 1e9 for t, _ in hull]
        ys = [float(y - y_ref) for _, y in hull]
        n = len(hull)
        mx = sum(xs) / n
        my = sum(ys) / n
        denom = sum((x - mx) ** 2 for x in xs)
        if denom > 0.0:
            slope = sum(
                (x - mx) * (y - my) for x, y in zip(xs, ys)
            ) / denom
        else:
            slope = 0.0
        limit = self.max_skew_ppm * 1e3  # ns per second
        slope = max(-limit, min(limit, slope))
        self._env_slope_ns_per_s = slope
        self._env_intercept = my - slope * mx

    def update(self, value, t_cam=None):
        r"""Add a sample and apply outlier rejection or envelope fitting.

        Args:
            value (float): New value, usually a clock delta in nanoseconds.
            t_cam (float | int | None, optional): Camera timestamp in
                nanoseconds for the lower-envelope skew estimator. Ignored
                by the moving-average mode. Default: ``None``.

        Returns:
            bool: ``True`` if the value was accepted, ``False`` if it was
            rejected as an outlier.
        """
        if self.use_lower_envelope:
            if t_cam is None:
                t_cam = self._env_seq
                self._env_seq += 1
            self._env_last_t = t_cam
            limit = self.outlier_threshold * self.min_std_ns
            residual = None
            if self._env_t_ref is not None:
                residual = float(value) - self.estimate_ns(t_cam)
            if not self.use_outlier_rejection:
                self._envelope_points.append((t_cam, value))
                self._fit_lower_envelope()
                self.last_residual_ns = residual if residual is not None else 0.0
                return True
            if residual is None or (-limit <= residual <= limit):
                self._envelope_points.append((t_cam, value))
                self._fit_lower_envelope()
                self.last_residual_ns = residual if residual is not None else 0.0
                self._env_reject_run = 0
                self._env_reject_ref = None
                return True

            # A stable run of large residuals means the clock level moved.
            # Re-anchor in either direction instead of letting one outlier
            # pull the lower hull down.
            if self.max_consecutive_rejections and self.max_consecutive_rejections > 0:
                tolerance = max(
                    self.reanchor_tolerance_sigma * self.min_std_ns, 1.0
                )
                if (
                    self._env_reject_ref is None
                    or abs(residual - self._env_reject_ref) > tolerance
                ):
                    self._env_reject_ref = residual
                    self._env_reject_run = 0
                self._env_reject_run += 1
                if self._env_reject_run >= self.max_consecutive_rejections:
                    self.reset(value, t_cam=t_cam)
                    self.reanchor_count += 1
                    return True
            self.last_residual_ns = residual
            return False

        # If we disabled rejection for ablation, just accept everything
        if not self.use_outlier_rejection:
            self._append_value(value)
            return True

        n = len(self.data)
        if n == 0:
            self._append_value(value)
            return True

        # Rolling median and MAD over the accepted window. A sorted list of
        # up to `size` values costs microseconds at camera frame rates.
        window = sorted(self.data)
        if n % 2:
            median = window[n // 2]
        else:
            median = 0.5 * (window[n // 2 - 1] + window[n // 2])
        deviations = sorted(abs(x - median) for x in self.data)
        if n % 2:
            mad = deviations[n // 2]
        else:
            mad = 0.5 * (deviations[n // 2 - 1] + deviations[n // 2])

        effective_sigma = max(1.4826 * mad, self.min_std_ns)
        if abs(value - median) > self.outlier_threshold * effective_sigma:
            if self.max_consecutive_rejections and self.max_consecutive_rejections > 0:
                tolerance = max(
                    self.reanchor_tolerance_sigma * effective_sigma, 1.0
                )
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

    def reset(self, value=None, t_cam=None):
        r"""Drop all history and start a new baseline.

        Use this after a clock step. When ``value`` is given, the filter
        immediately accepts that value as the first sample of the new level.
        In lower-envelope mode, pass ``t_cam`` so the first sample uses the
        real camera timestamp instead of a synthetic sequence number.

        Args:
            value (float, optional): First value of the new baseline.
                Default: ``None``.
            t_cam (float | int | None, optional): Camera timestamp in
                nanoseconds for lower-envelope mode. Default: ``None``.
        """
        self.data.clear()
        self._baseline = None
        self.sum = 0.0
        self._since_rebuild = 0
        self._reject_run = 0
        self._reject_ref = None
        self._envelope_points.clear()
        self._env_t_ref = None
        self._env_intercept = 0.0
        self._env_slope_ns_per_s = 0.0
        self._env_last_t = None
        self.last_residual_ns = 0.0
        self._env_reject_run = 0
        self._env_reject_ref = None
        if value is not None:
            if self.use_lower_envelope:
                if t_cam is None:
                    t_cam = self._env_seq
                self._envelope_points.append((t_cam, value))
                self._env_last_t = t_cam
                self._env_seq += 1
                self._fit_lower_envelope()
            else:
                self._append_value(value)

    def _rebuild(self):
        r"""Rebuild the running sums from the current window."""
        self._baseline = self.data[0] if self.data else None
        if self._baseline is None:
            self.sum = 0.0
            self._since_rebuild = 0
            return
        shifted = [x - self._baseline for x in self.data]
        self.sum = sum(shifted)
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

        self.data.append(value)
        shifted = value - self._baseline
        self.sum += shifted
        self._since_rebuild += 1

        # Periodically rebuild from scratch to prevent baseline drift
        if self._since_rebuild >= 100:
            self._rebuild()

    def mean(self, t_cam=None):
        r"""Return the current offset estimate as a float.

        In lower-envelope mode this is the fitted line value at ``t_cam``
        (or at the last camera time when ``t_cam`` is ``None``).

        Args:
            t_cam (float | int | None, optional): Query camera timestamp
                for the lower-envelope estimator. Default: ``None``.

        Returns:
            float: Offset estimate, or ``0.0`` when the window is empty.
        """
        if self.use_lower_envelope:
            if self._env_last_t is None:
                return 0.0
            return self.estimate_ns(t_cam)
        if not self.data:
            return 0.0
        return self._baseline + (self.sum / len(self.data))

    def mean_ns(self, t_cam=None):
        r"""Return the current offset estimate rounded to nanoseconds.

        Integer rounding avoids the float64 precision loss at epoch-sized
        nanosecond values.

        Args:
            t_cam (float | int | None, optional): Query camera timestamp
                for the lower-envelope estimator. Default: ``None``.

        Returns:
            int: Offset estimate rounded to whole nanoseconds.
        """
        if self.use_lower_envelope:
            if self._env_last_t is None:
                return 0
            return round(self.estimate_ns(t_cam))
        if not self.data:
            return 0
        return self._baseline + round(self.sum / len(self.data))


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
