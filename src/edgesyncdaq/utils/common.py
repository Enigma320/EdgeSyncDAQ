r"""Shared timing, filtering, and low-level helper utilities.

This module contains the session clock (:class:`TimeKeeper`), running-sum
moving averages used for camera clock-offset synchronization, sleep and bit
helpers, and the tail reader for live CSV files.
"""
from __future__ import annotations

import bisect
import collections
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)


class SessionClock:
    r"""Lock-protected session clock state.

    ``TimeKeeper`` keeps one shared instance of this class. Tests and
    standalone code may create their own instance for isolated sessions.
    """

    def __init__(self):
        r"""Create clock state anchored to the current wall time."""
        self._lock = threading.Lock()
        self._wall_anchor_ns = time.time_ns()
        self._perf_anchor_ns = time.perf_counter_ns()

    def reset_anchor(self):
        r"""Anchor the clock to the current wall time with a short span."""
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
        r"""Return anchored time in integer nanoseconds since the Unix epoch."""
        with self._lock:
            wall_anchor = self._wall_anchor_ns
            perf_anchor = self._perf_anchor_ns
        return wall_anchor + (time.perf_counter_ns() - perf_anchor)

    def get_time(self):
        r"""Return anchored time in seconds since the Unix epoch."""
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


def apply_current_thread_scheduling(cores, policy="OTHER", priority=0):
    r"""Apply CPU cores and scheduler policy to the calling thread.

    Args:
        cores (iterable[int]): Allowed CPU core numbers. A handler can use
            one or more cores.
        policy (str, optional): ``"OTHER"``, ``"FIFO"``, or ``"RR"``.
            Default: ``"OTHER"``.
        priority (int, optional): Scheduler priority. ``0`` for ``OTHER``,
            ``1..99`` for ``FIFO`` and ``RR``. Default: ``0``.

    Returns:
        dict: Applied mapping with keys ``cores``, ``policy``, ``priority``,
        ``effective_policy``, ``affinity_applied``, ``realtime_applied``,
        and ``fallback``. A missing permission or unsupported platform is
        recorded and does not raise.
    """
    core_list = sorted({int(core) for core in cores})
    requested_policy = str(policy or "OTHER").upper()
    if requested_policy not in {"OTHER", "FIFO", "RR"}:
        requested_policy = "OTHER"
    requested_priority = int(priority or 0)
    affinity_applied = set_current_thread_affinity(core_list) if core_list else False
    effective_policy = "OTHER"
    realtime_applied = False
    fallback = False
    if requested_policy == "OTHER":
        if hasattr(os, "sched_setscheduler") and hasattr(os, "SCHED_OTHER"):
            try:
                os.sched_setscheduler(
                    0, os.SCHED_OTHER, os.sched_param(0)
                )
                effective_policy = "OTHER"
            except (OSError, ValueError):
                fallback = True
    elif hasattr(os, "sched_setscheduler"):
        policy_value = {
            "FIFO": getattr(os, "SCHED_FIFO", None),
            "RR": getattr(os, "SCHED_RR", None),
        }.get(requested_policy)
        try:
            if policy_value is None:
                raise OSError("policy unavailable")
            os.sched_setscheduler(
                0, policy_value, os.sched_param(requested_priority)
            )
            effective_policy = requested_policy
            realtime_applied = True
        except (OSError, ValueError):
            fallback = True
            try:
                if hasattr(os, "SCHED_OTHER"):
                    os.sched_setscheduler(
                        0, os.SCHED_OTHER, os.sched_param(0)
                    )
            except (OSError, ValueError):
                pass
    else:
        fallback = requested_policy != "OTHER"
    return {
        "cores": core_list,
        "policy": requested_policy,
        "priority": requested_priority,
        "effective_policy": effective_policy,
        "affinity_applied": bool(affinity_applied),
        "realtime_applied": bool(realtime_applied),
        "fallback": bool(fallback),
    }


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
        r"""Initialize the rolling mean window.

        Args:
            size (int, optional): Maximum samples in the window. Default: ``100``.
        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive integer")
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

    In lower-envelope mode the gate is asymmetric. A residual is accepted
    when ``-max_negative_residual_ns <= residual <= upper_gate``, where
    ``upper_gate`` is ``outlier_threshold`` times the larger of
    ``min_std_ns`` and ``1.4826 * MAD`` over accepted residuals. Negative
    residuals mean the sample arrived earlier than the fitted line, so
    they are accepted down to ``max_negative_residual_ns``. Re-anchoring
    still handles persistent positive level shifts and downward clock
    steps beyond that limit.

    Cost: the accepted values are kept in a sorted list, so each update
    costs O(log n) for the insert and O(n) to build the MAD deviations.
    This is not an O(1) filter; it is cheap at camera frame rates for the
    default window size of 200 samples.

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
        reanchor_tolerance_sigma (float, optional): Kept for API
            compatibility. The current re-anchor rule counts every
            consecutive rejected value, so OS jitter cannot break a real
            clock-step run. Default: ``4.0``.
        max_negative_residual_ns (float, optional): Largest negative
            residual accepted in lower-envelope mode, in nanoseconds.
            Default: ``1e9``.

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
                 max_skew_ppm=5000.0,
                 max_negative_residual_ns=1_000_000_000.0):
        r"""Initialize the offset filter (see class docstring for parameters)."""
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive integer")
        self.size = size
        self.data = collections.deque(maxlen=size)
        self._sorted = []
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
        self._reject_values = collections.deque(
            maxlen=max(1, int(max_consecutive_rejections or 1))
        )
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
        self._env_y_ref = 0  # exact int; never cast epoch ns through float
        self._env_intercept = 0.0
        self._env_slope_ns_per_s = 0.0
        self._env_last_t = None
        self._env_seq = 0
        # Residual of the last lower-envelope sample above the fitted line.
        self.last_residual_ns = 0.0
        self._env_reject_run = 0
        self._env_reject_ref = None
        self._env_reject_values = collections.deque(
            maxlen=max(1, int(max_consecutive_rejections or 1))
        )
        self._env_accept_residuals = collections.deque(maxlen=size)
        # Negative residuals (clock level moves down) are accepted up to
        # this limit. Upward jitter is gated from observed residual spread.
        self.max_negative_residual_ns = float(max_negative_residual_ns)

    @staticmethod
    def _median_mad(values):
        ordered = sorted(values)
        n = len(ordered)
        if n == 0:
            return 0.0, 0.0
        if n % 2:
            med = ordered[n // 2]
        else:
            med = 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
        deviations = sorted(abs(v - med) for v in ordered)
        if n % 2:
            mad = deviations[n // 2]
        else:
            mad = 0.5 * (deviations[n // 2 - 1] + deviations[n // 2])
        return med, mad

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

    @property
    def slope_ns_per_s(self):
        r"""Return the lower-envelope slope in ns per second of x."""
        if not self.use_lower_envelope:
            return 0.0
        return self._env_slope_ns_per_s

    def _envelope_value_ns(self, t_cam):
        r"""Return the integer envelope estimate at camera time ``t_cam``."""
        if not self.use_lower_envelope or self._env_t_ref is None:
            return 0
        x_s = (t_cam - self._env_t_ref) / 1e9
        residual = self._env_intercept + self._env_slope_ns_per_s * x_s
        # Keep the epoch-scale part as an exact int. Casting it through
        # float64 quantizes non-round epoch timestamps by up to 256 ns.
        return int(self._env_y_ref) + int(round(residual))

    def estimate_ns(self, t_cam=None):
        r"""Return the estimated offset in ns at camera time ``t_cam``.

        The estimate is formed as an exact integer part plus a small
        residual. This avoids float64 rounding of epoch-scale values.

        Args:
            t_cam (int | None, optional): Camera timestamp in ``ns``;
                ``None`` uses the latest sample. Default: ``None``.

        Returns:
            float: Estimated offset in ``ns``.
        """
        if not self.use_lower_envelope or self._env_t_ref is None:
            return 0.0
        query_t = self._env_last_t if t_cam is None else t_cam
        return float(self._envelope_value_ns(query_t))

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
        self._env_y_ref = int(y_ref) if int(y_ref) == y_ref else y_ref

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
            upper_gate = self.outlier_threshold * self.min_std_ns
            if len(self._env_accept_residuals) >= 2:
                _, mad = self._median_mad(self._env_accept_residuals)
                upper_gate = max(
                    upper_gate, self.outlier_threshold * 1.4826 * mad
                )
            residual = None
            if self._env_t_ref is not None:
                x_s = (t_cam - self._env_t_ref) / 1e9
                fitted = self._env_intercept + self._env_slope_ns_per_s * x_s
                # Subtract epoch-scale values before the float cast so the
                # residual keeps sub-microsecond precision.
                residual = float(value - self._env_y_ref) - fitted
            if not self.use_outlier_rejection:
                self._envelope_points.append((t_cam, value))
                self._fit_lower_envelope()
                self.last_residual_ns = residual if residual is not None else 0.0
                return True
            accepted = residual is None or (
                -self.max_negative_residual_ns <= residual <= upper_gate
            )
            if accepted:
                self._envelope_points.append((t_cam, value))
                self._fit_lower_envelope()
                self.last_residual_ns = residual if residual is not None else 0.0
                if residual is not None:
                    self._env_accept_residuals.append(residual)
                self._env_reject_run = 0
                self._env_reject_ref = None
                self._env_reject_values.clear()
                return True

            # A stable cluster of rejected values means the clock level
            # moved. Jitter with a wide internal spread must not trigger a
            # false re-anchor; re-anchor to the cluster median when the
            # internal MAD is low compared with the step size.
            if self.max_consecutive_rejections and self.max_consecutive_rejections > 0:
                if self._env_reject_ref is None:
                    self._env_reject_ref = residual
                self._env_reject_run += 1
                self._env_reject_values.append(float(residual))
                if self._env_reject_run >= self.max_consecutive_rejections:
                    med_res, mad_res = self._median_mad(
                        self._env_reject_values
                    )
                    stable = mad_res == 0.0 or (
                        1.4826 * mad_res
                        <= max(0.5 * abs(med_res), 3.0 * self.min_std_ns)
                    )
                    if stable:
                        # Convert the residual median back to a raw value
                        # near this sample's envelope line. Keep the epoch
                        # nanosecond integer exact; float64 cannot represent
                        # every integer near 1.7e18.
                        target = int(value) + int(round(med_res - residual))
                        self.reset(target, t_cam=t_cam)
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

        # Median from the incrementally sorted accepted window. The MAD is
        # computed from the accepted window in O(n log n) time.
        window = self._sorted
        if len(window) != n:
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
                # Count every consecutive rejected value. Re-anchor only
                # when their internal MAD is low compared with the step, so
                # wide OS jitter cannot move the filter to a false level.
                if self._reject_ref is None:
                    self._reject_ref = value
                self._reject_run += 1
                self._reject_values.append(value)
                if self._reject_run >= self.max_consecutive_rejections:
                    med_rej, mad_rej = self._median_mad(self._reject_values)
                    step = abs(med_rej - median)
                    stable = mad_rej == 0.0 or (
                        1.4826 * mad_rej
                        <= max(0.5 * step, 3.0 * self.min_std_ns)
                    )
                    if stable:
                        self.reset(med_rej)
                        self.reanchor_count += 1
                        return True
            # Outlier detected! Reject it and return False
            return False

        self._reject_run = 0
        self._reject_ref = None
        self._reject_values.clear()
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
        self._sorted = []
        self._baseline = None
        self.sum = 0.0
        self._since_rebuild = 0
        self._reject_run = 0
        self._reject_ref = None
        self._reject_values.clear()
        self._envelope_points.clear()
        self._env_t_ref = None
        self._env_y_ref = 0
        self._env_intercept = 0.0
        self._env_slope_ns_per_s = 0.0
        self._env_last_t = None
        self.last_residual_ns = 0.0
        self._env_reject_run = 0
        self._env_reject_ref = None
        self._env_reject_values.clear()
        self._env_accept_residuals.clear()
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
        r"""Rebuild the sorted window and running sums."""
        self._sorted = sorted(self.data)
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
            remove_index = bisect.bisect_left(self._sorted, self.data[0])
            if remove_index < len(self._sorted):
                del self._sorted[remove_index]

        self.data.append(value)
        bisect.insort(self._sorted, value)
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
            query_t = self._env_last_t if t_cam is None else t_cam
            return self._envelope_value_ns(query_t)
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
        ValueError: If ``block_size`` is not a positive integer.
        IndexError: The file is empty or has no complete line.

    Example:
        >>> with open("data/session/imu.csv", "rb") as f:
        ...     line = read_last_line_from(f)
    """
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer")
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
