r"""LWIR thermal camera handler for the OpenCV/V4L2 backend."""
from __future__ import annotations

import logging
import time

try:
    import cv2
except Exception:  # pragma: no cover - hardware dependency
    cv2 = None
from ...utils.common import MovingAverageWithOutlierRejection, TimeKeeper

logger = logging.getLogger(__name__)


class LwirCameraHandler:
    r"""OpenCV LWIR thermal camera handler.

    Each frame is timestamped in one clock domain for the whole session:

    * ``pos_msec``: ``CAP_PROP_POS_MSEC`` (stream clock). Used while it
      advances on every frame.
    * ``monotonic``: ``time.monotonic_ns()`` at frame read minus the time at
      camera open. This is arrival-time stamping, not hardware clock
      synchronization. The timestamp is the time when userspace read the
      frame; it carries no camera capture time.

    Each domain has its own offset filter. Deltas from different domains are
    never mixed in one filter.

    Args:
        max_fps_limit (float | None, optional): Maximum capture rate.
            ``None`` means free-run. Default: ``None``.
        offset_avg_size (int, optional): Window size of the clock offset
            filter. Default: ``200``.
        calibration_frames (int, optional): Number of frames used to
            calibrate the offset at open. Default: ``10``.
        use_outlier_rejection (bool, optional): Enable outlier rejection in
            the offset filter. Default: ``True``.
        camera_index (int, optional): OpenCV/V4L2 camera device number.
            Default: ``0``.
        use_lower_envelope (bool, optional): Use the sliding lower-envelope
            linear estimator instead of the moving average. Default: ``False``.

    Attributes:
        camera (cv2.VideoCapture): Open OpenCV capture object.
        last_timestamp_ns (int | None): Timestamp of the last frame in the
            active clock domain.

    Example:
        >>> cam = LwirCameraHandler(calibration_frames=2)
        >>> ok, frame = cam.read()
        >>> cam.last_timestamp_ns
        >>> cam.close()
    """

    POS_MSEC_DOMAIN = "pos_msec"
    MONOTONIC_DOMAIN = "monotonic"
    # Repeated non-advancing POS_MSEC samples needed before the domain
    # switches permanently to monotonic arrival time.
    POS_MSEC_STALE_LIMIT = 3
    # The camera timestamp needs the offset filter to reach the session clock.
    timestamps_pre_synced = False

    def __init__(self, max_fps_limit=None, offset_avg_size=200, calibration_frames=10, use_outlier_rejection=True,         camera_index=0, use_lower_envelope=False):
        r"""Initialize LWIR settings (see class docstring for parameters)."""
        if (
            isinstance(offset_avg_size, bool)
            or not isinstance(offset_avg_size, int)
            or offset_avg_size < 1
        ):
            raise ValueError("offset_avg_size must be a positive integer")
        if (
            isinstance(calibration_frames, bool)
            or not isinstance(calibration_frames, int)
            or calibration_frames < 1
        ):
            raise ValueError("calibration_frames must be a positive integer")
        self.camera_index = camera_index
        self.use_lower_envelope = bool(use_lower_envelope)
        self.fps_limit = max_fps_limit

        if cv2 is None:
            raise ImportError("cv2 is required for the OpenCV LWIR backend")
        self.camera = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)

        if not self.camera.isOpened():
            logger.error(f"Error: Could not open thermal camera at index {camera_index}")
            try:
                self.camera.release()
            except Exception:
                pass
            raise RuntimeError(
                f"Could not open thermal camera at index {camera_index}"
            )
        else:
            logger.info("Thermal camera opened successfully!")
            # Keep one frame in the driver queue. With a longer queue, a paced
            # read returns old frames that waited in the queue.
            try:
                self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception as e:
                logger.warning(f"[LWIR] Could not set CAP_PROP_BUFFERSIZE: {e}")

        # Timestamp state
        self.last_timestamp_ns = None
        self.last_timestamp_domain = None
        self._last_ts_in_domain = None
        self._last_pos_ns = None
        self._pos_stale_count = 0
        # Monotonic reference taken at open, used for the monotonic domain.
        self._open_mono_ns = time.monotonic_ns()
        self._domain = None

        # One filter per clock domain so the two domains never mix.
        self._offset_avgs = {
            self.POS_MSEC_DOMAIN: MovingAverageWithOutlierRejection(
                size=offset_avg_size,
                use_outlier_rejection=use_outlier_rejection,
                use_lower_envelope=self.use_lower_envelope,
            ),
            self.MONOTONIC_DOMAIN: MovingAverageWithOutlierRejection(
                size=offset_avg_size,
                use_outlier_rejection=use_outlier_rejection,
                use_lower_envelope=self.use_lower_envelope,
            ),
        }

        # Calibration runs at recording start, after the GPS wait and delay.
        self.calibration_frames = calibration_frames
        self.device_info = {
            "backend": "opencv",
            "camera_index": camera_index,
            "serial": None,
            "model": None,
            "firmware_version": None,
            "timestamp_tick_frequency_hz": None,
            "width": None,
            "height": None,
            "fps": None,
        }
        for key, prop in (
            ("width", "CAP_PROP_FRAME_WIDTH"),
            ("height", "CAP_PROP_FRAME_HEIGHT"),
            ("fps", "CAP_PROP_FPS"),
        ):
            prop_id = getattr(cv2, prop, None)
            if prop_id is not None:
                try:
                    value = self.camera.get(prop_id)
                    if value is not None and float(value) > 0:
                        self.device_info[key] = float(value)
                except Exception:
                    pass

    def hardware_info(self):
        r"""Return LWIR camera information for the run manifest."""
        return dict(getattr(self, "device_info", {}) or {})

    @property
    def offset_avg(self):
        r"""Offset filter of the active timestamp domain.

        Returns:
            MovingAverageWithOutlierRejection: Filter for the current domain.
        """
        return self._offset_avgs[self._domain or self.MONOTONIC_DOMAIN]

    @property
    def timestamp_domain(self):
        r"""Name of the active timestamp domain.

        Returns:
            str | None: ``"pos_msec"``, ``"monotonic"``, or ``None`` before
            the first frame.
        """
        return self._domain

    @property
    def arrival_time_stamping(self):
        r"""Whether the timestamp is the userspace arrival time.

        Returns:
            bool: ``True`` when the timestamp is the userspace arrival time.
        """
        return self._domain == self.MONOTONIC_DOMAIN

    @property
    def timestamp_source(self):
        r"""Describe where the frame timestamp comes from.

        Returns:
            str: ``"camera_stream_clock"`` or ``"arrival_time"``.
        """
        if self._domain == self.POS_MSEC_DOMAIN:
            return "camera_stream_clock"
        return "arrival_time"

    def read(self):
        r"""Read one frame from the thermal camera.

        The frame timestamp is stored in ``self.last_timestamp_ns``.

        Returns:
            tuple[bool, numpy.ndarray | None]: ``(ok, image)``. ``ok`` is
            ``False`` and ``image`` is ``None`` on a read error.
        """
        try:
            ret, img = self.camera.read()
        except Exception as e:
            logger.warning(f"[LWIR] Frame read error: {e}")
            return False, None

        if not ret:
            return False, None

        cam_ns = self._get_frame_timestamp_ns()
        self.last_timestamp_ns = cam_ns
        return True, img

    def _get_frame_timestamp_ns(self):
        r"""Return the frame timestamp in one clock domain.

        The method chooses ``pos_msec`` when the stream clock advances on
        every frame. It switches to ``monotonic`` when ``POS_MSEC`` stops
        advancing. It also forces the timestamp to increase by at least 1 ns
        inside the active domain.

        Returns:
            int: Frame timestamp in nanoseconds, in the active domain.
        """
        try:
            pos_msec = self.camera.get(cv2.CAP_PROP_POS_MSEC)
        except Exception:
            pos_msec = 0

        raw_pos_ns = int(pos_msec * 1e6) if pos_msec and pos_msec > 0 else 0
        pos_valid = raw_pos_ns > 0 and (
            self._last_pos_ns is None or raw_pos_ns > self._last_pos_ns
        )
        if pos_valid:
            self._last_pos_ns = raw_pos_ns
            self._pos_stale_count = 0
        else:
            self._pos_stale_count = getattr(self, "_pos_stale_count", 0) + 1

        domain_changed = False
        if self._domain is None:
            self._domain = self.POS_MSEC_DOMAIN if pos_valid else self.MONOTONIC_DOMAIN
            domain_changed = True
            logger.info(f"[LWIR] Timestamp domain: {self._domain}")
        elif (
            self._domain == self.POS_MSEC_DOMAIN
            and not pos_valid
            and self._pos_stale_count >= self.POS_MSEC_STALE_LIMIT
        ):
            # POS_MSEC stopped advancing for several frames (or was never
            # valid). Switch to the monotonic domain once.
            self._domain = self.MONOTONIC_DOMAIN
            domain_changed = True
            logger.warning(
                "[LWIR] POS_MSEC did not advance for %d frames; switching "
                "to monotonic timestamp domain",
                self._pos_stale_count,
            )
            # Seed the monotonic filter so get_synced_ts() does not use an
            # empty filter after the domain switch.
            try:
                cam_ns_seed = time.monotonic_ns() - self._open_mono_ns
                delta_seed = TimeKeeper.get_time_ns() - cam_ns_seed
                self._offset_avgs[self.MONOTONIC_DOMAIN].update(
                    delta_seed, t_cam=cam_ns_seed
                )
            except Exception:
                pass

        if self._domain == self.POS_MSEC_DOMAIN:
            cam_ns = raw_pos_ns if raw_pos_ns > 0 else (self._last_pos_ns or 0)
        else:
            cam_ns = time.monotonic_ns() - self._open_mono_ns

        self.last_timestamp_domain = self._domain

        # Guarantee strictly increasing timestamps inside the active domain.
        if domain_changed:
            self._last_ts_in_domain = None
        if self._last_ts_in_domain is not None and cam_ns <= self._last_ts_in_domain:
            cam_ns = self._last_ts_in_domain + 1
        self._last_ts_in_domain = cam_ns
        return cam_ns

    def calibrate_offset(self, n=10, stop_event=None):
        r"""Estimate the camera-to-session clock offset.

        Args:
            n (int, optional): Number of accepted frames to collect.
                Default: ``10``.
            stop_event (threading.Event | None, optional): When set, the
                calibration stops early. Default: ``None``.
        """
        logger.info(f"[Camera] Calibrating camera timestamp offset using {n} frames... (will be calibrated actively during data collection)")

        period = 1.0 / self.fps_limit if self.fps_limit else 0.0
        next_t = time.monotonic()

        counter = 0
        attempts = 0
        max_attempts = max(n * 10, 50)

        while self.camera.isOpened() and counter < n and attempts < max_attempts:
            if stop_event is not None and stop_event.is_set():
                break
            attempts += 1
            ret, _ = self.read()
            if ret:
                sys_ns = TimeKeeper.get_time_ns()
                cam_ns = self.last_timestamp_ns
                delta = sys_ns - cam_ns
                domain = self._domain or self.MONOTONIC_DOMAIN
                self._offset_avgs[domain].update(delta, t_cam=cam_ns)
                counter += 1

            if period:
                # Drain frames until the next pacing slot instead of sleeping,
                # so the driver queue never holds an old frame.
                next_t += period
                while time.monotonic() < next_t:
                    if stop_event is not None and stop_event.is_set():
                        break
                    ok, _ = self.read()
                    if not ok:
                        time.sleep(0.005)
                if time.monotonic() >= next_t:
                    next_t = time.monotonic()

        if counter < n:
            logger.warning(
                f"[thermalCamera] Calibration ended after {counter}/{n} frames"
            )
        logger.info(f"[thermalCamera] Initial offset calibration finished; offset_avg={self.offset_avg.mean()}")

    def reset_offset(self):
        r"""Clear both clock-domain offset filters.

        Call this at recording start after the session clock is anchored, so
        deltas from a previous session or anchor cannot leak into the new
        recording.
        """
        for offset_filter in self._offset_avgs.values():
            offset_filter.reset()

    def get_synced_ts(self, cam_ns, domain=None):
        r"""Convert a camera timestamp to seconds on the session clock.

        Args:
            cam_ns (int): Camera timestamp in nanoseconds in one timestamp
                domain.
            domain (str | None, optional): Timestamp domain for ``cam_ns``.
                When ``None``, the active domain is used.

        Returns:
            float: Session time in seconds.
        """
        if domain is None:
            domain = self.last_timestamp_domain or self._domain
        if domain is None:
            domain = self.MONOTONIC_DOMAIN
        offset_filter = self._offset_avgs.get(
            domain, self._offset_avgs[self.MONOTONIC_DOMAIN]
        )
        return (cam_ns + offset_filter.mean_ns(t_cam=cam_ns)) / 1e9

    def close(self):
        r"""Release the OpenCV capture."""
        try:
            self.camera.release()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


if __name__ == "__main__":
    print("thermal camera detecting ...")
    print(TimeKeeper.get_time_ns())
    print(TimeKeeper.get_time_ns())
    cam = LwirCameraHandler()
