r"""Native linuxpy V4L2 LWIR camera handler with kernel timestamps."""
from __future__ import annotations

import logging
import select
import time

try:
    import cv2
except Exception:  # pragma: no cover - hardware dependency
    cv2 = None
import numpy as np
from linuxpy.video.device import BufferType, Device, VideoCapture

from ...utils.common import MovingAverageWithOutlierRejection, TimeKeeper

logger = logging.getLogger(__name__)


class LwirCameraHandler:
    r"""LWIR/V4L2 camera handler using the V4L2 buffer timestamp.

    Important:
        V4L2 timestamps are not necessarily Unix timestamps.
        When the driver reports CLOCK_MONOTONIC, the handler converts that
        monotonic timestamp into the Unix epoch using a one-time
        clock-domain offset.

    The kernel capture timestamp is already in the session epoch clock. The
    handler never adds the delivery-latency filter to frame timestamps.

    Args:
        max_fps_limit (float | None, optional): Maximum capture rate.
            ``None`` means free-run. Default: ``None``.
        offset_avg_size (int, optional): Window size of the delivery latency
            filter. Default: ``200``.
        calibration_frames (int, optional): Number of frames used to measure
            delivery latency at open. Default: ``10``.
        use_outlier_rejection (bool, optional): Enable outlier rejection in
            the latency filter. Default: ``True``.
        camera_index (int, optional): V4L2 device number. Default: ``0``.
        use_lower_envelope (bool, optional): Use the sliding lower-envelope
            linear estimator for delivery latency. Default: ``False``.
        read_timeout_s (float, optional): Poll timeout per frame read in
            seconds. Must be non-negative. Default: ``0.2``.

    Raises:
        ValueError: If ``offset_avg_size`` is not a positive integer or
            ``calibration_frames`` is less than 1.

    Attributes:
        camera (linuxpy.video.device.Device): Open V4L2 device.
        capture (linuxpy.video.device.VideoCapture): Frame iterator.
        offset_avg (MovingAverageWithOutlierRejection): Delivery latency
            filter in nanoseconds.
        last_timestamp_ns (int | None): Last frame capture time in Unix
            epoch nanoseconds.

    Example:
        >>> cam = LwirCameraHandler(camera_index=0, calibration_frames=2)
        >>> ok, image = cam.read()
        >>> cam.close()
    """

    V4L2_TIMESTAMP_MONOTONIC = 0x2000
    # Some drivers (and vendor kernels) report a monotonic clock under a
    # different timestamp-type value. Treat these as monotonic too.
    V4L2_TIMESTAMP_MONOTONIC_RAW = 0x4000
    MONOTONIC_TIMESTAMP_FLAGS = (0x2000, 0x4000)
    V4L2_TIMESTAMP_MASK = 0xE000
    V4L2_TSTAMP_SRC_MASK = 0x70000
    V4L2_TSTAMP_SRC_SOE = 0x10000

    # The V4L2 buffer timestamp is already the kernel capture time in epoch
    # nanoseconds. Do not add the delivery-latency filter to it.
    timestamps_pre_synced = True
    arrival_time_stamping = False

    def __init__(
        self,
        max_fps_limit=None,
        offset_avg_size=200,
        calibration_frames=10,
        use_outlier_rejection=True,
        camera_index=0,
        use_lower_envelope=False,
        read_timeout_s=0.2,
    ):
        r"""Initialize LWIR settings (see class docstring for parameters)."""
        if (
            isinstance(offset_avg_size, bool)
            or not isinstance(offset_avg_size, int)
            or offset_avg_size <= 0
        ):
            raise ValueError("offset_avg_size must be a positive integer")
        if (
            isinstance(calibration_frames, bool)
            or not isinstance(calibration_frames, int)
            or calibration_frames < 1
        ):
            raise ValueError("calibration_frames must be at least 1")
        self.camera_index = camera_index
        self.use_lower_envelope = bool(use_lower_envelope)
        self.fps_limit = max_fps_limit
        self.read_timeout_s = max(0.0, float(read_timeout_s))

        # Delivery-latency filter (userspace read time minus kernel capture
        # time). It is delivery latency in camera.csv, never added to timestamps.
        self.offset_avg = MovingAverageWithOutlierRejection(
            size=offset_avg_size,
            use_outlier_rejection=use_outlier_rejection,
            use_lower_envelope=self.use_lower_envelope,
        )

        # V4L2 timestamp -> Unix epoch conversion
        self._clock_offset_ns = None
        self._clock_offset_anchor_ns = None

        # Last frame timestamp in Unix epoch nanoseconds
        self.last_timestamp_ns = None
        # Host time right after the frame leaves the kernel queue, before
        # any software decoding or color conversion.
        self.last_read_sys_ns = None

        self.camera = Device.from_id(camera_index)
        self.capture = None
        self._started = False
        try:
            self.camera.open()
            logger.info(
                "LWIR V4L2 camera opened: /dev/video%s",
                camera_index,
            )

            self.capture = VideoCapture(self.camera)

            # Keep the camera's currently selected format.
            # Do not force a format here unless you already know
            # exactly which format the LWIR device requires. Streaming is
            # started by start() at recording start, so the kernel buffers
            # do not fill with stale frames during a start delay.

            # Query the format once; do not call ioctl on every frame.
            self._format = self.camera.get_format(BufferType.VIDEO_CAPTURE)
            self._width = int(self._format.width)
            self._height = int(self._format.height)
            self._pixelformat = str(self._format.pixelformat)

            logger.info(
                "LWIR V4L2 format: %s",
                self._format,
            )

        except Exception:
            self.close()
            raise

        # Calibration runs at recording start, after the GPS wait and delay.
        self.calibration_frames = calibration_frames
        card = None
        driver = None
        bus_info = None
        try:
            dev_info = getattr(self.camera, "info", None)
            if dev_info is not None:
                card = getattr(dev_info, "card", None)
                driver = getattr(dev_info, "driver", None)
                bus_info = getattr(dev_info, "bus_info", None)
        except Exception:
            pass
        self.device_info = {
            "backend": "v4l2",
            "camera_index": camera_index,
            "device": f"/dev/video{camera_index}",
            "card": card,
            "driver": driver,
            "bus_info": bus_info,
            "serial": None,
            "model": card,
            "firmware_version": None,
            "width": int(self._width),
            "height": int(self._height),
            "pixel_format": self._pixelformat,
            "timestamp_tick_frequency_hz": None,
        }

    def hardware_info(self):
        r"""Return LWIR V4L2 camera information for the run manifest."""
        return dict(getattr(self, "device_info", {}) or {})

    def start(self):
        r"""Start V4L2 streaming (VIDIOC_STREAMON) when it is not active."""
        if self.capture is not None and not self._started:
            self.capture.__enter__()
            self._started = True

    def reset_offset(self):
        r"""Clear the delivery-latency filter for a new recording."""
        self.offset_avg.reset()

    def _device_fd(self):
        r"""Return a pollable file descriptor for the V4L2 device, or None."""
        for name in ("fileno", "fd"):
            attr = getattr(self.camera, name, None)
            if callable(attr):
                try:
                    return int(attr())
                except Exception:
                    pass
            elif isinstance(attr, int):
                return attr
        return None

    def _wait_for_frame(self, timeout):
        r"""Wait until a frame is ready. Return True when a read can run.

        When the device has no pollable descriptor, return True so the
        caller keeps the original blocking behaviour.
        """
        fd = self._device_fd()
        if fd is None:
            return True
        try:
            ready, _, _ = select.select([fd], [], [], timeout)
        except (OSError, ValueError):
            return True
        return bool(ready)

    # ------------------------------------------------------------------
    # Timestamp handling
    # ------------------------------------------------------------------

    @property
    def timestamp_domain(self):
        r"""Name of the timestamp domain.

        Returns:
            str: Always ``"v4l2_epoch"``.
        """
        return "v4l2_epoch"

    @property
    def timestamp_source(self):
        r"""Describe the timestamp source.

        Returns:
            str: Always ``"v4l2_capture_timestamp"``.
        """
        return "v4l2_capture_timestamp"

    @staticmethod
    def _timeval_to_ns(timestamp):
        r"""Convert a V4L2 timeval-like object into nanoseconds.

        ``linuxpy`` exposes the native ``v4l2_buffer`` timestamp through
        ``frame.buff.timestamp``.

        Args:
            timestamp: Object with ``tv_sec`` and ``tv_usec`` attributes.

        Returns:
            int: Time value in nanoseconds.
        """
        return int(timestamp.tv_sec) * 1_000_000_000 + int(timestamp.tv_usec) * 1_000

    def _v4l2_timestamp_to_epoch_ns(self, frame):
        r"""Convert a V4L2 buffer timestamp to Unix epoch nanoseconds.

        For ``CLOCK_MONOTONIC``::

            epoch_ns = v4l2_monotonic_ns + anchored_epoch_ns - monotonic_ns

        The clock-domain offset is sampled once from :class:`TimeKeeper`, so
        an NTP step during the recording cannot move the frame timestamps.

        Args:
            frame: V4L2 buffer frame with ``frame.buff.timestamp`` and
                ``frame.buff.flags``.

        Returns:
            int: Capture time in Unix epoch nanoseconds.
        """
        buff = frame.buff
        raw_ts = self._timeval_to_ns(buff.timestamp)
        flags = int(buff.flags)

        if (flags & self.V4L2_TIMESTAMP_MASK) in self.MONOTONIC_TIMESTAMP_FLAGS:
            anchor_ns = TimeKeeper.anchor_id()
            if (
                self._clock_offset_ns is None
                or self._clock_offset_anchor_ns != anchor_ns
            ):
                # Sample the wall/monotonic offset over several short spans.
                # The midpoint brackets any OS preemption between calls.
                best_span = None
                best_offset = None
                for _ in range(7):
                    mono_before = time.monotonic_ns()
                    wall_ns = TimeKeeper.get_time_ns()
                    mono_after = time.monotonic_ns()
                    span = mono_after - mono_before
                    offset = wall_ns - (mono_before + mono_after) // 2
                    if best_span is None or span < best_span:
                        best_span = span
                        best_offset = offset
                self._clock_offset_ns = best_offset
                self._clock_offset_anchor_ns = anchor_ns

            return raw_ts + self._clock_offset_ns

        # Driver uses REALTIME / unknown timestamp domain.
        #
        # For UNKNOWN, the kernel documentation says the timestamp
        # source is driver-dependent. We treat it as realtime here,
        # which is preferable to inventing an offset.
        return raw_ts

    def read(self, decode=True):
        r"""Read one V4L2 frame and convert it to NumPy.

        Args:
            decode (bool, optional): Decode the frame to a NumPy image.
                When ``False`` the frame is drained without decoding and
                the image is ``None``. Default: ``True``.

        Returns:
            tuple[bool, numpy.ndarray | None]: ``(True, image)`` on success.
            ``(False, None)`` when no frame is available or acquisition
            fails. The timestamp for the returned image is stored in
            :attr:`last_timestamp_ns`.
        """
        if self.capture is None or not self._started:
            return False, None
        try:
            if not self._wait_for_frame(self.read_timeout_s):
                return False, None
            frame = next(self.capture)
            self.last_read_sys_ns = TimeKeeper.get_time_ns()

            self.last_timestamp_ns = self._v4l2_timestamp_to_epoch_ns(frame)

            if not decode:
                return True, None

            image = self._frame_to_numpy(frame)

            return True, image

        except StopIteration:
            return False, None

        except Exception as e:
            logger.warning(
                "[LWIR] V4L2 frame acquisition error: %s",
                e,
            )
            return False, None

    # ------------------------------------------------------------------
    # Frame conversion
    # ------------------------------------------------------------------

    def _frame_to_numpy(self, frame):
        r"""Convert a V4L2 frame to the NumPy form used by the app.

        The conversion depends on the negotiated pixel format. It supports
        MJPEG, YUYV, 8-bit grayscale, 16-bit grayscale, and big-endian
        16-bit grayscale.

        Args:
            frame: V4L2 frame with a ``data`` buffer.

        Returns:
            numpy.ndarray: Decoded image array.

        Raises:
            RuntimeError: If the pixel format is unsupported or an MJPEG
                frame cannot be decoded.
        """

        width = self._width
        height = self._height
        pixelformat = self._pixelformat

        data = frame.data

        # --------------------------------------------------------------
        # MJPEG
        # --------------------------------------------------------------
        if "MJPG" in pixelformat or "JPEG" in pixelformat:
            encoded = np.frombuffer(data, dtype=np.uint8)

            image = cv2.imdecode(
                encoded,
                cv2.IMREAD_UNCHANGED,
            )

            if image is None:
                raise RuntimeError("Could not decode LWIR MJPEG frame")

            return image

        # --------------------------------------------------------------
        # YUYV
        # --------------------------------------------------------------
        bytes_per_line = int(getattr(self._format, "bytesperline", 0) or 0)

        if "YUYV" in pixelformat:
            row_bytes = bytes_per_line or width * 2
            raw = np.frombuffer(
                data,
                dtype=np.uint8,
                count=height * row_bytes,
            ).reshape(height, row_bytes)
            if row_bytes != width * 2:
                raw = raw[:, :width * 2]
            raw = np.ascontiguousarray(raw).reshape(height, width, 2)

            return cv2.cvtColor(
                raw,
                cv2.COLOR_YUV2BGR_YUYV,
            )

        # --------------------------------------------------------------
        # 16-bit grayscale (must be checked before 8-bit "GREY")
        # --------------------------------------------------------------
        if any(x in pixelformat for x in ("Y16", "GREY16", "Y16_BE")):
            # Copy: the V4L2 mmap buffer is reused by the driver.
            row_bytes = bytes_per_line or width * 2
            # One copy is enough: the V4L2 mmap buffer is reused. The
            # copied uint8 rows are contiguous, so the uint16 view is safe.
            image = np.frombuffer(
                data,
                dtype=np.uint8,
                count=height * row_bytes,
            ).reshape(height, row_bytes)[:, :width * 2].copy()
            image = image.view(np.uint16).reshape(height, width)

            if "BE" in pixelformat:
                image = image.byteswap()

            return image

        # --------------------------------------------------------------
        # 8-bit grayscale
        # --------------------------------------------------------------
        if any(x in pixelformat for x in ("GREY", "GRAY", "Y8")):
            # Copy: the V4L2 mmap buffer is reused by the driver.
            row_bytes = bytes_per_line or width
            raw = np.frombuffer(
                data,
                dtype=np.uint8,
                count=height * row_bytes,
            ).reshape(height, row_bytes)
            return raw[:, :width].copy()

        raise RuntimeError(
            f"Unsupported LWIR V4L2 pixel format: {pixelformat}"
        )

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate_offset(self, n=10, stop_event=None):
        r"""Measure the delivery latency of frames at open.

        The measured delta is userspace read time minus kernel capture time.
        It is used for ``camera.csv`` only. Frames are drained until each
        pacing deadline, so old driver frames never bias the latency.

        Args:
            n (int, optional): Number of frames to measure. Default: ``10``.
            stop_event (threading.Event | None, optional): When set, the
                calibration stops early. Default: ``None``.
        """
        logger.info(
            "[thermalCamera] Calibrating V4L2 timestamp offset "
            "using %d frames...",
            n,
        )

        self.start()
        period = 1.0 / self.fps_limit if self.fps_limit else 0.0
        next_t = time.monotonic()

        counter = 0
        attempts = 0
        max_attempts = max(n * 10, 50)

        while counter < n and attempts < max_attempts:
            if stop_event is not None and stop_event.is_set():
                break
            attempts += 1
            ret, _ = self.read()

            if not ret:
                time.sleep(0.01)
                continue

            cam_ns = self.last_timestamp_ns
            sys_ns = (
                self.last_read_sys_ns
                if self.last_read_sys_ns is not None
                else TimeKeeper.get_time_ns()
            )

            delta = sys_ns - cam_ns

            self.offset_avg.update(delta, t_cam=cam_ns)
            counter += 1

            if period:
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
                "[thermalCamera] V4L2 calibration ended after %d/%d frames",
                counter,
                n,
            )

        logger.info(
            "[thermalCamera] V4L2 timestamp calibration finished; "
            "offset_avg=%s",
            self.offset_avg.mean(),
        )

    # ------------------------------------------------------------------
    # Synchronization
    # ------------------------------------------------------------------

    def get_synced_ts(self, cam_ns):
        r"""Convert a capture timestamp to session seconds.

        Args:
            cam_ns (int): Kernel capture time in Unix epoch nanoseconds.

        Returns:
            float: Session time in seconds.
        """
        # cam_ns is already in the session epoch clock. offset_avg holds the
        # delivery latency only, so it must not be added here.
        return cam_ns / 1e9

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self):
        r"""Stop the V4L2 capture and close the device."""
        if self.capture is not None and self._started:
            try:
                self.capture.__exit__(None, None, None)
            except Exception:
                pass
        self._started = False

        try:
            self.camera.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
