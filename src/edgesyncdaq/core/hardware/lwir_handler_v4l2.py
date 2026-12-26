r"""Native linuxpy V4L2 LWIR camera handler with kernel timestamps."""

import time
import logging
import cv2
import numpy as np

from linuxpy.video.device import Device, VideoCapture, BufferType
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
    ):
        self.camera_index = camera_index
        self.fps_limit = max_fps_limit

        # Delivery-latency filter (userspace read time minus kernel capture
        # time). It is used for jitter.csv only, never added to timestamps.
        self.offset_avg = MovingAverageWithOutlierRejection(
            size=offset_avg_size,
            use_outlier_rejection=use_outlier_rejection,
        )

        # V4L2 timestamp -> Unix epoch conversion
        self._clock_offset_ns = None

        # Last frame timestamp in Unix epoch nanoseconds
        self.last_timestamp_ns = None

        self.camera = Device.from_id(camera_index)
        self.camera.open()

        logger.info(
            "LWIR V4L2 camera opened: /dev/video%s",
            camera_index,
        )

        self.capture = VideoCapture(self.camera)

        # Keep the camera's currently selected format.
        # Do not force a format here unless you already know
        # exactly which format the LWIR device requires.
        self.capture.__enter__()

        # Query the format once; do not call ioctl on every frame.
        self._format = self.camera.get_format(BufferType.VIDEO_CAPTURE)
        self._width = int(self._format.width)
        self._height = int(self._format.height)
        self._pixelformat = str(self._format.pixelformat)

        logger.info(
            "LWIR V4L2 format: %s",
            self._format,
        )

        self.calibrate_offset(calibration_frames)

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

        if flags & self.V4L2_TIMESTAMP_MONOTONIC:
            if self._clock_offset_ns is None:
                self._clock_offset_ns = (
                    TimeKeeper.get_time_ns() - time.monotonic_ns()
                )

            return raw_ts + self._clock_offset_ns

        # Driver uses REALTIME / unknown timestamp domain.
        #
        # For UNKNOWN, the kernel documentation says the timestamp
        # source is driver-dependent. We treat it as realtime here,
        # which is preferable to inventing an offset.
        return raw_ts

    def read(self):
        r"""Read one V4L2 frame and convert it to NumPy.

        Returns:
            tuple[bool, numpy.ndarray | None]: ``(True, image)`` on success.
            ``(False, None)`` when no frame is available or acquisition
            fails. The timestamp for the returned image is stored in
            :attr:`last_timestamp_ns`.
        """
        try:
            frame = next(self.capture)

            self.last_timestamp_ns = self._v4l2_timestamp_to_epoch_ns(frame)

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
        if "YUYV" in pixelformat:
            raw = np.frombuffer(
                data,
                dtype=np.uint8,
            ).reshape(height, width, 2)

            return cv2.cvtColor(
                raw,
                cv2.COLOR_YUV2BGR_YUYV,
            )

        # --------------------------------------------------------------
        # 8-bit grayscale
        # --------------------------------------------------------------
        if any(x in pixelformat for x in ("GREY", "GRAY", "Y8")):
            return np.frombuffer(
                data,
                dtype=np.uint8,
            ).reshape(height, width)

        # --------------------------------------------------------------
        # 16-bit grayscale
        # --------------------------------------------------------------
        if any(x in pixelformat for x in ("Y16", "GREY16", "Y16_BE")):
            image = np.frombuffer(
                data,
                dtype=np.uint16,
            ).reshape(height, width)

            if "BE" in pixelformat:
                image = image.byteswap()

            return image

        raise RuntimeError(
            f"Unsupported LWIR V4L2 pixel format: {pixelformat}"
        )

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate_offset(self, n=10):
        r"""Measure the delivery latency of frames at open.

        The measured delta is userspace read time minus kernel capture time.
        It is used for ``jitter.csv`` only.

        Args:
            n (int, optional): Number of frames to measure. Default: ``10``.
        """
        logger.info(
            "[thermalCamera] Calibrating V4L2 timestamp offset "
            "using %d frames...",
            n,
        )

        sleep_time = (
            1 / self.fps_limit
            if self.fps_limit
            else 0
        )

        counter = 0
        attempts = 0
        max_attempts = max(n * 10, 50)

        while counter < n and attempts < max_attempts:
            attempts += 1
            ret, _ = self.read()

            if not ret:
                time.sleep(0.01)
                continue

            cam_ns = self.last_timestamp_ns
            sys_ns = TimeKeeper.get_time_ns()

            delta = sys_ns - cam_ns

            self.offset_avg.update(delta)
            counter += 1

            if sleep_time:
                time.sleep(sleep_time)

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
        try:
            self.capture.__exit__(None, None, None)
        except Exception:
            pass

        try:
            self.camera.close()
        except Exception:
            pass
