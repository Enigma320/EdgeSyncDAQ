import time
import logging
import cv2
import numpy as np

from linuxpy.video.device import Device, VideoCapture, BufferType
from ...utils.common import MovingAverageWithOutlierRejection, TimeKeeper


logger = logging.getLogger(__name__)


class LwirCameraHandler:
    """
    LWIR/V4L2 camera handler using the V4L2 buffer timestamp.

    Important:
        V4L2 timestamps are not necessarily Unix timestamps.
        When the driver reports CLOCK_MONOTONIC, we convert that
        monotonic timestamp into the Unix epoch using a one-time
        clock-domain offset.
    """

    V4L2_TIMESTAMP_MONOTONIC = 0x2000
    V4L2_TSTAMP_SRC_MASK = 0x70000
    V4L2_TSTAMP_SRC_SOE = 0x10000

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

    @staticmethod
    def _timeval_to_ns(timestamp):
        """
        Convert V4L2 timeval-like object into nanoseconds.

        linuxpy exposes the native v4l2_buffer timestamp through
        frame.buff.timestamp.
        """
        return int(timestamp.tv_sec) * 1_000_000_000 + int(timestamp.tv_usec) * 1_000

    def _v4l2_timestamp_to_epoch_ns(self, frame):
        """
        Convert the V4L2 buffer timestamp to Unix epoch nanoseconds.

        For CLOCK_MONOTONIC:
            epoch_ns = v4l2_monotonic_ns + anchored_epoch_ns - monotonic_ns

        The clock-domain offset is sampled once from TimeKeeper, so an NTP
        step during the recording cannot move the frame timestamps.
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
        """
        Return:
            (True, image)

        Timestamp for the returned image is available through:
            self.last_timestamp_ns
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
        """
        Convert the V4L2 frame into the NumPy representation expected
        by the rest of the application.

        The exact conversion depends on the negotiated pixel format.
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
        return (cam_ns + self.offset_avg.mean_ns()) / 1e9

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self):
        try:
            self.capture.__exit__(None, None, None)
        except Exception:
            pass

        try:
            self.camera.close()
        except Exception:
            pass