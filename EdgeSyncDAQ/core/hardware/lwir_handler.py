import time
import logging
import cv2
from ...utils.common import MovingAverageWithOutlierRejection, TimeKeeper

logger = logging.getLogger(__name__)


class LwirCameraHandler:
    """
    LWIR thermal camera handler for the OpenCV/V4L2 backend.

    Each frame is timestamped in one clock domain for the whole session:

    * ``pos_msec``: CAP_PROP_POS_MSEC (stream clock). Used while it advances
      on every frame.
    * ``monotonic``: time.monotonic_ns() at frame read minus the time at
      camera open.

    Each domain has its own offset filter. Deltas from different domains are
    never mixed in one filter.
    """

    POS_MSEC_DOMAIN = "pos_msec"
    MONOTONIC_DOMAIN = "monotonic"

    def __init__(self, max_fps_limit=None, offset_avg_size=200, calibration_frames=10, use_outlier_rejection=True):

        # Hardcode the known good video node
        camera_index = 0
        self.fps_limit = max_fps_limit

        self.camera = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)

        if not self.camera.isOpened():
            logger.error(f"Error: Could not open thermal camera at index {camera_index}")
        else:
            logger.info("Thermal camera opened successfully!")

        # Timestamp state
        self.last_timestamp_ns = None
        self._last_ts_in_domain = None
        self._last_pos_ns = None
        # Monotonic reference taken at open, used for the monotonic domain.
        self._open_mono_ns = time.monotonic_ns()
        self._domain = None

        # One filter per clock domain so the two domains never mix.
        self._offset_avgs = {
            self.POS_MSEC_DOMAIN: MovingAverageWithOutlierRejection(
                size=offset_avg_size,
                use_outlier_rejection=use_outlier_rejection,
            ),
            self.MONOTONIC_DOMAIN: MovingAverageWithOutlierRejection(
                size=offset_avg_size,
                use_outlier_rejection=use_outlier_rejection,
            ),
        }

        self.calibrate_offset(calibration_frames)

    @property
    def offset_avg(self):
        """Offset filter of the active timestamp domain."""
        return self._offset_avgs[self._domain or self.MONOTONIC_DOMAIN]

    @property
    def timestamp_domain(self):
        return self._domain

    def read(self):
        """
        Read one frame. Returns (ret, image).
        The frame timestamp is stored in self.last_timestamp_ns.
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
        """Return the frame timestamp in one clock domain."""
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

        domain_changed = False
        if self._domain is None:
            self._domain = self.POS_MSEC_DOMAIN if pos_valid else self.MONOTONIC_DOMAIN
            domain_changed = True
            logger.info(f"[LWIR] Timestamp domain: {self._domain}")
        elif self._domain == self.POS_MSEC_DOMAIN and not pos_valid:
            # POS_MSEC stopped advancing (or is not supported). Stay in the
            # monotonic domain for the rest of the session.
            self._domain = self.MONOTONIC_DOMAIN
            domain_changed = True
            logger.warning("[LWIR] POS_MSEC is not usable; switching to monotonic timestamp domain")

        if self._domain == self.POS_MSEC_DOMAIN:
            cam_ns = raw_pos_ns
        else:
            cam_ns = time.monotonic_ns() - self._open_mono_ns

        # Guarantee strictly increasing timestamps inside the active domain.
        if domain_changed:
            self._last_ts_in_domain = None
        if self._last_ts_in_domain is not None and cam_ns <= self._last_ts_in_domain:
            cam_ns = self._last_ts_in_domain + 1
        self._last_ts_in_domain = cam_ns
        return cam_ns

    def calibrate_offset(self, n=10):
        logger.info(f"[Camera] Calibrating camera timestamp offset using {n} frames... (will be calibrated actively during data collection)")

        sleep_time = 0  # to limit camera fps by using sleep function.
        if self.fps_limit:
            sleep_time = 1 / self.fps_limit

        counter = 0
        attempts = 0
        max_attempts = max(n * 10, 50)

        while self.camera.isOpened() and counter < n and attempts < max_attempts:
            attempts += 1
            ret, _ = self.read()
            if ret:
                sys_ns = TimeKeeper.get_time_ns()
                cam_ns = self.last_timestamp_ns
                delta = sys_ns - cam_ns
                self.offset_avg.update(delta)
                counter += 1

            if self.fps_limit:  # it's simulate FPS for camera in free run mode
                time.sleep(sleep_time)

        if counter < n:
            logger.warning(
                f"[thermalCamera] Calibration ended after {counter}/{n} frames"
            )
        logger.info(f"[thermalCamera] Initial offset calibration finished; offset_avg={self.offset_avg.mean()}")

    def get_synced_ts(self, cam_ns):
        return (cam_ns + self.offset_avg.mean_ns()) / 1e9

    def close(self):
        try:
            self.camera.release()
        except Exception:
            pass


if __name__ == "__main__":
    print("thermal camera detecting ...")
    print(TimeKeeper.get_time_ns())
    print(TimeKeeper.get_time_ns())
    cam = LwirCameraHandler()
