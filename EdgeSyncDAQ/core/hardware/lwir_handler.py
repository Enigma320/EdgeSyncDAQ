import time
import logging
import cv2
from ...utils.common import MovingAverageWithOutlierRejection

logger = logging.getLogger(__name__)


class LwirCameraHandler:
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
        self._last_pos_ns = None
        # Monotonic reference taken at open, used when POS_MSEC is unusable.
        self._open_mono_ns = time.monotonic_ns()

        self.offset_avg = MovingAverageWithOutlierRejection(
            size=offset_avg_size,
            use_outlier_rejection=use_outlier_rejection,
        )

        self.calibrate_offset(calibration_frames)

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
        """Use POS_MSEC when it is sane; otherwise use monotonic time since open."""
        try:
            pos_msec = self.camera.get(cv2.CAP_PROP_POS_MSEC)
        except Exception:
            pos_msec = 0

        raw_pos_ns = int(pos_msec * 1e6) if pos_msec and pos_msec > 0 else 0

        # POS_MSEC = 0 or repeated value means the V4L2 backend is not updating it.
        if raw_pos_ns <= 0 or raw_pos_ns == self._last_pos_ns:
            cam_ns = time.monotonic_ns() - self._open_mono_ns
        else:
            cam_ns = raw_pos_ns
            if self.last_timestamp_ns is not None and cam_ns <= self.last_timestamp_ns:
                cam_ns = time.monotonic_ns() - self._open_mono_ns

        # Guarantee strictly increasing timestamps (unique frame filenames).
        if self.last_timestamp_ns is not None and cam_ns <= self.last_timestamp_ns:
            cam_ns = self.last_timestamp_ns + 1

        self._last_pos_ns = raw_pos_ns if raw_pos_ns > 0 else None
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
                sys_ns = time.time_ns()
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
        return (cam_ns + self.offset_avg.mean_ns()) / 1e9 #converts nanoseconds to seconds time.time()

    def close(self):
        try:
            self.camera.release()
        except Exception:
            pass


if __name__ == "__main__":
    print("thermal camera detecting ...")
    print(time.time_ns())
    print(time.time_ns())
    cam = LwirCameraHandler()
