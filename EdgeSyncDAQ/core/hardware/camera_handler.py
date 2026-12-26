r"""Basler monochrome camera driver, clock sync, and auto exposure."""

from pypylon import pylon
import time
import logging
from ...utils.common import MovingAverageWithOutlierRejection, TimeKeeper
from ...utils.sensory import set_exposure, set_gain
import numpy as np

logger = logging.getLogger(__name__)


class CameraHandler:
    r"""Basler monochrome camera handler.

    The handler opens the first Basler camera, configures Mono8 output, and
    keeps a moving-average offset between the camera clock and the
    :class:`~EdgeSyncDAQ.utils.common.TimeKeeper` session clock. It also
    controls exposure with a proportional update on the central image ROI.

    Args:
        exposure_interval (int): Number of frames between exposure
            evaluations. Must be a positive integer.
        max_fps_limit (float | None, optional): Acquisition frame rate
            limit. ``None`` uses the camera free-run rate. Default: ``None``.
        offset_avg_size (int, optional): Window size of the clock offset
            filter. Default: ``200``.
        calibration_frames (int, optional): Number of frames used to
            calibrate the offset at open. Default: ``10``.
        use_outlier_rejection (bool, optional): Enable outlier rejection in
            the offset filter. Default: ``True``.
        exposure_us (float | None, optional): Initial exposure in
            microseconds. Default: ``None``.
        gain (float | None, optional): Initial gain in dB. Default: ``None``.
        target_brightness (float, optional): Target mean brightness of the
            central ROI for auto exposure. Default: ``80``.
        exposure_tolerance (float, optional): Accepted brightness error
            around the target. Default: ``10``.
        max_exposure_change (float, optional): Maximum exposure change
            factor for one update. Must be at least ``1.0``.
            Default: ``2.0``.

    Attributes:
        camera: Open ``pypylon`` ``InstantCamera`` object.
        offset_avg (MovingAverageWithOutlierRejection): Camera-to-session
            clock offset filter in nanoseconds.
        fps_limit (float | None): Configured frame rate limit.

    Raises:
        ValueError: If ``exposure_interval`` is not a positive integer or
            ``max_exposure_change`` is below ``1.0``.

    Example:
        >>> cam = CameraHandler(exposure_interval=10, calibration_frames=2)
        >>> ts_s = cam.get_synced_ts(frame_time_ns)
        >>> cam.close()
    """

    def __init__(
        self,
        exposure_interval,
        max_fps_limit=None,
        offset_avg_size=200,
        calibration_frames=10,
        use_outlier_rejection=True,
        exposure_us=None,
        gain=None,
        target_brightness=80,
        exposure_tolerance=10,
        max_exposure_change=2.0
    ):

        if not isinstance(exposure_interval, int) or exposure_interval <= 0:
            raise ValueError("exposure_interval must be a positive integer")

        if max_exposure_change < 1.0:
            raise ValueError("max_exposure_change must be >= 1.0")

        self.exposure_interval = exposure_interval
        self.target_brightness = target_brightness
        self.exposure_tolerance = exposure_tolerance
        self.max_exposure_change = max_exposure_change

        # Exposure control state
        self.exposure_frame_count = 0
        self.brightness_values = []

        tl_factory = pylon.TlFactory.GetInstance()
        self.camera = pylon.InstantCamera(
            tl_factory.CreateFirstDevice()
        )
        self.camera.Open()

        self.fps_limit = max_fps_limit

        logger.info("[Camera] Camera opened")

        # Configure pixel format
        try:
            self.camera.PixelFormat.Value = "Mono8"
            logger.info("[Camera] Pixel format set to Mono8")
        except Exception:
            logger.exception("[Camera] Cannot set pixel format to Mono8")

        # Set initial exposure if provided
        if exposure_us is not None:
            try:
                set_exposure(self.camera, exposure_us)
                logger.info(
                    f"[Camera] Initial exposure set to {exposure_us} us"
                )
            except Exception:
                logger.exception("[Camera] Cannot set initial exposure")

        # Set initial gain if provided
        if gain is not None:
            try:
                set_gain(self.camera, gain)
                logger.info(f"[Camera] Initial gain set to {gain}")
            except Exception:
                logger.exception("[Camera] Cannot set initial gain")

        # Configure FPS
        try:
            if max_fps_limit is not None:
                self.camera.AcquisitionFrameRateEnable.Value = True
                self.camera.AcquisitionFrameRateAbs.Value = max_fps_limit

                logger.info(
                    f"[Camera] FPS limit set to {max_fps_limit}"
                )
        except Exception:
            logger.exception("[Camera] Cannot set FPS")

        # Timestamp offset averaging
        self.offset_avg = MovingAverageWithOutlierRejection(
            size=offset_avg_size,
            use_outlier_rejection=use_outlier_rejection
        )

        # Initial timestamp calibration only
        self.calibrate_offset(calibration_frames)


    # ---------------------------------------------------------
    # Timestamp offset calibration
    # ---------------------------------------------------------

    def calibrate_offset(self, n=10):
        r"""Estimate the camera-to-session clock offset.

        Grab ``n`` frames and add the delta between the session clock and
        the camera timestamp to :attr:`offset_avg`.

        Args:
            n (int, optional): Number of accepted frames to collect.
                Default: ``10``.
        """
        logger.info(
            f"[Camera] Starting offset calibration using {n} frames..."
        )

        self.camera.StartGrabbingMax(n)

        while self.camera.IsGrabbing():

            grab = self.camera.RetrieveResult(
                2000,
                pylon.TimeoutHandling_ThrowException
            )

            try:
                if grab.GrabSucceeded():

                    sys_ns = TimeKeeper.get_time_ns()
                    cam_ns = grab.TimeStamp

                    delta = sys_ns - cam_ns

                    self.offset_avg.update(delta)

            finally:
                grab.Release()

        logger.info(
            f"[Camera] Initial offset calibration finished; "
            f"offset_avg={self.offset_avg.mean()}"
        )


    # ---------------------------------------------------------
    # Frame-by-frame exposure control
    # ---------------------------------------------------------

    def control_exposure(self, frame):
        r"""Adjust camera exposure from the brightness of a frame.

        The method measures the mean brightness of the central 50% of the
        frame. Every ``exposure_interval`` frames it compares the mean with
        ``target_brightness`` and applies a limited proportional exposure
        change when the error is above ``exposure_tolerance``.

        Args:
            frame (numpy.ndarray): One 2-D monochrome frame. ``None`` or an
                invalid frame is ignored.
        """
        if frame is None:
            return

        frame = np.asarray(frame)

        if frame.ndim != 2 or frame.size == 0:
            logger.warning(
                "[Camera] Invalid frame received for exposure control"
            )
            return

        # 1. Extract central 50% ROI
        h, w = frame.shape

        roi = frame[
            h // 4: 3 * h // 4,
            w // 4: 3 * w // 4
        ]

        if roi.size == 0:
            return

        # 2. Calculate current frame average brightness
        brightness = float(np.mean(roi))

        if not np.isfinite(brightness):
            return

        # 3. Add brightness measurement to interval buffer
        self.brightness_values.append(brightness)
        self.exposure_frame_count += 1

        # 4. Wait until the complete interval is collected

        if self.exposure_frame_count < self.exposure_interval:
            return

        # 5. Calculate average brightness across the interval
        avg_brightness = float(
            np.mean(self.brightness_values)
        )

        logger.info(
            f"[Camera] Exposure evaluation: "
            f"Average brightness={avg_brightness:.2f}, "
            f"Target={self.target_brightness}, "
            f"Frames={self.exposure_frame_count}"
        )

        # 6. Reset interval buffer
        self.brightness_values.clear()
        self.exposure_frame_count = 0

        # 7. Check whether exposure adjustment is necessary
        target = self.target_brightness
        tolerance = self.exposure_tolerance


        if abs(avg_brightness - target) <= tolerance:

            logger.debug(
                "[Camera] Brightness is within target range. "
                "Exposure unchanged."
            )
            return

        # Avoid division by zero

        if avg_brightness <= 0:

            logger.warning(
                "[Camera] Average brightness is zero. "
                "Exposure cannot be calculated."
            )
            return

        # 8. Calculate new exposure
        try:

            exposure_node = self.camera.ExposureTime

            # if not exposure_node.IsWritable():
            #     logger.warning(
            #         "[Camera] ExposureTime is not writable"
            #     )
            #     return

            current_exposure = float(
                exposure_node.GetValue()
            )

            min_exposure = float(
                exposure_node.GetMin()
            )

            max_exposure = float(
                exposure_node.GetMax()
            )

            # Proportional exposure adjustment
            adjustment = target / avg_brightness

            # Limit maximum change per update
            adjustment = np.clip(
                adjustment,
                1.0 / self.max_exposure_change,
                self.max_exposure_change
            )

            # Calculate and clamp new exposure
            new_exposure = np.clip(
                current_exposure * adjustment,
                min_exposure,
                max_exposure
            )

            # Avoid unnecessary camera updates
            if np.isclose(
                new_exposure,
                current_exposure,
                rtol=1e-4
            ):
                return


            # 9. Apply new exposure
            exposure_node.SetValue(float(new_exposure))

            logger.info(
                f"[Camera] Exposure updated: "
                f"{current_exposure:.2f} -> "
                f"{new_exposure:.2f} us"
            )

        except Exception:

            logger.exception(
                "[Camera] Failed to update exposure"
            )


    # ---------------------------------------------------------
    # Timestamp synchronization
    # ---------------------------------------------------------

    def get_synced_ts(self, cam_ns):
        r"""Convert a camera timestamp to seconds on the session clock.

        Args:
            cam_ns (int): Camera timestamp in nanoseconds from Pylon.

        Returns:
            float: Session time in seconds.
        """
        return (cam_ns + self.offset_avg.mean_ns()) / 1e9


    #---------------------------------------------------------
    # Close camera
    # ---------------------------------------------------------

    def close(self):
        r"""Close the Basler camera."""
        try:
            self.camera.Close()

        except Exception as e:
            logger.exception(
                f"[Camera] Error closing camera: {e}"
            )
