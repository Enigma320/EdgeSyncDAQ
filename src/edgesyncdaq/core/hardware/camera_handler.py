r"""Basler monochrome camera driver, clock sync, and auto exposure."""
from __future__ import annotations

try:
    from pypylon import pylon
except Exception:  # pragma: no cover - hardware dependency
    pylon = None
import logging
import math
import queue
import threading
from fractions import Fraction

import numpy as np

from ...utils.common import MovingAverageWithOutlierRejection, TimeKeeper
from ...utils.sensory import set_exposure, set_gain

logger = logging.getLogger(__name__)


class CameraHandler:
    r"""Basler monochrome camera handler.

    The handler opens the first Basler camera, configures Mono8 output, and
    keeps a moving-average offset between the camera clock and the
    :class:`~edgesyncdaq.utils.common.TimeKeeper` session clock. It also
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
        use_lower_envelope (bool, optional): Use the sliding lower-envelope
            linear clock-offset estimator instead of the moving average.
            Default: ``False``.
        enable_auto_exposure (bool, optional): Request auto exposure.
            At open, the handler first tries to set Basler hardware
            ``ExposureAuto`` to ``Continuous``. If that fails, software ROI
            auto exposure is used when
            ``enable_software_auto_exposure`` is ``True``. Default: ``False``.
        enable_software_auto_exposure (bool, optional): Allow the software
            ROI auto-exposure computation. Set this to ``False`` to disable
            the computation completely. Default: ``True``.

    Attributes:
        camera: Open ``pypylon`` ``InstantCamera`` object.
        offset_avg (MovingAverageWithOutlierRejection): Camera-to-session
            clock offset filter in nanoseconds.
        fps_limit (float | None): Configured frame rate limit.

            Raises:
        ValueError: If ``exposure_interval`` or ``offset_avg_size`` is not a
            positive integer, ``calibration_frames`` is less than 1, or
            ``max_exposure_change`` is not finite or is below ``1.0``.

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
        max_exposure_change=2.0,
        use_lower_envelope=False,
        enable_auto_exposure=False,
        enable_software_auto_exposure=True,
    ):
        r"""Initialize camera settings (see class docstring for parameters)."""
        if (
            isinstance(exposure_interval, bool)
            or not isinstance(exposure_interval, int)
            or exposure_interval <= 0
        ):
            raise ValueError("exposure_interval must be a positive integer")

        if not math.isfinite(max_exposure_change) or max_exposure_change < 1.0:
            raise ValueError("max_exposure_change must be >= 1.0")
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

        self.exposure_interval = exposure_interval
        self.target_brightness = target_brightness
        self.exposure_tolerance = exposure_tolerance
        self.max_exposure_change = max_exposure_change

        # Exposure control state
        self.exposure_frame_count = 0
        self.brightness_values = []
        self.enable_auto_exposure = bool(enable_auto_exposure)
        self.enable_software_auto_exposure = bool(
            enable_software_auto_exposure
        )
        self.hardware_auto_exposure = False
        self.software_auto_exposure_active = False
        self._exposure_queue = queue.Queue(maxsize=1)
        self._exposure_stop = threading.Event()
        self._exposure_worker = None

        if pylon is None or not hasattr(pylon, "TlFactory"):
            raise ImportError("pypylon is required for Basler camera support")
        self.device_info = {}
        self.timestamp_tick_hz = None
        tl_factory = pylon.TlFactory.GetInstance()
        self.camera = pylon.InstantCamera(
            tl_factory.CreateFirstDevice()
        )
        try:
            self.camera.Open()
            self._configure_after_open(
                max_fps_limit=max_fps_limit,
                exposure_us=exposure_us,
                gain=gain,
                offset_avg_size=offset_avg_size,
                use_outlier_rejection=use_outlier_rejection,
                calibration_frames=calibration_frames,
                use_lower_envelope=use_lower_envelope,
                enable_auto_exposure=enable_auto_exposure,
                enable_software_auto_exposure=(
                    enable_software_auto_exposure
                ),
            )
            self.device_info = self._collect_device_info()
            self.timestamp_tick_hz = self.device_info.get(
                "timestamp_tick_frequency_hz"
            )
            if self.software_auto_exposure_active:
                self._start_exposure_worker()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _read_node(container, names):
        r"""Read the first available pylon node value from a list of names."""
        for name in names:
            node = getattr(container, name, None)
            if node is None:
                continue
            try:
                if hasattr(node, "GetValue"):
                    return node.GetValue()
                if hasattr(node, "Value"):
                    return node.Value
                return node
            except Exception:
                continue
        return None

    def _collect_device_info(self):
        r"""Capture camera identity, firmware, and timestamp tick frequency."""
        info = {
            "model": None,
            "serial": None,
            "vendor": None,
            "device_version": None,
            "firmware_version": None,
            "timestamp_tick_frequency_hz": None,
            "pixel_format": None,
            "exposure_us": None,
            "width": None,
            "height": None,
        }
        cam = getattr(self, "camera", None)
        if cam is None:
            return info
        try:
            dev_info = cam.GetDeviceInfo()
            for key, getter in (
                ("model", "GetModelName"),
                ("serial", "GetSerialNumber"),
                ("vendor", "GetVendorName"),
                ("device_version", "GetDeviceVersion"),
                ("device_class", "GetDeviceClass"),
            ):
                fn = getattr(dev_info, getter, None)
                if callable(fn):
                    try:
                        info[key] = fn()
                    except Exception:
                        pass
        except Exception:
            logger.debug("[Camera] DeviceInfo read failed", exc_info=True)
        for key, names in (
            (
                "firmware_version",
                ("DeviceFirmwareVersion", "FirmwareVersion", "DeviceVersion"),
            ),
            (
                "timestamp_tick_frequency_hz",
                (
                    "GevTimestampTickFrequency",
                    "TimestampTickFrequency",
                    "GevTimestampTickFrequencyAbs",
                ),
            ),
            ("pixel_format", ("PixelFormat",)),
            ("exposure_us", ("ExposureTime",)),
            ("width", ("Width",)),
            ("height", ("Height",)),
        ):
            value = self._read_node(cam, names)
            if value is not None:
                try:
                    info[key] = value.item() if hasattr(value, "item") else value
                except Exception:
                    info[key] = str(value)
        return info

    def hardware_info(self):
        r"""Return Basler camera identity for the run manifest."""
        return dict(getattr(self, "device_info", {}) or {})

    def timestamp_to_ns(self, cam_ts):
        r"""Convert a Pylon camera timestamp tick value to nanoseconds.

        Pylon reports ``TimeStamp`` in ticks of the camera tick frequency
        (``GevTimestampTickFrequency``), which is 1 GHz on most cameras.
        This method scales ticks to integer nanoseconds and fails back to
        treating the value as nanoseconds when no tick frequency is known.

        Args:
            cam_ts (int | float): Raw Pylon ``TimeStamp`` value.

        Returns:
            int: Timestamp in nanoseconds.
        """
        hz = getattr(self, "timestamp_tick_hz", None)
        if hz:
            try:
                hz = float(hz)
            except (TypeError, ValueError):
                hz = 0.0
        else:
            hz = 0.0
        # Integer ticks near 2**53 must stay exact; float64 would quantize
        # epoch-scale ticks by up to a few hundred nanoseconds.
        if isinstance(cam_ts, (int, np.integer)) and not isinstance(cam_ts, bool):
            ticks = int(cam_ts)
            if hz > 0 and abs(hz - 1e9) > 1.0:
                # Exact rational scaling avoids float64 quantization.
                return int(round(
                    Fraction(ticks * 1_000_000_000) / Fraction(hz)
                ))
            return ticks
        try:
            value = float(cam_ts)
        except (TypeError, ValueError):
            return int(cam_ts)
        if hz > 0 and abs(hz - 1e9) > 1.0:
            return int(round(value * 1e9 / hz))
        if value.is_integer():
            return int(value)
        return int(round(value))

    def _configure_after_open(
        self,
        max_fps_limit,
        exposure_us,
        gain,
        offset_avg_size,
        use_outlier_rejection,
        calibration_frames,
        use_lower_envelope=False,
        enable_auto_exposure=False,
        enable_software_auto_exposure=True,
    ):
        self.fps_limit = max_fps_limit
        self.use_lower_envelope = bool(use_lower_envelope)
        self.enable_auto_exposure = bool(enable_auto_exposure)
        self.enable_software_auto_exposure = bool(
            enable_software_auto_exposure
        )
        self.hardware_auto_exposure = False
        self.software_auto_exposure_active = False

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
                if hasattr(self.camera, "AcquisitionFrameRate"):
                    self.camera.AcquisitionFrameRate.Value = max_fps_limit
                else:
                    self.camera.AcquisitionFrameRateAbs.Value = max_fps_limit

                logger.info(
                    f"[Camera] FPS limit set to {max_fps_limit}"
                )
            else:
                # Registers persist on the camera across sessions. Explicitly
                # disable the limit so free-run mode is restored.
                self.camera.AcquisitionFrameRateEnable.Value = False
                logger.info("[Camera] FPS limit disabled (free-run)")
        except Exception:
            logger.exception("[Camera] Cannot set FPS")

        # Try Basler hardware auto exposure first. If that fails, use
        # software ROI auto exposure when it is enabled.
        self._configure_auto_exposure()

        # Timestamp offset averaging
        self.offset_avg = MovingAverageWithOutlierRejection(
            size=offset_avg_size,
            use_outlier_rejection=use_outlier_rejection,
            use_lower_envelope=self.use_lower_envelope,
        )

        # Calibration runs at recording start, after the GPS wait and delay.
        self.calibration_frames = calibration_frames


    # ---------------------------------------------------------
    # Timestamp offset calibration
    # ---------------------------------------------------------

    def calibrate_offset(self, n=10, stop_event=None):
        r"""Estimate the camera-to-session clock offset.

        Grab ``n`` frames and add the delta between the session clock and
        the camera timestamp to :attr:`offset_avg`.

        Args:
            n (int, optional): Number of accepted frames to collect.
                Default: ``10``.
            stop_event (threading.Event | None, optional): When set, the
                calibration stops early. Default: ``None``.
        """
        logger.info(
            f"[Camera] Starting offset calibration using {n} frames..."
        )

        self.camera.StartGrabbingMax(n)
        max_attempts = max(int(n) * 10, 50)
        attempts = 0
        collected = 0

        try:
            while self.camera.IsGrabbing():
                if stop_event is not None and stop_event.is_set():
                    break
                if attempts >= max_attempts:
                    logger.warning(
                        "[Camera] Calibration stopped after %d attempts "
                        "with %d/%d frames",
                        attempts, collected, n,
                    )
                    break
                attempts += 1

                try:
                    grab = self.camera.RetrieveResult(
                        200,
                        pylon.TimeoutHandling_ThrowException,
                    )
                except pylon.TimeoutException:
                    logger.warning(
                        "[Camera] RetrieveResult timed out during calibration"
                    )
                    continue

                try:
                    if grab.GrabSucceeded():

                        sys_ns = TimeKeeper.get_time_ns()
                        cam_ns = self.timestamp_to_ns(grab.TimeStamp)

                        delta = sys_ns - cam_ns

                        self.offset_avg.update(delta, t_cam=cam_ns)
                        collected += 1

                finally:
                    grab.Release()
        finally:
            self.camera.StopGrabbing()

        if collected < n:
            logger.warning(
                "[Camera] Calibration collected only %d/%d frames "
                "after %d attempts",
                collected, n, attempts,
            )
        logger.info(
            f"[Camera] Initial offset calibration finished; "
            f"offset_avg={self.offset_avg.mean()}"
        )


    # ---------------------------------------------------------
    # Auto-exposure setup and asynchronous control
    # ---------------------------------------------------------

    def _configure_auto_exposure(self):
        r"""Set Basler hardware auto exposure, else enable software control.

        Hardware ``ExposureAuto`` is tried first. If it cannot be set, the
        software ROI controller becomes active when requested and allowed.
        """
        if not self.enable_auto_exposure:
            # Registers persist across sessions. Explicitly turn off a
            # previous run's hardware auto exposure before manual control.
            try:
                self.camera.ExposureAuto.SetValue("Off")
                logger.info("[Camera] Basler hardware auto exposure disabled")
            except Exception as e:
                logger.warning(
                    "[Camera] Could not disable hardware auto exposure: %s",
                    e,
                )
            self.hardware_auto_exposure = False
            self.software_auto_exposure_active = False
            return

        try:
            self.camera.ExposureAuto.SetValue("Continuous")
            value = self.camera.ExposureAuto.GetValue()
            if str(value).lower() != "continuous":
                raise RuntimeError(
                    f"ExposureAuto stayed at {value!r}"
                )
            self.hardware_auto_exposure = True
            self.software_auto_exposure_active = False
            logger.info("[Camera] Basler hardware auto exposure enabled")
        except Exception as e:
            self.hardware_auto_exposure = False
            logger.warning(
                f"[Camera] Hardware auto exposure failed ({e}); "
                "software fallback selected"
            )
            self.software_auto_exposure_active = bool(
                self.enable_software_auto_exposure
            )
            if not self.software_auto_exposure_active:
                logger.info(
                    "[Camera] Software auto exposure is disabled"
                )

    def _start_exposure_worker(self):
        r"""Start the background thread that writes exposure to the camera."""
        if not hasattr(self, "_exposure_queue"):
            self._exposure_queue = queue.Queue(maxsize=1)
            self._exposure_stop = threading.Event()
        worker = getattr(self, "_exposure_worker", None)
        if worker is not None and worker.is_alive():
            return
        self._exposure_stop.clear()
        worker = threading.Thread(
            target=self._exposure_worker_loop,
            name="basler-exposure",
            daemon=True,
        )
        self._exposure_worker = worker
        worker.start()

    def _exposure_worker_loop(self):
        """Apply queued exposure adjustments away from the grab loop."""
        while not self._exposure_stop.is_set():
            try:
                adjustment = self._exposure_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if adjustment is None:
                break
            self._apply_exposure_adjustment(adjustment)

    def _enqueue_exposure_adjustment(self, adjustment):
        """Queue the latest adjustment without blocking the grab loop."""
        self._start_exposure_worker()
        try:
            self._exposure_queue.put_nowait(adjustment)
        except queue.Full:
            # Keep only the newest adjustment. The next interval recomputes
            # brightness again, so stale requests are not needed.
            try:
                self._exposure_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._exposure_queue.put_nowait(adjustment)
            except queue.Full:
                pass

    def _apply_exposure_adjustment(self, adjustment):
        """Read exposure limits, compute the new value, and write it.

        This method runs in the exposure worker thread, so slow USB control
        transfers do not block frame retrieval.
        """
        if self._exposure_stop.is_set():
            return
        try:
            # Automatic exposure must be off before ExposureTime can be set.
            try:
                auto_node = self.camera.ExposureAuto
                if auto_node.GetValue() != "Off":
                    auto_node.SetValue("Off")
            except Exception:
                pass

            exposure_node = self.camera.ExposureTime

            if not exposure_node.IsWritable():
                logger.warning(
                    "[Camera] ExposureTime is not writable"
                )
                return

            current_exposure = float(exposure_node.GetValue())
            min_exposure = float(exposure_node.GetMin())
            max_exposure = float(exposure_node.GetMax())

            new_exposure = np.clip(
                current_exposure * adjustment,
                min_exposure,
                max_exposure
            )

            if np.isclose(new_exposure, current_exposure, rtol=1e-4):
                return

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

    def control_exposure(self, frame):
        r"""Queue an exposure adjustment from the brightness of a frame.

        The method measures the mean brightness of the central 50% ROI with
        4x row and column subsampling (16x fewer pixels). Every
        ``exposure_interval`` frames it compares the mean with
        ``target_brightness`` and queues a limited proportional exposure
        change when the error is above ``exposure_tolerance``. The GenICam
        read/write runs in a background worker, so this method never blocks
        on USB control transfers.

        The computation returns at once when software auto exposure is
        disabled or when hardware auto exposure is active.

        Args:
            frame (numpy.ndarray): One 2-D monochrome frame. ``None`` or an
                invalid frame is ignored.
        """
        if frame is None:
            return

        if not getattr(self, "enable_auto_exposure", True):
            return
        if not getattr(self, "enable_software_auto_exposure", True):
            return
        if getattr(self, "hardware_auto_exposure", False):
            return

        frame = np.asarray(frame)

        if frame.ndim != 2 or frame.size == 0:
            logger.warning(
                "[Camera] Invalid frame received for exposure control"
            )
            return

        # 1. Extract central 50% ROI and subsample 4x in each axis.
        h, w = frame.shape
        roi = frame[
            h // 4: 3 * h // 4,
            w // 4: 3 * w // 4
        ][::4, ::4]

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
        avg_brightness = float(np.mean(self.brightness_values))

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

        if avg_brightness <= 0:
            logger.warning(
                "[Camera] Average brightness is zero. "
                "Exposure cannot be calculated."
            )
            return

        logger.info(
            f"[Camera] Exposure evaluation: "
            f"Average brightness={avg_brightness:.2f}, "
            f"Target={target}"
        )

        # 8. Compute the limited proportional adjustment. The camera read
        # and write happen in the exposure worker thread.
        adjustment = target / avg_brightness
        adjustment = float(np.clip(
            adjustment,
            1.0 / self.max_exposure_change,
            self.max_exposure_change
        ))
        self._enqueue_exposure_adjustment(adjustment)


    # ---------------------------------------------------------
    # Timestamp synchronization
    # ---------------------------------------------------------

    def reset_offset(self):
        r"""Clear the camera-to-session offset filter.

        Call this at recording start after the session clock is anchored, so
        deltas from an old anchor or a previous session cannot leak in.
        """
        self.offset_avg.reset()

    def get_synced_ts(self, cam_ns):
        r"""Convert a camera timestamp to seconds on the session clock.

        Args:
            cam_ns (int): Camera timestamp in nanoseconds from Pylon.

        Returns:
            float: Session time in seconds.
        """
        return (cam_ns + self.offset_avg.mean_ns(t_cam=cam_ns)) / 1e9


    #---------------------------------------------------------
    # Close camera
    # ---------------------------------------------------------

    def close(self):
        r"""Stop the exposure worker and close the Basler camera."""
        stop_event = getattr(self, "_exposure_stop", None)
        if stop_event is not None:
            stop_event.set()
        # Wake the worker from its queue timeout so close does not wait.
        queue_obj = getattr(self, "_exposure_queue", None)
        if queue_obj is not None:
            try:
                queue_obj.put_nowait(None)
            except queue.Full:
                try:
                    queue_obj.get_nowait()
                except queue.Empty:
                    pass
                try:
                    queue_obj.put_nowait(None)
                except queue.Full:
                    pass
        worker = getattr(self, "_exposure_worker", None)
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        if worker is not None and worker.is_alive():
            # A live worker may still use the GenICam handle. Do not close
            # the camera under it. Keep the worker reference so a later
            # close() retries the join before touching the camera handle.
            logger.warning(
                "[Camera] Exposure worker did not stop; skipping camera "
                "close"
            )
            return
        self._exposure_worker = None
        try:
            # Stop acquisition only after the exposure worker has stopped,
            # so no GenICam control transfer races with teardown.
            try:
                self.camera.StopGrabbing()
            except Exception as e:
                logger.warning("[Camera] StopGrabbing failed: %s", e)
            self.camera.Close()

        except Exception as e:
            logger.exception(
                f"[Camera] Error closing camera: {e}"
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
