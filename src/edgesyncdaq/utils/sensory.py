r"""Basler Pylon helpers for exposure, gain, and camera availability."""
from __future__ import annotations

try:
    from pypylon import pylon
except Exception:  # pragma: no cover - hardware dependency
    pylon = None
import logging

logger = logging.getLogger(__name__)


def set_exposure(camera, exposure_time):
    r"""Set the exposure time on a Basler camera.

    Args:
        camera: An open ``pypylon`` ``InstantCamera`` object.
        exposure_time (float | str): Exposure time in microseconds, or
            ``"auto"`` to enable continuous auto exposure.
    """
    if isinstance(exposure_time, str) and exposure_time.lower()=='auto':
        #camera.ExposureAuto.SetValue(mode)
        set_exposure_auto(camera)
    else:
        # Manual exposure needs ExposureAuto off.
        try:
            camera.ExposureAuto.SetValue("Off")
        except Exception as e:
            logger.warning(f"Could not disable ExposureAuto: {e}")
        camera.ExposureTime.SetValue(exposure_time)
        logger.info("Exposure set to %s us", camera.ExposureTime.GetValue())


def set_gain(camera, gain):
    r"""Set the gain on a Basler camera.

    Args:
        camera: An open ``pypylon`` ``InstantCamera`` object.
        gain (float | str): Gain in dB, or ``"auto"`` to enable continuous
            auto gain.
    """
    if isinstance(gain, str) and gain.lower()=='auto':
        set_gain_auto(camera)
    else:
        # Manual gain needs GainAuto off.
        try:
            camera.GainAuto.SetValue("Off")
        except Exception as e:
            logger.warning(f"Could not disable GainAuto: {e}")
        # For many Basler cameras "Gain" directly controls Analog Gain.
        # If your camera has multiple gain selectors, you can set "GainSelector" first.
        camera.Gain.SetValue(gain)
        logger.info("Gain set to %s dB", camera.Gain.GetValue())


def set_exposure_and_gain(camera, exposure_time_us, gain_db):
    r"""Set both exposure time and gain on a Basler camera.

    Args:
        camera: An open ``pypylon`` ``InstantCamera`` object.
        exposure_time_us (float): Exposure time in microseconds.
        gain_db (float): Gain in dB.
    """
    set_exposure(camera, exposure_time_us)
    set_gain(camera, gain_db)


def is_any_basler_camera_connected() -> bool:
    r"""Return whether at least one Basler camera is detected.

    Returns:
        bool: ``True`` if the Pylon transport layer reports a device.
    """
    if pylon is None or not hasattr(pylon, "TlFactory"):
        return False
    try:
        tl_factory = pylon.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()
        return len(devices) > 0
    except Exception as e:
        # Could not query the transport layer (runtime missing, etc.)
        logger.warning("Error accessing pylon: %s", e)
        return False


def check_camera_availability():
    r"""Check that a Basler camera exists and can be opened.

    Returns:
        bool: ``True`` if the first camera opens and closes correctly.
    """
    if pylon is None or not hasattr(pylon, "TlFactory"):
        return False
    try:
        # Get factory and devices (pypylon manages the runtime lifetime)
        tl_factory = pylon.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()

        if len(devices) == 0:
            logger.error("No Basler cameras found")
            return False

        # Try to open first camera
        camera = pylon.InstantCamera(tl_factory.CreateDevice(devices[0]))
        try:
            camera.Open()
            logger.info("Camera is available")
            camera.Close()
            return True
        except pylon.RuntimeException as e:
            if "exclusively opened" in str(e):
                logger.error("Camera is already in use by another application")

                # Try to find which process is using it
                try:
                    import subprocess
                    result = subprocess.run(['lsof', '/dev/video*'], capture_output=True, text=True)
                    logger.info(f"Processes using camera:\n{result.stdout}")
                except Exception:
                    logger.debug("[Sensory] ignored exception", exc_info=True)

                return False
            else:
                raise e

    except Exception as e:
        logger.error(f"basler Camera check failed: {e}")
        return False


def set_exposure_auto(camera, mode='Continuous'):
    r"""Set the auto-exposure mode on a Basler camera.

    Args:
        camera: An open ``pypylon`` ``InstantCamera`` object.
        mode (str, optional): Pylon auto exposure mode: ``"Off"``,
            ``"Once"``, or ``"Continuous"``. Default: ``"Continuous"``.
    """
    # The "ExposureAuto" node is an enumeration.
    # Valid values are typically "Off", "Once", "Continuous".
    camera.ExposureAuto.SetValue(mode)
    logger.info("ExposureAuto set to %s", camera.ExposureAuto.GetValue())


def set_gain_auto(camera, mode='Continuous'):
    r"""Set the auto-gain mode on a Basler camera.

    Args:
        camera: An open ``pypylon`` ``InstantCamera`` object.
        mode (str, optional): Pylon auto gain mode: ``"Off"``, ``"Once"``,
            or ``"Continuous"``. Default: ``"Continuous"``.
    """
    camera.GainAuto.SetValue(mode)
    logger.info("GainAuto set to %s", camera.GainAuto.GetValue())


if __name__ == "__main__":
    # Initialize the pylon runtime
    pylon.PylonInitialize()

    try:
        # Get the transport layer factory
        tl_factory = pylon.TlFactory.GetInstance()

        # Find all attached devices (you can filter by name if needed)
        devices = tl_factory.EnumerateDevices()
        if len(devices) == 0:
            raise RuntimeError("No camera found.")

        # Create and open the first camera
        camera = pylon.InstantCamera(tl_factory.CreateDevice(devices[0]))
        camera.Open()

        # For the acA1920‑155um, you may want to set the pixel format, etc.
        # camera.PixelFormat.SetValue("Mono8")  # e.g., Mono8, Mono12, etc.

        # Apply settings: 10000 µs exposure, 0.0 dB gain
        set_exposure_and_gain(camera, exposure_time_us=10000.0, gain_db=0.0)

        # Optionally grab a test image to verify
        # grab_result = camera.GrabOne(1000)  # 1000 ms timeout

        # Close the camera
        camera.Close()

    except Exception as e:
        logger.error("[utils] Error: %s", e)

    finally:
        # Shut down the pylon runtime
        pylon.PylonTerminate()
