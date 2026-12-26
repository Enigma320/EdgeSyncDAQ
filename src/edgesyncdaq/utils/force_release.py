#!/usr/bin/env python3
r"""Emergency release of a locked Basler camera.

Only kills processes that belong to the recorder (daemon, CLI, Streamlit UI).
It does not kill unrelated Python processes.
"""
import os
import time
import subprocess

# Command-line patterns that identify recorder processes only.
RECORDER_PATTERNS = (
    "collector_daemon.py",
    "collect.py",
    "streamlit run .*app.py",
)


def _kill_matching(pattern):
    r"""Kill processes whose command line matches a pattern.

    Args:
        pattern (str): Pattern passed to ``pgrep``/``pkill -f``.
    """
    try:
        result = subprocess.run(
            ["sudo", "pkill", "-9", "-f", pattern],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print(f"Killed processes matching: {pattern}")
    except Exception as e:
        print(f"Could not kill processes matching {pattern}: {e}")


def force_release_camera():
    r"""Kill recorder processes and reset the Basler USB device.

    This helper is for recovery on the Raspberry Pi. It kills only the
    recorder processes listed in :data:`RECORDER_PATTERNS`, resets the USB
    device, clears shared memory files, and waits for the device to come
    back.
    """
    print("Force releasing Basler camera...")

    # Kill only recorder processes (not all Python processes).
    for pattern in RECORDER_PATTERNS:
        _kill_matching(pattern)

    # Reset USB device
    os.system("sudo sh -c 'echo 0 > /sys/bus/usb/devices/4-1/authorized'")
    time.sleep(1)
    os.system("sudo sh -c 'echo 1 > /sys/bus/usb/devices/4-1/authorized'")

    # Clean shared memory used by the recorder
    os.system("sudo rm -rf /dev/shm/img_shm_*")

    # Wait for device to reinitialize
    time.sleep(3)

    print("Release complete!")


def test_camera():
    r"""Open and close the first Basler camera to check availability.

    Returns:
        bool: ``True`` if a camera opens, else ``False``.
    """
    try:
        from pypylon import pylon
        tl = pylon.TlFactory.GetInstance()
        devices = tl.EnumerateDevices()

        if len(devices) == 0:
            print("No cameras found!")
            return False

        print(f"Found {len(devices)} camera(s)")
        camera = pylon.InstantCamera(tl.CreateDevice(devices[0]))
        camera.Open()
        print(f"Camera opened successfully: {camera.GetDeviceInfo().GetModelName()}")
        camera.Close()
        return True

    except Exception as e:
        print(f"Camera test failed: {e}")
        return False


if __name__ == "__main__":
    force_release_camera()
    if test_camera():
        print("\nCamera is now available!")
    else:
        print("\nCamera still locked. Try rebooting the system.")
