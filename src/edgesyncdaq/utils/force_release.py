#!/usr/bin/env python3
r"""Emergency release of a locked Basler camera.

Only kills processes that belong to the recorder (daemon, CLI, Streamlit UI).
It does not kill unrelated Python processes.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from pathlib import Path

# Command-line patterns that identify recorder processes only.
RECORDER_PATTERNS = (
    r"python[0-9.]* ([^ ]*/)?collector_daemon\.py( |$)",
    r"python[0-9.]* ([^ ]*/)?collect\.py( |$)",
    r"streamlit run ([^ ]*/)?app\.py( |$)",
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


def _find_basler_usb_devices(sysfs_root="/sys/bus/usb/devices"):
    r"""Return ``authorized`` paths for USB devices with Basler vendor ID."""
    paths = []
    for vendor_file in glob.glob(os.path.join(sysfs_root, "*", "idVendor")):
        try:
            with open(vendor_file, "r", encoding="ascii") as f:
                vendor = f.read().strip().lower()
        except OSError:
            continue
        if vendor == "2676":
            authorized = os.path.join(os.path.dirname(vendor_file), "authorized")
            if os.path.exists(authorized):
                paths.append(authorized)
    return paths


def _kill_recorded_daemon():
    r"""Kill the daemon PID saved in state/collector_pid.txt, if it is alive.

    The saved PID is killed only when it still looks like the collector
    daemon, so a reused PID cannot kill an unrelated process. The check is
    conservative when procfs is unavailable.
    """
    try:
        from .process_check import pid_looks_like_daemon
    except ImportError:
        from process_check import pid_looks_like_daemon
    pid_path = Path(__file__).resolve().parents[3] / "state" / "collector_pid.txt"
    try:
        with open(pid_path, "r", encoding="utf-8") as f:
            pid = int(json.load(f).get("pid"))
        os.kill(pid, 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return
    if not pid_looks_like_daemon(pid):
        print(f"PID {pid} is not the recorder daemon; skipping kill")
        return
    try:
        subprocess.run(["sudo", "kill", "-9", str(pid)], check=False)
        print(f"Killed recorder daemon PID {pid}")
    except Exception as e:
        print(f"Could not kill daemon PID {pid}: {e}")


def force_release_camera():
    r"""Kill recorder processes and reset the Basler USB device.

    This helper is for recovery on the Raspberry Pi. It first kills the
    daemon recorded in the state file, then the remaining recorder processes
    listed in :data:`RECORDER_PATTERNS`. It resets every USB device with the
    Basler vendor ID, clears shared memory files, and waits for the device
    to come back.
    """
    print("Force releasing Basler camera...")

    _kill_recorded_daemon()
    # Kill only recorder processes (not all Python processes).
    for pattern in RECORDER_PATTERNS:
        _kill_matching(pattern)

    # Reset Basler USB devices found by vendor ID (2676 = Basler AG).
    devices = _find_basler_usb_devices()
    if not devices:
        print("No Basler USB device found under /sys/bus/usb/devices")
    for authorized in devices:
        subprocess.run(
            ["sudo", "tee", authorized],
            input="0\n",
            text=True,
            stdout=subprocess.DEVNULL,
            check=False,
        )
    time.sleep(1)
    for authorized in devices:
        subprocess.run(
            ["sudo", "tee", authorized],
            input="1\n",
            text=True,
            stdout=subprocess.DEVNULL,
            check=False,
        )

    # Clean shared memory used by the recorder
    shm_paths = glob.glob("/dev/shm/img_shm_*") + glob.glob("/dev/shm/esdq_*")
    if shm_paths:
        subprocess.run(["sudo", "rm", "-rf", *shm_paths], check=False)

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
