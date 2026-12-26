r"""EdgeSyncDAQ: asynchronous, synchronized multimodal data acquisition.

EdgeSyncDAQ records camera frames and sensor samples on a Raspberry Pi 5.
It aligns all streams to one session clock and saves them to per-session
CSV files, image files, and a JSON summary.

The top-level package re-exports the main classes and helper functions.

Example:
    >>> from edgesyncdaq import DataCollector
    >>> collector = DataCollector(duration=10.0)
    >>> collector.start_async()
"""
from __future__ import annotations

from ._version import __version__
from .core.hardware.sensor_handler import SensorHandler
from .core.hardware.camera_handler import CameraHandler
from .core.data_collector import DataCollector
from .core.hardware.lwir_handler import LwirCameraHandler
from .core.hardware.gps_handler import GPSHandler
from .core.state_manager import StateManager

from .utils import (
    TimeKeeper,
    MovingAverage,
    MovingAverageWithOutlierRejection,
    to_int16,
    set_exposure,
    set_gain,
    set_exposure_and_gain,
    set_exposure_auto,
    set_gain_auto,
    is_any_basler_camera_connected,
    check_camera_availability,
)


__all__ = [
    "__version__",
    "SensorHandler",
    "CameraHandler",
    "DataCollector",
    "GPSHandler",
    "LwirCameraHandler",
    "StateManager",
    "TimeKeeper",
    "MovingAverage",
    "MovingAverageWithOutlierRejection",
    "to_int16",
    "set_exposure",
    "set_gain",
    "set_exposure_and_gain",
    "set_exposure_auto",
    "set_gain_auto",
    "is_any_basler_camera_connected",
    "check_camera_availability",
]
