r"""

version info.

all works - manual FPS, No shared memory and multi-proccessing
same UI as before.
the whole code has been standardized

All bahar's codes removed :)))
timing issue exist for now. should be exchanged by perf_counter

"""


from .core.hardware.sensor_handler import SensorHandler
from .core.hardware.camera_handler import CameraHandler
from .core.data_collector import DataCollector
from .core.hardware.lwir_handler import LwirCameraHandler
from .core.hardware.gps_handler import GPSHandler
from .core.state_manager import StateManager

from .utils import (
    TimeKeeper,
    get_all_supported_sensors,
    all_recording_sensors,
    MovingAverage,
    MovingAverageWithOutlierRejection,
    precise_sleep,
    to_int16,
    time_stamp_verification,
    set_exposure,
    set_gain,
    set_exposure_and_gain,
    set_exposure_auto,
    set_gain_auto,
    is_any_basler_camera_connected,
    check_camera_availability,
)


__all__ = [
    "SensorHandler",
    "CameraHandler",
    "DataCollector",
    "GPSHandler",
    "LwirCameraHandler",
    "StateManager",
    "TimeKeeper",
    "get_all_supported_sensors",
    "all_recording_sensors",
    "MovingAverage",
    "MovingAverageWithOutlierRejection",
    "precise_sleep",
    "to_int16",
    "time_stamp_verification",
    "set_exposure",
    "set_gain",
    "set_exposure_and_gain",
    "set_exposure_auto",
    "set_gain_auto",
    "is_any_basler_camera_connected",
    "check_camera_availability",
]

__version__ = "2.2.2"