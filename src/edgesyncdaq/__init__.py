r"""EdgeSyncDAQ: asynchronous, synchronized multimodal data acquisition.

EdgeSyncDAQ records camera frames and sensor samples on a Raspberry Pi 5.
It aligns all streams to one session clock and saves them to per-session
CSV files, image files, and a JSON summary.

The top-level package re-exports the main classes and helper functions. Heavy
hardware dependencies are imported lazily, so pure-Python utilities such as
``edgesyncdaq.utils.common`` can be imported on a development machine that
does not have the Raspberry Pi hardware stack installed.
"""
from __future__ import annotations

from ._version import __version__

_LAZY_ATTRS = {
    "SensorHandler": ("edgesyncdaq.core.hardware.sensor_handler", "SensorHandler"),
    "CameraHandler": ("edgesyncdaq.core.hardware.camera_handler", "CameraHandler"),
    "LwirCameraHandler": ("edgesyncdaq.core.hardware.lwir_handler", "LwirCameraHandler"),
    "GPSHandler": ("edgesyncdaq.core.hardware.gps_handler", "GPSHandler"),
    "BoardHandler": ("edgesyncdaq.core.hardware.board_handler", "BoardHandler"),
    "DataCollector": ("edgesyncdaq.core.data_collector", "DataCollector"),
    "StateManager": ("edgesyncdaq.core.state_manager", "StateManager"),
    "CollectorConfig": ("edgesyncdaq.core.config", "CollectorConfig"),
    "TimeKeeper": ("edgesyncdaq.utils.common", "TimeKeeper"),
    "MovingAverage": ("edgesyncdaq.utils.common", "MovingAverage"),
    "MovingAverageWithOutlierRejection": (
        "edgesyncdaq.utils.common", "MovingAverageWithOutlierRejection",
    ),
    "to_int16": ("edgesyncdaq.utils.common", "to_int16"),
    "set_exposure": ("edgesyncdaq.utils.sensory", "set_exposure"),
    "set_gain": ("edgesyncdaq.utils.sensory", "set_gain"),
    "set_exposure_and_gain": ("edgesyncdaq.utils.sensory", "set_exposure_and_gain"),
    "set_exposure_auto": ("edgesyncdaq.utils.sensory", "set_exposure_auto"),
    "set_gain_auto": ("edgesyncdaq.utils.sensory", "set_gain_auto"),
    "is_any_basler_camera_connected": (
        "edgesyncdaq.utils.sensory", "is_any_basler_camera_connected",
    ),
    "check_camera_availability": (
        "edgesyncdaq.utils.sensory", "check_camera_availability",
    ),
    "ConnectivityReport": (
        "edgesyncdaq.utils.connectivity_check", "ConnectivityReport",
    ),
    "run_connectivity_checks": (
        "edgesyncdaq.utils.connectivity_check", "run_connectivity_checks",
    ),
}

__all__ = ["__version__", *sorted(_LAZY_ATTRS)]


def __getattr__(name):
    if name in _LAZY_ATTRS:
        module_name, attr_name = _LAZY_ATTRS[name]
        import importlib

        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
