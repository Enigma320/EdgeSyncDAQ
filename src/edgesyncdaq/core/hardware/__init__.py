r"""Hardware drivers for cameras, sensors, GPS, and board telemetry."""
from __future__ import annotations

_LAZY_ATTRS = {
    "SensorHandler": ("edgesyncdaq.core.hardware.sensor_handler", "SensorHandler"),
    "CameraHandler": ("edgesyncdaq.core.hardware.camera_handler", "CameraHandler"),
    "LwirCameraHandler": ("edgesyncdaq.core.hardware.lwir_handler", "LwirCameraHandler"),
    "LwirCameraHandlerV4L2": (
        "edgesyncdaq.core.hardware.lwir_handler_v4l2", "LwirCameraHandler",
    ),
    "GPSHandler": ("edgesyncdaq.core.hardware.gps_handler", "GPSHandler"),
    "BoardHandler": ("edgesyncdaq.core.hardware.board_handler", "BoardHandler"),
    "HardwareHandler": ("edgesyncdaq.core.hardware.protocol", "HardwareHandler"),
}

__all__ = sorted(_LAZY_ATTRS)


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
