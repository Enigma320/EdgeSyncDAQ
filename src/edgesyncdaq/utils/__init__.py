r"""Shared utilities: clocks, filtering, locking, JSON I/O, and camera setup."""
from __future__ import annotations

from .common import (
    TimeKeeper,
    MovingAverage,
    MovingAverageWithOutlierRejection,
    to_int16,
    read_last_line_from,
)
from .sensory import (
    set_exposure,
    set_gain,
    set_exposure_and_gain,
    set_exposure_auto,
    set_gain_auto,
    is_any_basler_camera_connected,
    check_camera_availability,
)

__all__ = [
    "TimeKeeper",
    "MovingAverage",
    "MovingAverageWithOutlierRejection",
    "to_int16",
    "read_last_line_from",
    "set_exposure",
    "set_gain",
    "set_exposure_and_gain",
    "set_exposure_auto",
    "set_gain_auto",
    "is_any_basler_camera_connected",
    "check_camera_availability",
]
