r"""Raspberry Pi board telemetry: SoC temperature and CPU utilization."""

import time
import logging
import psutil
import os
from ...utils.common import TimeKeeper

logger = logging.getLogger(__name__)


# ---------------------------
# Board Handler
# ---------------------------
class BoardHandler:
    r"""Read Raspberry Pi system metrics.

    The handler reads the SoC temperature from the Linux thermal sysfs file
    and the CPU utilization from ``psutil``. All timestamps use the
    :class:`~EdgeSyncDAQ.utils.common.TimeKeeper` session clock.

    Example:
        >>> board = BoardHandler()
        >>> ts, temp_c = board.read_board_temperature()
        >>> ts, cpu_percent = board.read_cpu_usage()
        >>> board.close()
    """
    def __init__(self):
        # Initialize psutil baseline for CPU monitoring
        # The first call to cpu_percent always returns 0.0, so we call it once here.
        psutil.cpu_percent(interval=None)
        logger.info("[BoardHandler] Initialized. Monitoring CPU and Board Temperature.")

    def read_board_temperature(self):
        r"""Read the Raspberry Pi SoC temperature.

        Returns:
            tuple[float, float | None]: ``(timestamp, temp_celsius)``, where
            ``timestamp`` is the session time in seconds and
            ``temp_celsius`` is ``None`` on a read error.
        """
        try:
            with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
                temp_millicelsius = int(f.read().strip())
            temp_celsius = temp_millicelsius / 1000.0
            ts = TimeKeeper.get_time()
            return (ts, temp_celsius)
        except (FileNotFoundError, PermissionError, OSError) as e:
            logger.warning(f"[BoardHandler] Error reading temperature file: {e}")
            ts = TimeKeeper.get_time()
            return (ts, None)
        except ValueError as e:
            logger.warning(f"[BoardHandler] Error converting temperature value: {e}")
            ts = TimeKeeper.get_time()
            return (ts, None)

    def read_cpu_usage(self):
        r"""Read the overall CPU utilization percentage.

        Returns:
            tuple[float, float | None]: ``(timestamp, cpu_percent)``, where
            ``timestamp`` is the session time in seconds and
            ``cpu_percent`` is ``None`` on a read error.
        """
        try:
            # interval=None makes it non-blocking, comparing to last call
            cpu_percent = psutil.cpu_percent(interval=None)
            ts = TimeKeeper.get_time()
            return (ts, cpu_percent)
        except Exception as e:
            logger.warning(f"[BoardHandler] Error reading CPU usage: {e}")
            ts = TimeKeeper.get_time()
            return (ts, None)

    def close(self):
        r"""Log that the handler is closed.

        The sysfs and ``psutil`` interfaces hold no open resources. This
        method exists for a common handler lifecycle.
        """
        logger.info("[BoardHandler] Closed.")
