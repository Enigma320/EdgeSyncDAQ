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
    """
    Handles monitoring of Raspberry Pi system metrics:
    CPU utilization and board temperature.
    """
    def __init__(self):
        # Initialize psutil baseline for CPU monitoring
        # The first call to cpu_percent always returns 0.0, so we call it once here.
        psutil.cpu_percent(interval=None)
        logger.info("[BoardHandler] Initialized. Monitoring CPU and Board Temperature.")

    def read_board_temperature(self):
        """
        Reads the Raspberry Pi CPU board temperature from the thermal zone sysfs.
        Returns: (timestamp, temp_celsius) or (timestamp, None) on error.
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
        """
        Reads the overall system CPU utilization percentage.
        Returns: (timestamp, cpu_percent) or (timestamp, None) on error.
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
        """Cleanup resources (nothing to close for sysfs/psutil, but good practice)."""
        logger.info("[BoardHandler] Closed.")