r"""Raspberry Pi board telemetry: temperature, CPU, frequency and I/O."""
from __future__ import annotations

import logging
import re
import shutil
import subprocess

try:
    import psutil
except Exception:  # pragma: no cover - hardware dependency
    psutil = None
from ...utils.common import TimeKeeper

logger = logging.getLogger(__name__)

# Linux sysfs paths used for the extra telemetry.
THERMAL_PATH = "/sys/class/thermal/thermal_zone0/temp"
CPU0_FREQ_PATH = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
MEMINFO_PATH = "/proc/meminfo"
THROTTLED_PATHS = (
    "/sys/devices/platform/soc/soc:firmware/get_throttled",
    "/sys/class/hwmon/hwmon0/get_throttled",
)


# ---------------------------
# Board Handler
# ---------------------------
class BoardHandler:
    r"""Read Raspberry Pi system metrics.

    The handler reads the SoC temperature from the Linux thermal sysfs file
    and CPU data from ``psutil``. All timestamps use the
    :class:`~edgesyncdaq.utils.common.TimeKeeper` session clock.

    :meth:`read_cpu_telemetry` returns one dictionary with overall CPU %,
    per-core CPU %, the CPU0 frequency, the ``vcgencmd get_throttled``
    flags, I/O wait %, and the Page Cache dirty and writeback kilobytes
    (kB) from ``/proc/meminfo``. Missing files or commands give ``None``
    for that value and do not stop the other readings.

    Example:
        >>> board = BoardHandler()
        >>> ts, temp_c = board.read_board_temperature()
        >>> cpu = board.read_cpu_telemetry()
        >>> board.close()
    """
    def __init__(self):
        r"""Initialize psutil baselines and vcgencmd discovery state."""
        if psutil is None:
            raise ImportError("psutil is required for board telemetry")
        # Initialize psutil baselines. The first call always returns 0.0.
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)
        psutil.cpu_times_percent(interval=None)
        self._vcgencmd = None
        self._vcgencmd_checked = False
        logger.info("[BoardHandler] Initialized. Monitoring CPU and Board Temperature.")

    def hardware_info(self):
        r"""Return Raspberry Pi board model and revision for the manifest."""
        model = None
        revision = None
        try:
            model_text = self._read_text("/proc/device-tree/model")
            if model_text:
                model = model_text.replace("\x00", "").strip()
        except Exception:
            pass
        try:
            cpuinfo = self._read_text("/proc/cpuinfo") or ""
            for line in cpuinfo.splitlines():
                if line.lower().startswith("revision"):
                    revision = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
        return {"model": model, "revision": revision}

    @staticmethod
    def _read_text(path):
        try:
            with open(path, "r", encoding="ascii", errors="replace") as f:
                return f.read().strip()
        except (FileNotFoundError, PermissionError, OSError):
            return None

    def read_board_temperature(self):
        r"""Read the Raspberry Pi SoC temperature.

        Returns:
            tuple[float, float | None]: ``(timestamp, temp_celsius)``, where
            ``timestamp`` is the session time in seconds and
            ``temp_celsius`` is ``None`` on a read error.
        """
        try:
            text = self._read_text(THERMAL_PATH)
            if text is None:
                raise FileNotFoundError(THERMAL_PATH)
            temp_millicelsius = int(text)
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

    def read_cpu_per_core(self):
        r"""Return the per-core CPU utilization in percent, or ``None``."""
        try:
            values = psutil.cpu_percent(interval=None, percpu=True)
            return [float(v) for v in values]
        except Exception as e:
            logger.warning(f"[BoardHandler] Error reading per-core CPU: {e}")
            return None

    def read_iowait_percent(self):
        r"""Return the CPU I/O wait percentage, or ``None``."""
        try:
            times = psutil.cpu_times_percent(interval=None)
            value = getattr(times, "iowait", None)
            return float(value) if value is not None else None
        except Exception as e:
            logger.warning(f"[BoardHandler] Error reading I/O wait: {e}")
            return None

    def read_cpu_freq_mhz(self):
        r"""Return the CPU0 current frequency in MHz, or ``None``."""
        text = self._read_text(CPU0_FREQ_PATH)
        if text is None:
            return None
        try:
            # The sysfs file is in kHz.
            return int(text) / 1000.0
        except ValueError:
            return None

    def read_throttled(self):
        r"""Return the ``vcgencmd get_throttled`` flags as text, or ``None``.

        The value is the raw hex flag word, for example ``"0x0"``.
        """
        # Prefer sysfs (zero process spawning) over vcgencmd.
        for path in THROTTLED_PATHS:
            text = self._read_text(path)
            if text is None:
                continue
            match = re.search(r"(0x[0-9a-fA-F]+|\d+)", text)
            if match:
                try:
                    return hex(int(match.group(1), 0))
                except ValueError:
                    return match.group(1)
        # Fallback for hosts without the sysfs node: cache the binary path
        # and query it (still one process, but only when sysfs is absent).
        if not self._vcgencmd_checked:
            self._vcgencmd_checked = True
            self._vcgencmd = shutil.which("vcgencmd")
        if not self._vcgencmd:
            return None
        try:
            result = subprocess.run(
                [self._vcgencmd, "get_throttled"],
                capture_output=True,
                text=True,
                timeout=0.5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        match = re.search(
            r"throttled=(0x[0-9a-fA-F]+|\d+)", result.stdout or ""
        )
        if not match:
            return None
        try:
            return hex(int(match.group(1), 0))
        except ValueError:
            return match.group(1)

    def read_meminfo_dirty_kb(self):
        r"""Return ``(Dirty_kB, Writeback_kB)`` from ``/proc/meminfo``.

        Returns ``(None, None)`` when the file or a field is missing.
        """
        text = self._read_text(MEMINFO_PATH)
        if text is None:
            return None, None
        dirty = None
        writeback = None
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            key = parts[0].rstrip(":")
            if key == "Dirty":
                try:
                    dirty = int(parts[1])
                except ValueError:
                    pass
            elif key == "Writeback":
                try:
                    writeback = int(parts[1])
                except ValueError:
                    pass
            if dirty is not None and writeback is not None:
                break
        return dirty, writeback

    def read_cpu_telemetry(self):
        r"""Read all CPU, frequency, throttle flag, and Page Cache values.

        Returns:
            dict: Telemetry with keys ``timestamp``, ``cpu_percent``,
            ``cpu_per_core`` (list or ``None``), ``cpu_freq_mhz``,
            ``throttled`` (hex text or ``None``), ``iowait`` (percent or
            ``None``), ``dirty_kb``, and ``writeback_kb`` (int or ``None``).
        """
        try:
            # Non-blocking: percent since the previous call.
            cpu_percent = psutil.cpu_percent(interval=None)
        except Exception as e:
            logger.warning(f"[BoardHandler] Error reading CPU usage: {e}")
            cpu_percent = None
        dirty_kb, writeback_kb = self.read_meminfo_dirty_kb()
        return {
            "timestamp": TimeKeeper.get_time(),
            "cpu_percent": cpu_percent,
            "cpu_per_core": self.read_cpu_per_core(),
            "cpu_freq_mhz": self.read_cpu_freq_mhz(),
            "throttled": self.read_throttled(),
            "iowait": self.read_iowait_percent(),
            "dirty_kb": dirty_kb,
            "writeback_kb": writeback_kb,
        }

    def close(self):
        r"""Log that the handler is closed.

        The sysfs and ``psutil`` interfaces hold no open resources. This
        method exists for a common handler lifecycle.
        """
        logger.info("[BoardHandler] Closed.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
