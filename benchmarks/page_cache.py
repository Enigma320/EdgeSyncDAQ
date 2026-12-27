"""Linux Page Cache helpers for ablation runs.

The benchmark timers must include the time to commit dirty pages to disk.
Otherwise a run measures RAM write speed, and dirty pages can spill into the
next trial.
"""

from __future__ import annotations

import os
import time

MEMINFO_PATH = "/proc/meminfo"
# Treat 1 MiB of dirty or writeback data as settled.
SETTLED_KB = 1024
QUIET_SECONDS = 1.0


def sync_disks():
    """Flush dirty Page Cache pages to disk when the platform supports it."""
    sync = getattr(os, "sync", None)
    if sync is not None:
        sync()


def page_cache_pressure_kb():
    """Return ``(Dirty_kB, Writeback_kB)``, or ``None`` when unavailable."""
    try:
        with open(MEMINFO_PATH, "r", encoding="ascii", errors="replace") as file:
            values = {}
            for line in file:
                parts = line.split()
                if len(parts) >= 2 and parts[0].rstrip(":") in (
                    "Dirty",
                    "Writeback",
                ):
                    values[parts[0].rstrip(":")] = int(parts[1])
    except (OSError, ValueError):
        return None
    if "Dirty" not in values or "Writeback" not in values:
        return None
    return values["Dirty"], values["Writeback"]


def wait_for_page_cache_settle(timeout=60.0, quiet_seconds=QUIET_SECONDS):
    """Wait until Dirty and Writeback stay low for a short quiet period.

    Args:
        timeout (float, optional): Maximum wait in seconds. Default: ``60``.
        quiet_seconds (float, optional): Required low-pressure time.
            Default: ``1.0``.

    Returns:
        bool: ``True`` when the cache settled, ``False`` on timeout or when
        the Linux meminfo file is unavailable.
    """
    deadline = time.monotonic() + max(0.0, float(timeout))
    low_since = None
    while time.monotonic() < deadline:
        pressure = page_cache_pressure_kb()
        if pressure is None:
            return False
        if max(pressure) <= SETTLED_KB:
            if low_since is None:
                low_since = time.monotonic()
            elif time.monotonic() - low_since >= quiet_seconds:
                return True
        else:
            low_since = None
        time.sleep(0.2)
    return False
