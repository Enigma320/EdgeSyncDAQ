r"""Process identity check for stale PID files."""
from __future__ import annotations


def pid_looks_like_daemon(pid):
    r"""Return ``True`` when PID is the collector daemon (Linux ``/proc``).

    A stale PID file can point at an unrelated process after a reboot or
    PID reuse. Check ``/proc/<pid>/cmdline`` when available; if procfs is
    unavailable or unreadable, keep the conservative answer ``True``.

    Args:
        pid (int | str): Process ID to check.

    Returns:
        bool: ``True`` when the PID looks like the collector daemon.
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    cmdline_path = f"/proc/{pid}/cmdline"
    try:
        with open(cmdline_path, "rb") as file:
            raw = file.read()
    except (OSError, PermissionError):
        return True
    cmdline = raw.replace(b"\x00", b" ").decode(errors="replace")
    return any(
        name in cmdline
        for name in ("collector_daemon", "edgesyncdaqd", "edgesyncdaq-rs")
    )
