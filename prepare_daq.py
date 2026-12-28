"""Keep the daemon log small before a new recording starts.

Run this script before you start data acquisition. It checks
``collector_daemon.log`` and keeps only the newest lines. The default limit is
5000 lines. The script does not change any other file.

Usage::

    python3 prepare_daq.py
    python3 prepare_daq.py --log /path/to/collector_daemon.log
    python3 prepare_daq.py --max-lines 5000
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

try:
    from edgesyncdaq.utils.process_check import pid_looks_like_daemon
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from edgesyncdaq.utils.process_check import pid_looks_like_daemon

HERE = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = HERE / "collector_daemon.log"
DEFAULT_MAX_LINES = 5000

# Read the file backwards in blocks. Do not read a very large file into memory.
CHUNK_SIZE = 256 * 1024
MAX_TAIL_BYTES = 8 * 1024 * 1024


def read_tail(log_path, max_lines):
    """Read the end of the log file.

    Return ``(start_offset, lines)``. ``lines`` is a list of byte lines with
    their line endings. ``start_offset`` is the byte offset of the first line
    in the list. If it is not zero, the first item may be a part of a line.
    """
    with open(log_path, "rb") as file_obj:
        file_obj.seek(0, os.SEEK_END)
        start = file_obj.tell()

        tail = b""
        newline_count = 0

        while (
            start > 0
            and newline_count <= max_lines
            and len(tail) < MAX_TAIL_BYTES
        ):
            step = min(CHUNK_SIZE, start)
            start -= step
            file_obj.seek(start)
            tail = file_obj.read(step) + tail
            newline_count = tail.count(b"\n")

    lines = tail.splitlines(keepends=True)

    if start > 0 and lines:
        # The first item can be a part of a line. Drop it.
        lines = lines[1:]

    return start, lines


def _daemon_running(
    pid_path=DEFAULT_LOG_PATH.parent / "state" / "collector_pid.txt"
):
    r"""Return the live collector daemon PID, or ``None``."""
    try:
        with open(pid_path, "r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
        pid = int(data.get("pid"))
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    if pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    except OSError:
        return None
    if not pid_looks_like_daemon(pid):
        return None
    return pid


def prepare_log(log_path=DEFAULT_LOG_PATH, max_lines=DEFAULT_MAX_LINES):
    """Limit the log file to its newest ``max_lines`` lines.

    Return a small result dictionary. The log file is not touched when it has
    ``max_lines`` lines or fewer.
    """
    log_path = Path(log_path)
    max_lines = int(max_lines)
    running_pid = _daemon_running(
        log_path.parent / "state" / "collector_pid.txt"
    )
    if running_pid is not None:
        raise RuntimeError(
            f"Collector daemon is running (PID {running_pid}). "
            "Stop it before trimming the log."
        )

    result = {
        "path": str(log_path),
        "max_lines": max_lines,
        "lines_before": 0,
        "lines_after": 0,
        "trimmed": False,
        "missing": False,
    }

    if max_lines < 1:
        raise ValueError("max_lines must be 1 or more")

    if not log_path.is_file():
        result["missing"] = True
        return result

    start, lines = read_tail(log_path, max_lines)
    result["lines_before"] = len(lines) if start == 0 else None
    result["lines_after"] = len(lines)

    if start == 0 and len(lines) <= max_lines:
        # The whole file fits; no need to rewrite it.
        result["lines_before"] = len(lines)
        result["lines_after"] = len(lines)
        return result

    # When start > 0, older bytes still exist even if the tail holds fewer
    # than max_lines lines (for example, very long lines hit MAX_TAIL_BYTES).
    keep = lines[-max_lines:] if lines else []

    # Write the new file next to the old one, then swap it in. A crash in the
    # middle leaves the old log in place.
    fd, temp_name = tempfile.mkstemp(
        prefix=log_path.name + ".", suffix=".tmp", dir=str(log_path.parent)
    )
    try:
        with os.fdopen(fd, "wb") as temp_file:
            temp_file.writelines(keep)
        os.replace(temp_name, str(log_path))
    except BaseException:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise

    result["trimmed"] = True
    result["lines_after"] = len(keep)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Keep only the newest lines of collector_daemon.log."
    )
    parser.add_argument(
        "--log",
        default=str(DEFAULT_LOG_PATH),
        help="path to the daemon log file (default: %(default)s)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=DEFAULT_MAX_LINES,
        help="number of lines to keep (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        result = prepare_log(args.log, args.max_lines)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if result["missing"]:
        print(f"Log file not found: {result['path']}")
        print("Nothing to do.")
        return 0

    if result["trimmed"]:
        print(f"Trimmed {result['path']}")
        print(f"Kept the newest {result['lines_after']} lines.")
    else:
        print(f"Log file OK: {result['path']}")
        print(f"Lines: {result['lines_after']} (limit {result['max_lines']})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
