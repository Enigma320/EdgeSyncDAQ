"""Prepare the daemon log and build the native backends.

By default the script keeps only the newest 5000 lines of
``collector_daemon.log``. It writes a temporary file and swaps it in safely.
The script does not change any other file unless a build or capability flag
is given.

Native backend options:

* ``--build-cpp`` builds the C++20 daemon ``edgesyncdaqd`` with CMake.
* ``--build-rust`` builds the Rust daemon ``edgesyncdaq-rs`` with Cargo.
* ``--build-all`` builds both daemons.
* ``--build-type {Release,Debug}`` selects the build type. Default: Release.
* ``--setcap`` grants ``cap_sys_nice`` and ``cap_ipc_lock`` with ``sudo``.
* ``--binary PATH`` adds an existing binary for ``--setcap``.

Usage::

    python3 prepare_daq.py
    python3 prepare_daq.py --log /path/to/collector_daemon.log
    python3 prepare_daq.py --max-lines 5000
    python3 prepare_daq.py --build-all
    python3 prepare_daq.py --setcap --binary src/native/cpp/build/edgesyncdaqd
"""

import argparse
import json
import os
import subprocess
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


def _run_command(command):
    r"""Run one build or capability command and return ``True`` on success."""
    print("+", " ".join(str(part) for part in command))
    try:
        completed = subprocess.run(command, check=False)
    except OSError as error:
        print(f"Error: {error}", file=sys.stderr)
        return False
    return completed.returncode == 0


def build_cpp(build_type="Release"):
    r"""Configure and build the C++20 daemon; return its binary path or ``None``.

    Release uses ``build/``. Debug uses ``build-debug/`` so a debug binary
    never replaces the default production executable.
    """
    source = HERE / "src" / "native" / "cpp"
    build_name = "build" if str(build_type).lower() == "release" else "build-debug"
    build_dir = source / build_name
    configure = [
        "cmake", "-S", str(source), "-B", str(build_dir),
        f"-DCMAKE_BUILD_TYPE={build_type}",
    ]
    if not _run_command(configure):
        return None
    if not _run_command(["cmake", "--build", str(build_dir), "--parallel"]):
        return None
    binary = build_dir / "edgesyncdaqd"
    if not binary.is_file():
        print(f"Error: C++ binary not found at {binary}", file=sys.stderr)
        return None
    return binary


def build_rust(build_type="Release"):
    r"""Build the Rust daemon; return its binary path or ``None``."""
    manifest = HERE / "src" / "native" / "rust" / "Cargo.toml"
    command = ["cargo", "build", "--manifest-path", str(manifest)]
    profile = "release" if str(build_type).lower() == "release" else "debug"
    if profile == "release":
        command.append("--release")
    if not _run_command(command):
        return None
    binary = manifest.parent / "target" / profile / "edgesyncdaq-rs"
    if not binary.is_file():
        print(f"Error: Rust binary not found at {binary}", file=sys.stderr)
        return None
    return binary


def apply_capabilities(binaries):
    r"""Apply ``cap_sys_nice`` and ``cap_ipc_lock`` to native binaries."""
    ok = True
    for binary in binaries:
        path = Path(binary)
        if not path.is_file():
            print(f"Error: binary not found for setcap: {path}", file=sys.stderr)
            ok = False
            continue
        if not _run_command(
            ["sudo", "setcap", "cap_sys_nice,cap_ipc_lock=eip", str(path)]
        ):
            ok = False
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Trim the daemon log and optionally build native backends."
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
    parser.add_argument(
        "--build-cpp", action="store_true", help="build the C++20 daemon"
    )
    parser.add_argument(
        "--build-rust", action="store_true", help="build the Rust daemon"
    )
    parser.add_argument(
        "--build-all", action="store_true", help="build both native daemons"
    )
    parser.add_argument(
        "--build-type", choices=["Release", "Debug"], default="Release",
        help="CMake/Cargo build type",
    )
    parser.add_argument(
        "--setcap", action="store_true",
        help="grant cap_sys_nice and cap_ipc_lock to built binaries with sudo",
    )
    parser.add_argument(
        "--binary", default=None,
        help="extra prebuilt native binary path for --setcap",
    )
    args = parser.parse_args(argv)

    built = []
    build_cpp_flag = args.build_cpp or args.build_all
    build_rust_flag = args.build_rust or args.build_all
    if build_cpp_flag:
        binary = build_cpp(args.build_type)
        if binary is None:
            return 1
        built.append(binary)
    if build_rust_flag:
        binary = build_rust(args.build_type)
        if binary is None:
            return 1
        built.append(binary)
    if args.binary:
        built.append(Path(args.binary).expanduser())
    if args.setcap:
        if not built:
            print("Error: --setcap needs --build-cpp, --build-rust, --build-all, or --binary", file=sys.stderr)
            return 1
        if not apply_capabilities(built):
            return 1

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
