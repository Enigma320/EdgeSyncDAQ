r"""Cross-process file locking and atomic JSON helpers.

These helpers protect the state files that the Streamlit UI and the
background daemon read and write.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
    # A partial fcntl shim can exist on Windows without the lock constants.
    if not all(
        hasattr(fcntl, name) for name in ("flock", "LOCK_EX", "LOCK_UN")
    ):
        fcntl = None
except ImportError:  # Windows development hosts
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None

logger = logging.getLogger(__name__)

# Paths whose lock is held by the current thread, for reentrant use.
_HELD_LOCKS = threading.local()

__all__ = [
    # Locking
    "file_lock",
    # Atomic I/O
    "atomic_write",
    # JSON helpers
    "read_json_file",
    "write_json_file",
]


@contextmanager
def file_lock(filepath):
    r"""Take an exclusive cross-process lock for a file.

    The lock uses a sidecar ``<filepath>.lock`` file. The data file itself is
    never opened for locking, so its metadata does not change while a reader
    reads it.

    On Linux it uses ``fcntl.flock``. On Windows it uses ``msvcrt.locking``
    on one byte of the sidecar file. If neither is available the lock is a
    no-op.

    Args:
        filepath (str | os.PathLike): Path of the protected data file.

    Yields:
        None: The lock is held while the context is active.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"{filepath}.lock")
    key = os.path.abspath(str(filepath))
    held = getattr(_HELD_LOCKS, "paths", None)
    if held is None:
        held = set()
        _HELD_LOCKS.paths = held
    if key in held:
        # The current thread already holds this lock.
        yield
        return
    fd = None

    try:
        # 0o600 is a safe default for a lock file.
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        locked = False
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
                locked = True
            elif msvcrt is not None:
                # Windows locks a byte range, so make sure one byte exists.
                os.lseek(fd, 0, os.SEEK_SET)
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                locked = True
            held.add(key)
            try:
                yield
            finally:
                held.discard(key)
        finally:
            if locked:
                try:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    elif msvcrt is not None:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError as e:
                    logger.warning("Could not unlock %s: %s", lock_path, e)
    finally:
        if fd is not None:
            os.close(fd)


def atomic_write(filename, data, fsync=True):
    r"""Write text to a file atomically.

    The function writes a temporary file in the same folder, then renames it
    over the target. A reader sees either the old file or the new file, not
    a partial file.

    Args:
        filename (str | os.PathLike): Target file path.
        data (str): Text to write.
        fsync (bool, optional): Call ``os.fsync`` before the rename. Set to
            ``False`` for frequent state files to avoid ext4 journal commits
            on every 1 Hz write. Default: ``True``.
    """
    dir_name = os.path.dirname(filename) or '.'
    Path(dir_name).mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        # Create a temp file in the same directory (so os.replace is atomic)
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=dir_name, delete=False
        ) as tmp_file:
            temp_name = tmp_file.name
            tmp_file.write(data)
            tmp_file.flush()
            if fsync:
                # Push the new content to the device before the rename, so
                # a crash cannot leave a renamed but empty summary file.
                try:
                    os.fsync(tmp_file.fileno())
                except OSError:
                    logger.debug("Could not fsync %s", temp_name, exc_info=True)
        os.replace(temp_name, filename)
        temp_name = None
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except OSError:
                pass


def read_json_file(filepath, default=None):
    r"""Read a JSON file under the cross-process file lock.

    Args:
        filepath (str | os.PathLike): Path of the JSON file.
        default: Value to return when the file is missing, empty, or not
            valid JSON. Default: ``None``.

    Returns:
        The parsed JSON value, or ``default``.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        logger.warning("JSON file not found: %s", filepath)
        return default

    try:
        with file_lock(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if not content:
                    return default
                return json.loads(content)
    except (json.JSONDecodeError, FileNotFoundError, OSError) as e:
        logger.warning("Could not read JSON file %s: %s", filepath, e)
        return default
    except Exception as e:
        logger.warning("Unexpected error reading JSON file %s: %s", filepath, e)
        return default


def write_json_file(filepath, data, fsync=True):
    r"""Serialize an object to JSON and write it atomically.

    Args:
        filepath (str | os.PathLike): Target file path.
        data: JSON-serializable object.
        fsync (bool, optional): Passed to :func:`atomic_write`. Default: ``True``.

    Returns:
        bool: ``True`` if the write succeeded, else ``False``.
    """
    filepath = Path(filepath)

    try:
        json_str = json.dumps(data, indent=2, ensure_ascii=False)
        with file_lock(filepath):
            atomic_write(filepath, json_str, fsync=fsync)
        return True
    except Exception as e:
        logger.error("Failed to write JSON file %s: %s", filepath, e)
        return False
