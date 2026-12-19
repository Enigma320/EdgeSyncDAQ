import fcntl
import os
import tempfile
import json
from contextlib import contextmanager
from pathlib import Path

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
    """
    Cross-process lock using a sidecar lock file.

    The data file itself is never opened for locking, which avoids changing
    its metadata while it is being read.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"{filepath}.lock")
    fd = None

    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600) #0o600 is the safe default for a lock file
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

            
def atomic_write(filename, data):
    """Write data to file atomically."""
    dir_name = os.path.dirname(filename) or '.'
    # Create a temp file in the same directory (so os.rename is atomic)
    with tempfile.NamedTemporaryFile(mode='w', dir=dir_name, delete=False) as tmp_file:
        tmp_file.write(data)
        temp_name = tmp_file.name
    
    # os.rename is strictly atomic on POSIX systems (Linux/Raspberry Pi)
    os.rename(temp_name, filename)

# def atomic_write(filepath, data):
#     """
#     Atomically replace a file using a temporary file in the same directory.

#     No fsync() is used intentionally: these files are low-rate UI/IPC state,
#     and forcing storage synchronization would add unnecessary latency.
#     """
#     filepath = Path(filepath)
#     filepath.parent.mkdir(parents=True, exist_ok=True)
#     temp_name = None

#     try:
#         with tempfile.NamedTemporaryFile(
#             mode='w',
#             encoding='utf-8',
#             dir=filepath.parent,
#             prefix=f'.{filepath.name}.',
#             suffix='.tmp',
#             delete=False,
#         ) as tmp_file:
#             tmp_file.write(data)
#             tmp_file.flush()
#             temp_name = tmp_file.name

#         os.replace(temp_name, filepath)
#         temp_name = None
#     finally:
#         if temp_name is not None:
#             try:
#                 os.unlink(temp_name)
#             except OSError:
#                 pass
    
def read_json_file(filepath, default=None):
    """Safely read a JSON file with the same cross-process locking"""
    filepath = Path(filepath)
    if not filepath.exists():
        print(f"⚠️ JS file not found {filepath}")
        return default

    try:
        with file_lock(filepath):
            with open(filepath, 'r') as f:
                content = f.read().strip()
                if not content:
                    return default
                return json.loads(content)
    except (json.JSONDecodeError, FileNotFoundError, OSError) as e:
        print(f"⚠️ Could not read JSON file {filepath}: {e}")
        return default
    except Exception as e:
        print(f"⚠️ Unexpected error reading JSON file {filepath}: {e}")
        return default

    
# def write_json_file(filepath, data):
#     """Safely write a JSON file atomically."""
#     try:
#         json_str = json.dumps(data, indent=2)
#         filepath.parent.mkdir(parents=True, exist_ok=True)
#         atomic_write(str(filepath), json_str)
#     except Exception as e:
#         print(f"❌ Failed to write {filepath}: {e}")

def write_json_file(filepath, data):
    """Serialize and atomically write JSON. Returns True on success."""
    filepath = Path(filepath)

    try:
        json_str = json.dumps(data, indent=2, ensure_ascii=False)
        atomic_write(filepath, json_str)
        return True
    except Exception as e:
        print(f"❌ Failed to write JSON file {filepath}: {e}")
        return False