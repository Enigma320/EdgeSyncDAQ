r"""Shared helpers for reading recorder session data.

Both the Streamlit UI and the live viewers need the same CSV parsing and
frame-selection logic. Keeping it here avoids duplicated implementations.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .common import read_last_line_from


def normalize_column(name: str) -> str:
    r"""Return a lowercase alphanumeric key for fuzzy CSV header matching.

    Args:
        name (str): Raw CSV header name.

    Returns:
        str: Lowercase text with non-alphanumeric characters removed.
    """
    return "".join(ch for ch in name.lower() if ch.isalnum())


def find_column(fieldnames: Iterable[str], *candidates: str) -> Optional[str]:
    r"""Find the first header name whose normalized form matches a candidate.

    Args:
        fieldnames: Header names from a CSV file.
        *candidates: Normalized candidate names in priority order.

    Returns:
        The original header name, or ``None`` when no candidate matches.
    """
    normalized = {normalize_column(name): name for name in fieldnames}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def frame_sort_key(path: Path) -> float:
    r"""Sort frame files by numeric epoch stamp; fall back to mtime.

    Args:
        path (pathlib.Path): Frame file path.

    Returns:
        float: Numeric file stem, or modification time when the stem is
        not numeric.
    """
    try:
        return float(path.stem)
    except (TypeError, ValueError):
        return path.stat().st_mtime


def latest_frame_path(folder: Path) -> Optional[Path]:
    r"""Return the newest frame file in ``folder``.

    Args:
        folder (pathlib.Path): Folder that contains frame files.

    Returns:
        pathlib.Path | None: Newest file, or ``None`` when the folder is
        missing or empty.
    """
    if not folder.exists():
        return None
    files = [p for p in folder.iterdir() if p.is_file()]
    if not files:
        return None
    files.sort(key=frame_sort_key)
    return files[-1]


def read_csv_tail(path: Path, max_bytes: int = 65536) -> List[str]:
    r"""Return text lines from the last ``max_bytes`` of a file.

    Args:
        path: File to read.
        max_bytes: Maximum number of trailing bytes to read.

    Returns:
        list[str]: Decoded lines. An unreadable file returns an empty list.
    """
    try:
        if not path.exists():
            return []
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", errors="replace")
        return data.splitlines()
    except OSError:
        return []


def get_latest_sensor_data(data_dir: str, sensor: str) -> Dict[str, Any]:
    r"""Read the header and last data row of ``<sensor>.csv``.

    Args:
        data_dir: Session folder.
        sensor: Sensor CSV stem, for example ``"imu"``.

    Returns:
        dict: Header name to last value mapping, or ``{}`` when missing.
    """
    csv_path = Path(data_dir) / f"{sensor}.csv"
    if not csv_path.exists():
        return {}
    try:
        # Read only the header and the tail line, not the whole CSV.
        with csv_path.open("rb") as f:
            header_line = f.readline()
            if not header_line:
                return {}
            try:
                last_line = read_last_line_from(f)
            except IndexError:
                return {}
        header_text = header_line.decode("utf-8", errors="replace")
        last_text = (
            last_line.decode("utf-8", errors="replace")
            if isinstance(last_line, (bytes, bytearray))
            else last_line
        )
        header = next(csv.reader([header_text]), [])
        values = next(csv.reader([last_text]), [])
        if not header or not values or values == header:
            return {}
        return {
            name: (values[i] if i < len(values) else "")
            for i, name in enumerate(header)
            if name
        }
    except (OSError, csv.Error):
        return {}
