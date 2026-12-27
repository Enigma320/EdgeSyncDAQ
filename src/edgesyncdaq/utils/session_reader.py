r"""Shared helpers for reading recorder session data.

Both the Streamlit UI and the live viewers need the same CSV parsing and
frame-selection logic. Keeping it here avoids duplicated implementations.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .common import read_last_line_from


def normalize_column(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def find_column(fieldnames: Iterable[str], *candidates: str) -> Optional[str]:
    normalized = {normalize_column(name): name for name in fieldnames}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def frame_sort_key(path: Path) -> float:
    try:
        return float(path.stem)
    except (TypeError, ValueError):
        return path.stat().st_mtime


def latest_frame_path(folder: Path) -> Optional[Path]:
    if not folder.exists():
        return None
    files = [p for p in folder.iterdir() if p.is_file()]
    if not files:
        return None
    files.sort(key=frame_sort_key)
    return files[-1]


def read_csv_tail(path: Path, max_bytes: int = 65536) -> List[str]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        data = f.read().decode("utf-8", errors="replace")
    return data.splitlines()


def get_latest_sensor_data(data_dir: str, sensor: str) -> Dict[str, Any]:
    csv_path = Path(data_dir) / f"{sensor}.csv"
    if not csv_path.exists():
        return {}
    try:
        with csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return rows[-1] if rows else {}
    except (OSError, csv.Error):
        return {}
