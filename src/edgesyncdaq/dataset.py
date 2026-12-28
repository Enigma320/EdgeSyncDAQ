r"""Standardized EdgeSyncDAQ session loader and dataset exporters.

``SessionDataset`` reads a recorded session without loading every frame into
memory. It gives nearest-neighbor and linear-interpolation time queries on
all sensor CSV files and random-access frame bytes for directory, blob, tar,
and MCAP stores. Export helpers write MCAP, HDF5, or Parquet datasets for ML
and SLAM tools.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_SENSOR_FILES = {
    "imu": "imu.csv",
    "mag": "mag.csv",
    "bmp": "bmp.csv",
    "gps": "gps.csv",
    "board": "board.csv",
    "camera": "camera.csv",
}


def _number_or_zero(value) -> float:
    r"""Return a finite float, with ``None``, bad text, or NaN/Inf as ``0.0``."""
    if value is None:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _parse_number(text: str):
    text = text.strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        try:
            value = float(text)
            return value if math.isfinite(value) else None
        except ValueError:
            return None


class SensorTable:
    r"""One sensor CSV table with vectorized time queries."""

    def __init__(self, name: str, fields: List[str], rows: List[Dict[str, str]]):
        self.name = name
        self.fields = list(fields)
        self.rows = rows
        ts_values = []
        valid_indices = []
        for index, row in enumerate(rows):
            value = _parse_number(row.get("ts_ns", ""))
            if value is not None:
                ts_values.append(int(value))
                valid_indices.append(index)
        # Sort by timestamp for searchsorted while keeping row order stable.
        order = sorted(range(len(valid_indices)), key=lambda i: ts_values[i])
        self._row_indices = [valid_indices[i] for i in order]
        self.ts_ns = np.array([ts_values[i] for i in order], dtype=np.int64)
        self._numeric: Dict[str, np.ndarray] = {}
        self._numeric_masks: Dict[str, np.ndarray] = {}
        self._numeric_fields: List[str] = []
        self._has_numeric: Dict[str, bool] = {}
        for field in self.fields:
            if field == "ts_ns":
                continue
            values = []
            numeric = True
            for row in rows:
                parsed = _parse_number(row.get(field, ""))
                if parsed is None and (row.get(field, "") or "").strip() != "":
                    numeric = False
                    break
                values.append(parsed)
            # Empty columns are type-unknown: keep as string.
            if numeric and any(v is not None for v in values):
                is_int = all(
                    isinstance(v, int) for v in values if v is not None
                )
                if is_int:
                    arr = np.array(
                        [v if v is not None else 0 for v in values],
                        dtype=np.int64,
                    )
                    mask = np.array(
                        [v is not None for v in values], dtype=bool
                    )
                else:
                    arr = np.array(
                        [float(v) if v is not None else np.nan for v in values],
                        dtype=np.float64,
                    )
                    mask = np.array(
                        [v is not None for v in values], dtype=bool
                    )
                self._numeric[field] = arr
                self._numeric_masks[field] = mask

                self._numeric_fields.append(field)
                self._has_numeric[field] = True
            else:
                self._numeric[field] = np.array(
                    [row.get(field, "") for row in rows], dtype=object
                )
                self._has_numeric[field] = False

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.row(int(index))

    def row(self, index: int) -> Dict[str, Any]:
        r"""Return one row as a typed dict (ints, floats, str, or None)."""
        row = self.rows[index]
        result: Dict[str, Any] = {}
        for field in self.fields:
            if field == "ts_ns":
                value = _parse_number(row.get(field, ""))
                result[field] = int(value) if value is not None else None
                continue
            if self._has_numeric.get(field):
                arr = self._numeric[field]
                mask = self._numeric_masks.get(field)
                if mask is not None and not bool(mask[index]):
                    result[field] = None
                    continue
                value = arr[index]
                if isinstance(value, (np.integer,)):
                    value = int(value)
                elif isinstance(value, np.floating):
                    value = None if np.isnan(value) else float(value)
                result[field] = value
            else:
                text = (row.get(field, "") or "").strip()
                result[field] = text
        return result

    def _sorted_row(self, sorted_index: int) -> Dict[str, Any]:
        return self.row(self._row_indices[sorted_index])

    def _sorted_values(self, field: str):
        values = self._numeric.get(field)
        if values is None or not self._has_numeric.get(field):
            return None
        return values[self._row_indices]

    @staticmethod
    def _as_int_ns(t_ns) -> int:
        """Convert a timestamp in epoch nanoseconds to an exact integer.

        Args:
            t_ns (int | str | float): Timestamp in nanoseconds. Integer and
                decimal-text inputs keep full precision.

        Returns:
            int: Timestamp rounded to the nearest nanosecond.
        """
        # Epoch nanoseconds exceed float64 integer precision, so keep Python
        # integers and numeric strings exact.
        if isinstance(t_ns, (int, np.integer)):
            return int(t_ns)
        if isinstance(t_ns, str):
            try:
                return int(t_ns.strip())
            except ValueError:
                pass
        return int(round(float(t_ns)))

    def nearest_index(self, t_ns: float) -> Optional[int]:
        r"""Return the row index nearest to ``t_ns``, or ``None`` if empty."""
        n = len(self.ts_ns)
        if n == 0:
            return None
        t = self._as_int_ns(t_ns)
        idx = int(np.searchsorted(self.ts_ns, t, side="left"))
        if idx <= 0:
            return 0
        if idx >= n:
            return n - 1
        left = int(self.ts_ns[idx - 1])
        right = int(self.ts_ns[idx])
        if abs(t - left) <= abs(right - t):
            return idx - 1
        return idx

    def nearest(self, t_ns: float) -> Optional[Dict[str, Any]]:
        r"""Return the row nearest to ``t_ns`` (epoch ns), or ``None``."""
        idx = self.nearest_index(t_ns)
        if idx is None:
            return None
        return self._sorted_row(idx)

    def linear(self, t_ns: float) -> Optional[Dict[str, Any]]:
        r"""Return a linearly interpolated row at ``t_ns`` (epoch ns).

        Values outside the time range clamp to the first or last row.
        """
        n = len(self.ts_ns)
        if n == 0:
            return None
        t = self._as_int_ns(t_ns)
        if t <= int(self.ts_ns[0]):
            row = self._sorted_row(0)
            return row
        if t >= int(self.ts_ns[-1]):
            return self._sorted_row(n - 1)
        right = int(np.searchsorted(self.ts_ns, t, side="left"))
        if right < n and t == int(self.ts_ns[right]):
            return self._sorted_row(right)
        left = max(0, right - 1)
        t0 = int(self.ts_ns[left])
        t1 = int(self.ts_ns[right])
        if t1 == t0:
            return self._sorted_row(left)
        frac = (t - t0) / float(t1 - t0)
        base = self._sorted_row(left)
        result: Dict[str, Any] = {"ts_ns": int(t)}
        for field in self.fields:
            if field == "ts_ns":
                continue
            values = self._sorted_values(field)
            if values is None:
                result[field] = base.get(field)
                continue
            v0 = values[left]
            v1 = values[right]
            if np.issubdtype(values.dtype, np.integer):
                if (
                    (self._numeric_masks.get(field) is not None)
                    and not (
                        bool(self._numeric_masks[field][self._row_indices[left]])
                        and bool(self._numeric_masks[field][self._row_indices[right]])
                    )
                ):
                    result[field] = base.get(field)
                    continue
                base_int = int(v0)
                delta_int = int(v1) - base_int
                result[field] = base_int + int(round(delta_int * frac))
            else:
                a, b = float(v0), float(v1)
                if math.isnan(a) or math.isnan(b):
                    result[field] = base.get(field)
                else:
                    result[field] = a + (b - a) * frac
        return result

    def query(self, t_ns: float, method: str = "nearest") -> Optional[Dict[str, Any]]:
        r"""Query at ``t_ns`` with ``nearest`` or ``linear`` interpolation."""
        method = str(method or "nearest").lower()
        if method in ("nearest", "nearest_neighbor", "nn"):
            return self.nearest(t_ns)
        if method in ("linear", "interp", "interpolate", "linear_interpolation"):
            return self.linear(t_ns)
        raise ValueError("method must be 'nearest' or 'linear'")

    def query_many(
        self, times_ns: Sequence[float], method: str = "nearest"
    ) -> List[Optional[Dict[str, Any]]]:
        r"""Query many timestamps (epoch ns) with the selected method."""
        return [self.query(t, method) for t in times_ns]

    def window(self, start_ns: float, end_ns: float) -> Dict[str, np.ndarray]:
        r"""Return inclusive time-window columns as numpy arrays."""
        start = self._as_int_ns(start_ns)
        end = self._as_int_ns(end_ns)
        lo = int(np.searchsorted(self.ts_ns, start, side="left"))
        hi = int(np.searchsorted(self.ts_ns, end, side="right"))
        out: Dict[str, np.ndarray] = {"ts_ns": self.ts_ns[lo:hi]}
        for field in self.fields:
            if field == "ts_ns":
                continue
            values = self._sorted_values(field)
            out[field] = values[lo:hi] if values is not None else np.array(
                [self._sorted_row(i).get(field) for i in range(lo, hi)],
                dtype=object,
            )
        return out

    def to_columns(self) -> Dict[str, np.ndarray]:
        r"""Return all rows as a column dict sorted by timestamp.

        Note:
            Empty numeric cells keep a placeholder value in the returned
            array (``0`` for integers and ``NaN`` for floats). Use
            :meth:`validity_masks` to find them.
        """
        out = {"ts_ns": self.ts_ns}
        for field in self.fields:
            if field == "ts_ns":
                continue
            values = self._sorted_values(field)
            out[field] = values if values is not None else np.array(
                [self._sorted_row(i).get(field) for i in range(len(self._row_indices))],
                dtype=object,
            )
        return out

    def validity_masks(self) -> Dict[str, np.ndarray]:
        r"""Return validity masks for numeric columns with empty cells.

        Returns:
            dict[str, numpy.ndarray]: Map from field name to a sorted boolean
            array where ``False`` marks an empty cell. Fields without empty
            cells and non-numeric fields are omitted.
        """
        masks: Dict[str, np.ndarray] = {}
        for field in self._numeric_fields:
            mask = self._numeric_masks.get(field)
            if mask is None:
                continue
            sorted_mask = mask[self._row_indices]
            if not bool(np.all(sorted_mask)):
                masks[field] = sorted_mask
        return masks

    def to_rows(self) -> List[Dict[str, Any]]:
        r"""Return all rows as type-converted dicts sorted by ``ts_ns``.

        Rows without a valid ``ts_ns`` value come after the timed rows in
        their original order.
        """
        rows = [self._sorted_row(i) for i in range(len(self._row_indices))]
        valid = set(self._row_indices)
        rows.extend(
            self.row(i)
            for i in range(len(self.rows))
            if i not in valid
        )
        return rows


class SessionDataset:
    r"""Read-only API for one EdgeSyncDAQ session folder.

    Args:
        session_dir (str | os.PathLike): Recorded session folder.
    """

    def __init__(self, session_dir: str | os.PathLike):
        self.session_dir = Path(session_dir)
        self.summary: Dict[str, Any] = {}
        summary_path = self.session_dir / "record_summary.json"
        if summary_path.is_file():
            try:
                loaded = json.loads(
                    summary_path.read_text(encoding="utf-8")
                )
                self.summary = loaded if isinstance(loaded, dict) else {}
            except Exception:
                self.summary = {}
        self.storage = self._detect_storage()
        self.tables: Dict[str, SensorTable] = {}
        self._camera_tables: Dict[int, SensorTable] = {}
        self._store = None
        for name, filename in _SENSOR_FILES.items():
            path = self.session_dir / filename
            if not path.is_file():
                continue
            fields, rows = self._read_csv(path)
            if fields is None:
                continue
            self.tables[name] = SensorTable(name, fields, rows)

    def _detect_storage(self) -> str:
        manifest = self.summary.get("manifest") if isinstance(self.summary, dict) else None
        if isinstance(manifest, dict) and isinstance(manifest.get("config"), dict):
            storage = manifest["config"].get("frame_storage")
            if storage:
                return str(storage).lower()
        for key in ("frame_storage",):
            if isinstance(self.summary, dict) and self.summary.get(key):
                return str(self.summary[key]).lower()
        for base in ("basler_frames", "lwir_frames"):
            for suffix in (".bin", ".tar", ".mcap"):
                if (self.session_dir / f"{base}{suffix}").is_file():
                    return {
                        ".bin": "blob", ".tar": "tar", ".mcap": "mcap"
                    }[suffix]
        return "directory"

    @staticmethod
    def _read_csv(path: Path):
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                return list(reader.fieldnames or []), list(reader)
        except (OSError, csv.Error, UnicodeDecodeError):
            return None, None

    @property
    def sensor_names(self) -> List[str]:
        r"""Return the sorted names of tables loaded from CSV files."""
        return sorted(self.tables.keys())

    def table(self, sensor: str) -> SensorTable:
        r"""Return a sensor table by name or camera alias.

        Raises:
            KeyError: If the sensor name is unknown.
        """
        sensor = str(sensor).lower()
        if sensor in ("camera_0", "camera0", "frame_m", "basler"):
            return self.camera_table(0)
        if sensor in ("camera_1", "camera1", "frame_t", "lwir"):
            return self.camera_table(1)
        if sensor not in self.tables:
            raise KeyError(f"Unknown sensor table: {sensor}")
        return self.tables[sensor]

    def camera_table(self, cam_id: int = 0) -> SensorTable:
        r"""Return the cached table for camera ``cam_id`` (0 or 1)."""
        cam_id = int(cam_id)
        if cam_id in self._camera_tables:
            return self._camera_tables[cam_id]
        table = self.tables.get("camera")
        if table is None:
            empty = SensorTable("camera", ["cam_id", "ts_ns"], [])
        else:
            rows = [
                row for row in table.rows
                if str(row.get("cam_id", "")).strip() == str(cam_id)
            ]
            empty = SensorTable(f"camera_{cam_id}", table.fields, rows)
        self._camera_tables[cam_id] = empty
        return empty

    def timestamps(self, sensor: str) -> np.ndarray:
        r"""Return sorted timestamps (epoch ns) for ``sensor``."""
        return self.table(sensor).ts_ns

    def query(
        self, sensor: str, t_ns: float, method: str = "nearest"
    ) -> Optional[Dict[str, Any]]:
        r"""Query one sensor at ``t_ns`` (epoch ns) with a time method."""
        return self.table(sensor).query(t_ns, method)

    def nearest(self, sensor: str, t_ns: float) -> Optional[Dict[str, Any]]:
        r"""Return the nearest sample for ``sensor`` at ``t_ns`` (epoch ns)."""
        return self.query(sensor, t_ns, "nearest")

    def interpolate(self, sensor: str, t_ns: float) -> Optional[Dict[str, Any]]:
        r"""Return a linearly interpolated sample at ``t_ns`` (epoch ns)."""
        return self.query(sensor, t_ns, "linear")

    def query_many(
        self, sensor: str, times_ns: Sequence[float], method: str = "nearest"
    ) -> List[Optional[Dict[str, Any]]]:
        r"""Query many timestamps (epoch ns) for one sensor."""
        return self.table(sensor).query_many(times_ns, method)

    def query_all(
        self, t_ns: float, method: str = "nearest"
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        r"""Query every loaded sensor and both cameras at ``t_ns`` (epoch ns)."""
        result = {}
        for name in self.tables:
            if name == "camera":
                result["camera_0"] = self.camera_table(0).query(t_ns, method)
                result["camera_1"] = self.camera_table(1).query(t_ns, method)
            else:
                result[name] = self.tables[name].query(t_ns, method)
        return result

    def window(
        self, sensor: str, start_ns: float, end_ns: float
    ) -> Dict[str, np.ndarray]:
        r"""Return inclusive time-window columns for one sensor."""
        return self.table(sensor).window(start_ns, end_ns)

    # ------------------------------------------------------------- frames
    def frames(self, cam_id: int = 0) -> List[Dict[str, Any]]:
        r"""Return camera frame rows sorted by timestamp."""
        return self.camera_table(cam_id).to_rows()

    def _frame_store(self):
        if self._store is None:
            from .core.frame_storage import open_frame_store
            self._store = open_frame_store(self.storage, self.session_dir)
        return self._store

    def _frame_payload(self, cam_id: int, row: Dict[str, Any]) -> Optional[bytes]:
        typ = "frame_m" if int(cam_id) == 0 else "frame_t"
        if self.storage == "directory":
            folder = self.session_dir / typ
            ts = row.get("ts_ns")
            if folder.is_dir() and ts is not None:
                for path in sorted(folder.glob(f"{int(ts)}.*")):
                    if path.is_file():
                        try:
                            return path.read_bytes()
                        except OSError:
                            return None
            return None
        offset = row.get("byte_offset")
        length = row.get("byte_length")
        if offset is None or length is None:
            return None
        try:
            return self._frame_store().read_bytes(
                typ, int(offset), int(length)
            )
        except (OSError, ValueError):
            return None

    def frame_bytes(self, cam_id: int, row_or_ts) -> Optional[bytes]:
        r"""Return encoded frame bytes for a row dict or nearest timestamp.

        Args:
            cam_id (int): Camera ID, 0 for Basler or 1 for LWIR.
            row_or_ts (dict | int | float | str): Camera row dictionary, or
                epoch timestamp in nanoseconds. Integer and text timestamps
                keep full nanosecond precision.

        Returns:
            bytes | None: Raw frame payload, or ``None`` when missing.
        """
        if isinstance(row_or_ts, dict):
            row = row_or_ts
        else:
            row = self.camera_table(cam_id).nearest(row_or_ts)
        if row is None:
            return None
        return self._frame_payload(cam_id, row)

    def frame_image(self, cam_id: int, row_or_ts):
        r"""Decode a frame to a numpy image, or return ``None`` on failure."""
        payload = self.frame_bytes(cam_id, row_or_ts)
        if payload is None:
            return None
        try:
            import cv2  # type: ignore
            if hasattr(cv2, "imdecode"):
                arr = np.frombuffer(payload, dtype=np.uint8)
                image = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                if image is not None:
                    return image
        except Exception:
            pass
        try:
            import io

            from PIL import Image
            return np.asarray(Image.open(io.BytesIO(payload)))
        except Exception:
            return None

    def iter_frames(self, cam_id: int = 0) -> Iterator[Tuple[Dict[str, Any], Optional[bytes]]]:
        r"""Yield ``(row, encoded_bytes_or_None)`` for each camera frame."""
        for row in self.frames(cam_id):
            yield row, self._frame_payload(cam_id, row)

    def close(self) -> None:
        r"""Close the frame store and release its file handles; safe to repeat."""
        if self._store is not None:
            try:
                self._store.close()
            except Exception:
                pass
            self._store = None

    def __del__(self):
        r"""Release an open frame store if the caller did not call close."""
        try:
            self.close()
        except Exception:
            pass


# --------------------------------------------------------------- MCAP writer

_MCAP_MAGIC = b"\x89MCAP0\r\n"


def _mcap_record(opcode: int, payload: bytes) -> bytes:
    return bytes((opcode,)) + len(payload).to_bytes(8, "little") + payload


def _mcap_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return len(raw).to_bytes(4, "little") + raw


class _McapWriter:
    def __init__(self, path: Path, profile: str = "edgesyncdaq"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("wb")
        self.handle.write(_MCAP_MAGIC)
        self._record(0x01, _mcap_str(profile) + _mcap_str("edgesyncdaq.dataset"))
        self._next_channel = 1
        self._sequence = 0

    def _record(self, opcode: int, payload: bytes) -> None:
        self.handle.write(_mcap_record(opcode, payload))

    def add_json_channel(self, topic: str, schema_name: str, fields: List[str]) -> int:
        r"""Add a JSON channel and return its numeric channel id."""
        channel_id = self._next_channel
        self._next_channel += 1
        schema_data = json.dumps({
            "type": "object",
            "properties": {field: {} for field in fields},
        }).encode("utf-8")
        schema_id = channel_id
        schema_payload = (
            schema_id.to_bytes(2, "little")
            + _mcap_str(schema_name)
            + _mcap_str("jsonschema")
            + len(schema_data).to_bytes(4, "little")
            + schema_data
        )
        self._record(0x03, schema_payload)
        channel_payload = (
            channel_id.to_bytes(2, "little")
            + schema_id.to_bytes(2, "little")
            + _mcap_str(topic)
            + _mcap_str("json")
            + (0).to_bytes(4, "little")
        )
        self._record(0x04, channel_payload)
        return channel_id

    def add_raw_channel(self, topic: str, encoding: str = "application/octet-stream") -> int:
        r"""Add a raw-bytes channel and return its numeric channel id."""
        channel_id = self._next_channel
        self._next_channel += 1
        channel_payload = (
            channel_id.to_bytes(2, "little")
            + (0).to_bytes(2, "little")
            + _mcap_str(topic)
            + _mcap_str(encoding)
            + (0).to_bytes(4, "little")
        )
        self._record(0x04, channel_payload)
        return channel_id

    def write_message(self, channel_id: int, log_time_ns: int, payload: bytes) -> None:
        r"""Write one message with a log time in integer nanoseconds."""
        self._sequence += 1
        body = (
            channel_id.to_bytes(2, "little")
            + self._sequence.to_bytes(4, "little")
            + int(log_time_ns).to_bytes(8, "little", signed=False)
            + int(log_time_ns).to_bytes(8, "little", signed=False)
            + payload
        )
        self._record(0x05, body)

    def close(self) -> None:
        r"""Write the MCAP footer and close the file; safe to repeat."""
        if self.handle is None:
            return
        try:
            self._record(0x0F, b"\x00" * 4)
            # Footer: summary_start, summary_offset_start, summary_crc
            self._record(
                0x02,
                (0).to_bytes(8, "little")
                + (0).to_bytes(8, "little")
                + (0).to_bytes(4, "little"),
            )
            self.handle.write(_MCAP_MAGIC)
        finally:
            self.handle.close()
            self.handle = None


def export_mcap(
    dataset: SessionDataset | str | os.PathLike,
    output_path: str | os.PathLike,
    *,
    include_frames: bool = True,
) -> Path:
    r"""Export all sensors and optional frame bytes to one MCAP file.

    Args:
        dataset: Loaded session or session folder path.
        output_path: Output file or existing folder.
        include_frames (bool, optional): Add raw frame messages. Default: ``True``.

    Returns:
        Path: Path to the written MCAP file.
    """
    created = not isinstance(dataset, SessionDataset)
    if created:
        dataset = SessionDataset(dataset)
    output_path = Path(output_path)
    target = output_path / "dataset.mcap" if output_path.is_dir() else output_path
    writer = _McapWriter(target)
    try:
        channels = {}
        for name, table in dataset.tables.items():
            topic = f"/edgesyncdaq/{name}"
            channels[name] = writer.add_json_channel(
                topic, f"edgesyncdaq/{name}", table.fields
            )
            for row in table.to_rows():
                ts = row.get("ts_ns")
                if ts is None:
                    continue
                payload = json.dumps(row, default=str, separators=(",", ":")).encode("utf-8")
                writer.write_message(channels[name], int(ts), payload)
        if include_frames:
            for cam_id, typ in ((0, "frame_m"), (1, "frame_t")):
                frames = dataset.frames(cam_id)
                if not frames:
                    continue
                channel = writer.add_raw_channel(
                    f"/edgesyncdaq/{typ}", "application/octet-stream"
                )
                for frame_row, payload in dataset.iter_frames(cam_id):
                    if payload is None:
                        continue
                    ts = frame_row.get("ts_ns")
                    if ts is None:
                        continue
                    # Raw frame bytes only; camera.csv rows are exported once
                    # in the sensor-table pass above.
                    writer.write_message(channel, int(ts), payload)
    finally:
        writer.close()
        if created:
            dataset.close()
    return target


def export_hdf5(
    dataset: SessionDataset | str | os.PathLike,
    output_path: str | os.PathLike,
    *,
    include_frames: bool = True,
) -> Path:
    r"""Export one HDF5 file with one group per sensor.

    Args:
        dataset: Loaded session or session folder path.
        output_path: Output file or existing folder.
        include_frames (bool, optional): Add frame datasets. Default: ``True``.

    Returns:
        Path: Path to the written HDF5 file.

    Raises:
        ImportError: If ``h5py`` is not installed.
    """
    try:
        import h5py  # type: ignore
    except Exception as exc:
        raise ImportError(
            "h5py is required for HDF5 export; install edgesyncdaq[export]"
        ) from exc
    created = not isinstance(dataset, SessionDataset)
    if created:
        dataset = SessionDataset(dataset)
    output_path = Path(output_path)
    if output_path.is_dir():
        output_path = output_path / "dataset.h5"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as handle:
        handle.attrs["schema"] = "edgesyncdaq.dataset.v1"
        handle.attrs["source_session"] = str(dataset.session_dir)
        sensors_group = handle.create_group("sensors")
        for name, table in dataset.tables.items():
            group = sensors_group.create_group(name)
            masks = table.validity_masks()
            for field, values in table.to_columns().items():
                if values.dtype == object:
                    dt = h5py.string_dtype(encoding="utf-8")
                    strings = ["" if v is None else str(v) for v in values]
                    group.create_dataset(field, data=strings, dtype=dt)
                else:
                    group.create_dataset(field, data=values)
                    mask = masks.get(field)
                    if mask is not None:
                        group.create_dataset(
                            f"{field}__valid", data=mask
                        )
            group.attrs["rows"] = len(table)
        if include_frames:
            frames_group = handle.create_group("frames")
            for cam_id, typ in ((0, "frame_m"), (1, "frame_t")):
                group = frames_group.create_group(typ)
                rows = dataset.frames(cam_id)
                if not rows:
                    continue
                ts = np.array([int(row["ts_ns"]) for row in rows if row.get("ts_ns") is not None], dtype=np.int64)
                group.create_dataset("ts_ns", data=ts)
                # Keep one bytes entry per timestamp row. A missing frame
                # payload becomes an empty array so indexes stay aligned.
                payloads = []
                for row in rows:
                    if row.get("ts_ns") is None:
                        continue
                    payload = dataset.frame_bytes(cam_id, row)
                    if payload is None:
                        payloads.append(np.empty(0, dtype=np.uint8))
                    else:
                        payloads.append(
                            np.frombuffer(payload, dtype=np.uint8)
                        )
                if payloads:
                    vlen = h5py.vlen_dtype(np.dtype("uint8"))
                    ds = group.create_dataset(
                        "bytes", (len(payloads),), dtype=vlen
                    )
                    for i, payload in enumerate(payloads):
                        ds[i] = payload
    if created:
        dataset.close()
    return output_path


def export_parquet(
    dataset: SessionDataset | str | os.PathLike,
    output_dir: str | os.PathLike,
    *,
    include_frames: bool = True,
) -> Dict[str, Path]:
    r"""Export one Parquet file per sensor plus frame metadata/bytes.

    Args:
        dataset: Loaded session or session folder path.
        output_dir: Output folder.
        include_frames (bool, optional): Add frame Parquet files. Default: ``True``.

    Returns:
        dict[str, Path]: Map from table name to written Parquet path.

    Raises:
        ImportError: If ``pyarrow`` is not installed.
    """
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except Exception as exc:
        raise ImportError(
            "pyarrow is required for Parquet export; install edgesyncdaq[export]"
        ) from exc
    created = not isinstance(dataset, SessionDataset)
    if created:
        dataset = SessionDataset(dataset)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, Path] = {}
    for name, table in dataset.tables.items():
        columns = table.to_columns()
        masks = table.validity_masks()
        arrays = []
        names = []
        for field, values in columns.items():
            names.append(field)
            if values.dtype == object:
                arrays.append(pa.array([None if v is None else str(v) for v in values]))
            else:
                mask = masks.get(field)
                if mask is not None:
                    arrays.append(pa.array(values, mask=~mask))
                else:
                    arrays.append(pa.array(values))
        pq.write_table(pa.table(dict(zip(names, arrays))), output_dir / f"{name}.parquet")
        outputs[name] = output_dir / f"{name}.parquet"
    if include_frames:
        for cam_id, typ in ((0, "frame_m"), (1, "frame_t")):
            rows = dataset.frames(cam_id)
            if not rows:
                continue
            payloads = []
            payload_ts = []
            for row in rows:
                if row.get("ts_ns") is None:
                    continue
                payload = dataset.frame_bytes(cam_id, row)
                if payload is not None:
                    payloads.append(payload)
                    payload_ts.append(int(row["ts_ns"]))
            table = pa.table({
                "ts_ns": pa.array(payload_ts, type=pa.int64()),
                "data": pa.array(payloads, type=pa.binary()),
            })
            path = output_dir / f"{typ}_frames.parquet"
            pq.write_table(table, path)
            outputs[typ] = path
    if created:
        dataset.close()
    return outputs


def _payload_ext(payload: bytes) -> str:
    r"""Return the file extension for an encoded frame payload."""
    if payload.startswith(b"\xff\xd8"):
        return ".jpg"
    if payload.startswith(b"\x89PNG"):
        return ".png"
    if payload.startswith(b"\x93NUMPY"):
        return ".npy"
    return ".bin"


def _imu_axis(row: dict, axis: str, use_calibrated: bool) -> float:
    r"""Return an IMU value, preferring non-empty calibrated columns."""
    if use_calibrated:
        value = row.get(f"{axis}_cal")
        if value is not None and str(value).strip() != "":
            return _number_or_zero(value)
    return _number_or_zero(row.get(axis))


def _seconds_text(ts_ns: int) -> str:
    r"""Format a nanosecond timestamp as ``seconds.nanoseconds``."""
    sign = "-" if ts_ns < 0 else ""
    ts_ns = abs(int(ts_ns))
    return f"{sign}{ts_ns // 1_000_000_000}.{ts_ns % 1_000_000_000:09d}"



def export_euroc(
    dataset: SessionDataset | str | os.PathLike,
    output_path: str | os.PathLike,
    *,
    include_frames: bool = True,
    use_calibrated: bool = True,
) -> Path:
    r"""Export a session in EuRoC MAV format for VIO/SLAM benchmarks.

    Args:
        dataset: Loaded session or session folder path.
        output_path: Output folder that receives ``mav0/``.
        include_frames (bool, optional): Copy frame images. Default: ``True``.
        use_calibrated (bool, optional): Use calibrated IMU columns when
            present. Default: ``True``.
    """
    created = not isinstance(dataset, SessionDataset)
    if created:
        dataset = SessionDataset(dataset)
    root = Path(output_path)
    mav = root / "mav0"
    (mav / "imu0").mkdir(parents=True, exist_ok=True)
    imu_table = dataset.tables.get("imu")
    with (mav / "imu0" / "data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["#timestamp [ns]", "w_RS_S_x [rad s^-1]", "w_RS_S_y [rad s^-1]",
             "w_RS_S_z [rad s^-1]", "a_RS_S_x [m s^-2]", "a_RS_S_y [m s^-2]",
             "a_RS_S_z [m s^-2]"]
        )
        if imu_table is not None:
            for row in imu_table.to_rows():
                ts = row.get("ts_ns")
                if ts is None:
                    continue
                writer.writerow([
                    int(ts),
                    _imu_axis(row, "gx", use_calibrated) * math.pi / 180.0,
                    _imu_axis(row, "gy", use_calibrated) * math.pi / 180.0,
                    _imu_axis(row, "gz", use_calibrated) * math.pi / 180.0,
                    _imu_axis(row, "ax", use_calibrated) * 9.80665,
                    _imu_axis(row, "ay", use_calibrated) * 9.80665,
                    _imu_axis(row, "az", use_calibrated) * 9.80665,
                ])
    for cam_id in (0, 1):
        cam_rows = dataset.camera_table(cam_id).to_rows()
        if not cam_rows and cam_id != 0:
            continue
        cam_dir = mav / f"cam{cam_id}"
        data_dir = cam_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        with (cam_dir / "data.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["#timestamp [ns]", "filename"])
            for row in cam_rows:
                ts = row.get("ts_ns")
                if ts is None:
                    continue
                payload = dataset.frame_bytes(cam_id, row) if include_frames else None
                ext = _payload_ext(payload) if payload is not None else ".png"
                filename = f"{int(ts)}{ext}"
                writer.writerow([int(ts), filename])
                if include_frames and payload is not None:
                    (data_dir / filename).write_bytes(payload)
    if created:
        dataset.close()
    return root


def export_tum(
    dataset: SessionDataset | str | os.PathLike,
    output_path: str | os.PathLike,
    *,
    include_frames: bool = True,
    use_calibrated: bool = True,
) -> Path:
    r"""Export a session in a TUM-VI-style layout for VIO/SLAM benchmarks.

    Args:
        dataset: Loaded session or session folder path.
        output_path: Output folder that receives ``imu.txt`` and ``cam0/``.
        include_frames (bool, optional): Copy frame images. Default: ``True``.
        use_calibrated (bool, optional): Use calibrated IMU columns when
            present. Default: ``True``.
    """
    created = not isinstance(dataset, SessionDataset)
    if created:
        dataset = SessionDataset(dataset)
    root = Path(output_path)
    root.mkdir(parents=True, exist_ok=True)
    imu_table = dataset.tables.get("imu")
    with (root / "imu.txt").open("w", encoding="utf-8") as handle:
        if imu_table is not None:
            for row in imu_table.to_rows():
                ts = row.get("ts_ns")
                if ts is None:
                    continue
                handle.write(
                    f"{_seconds_text(ts)} "
                    f"{_imu_axis(row, 'gx', use_calibrated) * math.pi / 180.0} "
                    f"{_imu_axis(row, 'gy', use_calibrated) * math.pi / 180.0} "
                    f"{_imu_axis(row, 'gz', use_calibrated) * math.pi / 180.0} "
                    f"{_imu_axis(row, 'ax', use_calibrated) * 9.80665} "
                    f"{_imu_axis(row, 'ay', use_calibrated) * 9.80665} "
                    f"{_imu_axis(row, 'az', use_calibrated) * 9.80665}\n"
                )
    for cam_id in (0, 1):
        cam_rows = dataset.camera_table(cam_id).to_rows()
        if not cam_rows and cam_id != 0:
            continue
        cam_dir = root / f"cam{cam_id}"
        (cam_dir / "images").mkdir(parents=True, exist_ok=True)
        with (cam_dir / "times.txt").open("w", encoding="utf-8") as handle:
            for row in cam_rows:
                ts = row.get("ts_ns")
                if ts is None:
                    continue
                payload = dataset.frame_bytes(cam_id, row) if include_frames else None
                ext = _payload_ext(payload) if payload is not None else ".png"
                filename = f"{int(ts)}{ext}"
                handle.write(f"{_seconds_text(ts)} {filename}\n")
                if include_frames and payload is not None:
                    (cam_dir / "images" / filename).write_bytes(payload)
    if created:
        dataset.close()
    return root


def export_session(
    session_dir: str | os.PathLike,
    output_path: str | os.PathLike,
    fmt: str = "mcap",
    *,
    include_frames: bool = True,
):
    r"""Load a native session and export it in a supported format.

    Args:
        session_dir: Session folder to read.
        output_path: Output file or folder.
        fmt (str, optional): ``mcap``, ``hdf5``, ``parquet``, ``euroc``, or
            ``tum``. Default: ``"mcap"``.
        include_frames (bool, optional): Include frame payloads. Default: ``True``.

    Returns:
        Path | dict[str, Path]: Exported path, or a mapping of output paths for
        the ``parquet`` format.

    Raises:
        ValueError: If ``fmt`` is unknown.
    """
    dataset = SessionDataset(session_dir)
    try:
        fmt = str(fmt or "mcap").lower()
        if fmt == "mcap":
            return export_mcap(dataset, output_path, include_frames=include_frames)
        if fmt in ("hdf5", "h5"):
            return export_hdf5(dataset, output_path, include_frames=include_frames)
        if fmt in ("parquet", "pq"):
            return export_parquet(dataset, output_path, include_frames=include_frames)
        if fmt in ("euroc", "euroc_mav", "mav"):
            return export_euroc(dataset, output_path, include_frames=include_frames)
        if fmt in ("tum", "tumvi", "tum-vi", "tum_vi"):
            return export_tum(dataset, output_path, include_frames=include_frames)
        raise ValueError("format must be mcap, hdf5, parquet, euroc, or tum")
    finally:
        dataset.close()
