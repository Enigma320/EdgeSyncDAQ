#!/usr/bin/env python3
r"""Verify the integrity of an EdgeSyncDAQ session folder.

Checks:
  * ``record_summary.json`` exists and parses.
  * Frame files on disk match ``camera.csv`` rows and summary write counts.
  * Sensor CSV headers and row counts match the summary counters.
  * Timestamps are monotonic and contain no duplicates.
  * All files use one epoch-nanosecond clock domain and fit the session
    start/end window.
  * Frame reconciliation from the summary has no unaccounted frames.

Usage:
    python scripts/verify_session.py data/2026-01-01_12-00-00_000000
    python scripts/verify_session.py --root data
    python scripts/verify_session.py --root data --json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    from edgesyncdaq.core.data_writer import _SENSOR_FILES
except Exception:  # pragma: no cover - fallback spec
    # Must match edgesyncdaq.core.data_writer._SENSOR_FILES exactly.
    _SENSOR_FILES = {
        "imu": ("imu.csv", "ts_ns,ax,ay,az,gx,gy,gz,latency_s\n"),
        "mag": ("mag.csv", "ts_ns,mx_uT,my_uT,mz_uT,latency_s\n"),
        "bmp": ("bmp.csv", "ts_ns,temp,pressure,latency_s\n"),
        "gps": (
            "gps.csv",
            "ts_ns,latitude,longitude,altitude,altitude_units,num_sats,"
            "gps_qual,horizontal_dil,rx_ts_ns,utc_ns,t_acc_ns,h_acc_mm,"
            "v_acc_mm,pdop,vel_n_mps,vel_e_mps,vel_d_mps\n",
        ),
        "board": (
            "board.csv",
            "ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,"
            "iowait,dirty_kb,writeback_kb\n",
        ),
        "camera": (
            "camera.csv",
            "cam_id,ts_ns,delta,is_outlier,delivery_ns\n",
        ),
    }

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
EPOCH_NS_MIN = 10 ** 15  # about 1970-01-12 in epoch nanoseconds


def _add(checks, name, status, detail, **extra):
    item = {"name": name, "status": status, "detail": detail}
    item.update(extra)
    checks.append(item)
    return item


def _read_csv(path: Path):
    """Return (fieldnames, rows) or (None, None) when unreadable."""
    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            return reader.fieldnames or [], rows
    except (OSError, UnicodeDecodeError, csv.Error):
        return None, None


def _frame_files(session: Path, folder: str) -> List[Path]:
    base = session / folder
    if not base.is_dir():
        return []
    return sorted(
        p for p in base.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".npy"}
    )


def _parse_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _parse_float(value):
    try:
        result = float(str(value).strip())
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _dict_or_empty(value: Any) -> Dict[str, Any]:
    """Return ``value`` when it is a mapping, else an empty dict."""
    return value if isinstance(value, dict) else {}


def _as_count(value: Any) -> int:
    """Convert a summary count to int, using ``0`` for malformed values."""
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _summary_counts(summary: Dict[str, Any]) -> Dict[str, int]:
    frames = _dict_or_empty(summary.get("frames"))
    sensors = _dict_or_empty(summary.get("sensors"))
    return {
        "frame_m": _as_count(
            frames.get("basler_written", frames.get("basler_enqueued", 0))
        ),
        "frame_t": _as_count(
            frames.get("thermal_written", frames.get("thermal_enqueued", 0))
        ),
        "imu": _as_count(sensors.get("imu_count", 0)),
        "mag": _as_count(sensors.get("mag_count", 0)),
        "bmp": _as_count(sensors.get("bmp_count", 0)),
        "gps": _as_count(sensors.get("gps_count", 0)),
        "board": _as_count(sensors.get("board_count", 0)),
    }


def verify_session(session_dir, tolerance_ms: float = 2000.0) -> Dict[str, Any]:
    """Verify one session folder and return a JSON-serializable report."""
    session = Path(session_dir)
    checks: List[Dict[str, Any]] = []
    counts: Dict[str, Any] = {}
    report = {
        "session": str(session),
        "checks": checks,
        "counts": counts,
        "passed": False,
    }
    if not session.is_dir():
        _add(checks, "session_folder", FAIL, f"Folder not found: {session}")
        return report

    summary_path = session / "record_summary.json"
    summary: Dict[str, Any] = {}
    try:
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        if not isinstance(summary, dict):
            raise ValueError("record_summary.json root must be an object")
        _add(
            checks,
            "summary",
            PASS,
            f"record_summary.json parsed (schema={summary.get('schema_version')})",
        )
    except FileNotFoundError:
        summary = {}
        _add(checks, "summary", FAIL, "record_summary.json is missing")
    except Exception as exc:
        summary = {}
        _add(checks, "summary", FAIL, f"record_summary.json is invalid: {exc}")

    if not summary:
        return report

    dry_run = bool(
        summary.get("dry_run", {}).get("enabled", False)
        if isinstance(summary.get("dry_run"), dict)
        else summary.get("dry_run", False)
    )
    counts["dry_run"] = dry_run

    manifest = summary.get("manifest")
    if isinstance(manifest, dict) and manifest.get("schema_version"):
        _add(
            checks,
            "manifest",
            PASS,
            f"manifest schema={manifest.get('schema_version')}",
        )
    else:
        _add(
            checks,
            "manifest",
            WARN,
            "manifest is missing from record_summary.json",
        )

    expected = _summary_counts(summary)
    counts["summary"] = expected

    # --- Reconciliation from summary --------------------------------
    frames = _dict_or_empty(summary.get("frames"))
    reconciliation = frames.get("reconciliation")
    if isinstance(reconciliation, dict):
        if reconciliation.get("ok"):
            _add(
                checks,
                "frame_reconciliation",
                PASS,
                "queued and written frames reconcile "
                f"(enqueued={reconciliation.get('enqueued')}, "
                f"written={reconciliation.get('written')})",
            )
        else:
            _add(
                checks,
                "frame_reconciliation",
                FAIL,
                "unaccounted frames="
                f"{reconciliation.get('unaccounted')} "
                f"({reconciliation})",
            )

    # --- Camera CSV and frame files --------------------------------
    camera_path = session / "camera.csv"
    camera_rows = []
    if camera_path.is_file():
        fields, rows = _read_csv(camera_path)
        if fields is None or "ts_ns" not in fields or "cam_id" not in fields:
            _add(checks, "camera_csv", FAIL, "camera.csv header invalid")
        else:
            camera_rows = rows
            _add(
                checks,
                "camera_csv",
                PASS,
                f"camera.csv rows={len(rows)}",
            )
    elif dry_run:
        _add(checks, "camera_csv", PASS, "dry run: camera.csv not expected")
    elif expected["frame_m"] or expected["frame_t"]:
        _add(checks, "camera_csv", FAIL, "camera.csv is missing")

    camera_ts_by_id: Dict[int, List[int]] = {0: [], 1: []}
    for row in camera_rows:
        cam_id = _parse_int(row.get("cam_id"))
        ts = _parse_int(row.get("ts_ns"))
        if cam_id in camera_ts_by_id and ts is not None:
            camera_ts_by_id[cam_id].append(ts)

    container_mode = any(
        (session / f"basler_frames{suffix}").is_file()
        for suffix in (".bin", ".tar", ".mcap")
    ) or any(
        (session / f"lwir_frames{suffix}").is_file()
        for suffix in (".bin", ".tar", ".mcap")
    )
    for cam_id, folder, _key in ((0, "frame_m", "frame_m"), (1, "frame_t", "frame_t")):
        files = _frame_files(session, folder)
        counts[f"{folder}_files"] = len(files)
        rows_for_cam = len(camera_ts_by_id.get(cam_id, []))
        if container_mode:
            base = "basler_frames" if cam_id == 0 else "lwir_frames"
            container = None
            for suffix in (".bin", ".tar", ".mcap"):
                path = session / f"{base}{suffix}"
                if path.is_file():
                    container = path
                    break
            if container is None:
                if rows_for_cam:
                    _add(
                        checks,
                        f"{folder}_frame_match",
                        FAIL,
                        f"container for {folder} is missing",
                    )
                else:
                    _add(
                        checks,
                        f"{folder}_frame_match",
                        PASS,
                        f"no {folder} rows and no container",
                    )
                continue
            size = container.stat().st_size
            bad = 0
            for row in camera_rows:
                if _parse_int(row.get("cam_id")) != cam_id:
                    continue
                offset = _parse_int(row.get("byte_offset"))
                length = _parse_int(row.get("byte_length"))
                if (
                    offset is None or length is None
                    or length <= 0 or offset < 0
                    or offset + length > size
                ):
                    bad += 1
            if bad:
                _add(
                    checks,
                    f"{folder}_frame_match",
                    FAIL,
                    f"{bad} rows have invalid offset/length in {container.name}",
                )
            else:
                _add(
                    checks,
                    f"{folder}_frame_match",
                    PASS,
                    f"{rows_for_cam} rows have in-bounds offsets in {container.name}",
                )
            continue
        if dry_run:
            if files:
                _add(
                    checks,
                    f"{folder}_frame_match",
                    WARN,
                    f"dry run has {len(files)} files in {folder}",
                )
            continue
        if len(files) != rows_for_cam:
            _add(
                checks,
                f"{folder}_frame_match",
                FAIL,
                f"{folder} files={len(files)} != camera.csv rows={rows_for_cam}",
            )
        else:
            _add(
                checks,
                f"{folder}_frame_match",
                PASS,
                f"{folder} files == camera.csv rows ({len(files)})",
            )

    # --- Sensor CSV headers and row counts -------------------------
    csv_data: Dict[str, Dict[str, Any]] = {}
    for typ, (filename, header) in _SENSOR_FILES.items():
        path = session / filename
        if not path.is_file():
            if dry_run:
                _add(checks, f"{typ}_csv", PASS, "dry run: CSV not expected")
            elif typ == "camera" and camera_rows:
                continue
            elif expected.get(typ, 0) > 0:
                _add(checks, f"{typ}_csv", FAIL, f"{filename} is missing")
            else:
                _add(checks, f"{typ}_csv", WARN, f"{filename} is missing")
            continue
        fields, rows = _read_csv(path)
        if fields is None:
            _add(checks, f"{typ}_csv", FAIL, f"{filename} unreadable")
            continue
        expected_header = [c.strip() for c in header.strip().split(",")]
        # Allow optional refinement/container columns appended to the base
        # schema without treating the session as invalid.
        header_ok = (
            len(fields) >= len(expected_header)
            and fields[:len(expected_header)] == expected_header
        )
        if typ == "camera" and len(fields) >= 5:
            header_ok = (
                fields[:5] == expected_header[:5]
            )
        if not header_ok:
            _add(
                checks,
                f"{typ}_csv_header",
                FAIL,
                f"{filename} header={fields} expected={expected_header}",
            )
        counts[f"{typ}_rows"] = len(rows)
        csv_data[typ] = {"fields": fields, "rows": rows}
        if typ == "camera":
            continue
        counter = expected.get(typ, 0)
        if len(rows) > counter:
            _add(
                checks,
                f"{typ}_row_count",
                FAIL,
                f"{filename} rows={len(rows)} > summary count={counter}",
            )
        elif len(rows) < counter:
            _add(
                checks,
                f"{typ}_row_count",
                WARN,
                f"{filename} rows={len(rows)} < summary count={counter} "
                f"(missing={counter - len(rows)})",
            )
        else:
            _add(
                checks,
                f"{typ}_row_count",
                PASS,
                f"{filename} rows == summary count ({len(rows)})",
            )

    # --- Timestamp monotonicity, duplicates, clock domain ----------
    time_ranges: List[Tuple[str, int, int]] = []
    for typ, data in csv_data.items():
        fields = data["fields"]
        if "ts_ns" not in fields:
            continue
        if typ == "camera":
            for cam_id in (0, 1):
                stamps = camera_ts_by_id.get(cam_id, [])
                name = f"camera.csv cam{cam_id}"
                if not stamps:
                    continue
                duplicates = len(stamps) - len(set(stamps))
                non_increasing = sum(
                    1 for a, b in zip(stamps, stamps[1:]) if b <= a
                )
                strict_decreases = sum(
                    1 for a, b in zip(stamps, stamps[1:]) if b < a
                )
                if strict_decreases:
                    _add(
                        checks,
                        f"monotonic_{name}",
                        FAIL,
                        f"{strict_decreases} decreasing timestamps",
                    )
                elif non_increasing:
                    _add(
                        checks,
                        f"duplicate_ts_{name}",
                        FAIL,
                        f"{non_increasing} duplicate or non-increasing timestamps",
                    )
                else:
                    _add(
                        checks,
                        f"monotonic_{name}",
                        PASS,
                        f"{len(stamps)} strictly increasing timestamps",
                    )
                if stamps and min(stamps) < EPOCH_NS_MIN:
                    _add(
                        checks,
                        f"clock_domain_{name}",
                        FAIL,
                        f"timestamps are not epoch nanoseconds: min={min(stamps)}",
                    )
                time_ranges.append((name, min(stamps), max(stamps)))
            continue

        stamps = []
        invalid = 0
        for row in data["rows"]:
            value = _parse_int(row.get("ts_ns"))
            if value is None:
                invalid += 1
            else:
                stamps.append(value)
        if invalid:
            _add(
                checks,
                f"{typ}_timestamps",
                FAIL,
                f"{invalid} rows have a non-integer ts_ns",
            )
        if not stamps:
            continue
        strict_decreases = sum(
            1 for a, b in zip(stamps, stamps[1:]) if b < a
        )
        duplicates = len(stamps) - len(set(stamps))
        if strict_decreases:
            _add(
                checks,
                f"monotonic_{typ}",
                FAIL,
                f"{strict_decreases} decreasing timestamps in {typ}.csv",
            )
        elif duplicates and typ == "imu":
            _add(
                checks,
                f"duplicate_ts_{typ}",
                FAIL,
                f"{duplicates} duplicate timestamps in {typ}.csv",
            )
        elif duplicates:
            _add(
                checks,
                f"duplicate_ts_{typ}",
                WARN,
                f"{duplicates} duplicate timestamps in {typ}.csv",
            )
        else:
            _add(
                checks,
                f"monotonic_{typ}",
                PASS,
                f"{len(stamps)} strictly increasing timestamps in {typ}.csv",
            )
        if min(stamps) < EPOCH_NS_MIN:
            _add(
                checks,
                f"clock_domain_{typ}",
                FAIL,
                f"timestamps are not epoch nanoseconds: min={min(stamps)}",
            )
        time_ranges.append((f"{typ}.csv", min(stamps), max(stamps)))

    # --- Cross-file clock consistency ------------------------------
    record = _dict_or_empty(summary.get("record"))
    start_s = record.get("start_timestamp")
    end_s = record.get("end_timestamp")
    if (
        time_ranges
        and isinstance(start_s, (int, float))
        and not isinstance(start_s, bool)
        and isinstance(end_s, (int, float))
        and not isinstance(end_s, bool)
        and math.isfinite(float(start_s))
        and math.isfinite(float(end_s))
    ):
        tolerance_ms = float(tolerance_ms)
        if not math.isfinite(tolerance_ms) or tolerance_ms < 0:
            tolerance_ms = 0.0
        tol_ns = int(tolerance_ms * 1e6)
        start_ns = int(float(start_s) * 1e9)
        end_ns = int(float(end_s) * 1e9)
        outside = []
        for name, lo, hi in time_ranges:
            if lo < start_ns - tol_ns or hi > end_ns + tol_ns:
                outside.append(
                    f"{name}: [{lo}, {hi}] outside [{start_ns}, {end_ns}] "
                    f"+/- {tolerance_ms} ms"
                )
        if outside:
            _add(
                checks,
                "cross_file_clock_window",
                FAIL,
                "; ".join(outside),
            )
        else:
            _add(
                checks,
                "cross_file_clock_window",
                PASS,
                f"{len(time_ranges)} file clock ranges fit the session window",
            )
        if len(time_ranges) > 1:
            min_lo = min(r[1] for r in time_ranges)
            max_hi = max(r[2] for r in time_ranges)
            span_s = (max_hi - min_lo) / 1e9
            _add(
                checks,
                "cross_file_clock_span",
                PASS,
                f"all files share the epoch clock; total span={span_s:.3f} s",
            )

        # GPS utc_ns vs receive ts_ns consistency.
        gps_rows = csv_data.get("gps", {}).get("rows", [])
        skews = []
        for row in gps_rows:
            utc = _parse_int(row.get("utc_ns"))
            rx = _parse_int(row.get("ts_ns"))
            if utc is not None and rx is not None:
                skews.append(utc - rx)
        if skews:
            skews.sort()
            median_skew_ms = skews[len(skews) // 2] / 1e6
            if abs(median_skew_ms) > 5000.0:
                _add(
                    checks,
                    "gps_clock_skew",
                    WARN,
                    f"median UTC-receive skew={median_skew_ms:.1f} ms",
                )
            else:
                _add(
                    checks,
                    "gps_clock_skew",
                    PASS,
                    f"median UTC-receive skew={median_skew_ms:.1f} ms",
                )

    report["passed"] = not any(c["status"] == FAIL for c in checks)
    report["warnings"] = sum(1 for c in checks if c["status"] == WARN)
    report["failures"] = sum(1 for c in checks if c["status"] == FAIL)
    return report


def _svg_escape(text: Any) -> str:
    return (
        str(text).replace("&", "&amp;").replace("<", "&lt;")
        .replace(">", "&gt;").replace('"', "&quot;")
    )


def _svg_file(
    path: Path,
    title: str,
    body: List[str],
    width: int = 800,
    height: int = 380,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.0f}" y="24" text-anchor="middle" '
        f'font-family="sans-serif" font-size="16" fill="#111">{_svg_escape(title)}</text>',
        *body,
        '</svg>',
    ]
    path.write_text("\n".join(text), encoding="utf-8")
    return path


def _svg_axes(
    xlabel: str,
    ylabel: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    left: int = 70,
    right: int = 760,
    top: int = 45,
    bottom: int = 330,
) -> List[str]:
    parts = [
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333"/>',
        f'<text x="{(left+right)/2:.0f}" y="{bottom+34}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="12">{_svg_escape(xlabel)}</text>',
        f'<text x="16" y="{(top+bottom)/2:.0f}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="12" '
        f'transform="rotate(-90 16 {(top+bottom)/2:.0f})">{_svg_escape(ylabel)}</text>',
    ]
    for i in range(5):
        frac = i / 4.0
        x = left + (right - left) * frac
        y = bottom - (bottom - top) * frac
        xv = x0 + (x1 - x0) * frac
        yv = y0 + (y1 - y0) * frac
        parts.append(
            f'<line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" y2="{bottom+4}" stroke="#333"/>'
            f'<text x="{x:.1f}" y="{bottom+16}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10">{xv:.3g}</text>'
        )
        parts.append(
            f'<line x1="{left-4}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}" stroke="#333"/>'
            f'<text x="{left-8}" y="{y+3:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="10">{yv:.3g}</text>'
        )
    return parts


def _svg_line_chart(
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    series: List[Dict[str, Any]],
) -> Path:
    left, right, top, bottom = 70, 760, 45, 330
    xs, ys = [], []
    for item in series:
        for x, y in zip(item.get("x", []), item.get("y", [])):
            if x is not None and y is not None:
                xs.append(float(x))
                ys.append(float(y))
    if not xs:
        return _svg_file(path, title, [
            '<text x="400" y="190" text-anchor="middle" font-family="sans-serif" '
            'font-size="14" fill="#777">No data available</text>'
        ])
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        pad = abs(y_min) * 0.05 + 1.0
        y_min -= pad
        y_max += pad
    else:
        pad = (y_max - y_min) * 0.04
        y_min -= pad
        y_max += pad

    def sx(value):
        return left + (float(value) - x_min) / (x_max - x_min) * (right - left)

    def sy(value):
        return bottom - (float(value) - y_min) / (y_max - y_min) * (bottom - top)

    body = _svg_axes(xlabel, ylabel, x_min, x_max, y_min, y_max)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    legend_y = 40
    for idx, item in enumerate(series):
        color = item.get("color") or colors[idx % len(colors)]
        pts = [
            (sx(x), sy(y))
            for x, y in zip(item.get("x", []), item.get("y", []))
            if x is not None and y is not None
        ]
        if len(pts) >= 2:
            point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            body.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{point_text}"/>'
            )
        elif pts:
            body.append(
                f'<circle cx="{pts[0][0]:.1f}" cy="{pts[0][1]:.1f}" r="2.5" fill="{color}"/>'
            )
        label = item.get("label", "")
        if label:
            body.append(
                f'<line x1="{right-170}" y1="{legend_y}" x2="{right-150}" '
                f'y2="{legend_y}" stroke="{color}" stroke-width="2"/>'
                f'<text x="{right-145}" y="{legend_y+4}" font-family="sans-serif" '
                f'font-size="10">{_svg_escape(label)}</text>'
            )
            legend_y += 16
    return _svg_file(path, title, body)


def _svg_histogram(
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    values: List[float],
    bins: int = 30,
) -> Path:
    if not values:
        return _svg_line_chart(path, title, xlabel, ylabel, [])
    lo, hi = min(values), max(values)
    if hi <= lo:
        hi = lo + 1.0
    counts = [0] * bins
    for value in values:
        idx = min(bins - 1, int((value - lo) / (hi - lo) * bins))
        counts[idx] += 1
    max_count = max(counts) or 1
    left, right, top, bottom = 70, 760, 45, 330
    width = (right - left) / bins
    body = _svg_axes(xlabel, ylabel, lo, hi, 0, max_count)
    for idx, count in enumerate(counts):
        h = count / max_count * (bottom - top)
        x = left + idx * width
        if h > 0:
            body.append(
                f'<rect x="{x+0.5:.1f}" y="{bottom-h:.1f}" width="{max(1.0, width-1):.1f}" '
                f'height="{h:.1f}" fill="#1f77b4" opacity="0.85"/>'
            )
    return _svg_file(path, title, body)


def generate_diagnostic_figures(
    session_dir,
    output_dir=None,
) -> Dict[str, str]:
    r"""Write compact SVG diagnostic figures for one session.

    Figures: inter-frame interval histogram, IMU jitter CDF, camera clock
    drift curves, CPU/throttling timeline, and a drop/outlier map.
    """
    session = Path(session_dir)
    out = Path(output_dir) if output_dir else session / "qa_figures"
    out.mkdir(parents=True, exist_ok=True)
    figures: Dict[str, str] = {}

    camera_fields, camera_rows = _read_csv(session / "camera.csv")
    camera_rows = camera_rows or []
    intervals_by_cam: Dict[int, List[float]] = {0: [], 1: []}
    camera_by_cam: Dict[int, List[Any]] = {0: [], 1: []}
    for cam_id in (0, 1):
        rows = []
        for row in camera_rows:
            cid = _parse_int(row.get("cam_id"))
            ts = _parse_int(row.get("ts_ns"))
            if cid == cam_id and ts is not None:
                rows.append((ts, row))
        rows.sort(key=lambda item: item[0])
        camera_by_cam[cam_id] = rows
        intervals_by_cam[cam_id] = [
            (b[0] - a[0]) / 1e6
            for a, b in zip(rows, rows[1:])
            if b[0] > a[0]
        ]
    all_intervals = intervals_by_cam[0] + intervals_by_cam[1]
    figures["interframe_intervals"] = str(_svg_histogram(
        out / "01_interframe_intervals.svg",
        "Inter-frame interval distribution",
        "Interval (ms)", "Frames", all_intervals, bins=30,
    ))

    imu_fields, imu_rows = _read_csv(session / "imu.csv")
    imu_rows = imu_rows or []
    imu_ts = [
        ts for ts in (_parse_int(row.get("ts_ns")) for row in imu_rows)
        if ts is not None
    ]
    jitter_ms = []
    if len(imu_ts) > 2:
        gaps = [b - a for a, b in zip(imu_ts, imu_ts[1:]) if b >= a]
        if gaps:
            ordered = sorted(gaps)
            nominal = ordered[len(ordered) // 2]
            jitter_ms = sorted((gap - nominal) / 1e6 for gap in gaps)
    cdf_x = []
    cdf_y = []
    if jitter_ms:
        n = len(jitter_ms)
        cdf_x = [jitter_ms[0], jitter_ms[-1]]
        cdf_y = [0.0, 1.0]
        if n > 1:
            step = max(1, n // 400)
            cdf_x = [jitter_ms[i] for i in range(0, n, step)] + [jitter_ms[-1]]
            cdf_y = [i / (n - 1) for i in range(0, n, step)] + [1.0]
    figures["imu_jitter_cdf"] = str(_svg_line_chart(
        out / "02_imu_jitter_cdf.svg",
        "IMU inter-sample jitter CDF",
        "Jitter relative to nominal gap (ms)", "CDF",
        [{"x": cdf_x, "y": cdf_y, "label": "IMU jitter"}],
    ))

    drift_series = []
    for cam_id in (0, 1):
        rows = camera_by_cam[cam_id]
        if not rows:
            continue
        t0 = rows[0][0]
        xs, ys = [], []
        step = max(1, len(rows) // 1200)
        for ts, row in rows[::step]:
            delta = _parse_float(row.get("delta"))
            if delta is not None:
                xs.append((ts - t0) / 1e9)
                ys.append(delta / 1e6)
        drift_series.append({
            "x": xs, "y": ys, "label": f"camera {cam_id}",
            "color": "#1f77b4" if cam_id == 0 else "#d62728",
        })
    figures["clock_drift"] = str(_svg_line_chart(
        out / "03_clock_drift.svg",
        "Camera clock delta over session time",
        "Session time (s)", "Delta (ms)", drift_series,
    ))

    board_fields, board_rows = _read_csv(session / "board.csv")
    board_rows = board_rows or []
    cpu_x, cpu_y = [], []
    throttle_x, throttle_y = [], []
    for row in board_rows:
        ts = _parse_int(row.get("ts_ns"))
        if ts is None:
            continue
        x = ts / 1e9
        cpu = _parse_float(row.get("cpu_util"))
        if cpu is not None:
            cpu_x.append(x)
            cpu_y.append(cpu)
        text = (row.get("throttled") or "").strip().lower()
        mask = 0
        if text:
            try:
                mask = int(text, 0)
            except ValueError:
                mask = 1 if text not in {"0", "0x0"} else 0
        throttle_x.append(x)
        throttle_y.append(100.0 if mask else 0.0)
    figures["throttle_cpu_timeline"] = str(_svg_line_chart(
        out / "04_throttle_cpu_timeline.svg",
        "CPU usage and throttling timeline",
        "Session epoch (s)", "CPU % / throttle indicator",
        [
            {"x": cpu_x, "y": cpu_y, "label": "CPU %", "color": "#2ca02c"},
            {"x": throttle_x, "y": throttle_y, "label": "Throttled", "color": "#d62728"},
        ],
    ))

    # Drop map: outlier and large-gap events plus summary drop counters.
    summary = {}
    try:
        summary = json.loads((session / "record_summary.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    frames = _dict_or_empty(summary.get("frames")) if isinstance(summary, dict) else {}
    sensors = _dict_or_empty(summary.get("sensors")) if isinstance(summary, dict) else {}
    data_quality = (
        _dict_or_empty(summary.get("data_quality"))
        if isinstance(summary, dict) else {}
    )
    lanes = []
    for cam_id in (0, 1):
        rows = camera_by_cam[cam_id]
        event_idx = []
        ts_list = [row[0] for row in rows]
        gaps = [b - a for a, b in zip(ts_list, ts_list[1:])]
        nominal = sorted(gaps)[len(gaps) // 2] if gaps else 0
        for idx, (ts, row) in enumerate(rows):
            outlier = (row.get("is_outlier") or "").strip().lower() in {"1", "true"}
            large_gap = (
                idx > 0 and nominal > 0
                and (ts - ts_list[idx - 1]) > 1.5 * nominal
            )
            if outlier or large_gap:
                event_idx.append((idx / max(1, len(rows) - 1), ts))
        lanes.append((cam_id, len(rows), event_idx))
    body = [
        f'<text x="70" y="330" font-family="sans-serif" font-size="11" fill="#333">'
        f'Drops: frames={frames.get("dropped", frames.get("frames_dropped", 0))}, '
        f'queue={frames.get("queue_dropped", frames.get("frames_queue_dropped", 0))}, '
        f'camera_write_fail={frames.get("basler_write_failures", 0)}/{frames.get("thermal_write_failures", 0)}, '
        f'sensors={data_quality.get("sensors_dropped", sensors.get("sensors_dropped", 0))}, '
        f'imu_overflows={sensors.get("imu_fifo_overflows", 0)}</text>'
    ]
    for lane_idx, (cam_id, count, events) in enumerate(lanes):
        y = 100 + lane_idx * 90
        body.append(
            f'<text x="70" y="{y-15}" font-family="sans-serif" font-size="12">'
            f'Camera {cam_id}: {count} frames, {len(events)} outlier/gap events</text>'
        )
        body.append(
            f'<line x1="70" y1="{y}" x2="760" y2="{y}" stroke="#999" stroke-width="1"/>'
        )
        for frac, _ts in events[:500]:
            x = 70 + frac * (760 - 70)
            body.append(
                f'<line x1="{x:.1f}" y1="{y-18}" x2="{x:.1f}" y2="{y+18}" stroke="#d62728" stroke-width="1.2"/>'
            )
    if not any(events for _, _, events in lanes):
        body.append(
            '<text x="400" y="190" text-anchor="middle" font-family="sans-serif" '
            'font-size="14" fill="#2ca02c">No dropout or outlier events</text>'
        )
    figures["drop_map"] = str(_svg_file(
        out / "05_drop_map.svg", "Drop and outlier event map", body
    ))

    # Optional matplotlib PNG copies for papers, when matplotlib is present.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if all_intervals:
            fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=150)
            ax.hist(all_intervals, bins=30, color="#1f77b4")
            ax.set_title("Inter-frame interval distribution")
            ax.set_xlabel("Interval (ms)")
            ax.set_ylabel("Frames")
            fig.tight_layout()
            fig.savefig(out / "01_interframe_intervals.png")
            plt.close(fig)
        if jitter_ms:
            fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=150)
            n = len(jitter_ms)
            ys = [(i + 1) / n for i in range(n)]
            step = max(1, n // 1200)
            ax.plot(jitter_ms[::step], ys[::step], color="#1f77b4")
            ax.set_title("IMU inter-sample jitter CDF")
            ax.set_xlabel("Jitter relative to nominal gap (ms)")
            ax.set_ylabel("CDF")
            fig.tight_layout()
            fig.savefig(out / "02_imu_jitter_cdf.png")
            plt.close(fig)
        if drift_series:
            fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=150)
            for item in drift_series:
                ax.plot(item["x"], item["y"], label=item["label"], color=item["color"])
            ax.set_title("Camera clock delta over session time")
            ax.set_xlabel("Session time (s)")
            ax.set_ylabel("Delta (ms)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / "03_clock_drift.png")
            plt.close(fig)
        if cpu_x or throttle_x:
            fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=150)
            ax.plot(cpu_x, cpu_y, label="CPU %", color="#2ca02c")
            if throttle_x:
                ax.plot(throttle_x, throttle_y, label="Throttled", color="#d62728")
            ax.set_title("CPU usage and throttling timeline")
            ax.set_xlabel("Session epoch (s)")
            ax.set_ylabel("CPU % / throttle indicator")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / "04_throttle_cpu_timeline.png")
            plt.close(fig)
        for name in list(figures):
            png = out / (Path(figures[name]).stem + ".png")
            if png.exists():
                figures[name + "_png"] = str(png)
    except Exception:
        pass

    manifest = out / "figures.json"
    try:
        manifest.write_text(json.dumps(figures, indent=2), encoding="utf-8")
        figures["manifest"] = str(manifest)
    except OSError:
        pass
    return figures


def format_report(report: Dict[str, Any]) -> str:
    lines = [f"Session verification: {report['session']}"]
    for check in report.get("checks", []):
        lines.append(
            f"[{check['status']:4s}] {check['name']}: {check['detail']}"
        )
    verdict = "PASS" if report.get("passed") else "FAIL"
    lines.append(
        f"Result: {verdict} "
        f"({report.get('failures', 0)} failures, "
        f"{report.get('warnings', 0)} warnings)"
    )
    return "\n".join(lines)


def find_sessions(root: Path) -> List[Path]:
    root = Path(root)
    if (root / "record_summary.json").is_file():
        return [root]
    sessions = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "record_summary.json").is_file():
                sessions.append(child)
    return sessions


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify EdgeSyncDAQ session integrity."
    )
    parser.add_argument(
        "session", nargs="?", default=None,
        help="Session folder to verify.",
    )
    parser.add_argument(
        "--root", default=None,
        help="Verify every session folder under this root.",
    )
    parser.add_argument(
        "--json", action="store_true", dest="as_json",
        help="Emit machine-readable JSON.",
    )
    parser.add_argument(
        "--tolerance-ms", type=float, default=2000.0,
        help="Clock window tolerance in milliseconds (default 2000).",
    )
    parser.add_argument(
        "--figures-dir", default=None,
        help="Folder for SVG/PNG QA figures (default session/qa_figures).",
    )
    parser.add_argument(
        "--no-figures", action="store_true",
        help="Skip diagnostic figure generation.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.tolerance_ms) or args.tolerance_ms < 0:
        parser.error("--tolerance-ms must be a finite non-negative number")

    sessions: List[Path] = []
    if args.root:
        sessions = find_sessions(Path(args.root))
    elif args.session:
        sessions = [Path(args.session)]
    else:
        data_root = ROOT / "data"
        sessions = find_sessions(data_root)
        if sessions:
            sessions = [max(sessions, key=lambda p: p.stat().st_mtime)]
    if not sessions:
        print("No session folder found.", file=sys.stderr)
        return 2

    reports = []
    for session in sessions:
        report = verify_session(session, tolerance_ms=args.tolerance_ms)
        if not args.no_figures and session.is_dir():
            try:
                report["figures"] = generate_diagnostic_figures(
                    session, args.figures_dir
                )
            except Exception as exc:
                report["figures_error"] = f"{type(exc).__name__}: {exc}"
        reports.append(report)
    if args.as_json:
        print(json.dumps(reports if len(reports) > 1 else reports[0], indent=2))
    else:
        for report in reports:
            print(format_report(report))
            print()
    return 0 if all(r["passed"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
