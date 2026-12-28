r"""Offline IMU bias and thermal-drift calibration.

The module reads ``imu.csv`` and ``board.csv`` from one session folder. It
finds quiet windows where the sensor is stationary, fits a per-axis line
against SoC temperature, and appends calibrated columns to ``imu.csv``:
``ax_cal,ay_cal,az_cal,gx_cal,gy_cal,gz_cal``. Raw columns are never
changed. It also writes ``imu_calibration.json`` with the fit details.

Calibration model per axis, where ``T`` is the board temperature in degrees
Celsius and ``T_ref`` is the reference temperature:

* Gyroscope: ``cal = raw - (bias + slope * (T - T_ref))``.
* Accelerometer: ``cal = raw - slope * (T - T_ref)``.

The gyroscope constant bias comes from the quiet windows, because a
stationary gyroscope reads only bias and noise. A stationary accelerometer
also reads gravity, so its mean mixes bias with gravity. The module removes
only the temperature-dependent part of the accelerometer signal. This is
safe for any mounting orientation. A constant accelerometer offset stays in
the data.

The scan is streaming: it keeps only window statistics, so long recordings
use little memory. Rows are copied in a second pass with the new columns.
"""
from __future__ import annotations

import bisect
import csv
import logging
import math
import os
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils.file_lock import write_json_file

logger = logging.getLogger(__name__)

_RAW_AXES = ("ax", "ay", "az", "gx", "gy", "gz")
_OUTPUT_COLUMNS = (
    "ax_cal", "ay_cal", "az_cal", "gx_cal", "gy_cal", "gz_cal",
)
_GYRO_AXES = ("gx", "gy", "gz")
_ACCEL_AXES = ("ax", "ay", "az")
_DEFAULT_TEMP_REF_C = 25.0
_NOMINAL_GRAVITY_G = 1.0

DEFAULT_WINDOW_S = 0.5
DEFAULT_MIN_WINDOW_SAMPLES = 5
DEFAULT_MAX_GYRO_STD_DPS = 0.2
DEFAULT_MAX_ACCEL_STD_G = 0.02
DEFAULT_MAX_ACCEL_NORM_ERROR_G = 0.15
DEFAULT_MIN_TEMP_SPAN_C = 0.2


def _parse_int(value: Any) -> Optional[int]:
    text = ("" if value is None else str(value)).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return int(round(float(text)))
        except (ValueError, OverflowError):
            return None


def _parse_float(value: Any) -> Optional[float]:
    text = ("" if value is None else str(value)).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def _read_board_temperatures(
    data_dir,
) -> Tuple[List[int], List[float]]:
    r"""Read sorted ``(ts_ns, temp_c)`` pairs from ``board.csv``."""
    path = Path(data_dir) / "board.csv"
    times: List[int] = []
    temps: List[float] = []
    if not path.is_file():
        return times, temps
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                ts_ns = _parse_int(row.get("ts_ns"))
                temp_c = _parse_float(row.get("temp"))
                if ts_ns is None or temp_c is None:
                    continue
                if times and ts_ns <= times[-1]:
                    continue
                times.append(ts_ns)
                temps.append(temp_c)
    except (OSError, csv.Error, UnicodeError) as exc:
        logger.warning("[IMUCal] Could not read board.csv: %s", exc)
    return times, temps


def _make_temperature_lookup(times: List[int], temps: List[float]):
    r"""Return a function that interpolates board temperature by time."""
    if not times or not temps:
        def _no_temp(_ts_ns):
            return None
        return _no_temp

    def _temp_at(ts_ns: int) -> Optional[float]:
        pos = bisect.bisect_right(times, ts_ns)
        if pos <= 0:
            return temps[0]
        if pos >= len(times):
            return temps[-1]
        t0, t1 = times[pos - 1], times[pos]
        if t1 <= t0:
            return temps[pos]
        frac = (ts_ns - t0) / float(t1 - t0)
        return temps[pos - 1] + frac * (temps[pos] - temps[pos - 1])

    return _temp_at


def _finish_window(
    current: Optional[Dict[str, Any]],
    windows: List[Dict[str, Any]],
    min_samples: int,
    max_gyro_std: float,
    max_accel_std: float,
    max_accel_norm_error: float,
) -> None:
    if current is None or current["count"] < min_samples:
        return
    n = current["count"]
    means = list(current["mean"])
    stds = []
    for axis in range(6):
        variance = current["m2"][axis] / n
        stds.append(math.sqrt(max(0.0, variance)))
    # Gyro indices 3..5, accel indices 0..2.
    if any(stds[i] > max_gyro_std for i in (3, 4, 5)):
        return
    if any(stds[i] > max_accel_std for i in (0, 1, 2)):
        return
    accel_norm = math.sqrt(
        means[0] ** 2 + means[1] ** 2 + means[2] ** 2
    )
    if abs(accel_norm - _NOMINAL_GRAVITY_G) > max_accel_norm_error:
        return
    start_ts = current["start_ns"]
    end_ts = current["last_ns"]
    mid_ns = start_ts + (end_ts - start_ts) // 2
    windows.append({
        "ts_ns": mid_ns,
        "mean": means,
        "std": stds,
        "samples": n,
    })


def _scan_static_windows(
    path: Path,
    window_s: float,
    min_samples: int,
    max_gyro_std: float,
    max_accel_std: float,
    max_accel_norm_error: float,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], int]:
    r"""Scan ``imu.csv`` and return header info, quiet windows, row count."""
    windows: List[Dict[str, Any]] = []
    window_ns = max(1, int(round(window_s * 1e9)))
    total_rows = 0
    current: Optional[Dict[str, Any]] = None
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                return None, windows, 0
            fields = [field.strip() for field in header]
            required = ("ts_ns",) + _RAW_AXES
            missing = [name for name in required if name not in fields]
            if missing:
                return {
                    "fields": fields,
                    "missing": missing,
                    "index": {},
                }, windows, 0
            index = {name: fields.index(name) for name in required}
            ts_index = index["ts_ns"]
            axis_indices = [index[name] for name in _RAW_AXES]
            for row in reader:
                if len(row) < len(fields):
                    continue
                ts_ns = _parse_int(row[ts_index])
                if ts_ns is None:
                    continue
                values = []
                bad = False
                for axis_index in axis_indices:
                    value = _parse_float(row[axis_index])
                    if value is None:
                        bad = True
                        break
                    values.append(value)
                if bad:
                    continue
                total_rows += 1
                if current is None:
                    current = {
                        "start_ns": ts_ns,
                        "last_ns": ts_ns,
                        "count": 0,
                        "mean": [0.0] * 6,
                        "m2": [0.0] * 6,
                    }
                elif ts_ns - current["start_ns"] >= window_ns:
                    _finish_window(
                        current, windows, min_samples,
                        max_gyro_std, max_accel_std,
                        max_accel_norm_error,
                    )
                    current = {
                        "start_ns": ts_ns,
                        "last_ns": ts_ns,
                        "count": 0,
                        "mean": [0.0] * 6,
                        "m2": [0.0] * 6,
                    }
                current["last_ns"] = ts_ns
                current["count"] += 1
                count = current["count"]
                for axis in range(6):
                    value = values[axis]
                    delta = value - current["mean"][axis]
                    current["mean"][axis] += delta / count
                    current["m2"][axis] += delta * (
                        value - current["mean"][axis]
                    )
    except (OSError, csv.Error, UnicodeError) as exc:
        logger.warning("[IMUCal] Could not read imu.csv: %s", exc)
        return None, [], 0
    _finish_window(
        current, windows, min_samples,
        max_gyro_std, max_accel_std, max_accel_norm_error,
    )
    return {
        "fields": fields,
        "missing": [],
        "index": {name: fields.index(name) for name in ("ts_ns",) + _RAW_AXES},
    }, windows, total_rows


def _fit_axis(
    values: List[float],
    temperatures: List[Optional[float]],
    temp_ref_c: float,
    fit_slope: bool,
) -> Dict[str, float]:
    r"""Fit ``value = bias + slope * (T - T_ref)`` to static means."""
    mean_value = statistics.fmean(values)
    bias = mean_value
    slope = 0.0
    pairs = [
        (temp, value)
        for temp, value in zip(temperatures, values)
        if temp is not None
    ]
    if fit_slope and len(pairs) >= 2:
        xs = [temp - temp_ref_c for temp, _ in pairs]
        ys = [value for _, value in pairs]
        mean_x = statistics.fmean(xs)
        mean_y = statistics.fmean(ys)
        variance = sum((x - mean_x) ** 2 for x in xs)
        if variance > 1e-12:
            slope = sum(
                (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)
            ) / variance
            bias = mean_y - slope * mean_x
    residual_values = []
    for value, temp in zip(values, temperatures):
        delta_t = 0.0 if temp is None else temp - temp_ref_c
        residual_values.append(value - (bias + slope * delta_t))
    before_rmse = math.sqrt(
        sum((value - mean_value) ** 2 for value in values) / len(values)
    )
    after_rmse = math.sqrt(
        sum(value ** 2 for value in residual_values) / len(values)
    )
    return {
        "static_mean": float(mean_value),
        "bias_at_ref": float(bias),
        "slope_per_c": float(slope),
        "rmse_before": float(before_rmse),
        "rmse_after": float(after_rmse),
    }


def _format_value(value: float) -> str:
    text = format(value, ".9g")
    return "0" if text in ("-0", "-0.0") else text


def calibrate_imu_session(
    data_dir,
    window_s: float = DEFAULT_WINDOW_S,
    min_window_samples: int = DEFAULT_MIN_WINDOW_SAMPLES,
    max_gyro_std_dps: float = DEFAULT_MAX_GYRO_STD_DPS,
    max_accel_std_g: float = DEFAULT_MAX_ACCEL_STD_G,
    max_accel_norm_error_g: float = DEFAULT_MAX_ACCEL_NORM_ERROR_G,
    min_temp_span_c: float = DEFAULT_MIN_TEMP_SPAN_C,
) -> Optional[Dict[str, Any]]:
    r"""Fit IMU bias and thermal drift for one session folder.

    The method reads ``imu.csv`` and ``board.csv``, selects quiet windows
    (low gyro and accel variance and an accel norm near 1 g), and fits an
    affine temperature model per axis. It then appends ``ax_cal`` ...
    ``gz_cal`` to ``imu.csv`` and writes ``imu_calibration.json``.

    Raw columns stay unchanged. Gyro columns lose bias and thermal drift.
    Accel columns lose only thermal drift, because the static accel mean
    includes gravity.

    Args:
        data_dir: Session folder that holds ``imu.csv``.
        window_s (float, optional): Window length in seconds.
            Default: ``0.5``.
        min_window_samples (int, optional): Minimum samples in a window.
            Default: ``5``.
        max_gyro_std_dps (float, optional): Maximum gyro standard deviation
            for a quiet window, in deg/s. Default: ``0.2``.
        max_accel_std_g (float, optional): Maximum accel standard deviation
            for a quiet window, in g. Default: ``0.02``.
        max_accel_norm_error_g (float, optional): Maximum distance of the
            static accel norm from 1 g. Default: ``0.15``.
        min_temp_span_c (float, optional): Minimum temperature range needed
            to fit a thermal slope. Default: ``0.2``.

    Returns:
        dict | None: Calibration result, also stored in
        ``imu_calibration.json``. ``None`` when ``imu.csv`` is missing or
        unreadable. The result has ``ok`` False when no quiet window exists
        or a column is missing.
    """
    path = Path(data_dir) / "imu.csv"
    if not path.is_file():
        logger.info("[IMUCal] imu.csv not found in %s", data_dir)
        return None
    window_s = max(0.01, float(window_s))
    min_samples = max(2, int(min_window_samples))
    header_info, windows, total_rows = _scan_static_windows(
        path,
        window_s,
        min_samples,
        float(max_gyro_std_dps),
        float(max_accel_std_g),
        float(max_accel_norm_error_g),
    )
    if header_info is None:
        return None
    if header_info.get("missing"):
        result = {
            "ok": False,
            "reason": "missing_columns",
            "missing_columns": list(header_info["missing"]),
        }
        write_json_file(Path(data_dir) / "imu_calibration.json", result)
        return result
    if not windows:
        result = {
            "ok": False,
            "reason": "no_static_windows",
            "static_windows": 0,
            "samples": total_rows,
        }
        write_json_file(
            Path(data_dir) / "imu_calibration.json", result
        )
        return result

    temp_times, temp_values = _read_board_temperatures(data_dir)
    temp_at = _make_temperature_lookup(temp_times, temp_values)
    window_temps = [
        temp_at(window["ts_ns"]) for window in windows
    ]
    valid_temps = [temp for temp in window_temps if temp is not None]
    if valid_temps:
        temp_ref_c = float(statistics.median(valid_temps))
        temp_min_c = float(min(valid_temps))
        temp_max_c = float(max(valid_temps))
        temp_span_c = temp_max_c - temp_min_c
        temperature_source = "board.csv"
    else:
        temp_ref_c = _DEFAULT_TEMP_REF_C
        temp_min_c = None
        temp_max_c = None
        temp_span_c = 0.0
        temperature_source = None
    fit_slope = (
        len(valid_temps) >= 2 and temp_span_c >= float(min_temp_span_c)
    )

    axis_fits: Dict[str, Dict[str, Any]] = {}
    for axis_number, axis_name in enumerate(_RAW_AXES):
        values = [window["mean"][axis_number] for window in windows]
        fit = _fit_axis(values, window_temps, temp_ref_c, fit_slope)
        is_accel = axis_name in _ACCEL_AXES
        fit["units"] = "g" if is_accel else "deg/s"
        # The accel constant offset mixes bias and gravity. Keep it out of
        # the correction so the gravity vector stays in the data.
        fit["bias_removed"] = not is_accel
        fit["correction_bias"] = 0.0 if is_accel else fit["bias_at_ref"]
        axis_fits[axis_name] = fit

    derived_fields = [
        field.strip()
        for field in header_info["fields"]
    ]
    output_fields = list(derived_fields)
    output_index: Dict[str, int] = {}
    for column in _OUTPUT_COLUMNS:
        if column not in output_fields:
            output_fields.append(column)
        output_index[column] = output_fields.index(column)
    index = header_info["index"]
    ts_index = index["ts_ns"]
    raw_indices = {name: index[name] for name in _RAW_AXES}
    tmp_path = path.with_suffix(".csv.tmp")
    try:
        with path.open("r", newline="", encoding="utf-8") as src, \
                tmp_path.open("w", newline="", encoding="utf-8") as dst:
            reader = csv.reader(src)
            writer = csv.writer(dst, lineterminator="\n")
            next(reader, None)
            writer.writerow(output_fields)
            for row in reader:
                if len(row) < len(derived_fields):
                    row = row + [""] * (len(derived_fields) - len(row))
                elif len(row) > len(derived_fields):
                    row = row[:len(derived_fields)]
                out_row = [""] * len(output_fields)
                for position, _field in enumerate(derived_fields):
                    out_row[position] = row[position]
                ts_ns = _parse_int(row[ts_index])
                raw_values = {
                    name: _parse_float(row[raw_indices[name]])
                    for name in _RAW_AXES
                }
                temp_c = temp_at(ts_ns) if ts_ns is not None else None
                delta_t = (
                    temp_ref_c if temp_c is None else temp_c
                ) - temp_ref_c
                for axis_number, axis_name in enumerate(_RAW_AXES):
                    raw_value = raw_values[axis_name]
                    column = _OUTPUT_COLUMNS[axis_number]
                    if raw_value is None:
                        out_row[output_index[column]] = ""
                        continue
                    fit = axis_fits[axis_name]
                    correction = (
                        fit["correction_bias"]
                        + fit["slope_per_c"] * delta_t
                    )
                    out_row[output_index[column]] = _format_value(
                        raw_value - correction
                    )
                writer.writerow(out_row)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, path)
    except (OSError, csv.Error, UnicodeError) as exc:
        logger.warning("[IMUCal] Could not rewrite imu.csv: %s", exc)
        try:
            tmp_path.unlink()
        except OSError:
            pass
        return None

    result = {
        "ok": True,
        "method": "static_window_affine",
        "output_csv": "imu.csv",
        "metadata_file": "imu_calibration.json",
        "columns": list(_OUTPUT_COLUMNS),
        "units": {"accel": "g", "gyro": "deg/s"},
        "temperature_source": temperature_source,
        "temperature_reference_c": temp_ref_c,
        "temperature_min_c": temp_min_c,
        "temperature_max_c": temp_max_c,
        "temperature_span_c": temp_span_c,
        "thermal_slope_fitted": bool(fit_slope),
        "window_s": window_s,
        "min_window_samples": min_samples,
        "max_gyro_std_dps": float(max_gyro_std_dps),
        "max_accel_std_g": float(max_accel_std_g),
        "max_accel_norm_error_g": float(max_accel_norm_error_g),
        "min_temp_span_c": float(min_temp_span_c),
        "window_count": len(windows),
        "static_windows": len(windows),
        "static_samples": sum(window["samples"] for window in windows),
        "samples": total_rows,
        "axes": axis_fits,
    }
    write_json_file(Path(data_dir) / "imu_calibration.json", result)
    logger.info(
        "[IMUCal] Calibrated %d static windows (%d samples) in %s",
        len(windows), total_rows, data_dir,
    )
    return result
