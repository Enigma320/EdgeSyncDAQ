r"""Offline non-causal timestamp refinement.

Fits a global piecewise-linear lower envelope to camera ``delta`` values and
to MPU FIFO sample arrivals. Raw/online timestamps are never overwritten:
new ``ts_refined_ns`` and ``delivery_latency_ns`` columns are appended.

Both refiners use two streaming passes: the first pass reads only the small
numeric fields and fits the envelope, and the second pass copies the rows to
a temporary file with the new columns. This keeps memory low on long
multi-hour sessions.
"""
from __future__ import annotations

import csv
import logging
import math
import os
from array import array
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _median_mad(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    n = len(ordered)
    med = ordered[n // 2] if n % 2 else 0.5 * (
        ordered[n // 2 - 1] + ordered[n // 2]
    )
    dev = sorted(abs(v - med) for v in ordered)
    mad = dev[n // 2] if n % 2 else 0.5 * (dev[n // 2 - 1] + dev[n // 2])
    return med, mad


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(len(ordered) - 1, lo + 1)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo))


def sliding_hull(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    r"""Fit the lower convex hull and evaluate it at each input time.

    Args:
        x (numpy.ndarray): Sample times in seconds.
        y (numpy.ndarray): Observed values, for example clock deltas in ns.

    Returns:
        numpy.ndarray: Fitted value at each input ``x``.
    """
    if len(x) == 0:
        return np.array([], dtype=float)
    if len(x) <= 2:
        return np.asarray(y, dtype=float).copy()
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ys = y[order]
    hull: List[int] = []
    for idx in range(len(xs)):
        while len(hull) >= 2:
            i, j = hull[-2], hull[-1]
            # Cross product <= 0 removes points above the lower hull.
            cross = (xs[j] - xs[i]) * (ys[idx] - ys[i]) - (
                ys[j] - ys[i]
            ) * (xs[idx] - xs[i])
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(idx)
    fitted_sorted = np.interp(xs, xs[hull], ys[hull])
    fitted = np.empty_like(fitted_sorted)
    fitted[order] = fitted_sorted
    return fitted


def piecewise_lp(
    x: np.ndarray,
    y: np.ndarray,
    knot_interval_s: float = 30.0,
    quantile: float = 0.005,
) -> np.ndarray:
    r"""Piecewise-linear lower-envelope fit with smoothness regularization.

    Uses asymmetric quantile IRLS on piecewise-linear hat functions with a
    second-difference slope penalty. It approximates the linear program:
    minimize positive delay above the envelope plus a small slope-change
    penalty and a quantile tolerance for quantization noise.

    Args:
        x (numpy.ndarray): Sample times in seconds.
        y (numpy.ndarray): Observed values, for example clock deltas in ns.
        knot_interval_s (float, optional): Knot spacing in seconds.
            Default: ``30.0``.
        quantile (float, optional): Asymmetric quantile in the range
            ``[0, 0.5]``. Default: ``0.005``.

    Returns:
        numpy.ndarray: Fitted value at each input ``x``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n == 0:
        return np.array([], dtype=float)
    if n < 4:
        return np.full(n, float(np.quantile(y, quantile)))
    # Sort by time so the knot layout and span are valid for unsorted input.
    order = np.argsort(x, kind="stable")
    x = x[order]
    y = y[order]
    x0 = float(x[0])
    xs = x - x0
    span = float(xs[-1] - xs[0])
    if span <= 0:
        return np.full(n, float(np.quantile(y, quantile)))
    interval = max(1e-6, float(knot_interval_s))
    if span <= interval * 1.5:
        knots = np.array([float(xs[0]), float(xs[-1])])
    else:
        n_knots = max(2, int(math.ceil(span / interval)) + 1)
        knots = np.unique(
            np.concatenate(([xs[0]], np.linspace(xs[0], xs[-1], n_knots), [xs[-1]]))
        )
    k = len(knots)
    basis = np.zeros((n, k), dtype=float)
    idx = np.searchsorted(knots, xs, side="right") - 1
    idx = np.clip(idx, 0, k - 2)
    widths = knots[idx + 1] - knots[idx]
    widths = np.where(widths == 0, 1.0, widths)
    frac = (xs - knots[idx]) / widths
    basis[np.arange(n), idx] = 1.0 - frac
    basis[np.arange(n), idx + 1] = frac

    # Shift y to small numbers to keep float64 precision.
    y_base = float(y[0])
    ys = y - y_base
    tau = min(max(float(quantile), 1e-4), 0.49)
    weights = np.ones(n, dtype=float)
    # Second-difference smoothness matrix for slopes between knots.
    d2 = np.zeros((max(0, k - 2), k), dtype=float)
    for row in range(k - 2):
        d2[row, row] = 1.0
        d2[row, row + 1] = -2.0
        d2[row, row + 2] = 1.0
    smooth = (d2.T @ d2) if k > 2 else np.zeros((k, k))
    coeff = None
    for _ in range(20):
        w = np.maximum(weights, 1e-9)
        normal = basis.T @ (w[:, None] * basis)
        scale = float(np.sum(w)) / max(1, k)
        normal += (1e-4 * scale + 1e-9) * smooth + 1e-9 * np.eye(k)
        rhs = basis.T @ (w * ys)
        try:
            coeff = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            coeff, *_ = np.linalg.lstsq(normal, rhs, rcond=None)
        fitted = basis @ coeff
        residual = ys - fitted
        weights = np.where(
            residual >= 0,
            tau / np.maximum(residual, 1e-6),
            (1.0 - tau) / np.maximum(-residual, 1e-6),
        )
        weights = np.minimum(weights, 1e6)
    fitted_sorted = basis @ coeff + y_base
    fitted = np.empty_like(fitted_sorted)
    fitted[order] = fitted_sorted
    return fitted


def fit_lower_envelope(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "piecewise_lp",
    knot_interval_s: float = 30.0,
    quantile: float = 0.005,
) -> np.ndarray:
    r"""Fit a lower-envelope curve with the selected offline method.

    Args:
        x: Sample times, for example relative seconds.
        y: Observed values, for example clock deltas in ns.
        method: ``"none"``, ``"sliding_hull"``, or ``"piecewise_lp"``.
        knot_interval_s: Knot spacing for the piecewise fit.
        quantile: Asymmetric quantile used by the piecewise fit.

    Returns:
        numpy.ndarray: Fitted value at each input ``x``.
    """
    method = str(method or "none").lower()
    if method == "none":
        return np.asarray(y, dtype=float).copy()
    if method == "sliding_hull":
        return sliding_hull(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return piecewise_lp(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        knot_interval_s,
        quantile,
    )


def _split_segments(x: np.ndarray, y: np.ndarray) -> List[Tuple[int, int]]:
    n = len(x)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]
    diffs = np.diff(y)
    abs_diffs = [abs(float(v)) for v in diffs]
    _, mad = _median_mad(abs_diffs)
    threshold_ns = max(2_000_000.0, 12.0 * 1.4826 * mad)
    starts = [0]
    for i in range(1, n):
        jump = float(y[i] - y[i - 1])
        if abs(jump) <= threshold_ns:
            continue
        # A real clock step holds the new level for several points. A
        # transient SPI preemption spike returns to the old level on the
        # next point, so it must stay inside the current segment.
        if i + 1 >= n:
            continue
        direction = 1.0 if jump > 0 else -1.0
        end_i = min(n, i + 3)
        sustained = all(
            direction * float(y[j] - y[i - 1]) > 0.5 * threshold_ns
            for j in range(i, end_i)
        )
        if sustained:
            starts.append(i)
    ends = starts[1:] + [n]
    return list(zip(starts, ends))


def _parse_int(value):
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


def refine_camera_csv(
    data_dir,
    method: str = "none",
    knot_interval_s: float = 30.0,
    quantile: float = 0.005,
) -> Optional[Dict[str, Any]]:
    r"""Add offline ``ts_refined_ns`` and ``delivery_latency_ns`` columns.

    Args:
        data_dir (str | os.PathLike): Session folder.
        method (str, optional): ``"none"``, ``"sliding_hull"``, or
            ``"piecewise_lp"``. Default: ``"none"``.
        knot_interval_s (float, optional): Knot spacing in seconds.
            Default: ``30.0``.
        quantile (float, optional): Asymmetric quantile. Default: ``0.005``.

    Returns:
        dict | None: Per-camera fit statistics, or ``None`` when the file is
        missing, the method is ``"none"``, or the rewrite fails.
    """
    path = Path(data_dir) / "camera.csv"
    if not path.is_file() or str(method).lower() == "none":
        return None
    entries_by_cam: Dict[int, List[Tuple]] = {0: [], 1: []}
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            for row_index, row in enumerate(reader):
                cam_id = _parse_int(row.get("cam_id"))
                if cam_id not in entries_by_cam:
                    continue
                ts_ns = _parse_int(row.get("ts_ns"))
                delta = _parse_int(row.get("delta"))
                if ts_ns is None or delta is None:
                    continue
                outlier = (row.get("is_outlier") or "").strip().lower() in (
                    "1", "true"
                )
                delivery = _parse_int(row.get("delivery_ns"))
                # V4L2 LWIR timestamps are already on the session clock; their
                # ``delta`` is delivery latency, not a clock offset.
                if delivery is not None and delta == delivery:
                    sys_ns = int(ts_ns) + int(delivery)
                    delta = 0
                    cam_ns = int(ts_ns)
                else:
                    sys_ns = ts_ns + (delivery or 0)
                    cam_ns = sys_ns - delta
                entries_by_cam[cam_id].append(
                    (row_index, ts_ns, delta, outlier, delivery, sys_ns, cam_ns)
                )
    except (OSError, csv.Error, UnicodeError) as exc:
        logger.warning("[OfflineRefine] Could not read %s: %s", path, exc)
        return None

    cam_stats: Dict[str, Any] = {}
    refined_by_row: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
    for cam_id in (0, 1):
        entries = entries_by_cam[cam_id]
        clean = [entry for entry in entries if not entry[3]]
        if len(clean) < 2:
            continue
        # Keep epoch-nanosecond values exact by fitting on relative seconds
        # and relative nanoseconds; float64 cannot represent every integer
        # near 1.7e18.
        base_cam_ns = int(clean[0][6])
        x = np.array(
            [(entry[6] - base_cam_ns) / 1e9 for entry in clean], dtype=float
        )
        # Keep the epoch-scale delta baseline as an exact integer. Casting
        # both values through float64 before subtraction would quantize
        # epoch-nanosecond deltas by up to ~256 ns.
        y_base_int = int(clean[0][2])
        y_shifted = np.array(
            [float(int(entry[2]) - y_base_int) for entry in clean],
            dtype=float,
        )
        adjusted_idxs = []
        delivery_refined = []
        fit_residuals = []
        drift_ppm = 0.0
        segment_count = 0
        segments_fitted = []
        for seg_start, seg_end in _split_segments(x, y_shifted):
            segment_count += 1
            sx = x[seg_start:seg_end]
            sy = y_shifted[seg_start:seg_end]
            if len(sx) >= 3:
                fitted = fit_lower_envelope(
                    sx, sy, method, knot_interval_s, quantile
                )
            elif len(sx) == 2 and sx[1] > sx[0]:
                slope = float(sy[1] - sy[0]) / float(sx[1] - sx[0])
                fitted = sy[0] + slope * (sx - sx[0])
            else:
                fitted = np.full(len(sx), float(sy[0]) if len(sx) else 0.0)
            segments_fitted.append((sx, fitted))
            span = float(sx[-1] - sx[0]) if len(sx) > 1 else 0.0
            if span > 0:
                slope = float(fitted[-1] - fitted[0]) / span
                drift_ppm = max(drift_ppm, abs(slope) / 1000.0)
            for offset, idx in enumerate(range(seg_start, seg_end)):
                (row_index, ts_ns, delta, _outlier, _delivery,
                 sys_ns, cam_ns) = clean[idx]
                fitted_delta = y_base_int + int(round(float(fitted[offset])))
                refined_ts = int(cam_ns) + fitted_delta
                refined_delivery = int(sys_ns) - refined_ts
                refined_by_row[row_index] = (
                    refined_ts, refined_delivery,
                )
                adjusted_idxs.append(refined_ts - ts_ns)
                delivery_refined.append(refined_delivery)
                fit_residuals.append(abs(float(delta - fitted_delta)))
        # Evaluate outlier rows on the fitted lower envelope too, so OS
        # jitter spikes in rejected rows are corrected in ts_refined_ns.
        for entry in entries:
            if not entry[3]:
                continue
            if not segments_fitted:
                refined_by_row[entry[0]] = (entry[1], entry[4])
                continue
            xval = (int(entry[6]) - base_cam_ns) / 1e9
            chosen = None
            best_dist = None
            for sx_seg, fit_seg in segments_fitted:
                if len(sx_seg) == 0:
                    continue
                if sx_seg[0] <= xval <= sx_seg[-1]:
                    chosen = (sx_seg, fit_seg)
                    best_dist = 0.0
                    break
                dist = min(
                    abs(xval - float(sx_seg[0])),
                    abs(xval - float(sx_seg[-1])),
                )
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    chosen = (sx_seg, fit_seg)
            if chosen is None:
                refined_by_row[entry[0]] = (entry[1], entry[4])
                continue
            sx_seg, fit_seg = chosen
            if len(sx_seg) > 1 and sx_seg[-1] > sx_seg[0]:
                fit_val = float(np.interp(xval, sx_seg, fit_seg))
            else:
                fit_val = float(fit_seg[0]) if len(fit_seg) else 0.0
            fitted_delta = y_base_int + int(round(fit_val))
            refined_ts_out = int(entry[6]) + fitted_delta
            refined_delivery_out = int(entry[5]) - refined_ts_out
            refined_by_row[entry[0]] = (
                refined_ts_out, refined_delivery_out,
            )
        if adjusted_idxs:
            rmse = math.sqrt(
                sum(v * v for v in adjusted_idxs) / len(adjusted_idxs)
            )
            cam_stats[str(cam_id)] = {
                "samples": len(clean),
                "segments": segment_count,
                "online_vs_refined_rmse_ns": rmse,
                "online_vs_refined_p99_ns": _percentile(
                    [abs(v) for v in adjusted_idxs], 99
                ),
                "fit_residual_rmse_ns": math.sqrt(
                    sum(v * v for v in fit_residuals) / len(fit_residuals)
                ),
                "fit_residual_p99_ns": _percentile(fit_residuals, 99),
                "recovered_drift_ppm": drift_ppm,
                "delivery_latency_median_ns": _percentile(delivery_refined, 50),
                "delivery_latency_p99_ns": _percentile(delivery_refined, 99),
                "max_delivery_latency_ns": max(delivery_refined),
            }

    for column in ("ts_refined_ns", "delivery_latency_ns"):
        if column not in fields:
            fields.append(column)
    tmp_path = path.with_suffix(".csv.tmp")
    try:
        with path.open("r", newline="", encoding="utf-8") as src, \
                tmp_path.open("w", newline="", encoding="utf-8") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(
                dst, fieldnames=fields, extrasaction="ignore"
            )
            writer.writeheader()
            for row_index, row in enumerate(reader):
                refined_ts, delivery = refined_by_row.get(
                    row_index, (None, None)
                )
                row["ts_refined_ns"] = (
                    "" if refined_ts is None else str(refined_ts)
                )
                row["delivery_latency_ns"] = (
                    "" if delivery is None else str(delivery)
                )
                writer.writerow(row)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, path)
    except (OSError, csv.Error) as exc:
        logger.warning("[OfflineRefine] Could not rewrite %s: %s", path, exc)
        try:
            tmp_path.unlink()
        except OSError:
            pass
        return None
    return {
        "method": str(method),
        "knot_interval_s": float(knot_interval_s),
        "quantile": float(quantile),
        "cameras": cam_stats,
    }


def refine_imu_csv(
    data_dir,
    method: str = "none",
    knot_interval_s: float = 30.0,
    quantile: float = 0.005,
) -> Optional[Dict[str, Any]]:
    r"""Fit FIFO arrival times against sample index and add refined columns.

    Args:
        data_dir (str | os.PathLike): Session folder.
        method (str, optional): ``"none"``, ``"sliding_hull"``, or
            ``"piecewise_lp"``. Default: ``"none"``.
        knot_interval_s (float, optional): Knot spacing in seconds.
            Default: ``30.0``.
        quantile (float, optional): Asymmetric quantile. Default: ``0.005``.

    Returns:
        dict | None: Fit statistics, or ``None`` when ``imu.csv`` is missing,
        the method is ``"none"``, or too few rows exist.
    """
    path = Path(data_dir) / "imu.csv"
    if not path.is_file() or str(method).lower() == "none":
        return None
    # Compact integer arrays keep memory low for long 1 kHz sessions.
    ts_values = array("q")
    arrivals = array("q")
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            for row in reader:
                ts = _parse_int(row.get("ts_ns"))
                ts_int = int(ts) if ts is not None else 0
                ts_values.append(ts_int)
                lat_text = (row.get("latency_s") or "").strip()
                lat_ns = 0
                if lat_text:
                    try:
                        lat_value = float(lat_text)
                        lat_ns = (
                            max(0, int(round(lat_value * 1e9)))
                            if math.isfinite(lat_value) else 0
                        )
                    except (ValueError, OverflowError):
                        lat_ns = 0
                arrivals.append(ts_int + lat_ns if ts_int else 0)
    except (OSError, csv.Error, UnicodeError):
        return None
    row_count = len(ts_values)
    valid_idx = [i for i in range(row_count) if ts_values[i]]
    if len(valid_idx) < 4:
        return None

    ts_np = np.asarray(ts_values, dtype=np.int64)
    arr_np = np.asarray(arrivals, dtype=np.int64)
    valid_arrivals = arr_np[valid_idx]
    # Nominal period from adjacent valid rows only.
    valid_mask = ts_np > 0
    adjacent = valid_mask[1:] & valid_mask[:-1]
    diffs = (ts_np[1:] - ts_np[:-1])[adjacent]
    diffs = diffs[diffs > 0]
    nominal_period = float(np.median(diffs)) if diffs.size else 1_000_000.0
    if nominal_period <= 0:
        nominal_period = 1_000_000.0

    # Track cumulative FIFO sample count N_k against burst-arrival
    # timestamps t_k. All samples in one FIFO burst share the same read-end
    # arrival (ts_ns + latency), so consecutive equal arrivals form a burst.
    burst_counts = []
    burst_arrivals = []
    prev_arrival = None
    for i, value in enumerate(valid_arrivals):
        arrival_ns = int(value)
        if prev_arrival is not None and abs(arrival_ns - prev_arrival) <= 2:
            burst_counts[-1] = i + 1
            continue
        burst_counts.append(i + 1)
        burst_arrivals.append(arrival_ns)
        prev_arrival = arrival_ns
    base_arrival = int(burst_arrivals[0])
    # x is in nominal seconds, so a fitted slope of 1 means the true
    # hardware period equals nominal_period. Upward SPI preemption delays
    # sit above the lower envelope and do not pull the slope.
    x = np.array(
        [count * nominal_period / 1e9 for count in burst_counts],
        dtype=float,
    )
    y = np.array(
        [value - base_arrival for value in burst_arrivals], dtype=float
    )
    refined_ts_arr = array("q", [0]) * row_count
    refined_del_arr = array("q", [0]) * row_count
    refined_mask = bytearray(row_count)
    drift_ppm = 0.0
    delivery_values = []
    adjustment = []
    residual = []
    segment_count = 0
    fitted_all = np.empty(len(x), dtype=float)
    period_num = 0.0
    period_den = 0.0
    # Split only on real clock steps or FIFO overflows. Raw monotonically
    # increasing burst arrivals grow by one burst interval per point, so
    # detrend them by the nominal sample time before segment detection.
    detrended = y - (x - x[0]) * 1e9
    segments = _split_segments(x, detrended)
    for seg_start, seg_end in segments:
        segment_count += 1
        sx = x[seg_start:seg_end]
        sy = y[seg_start:seg_end]
        if len(sx) >= 3:
            fitted = fit_lower_envelope(
                sx, sy, method, knot_interval_s, quantile
            )
        elif len(sx) == 2 and sx[1] > sx[0]:
            slope = float(sy[1] - sy[0]) / float(sx[1] - sx[0])
            fitted = sy[0] + slope * (sx - sx[0])
        else:
            fitted = np.full(len(sx), float(sy[0]) if len(sx) else 0.0)
        fitted_all[seg_start:seg_end] = fitted
        if len(sx) > 1:
            span_n = float(
                burst_counts[seg_end - 1] - burst_counts[seg_start]
            )
            if span_n > 0:
                seg_delta = float(fitted[-1] - fitted[0])
                period_num += seg_delta
                period_den += span_n
                seg_period = seg_delta / span_n
                drift_ppm = max(
                    drift_ppm,
                    abs(seg_period - nominal_period) / nominal_period * 1e6,
                )

    estimated_period_ns = (
        nominal_period if period_den <= 0
        else period_num / period_den
    )
    skew_ppm = (
        (estimated_period_ns - nominal_period) / nominal_period * 1e6
        if period_den > 0 else 0.0
    )

    # Evaluate the fitted envelope at every sample index to interpolate each
    # burst sample with T_imu(t).
    x_rows = np.array(
        [(i + 1) * nominal_period / 1e9 for i in range(len(valid_idx))],
        dtype=float,
    )
    fitted_rows = np.full(len(valid_idx), np.nan, dtype=float)
    default_slope = estimated_period_ns * 1e9 / nominal_period
    for seg_start, seg_end in segments:
        row_lo = (
            burst_counts[seg_start - 1] if seg_start > 0 else 0
        )
        row_hi = burst_counts[seg_end - 1]
        if row_hi <= row_lo:
            continue
        sx = x[seg_start:seg_end]
        sf = fitted_all[seg_start:seg_end]
        seg_rows = x_rows[row_lo:row_hi]
        if len(sx) > 1 and sx[-1] > sx[0]:
            slope = float(sf[-1] - sf[0]) / float(sx[-1] - sx[0])
        else:
            slope = default_slope
        # Interpolate inside one segment only. Samples of the leading burst
        # sit before ``sx[0]`` (the burst end count), so extrapolate them
        # backward with this segment's slope instead of clamping or
        # stretching them across the segment gap.
        interp_vals = np.interp(seg_rows, sx, sf)
        pre_mask = seg_rows < sx[0]
        if np.any(pre_mask):
            interp_vals[pre_mask] = sf[0] + (
                (seg_rows[pre_mask] - sx[0]) * slope
            )
        fitted_rows[row_lo:row_hi] = interp_vals
    missing_rows = ~np.isfinite(fitted_rows)
    if np.any(missing_rows):
        fitted_rows[missing_rows] = np.interp(
            x_rows[missing_rows], x, fitted_all
        )
    fitted_abs = [
        base_arrival + int(round(float(value))) for value in fitted_rows
    ]
    # Align the envelope to the online timestamp level so the refined time
    # stays on the same clock domain.
    offset_ns = int(round(float(np.median(
        [int(ts_np[row]) - fitted_abs[i]
         for i, row in enumerate(valid_idx)]
    ))))
    for i, row_index in enumerate(valid_idx):
        online_ts = int(ts_np[row_index])
        fitted_arrival = fitted_abs[i]
        refined_ts = int(fitted_arrival + offset_ns)
        arrival_ns = int(valid_arrivals[i])
        ref_delivery = int(arrival_ns - refined_ts)
        refined_ts_arr[row_index] = refined_ts
        refined_del_arr[row_index] = ref_delivery
        refined_mask[row_index] = 1
        adjustment.append(refined_ts - online_ts)
        delivery_values.append(ref_delivery)
        residual.append(abs(arrival_ns - fitted_arrival))

    for column in ("ts_refined_ns", "delivery_latency_ns"):
        if column not in fields:
            fields.append(column)
    tmp_path = path.with_suffix(".csv.tmp")
    try:
        with path.open("r", newline="", encoding="utf-8") as src, \
                tmp_path.open("w", newline="", encoding="utf-8") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(
                dst, fieldnames=fields, extrasaction="ignore"
            )
            writer.writeheader()
            for row_index, row in enumerate(reader):
                if refined_mask[row_index]:
                    row["ts_refined_ns"] = str(refined_ts_arr[row_index])
                    row["delivery_latency_ns"] = str(
                        refined_del_arr[row_index]
                    )
                else:
                    row["ts_refined_ns"] = ""
                    row["delivery_latency_ns"] = ""
                writer.writerow(row)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, path)
    except (OSError, csv.Error, UnicodeError):
        try:
            tmp_path.unlink()
        except OSError:
            pass
        return None
    return {
        "method": str(method),
        "samples": len(valid_idx),
        "segments": segment_count,
        "nominal_period_ns": nominal_period,
        "estimated_period_ns": estimated_period_ns,
        "skew_ppm": skew_ppm,
        "recovered_drift_ppm": drift_ppm,
        "fit_residual_rmse_ns": math.sqrt(
            sum(v * v for v in residual) / len(residual)
        ),
        "fit_residual_p99_ns": _percentile(residual, 99),
        "online_vs_refined_rmse_ns": math.sqrt(
            sum(v * v for v in adjustment) / len(adjustment)
        ),
        "delivery_latency_median_ns": _percentile(delivery_values, 50),
        "delivery_latency_p99_ns": _percentile(delivery_values, 99),
    }


def refine_session_files(
    data_dir,
    method: str = "none",
    knot_interval_s: float = 30.0,
    quantile: float = 0.005,
) -> Optional[Dict[str, Any]]:
    r"""Refine camera and IMU CSVs in one session folder.

    Args:
        data_dir: Session folder.
        method: ``"none"``, ``"sliding_hull"``, or ``"piecewise_lp"``.
        knot_interval_s: Knot spacing for the piecewise fit.
        quantile: Asymmetric quantile for the piecewise fit.

    Returns:
        dict | None: Per-file fit statistics, or ``None`` when nothing was
        refined. The method adds refined columns and leaves raw columns.
    """
    if str(method).lower() == "none":
        return None
    camera = refine_camera_csv(
        data_dir, method, knot_interval_s, quantile
    )
    imu = refine_imu_csv(data_dir, method, knot_interval_s, quantile)
    if camera is None and imu is None:
        return None
    return {
        "method": str(method),
        "knot_interval_s": float(knot_interval_s),
        "quantile": float(quantile),
        "camera": camera.get("cameras") if camera else {},
        "imu": imu,
    }
