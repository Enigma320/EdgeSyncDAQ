r"""Dataset quality audit and ``edgesyncdaq verify`` command.

Runs six deterministic audits on a session folder and writes
``qa_report.json`` with Pass/Warn/Fail checks and a flat metric summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
DEFAULT_AXES = ("ax", "ay", "az", "gx", "gy", "gz")


def _read_csv(path: Path):
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            return list(reader.fieldnames or []), list(reader)
    except (OSError, UnicodeDecodeError, csv.Error):
        return None, None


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


def _parse_float(value):
    text = ("" if value is None else str(value)).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _pct(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(len(ordered) - 1, lo + 1)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo))


def _add(checks, name, status, detail, **extra):
    item = {"name": name, "status": status, "detail": detail}
    item.update(extra)
    checks.append(item)
    return item


# ------------------------------------------------------------ Allan / PSD

def overlapping_allan_deviation(values: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    r"""Compute overlapping Allan deviation for a uniform series.

    Args:
        values (numpy.ndarray): Uniformly sampled sensor values.
        dt (float): Sample period in seconds; must be positive.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Averaging times in seconds and
        Allan deviations in input units. Both are empty for short input or
        non-positive ``dt``.
    """
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n < 3 or dt <= 0:
        return np.array([]), np.array([])
    theta = np.concatenate(([0.0], np.cumsum(x)))
    taus = []
    adevs = []
    m = 1
    while 2 * m < n:
        # average over cluster length m is theta[k+m]-theta[k] / m
        avgs = (theta[m:] - theta[:-m]) / m
        diffs = avgs[m:] - avgs[:-m]
        if len(diffs) == 0:
            break
        tau = m * dt
        adev = math.sqrt(float(np.mean(diffs * diffs)) / 2.0)
        taus.append(tau)
        adevs.append(adev)
        m *= 2
    return np.array(taus), np.array(adevs)


def welch_psd(values: np.ndarray, fs: float, nperseg: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    r"""Estimate the power spectral density with a Hann-window Welch method.

    Args:
        values (numpy.ndarray): Uniformly sampled sensor values.
        fs (float): Sample rate in hertz; must be positive.
        nperseg (int, optional): Segment length in samples. Default: ``1024``.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Frequency in hertz and PSD in
        input units squared per hertz. Both are empty for short input or
        non-positive ``fs``.
    """
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n < 8 or fs <= 0:
        return np.array([]), np.array([])
    seg = min(max(16, int(nperseg)), n)
    step = max(1, seg // 2)
    window = np.hanning(seg)
    scale = 1.0 / (fs * float(np.sum(window * window)))
    acc = None
    count = 0
    for start in range(0, n - seg + 1, step):
        piece = x[start:start + seg]
        piece = piece - np.mean(piece)
        spec = np.fft.rfft(piece * window)
        psd = (spec.real ** 2 + spec.imag ** 2) * scale
        # One-sided PSD: double all bins except DC and Nyquist.
        if len(psd) > 1:
            psd[1:] *= 2.0
            if seg % 2 == 0:
                psd[-1] /= 2.0
        acc = psd if acc is None else acc + psd
        count += 1
    if acc is None or count == 0:
        return np.array([]), np.array([])
    psd = acc / count
    freqs = np.fft.rfftfreq(seg, d=1.0 / fs)
    return freqs, psd


def _allan_metrics(rows, axes, static_window_s, sample_rate_hz):
    dt = 1.0 / sample_rate_hz if sample_rate_hz > 0 else 0.001
    static_len = max(8, int(static_window_s * sample_rate_hz))
    result = {}
    for axis in axes:
        values = [_parse_float(row.get(axis)) for row in rows]
        clean = np.array([v for v in values if v is not None], dtype=np.float64)
        if len(clean) < 8:
            result[axis] = {"samples": len(clean)}
            continue
        # Pick the quietest contiguous window for static noise estimates.
        if len(clean) > static_len:
            best_start = 0
            best_var = None
            step = max(1, static_len // 2)
            for start in range(0, len(clean) - static_len + 1, step):
                window = clean[start:start + static_len]
                var = float(np.var(window))
                if best_var is None or var < best_var:
                    best_var = var
                    best_start = start
            segment = clean[best_start:best_start + static_len]
        else:
            segment = clean
        taus, adevs = overlapping_allan_deviation(segment, dt)
        metrics: Dict[str, Any] = {"samples": int(len(clean))}
        if len(taus) > 0:
            min_idx = int(np.argmin(adevs))
            # ARW N = sigma(tau) * sqrt(tau). Evaluate above the DLPF
            # corner so the estimate sits in the white-noise slope region.
            arw_idx = next(
                (i for i, tau in enumerate(taus) if tau >= 0.05),
                len(taus) - 1,
            )
            arw = (
                float(adevs[arw_idx] * math.sqrt(taus[arw_idx]))
                if taus[arw_idx] > 0 else None
            )
            metrics.update({
                "tau_min_s": float(taus[0]),
                "adev_tau_min": float(adevs[0]),
                "min_adev": float(adevs[min_idx]),
                "tau_at_min_s": float(taus[min_idx]),
                "angle_random_walk": arw,
                "angle_random_walk_tau_s": float(taus[arw_idx]),
                "bias_instability": float(adevs[min_idx] / 0.664),
            })
            if len(taus) >= 2:
                slope = float(
                    (math.log(max(adevs[-1], 1e-30))
                     - math.log(max(adevs[min_idx], 1e-30)))
                    / max(1e-9, math.log(taus[-1] / taus[min_idx]))
                )
                metrics["large_tau_slope"] = slope
                metrics["rate_random_walk"] = float(
                    adevs[-1] / math.sqrt(taus[-1] / 3.0)
                ) if taus[-1] > 0 else None
        freqs, psd = welch_psd(segment, sample_rate_hz)
        if len(freqs) >= 4:
            # Compare low-frequency power with power near the 184 Hz DLPF
            # corner to check the filter roll-off.
            low_band = psd[(freqs > 0) & (freqs <= 20.0)]
            near_184 = psd[(freqs >= 170.0) & (freqs <= 200.0)]
            if len(low_band) and len(near_184):
                low_power = float(np.mean(low_band))
                near_power = float(np.mean(near_184))
                metrics["psd_low_band_power"] = low_power
                metrics["psd_184hz_power"] = near_power
                metrics["dlpf_rolloff_184hz_db"] = (
                    10.0 * math.log10(max(near_power, 1e-30) / max(low_power, 1e-30))
                )
            # Spot strongest high-frequency peak (for cooling-fan vibration).
            high = freqs >= 50.0
            if np.any(high):
                indices = np.where(high)[0]
                peak_index = indices[int(np.argmax(psd[high]))]
                metrics["psd_peak_hz"] = float(freqs[peak_index])
                metrics["psd_peak_power"] = float(psd[peak_index])
        result[axis] = metrics
    return result


# ------------------------------------------------------- frame inspection

def _storage_backend(session: Path, summary: Dict[str, Any]) -> str:
    candidates = []
    manifest = summary.get("manifest") if isinstance(summary, dict) else None
    if isinstance(manifest, dict) and isinstance(manifest.get("config"), dict):
        candidates.append(manifest["config"])
    if isinstance(summary, dict):
        candidates.append(summary.get("config", {}))
        candidates.append(summary)
    for cfg in candidates:
        if isinstance(cfg, dict):
            storage = cfg.get("frame_storage")
            if storage:
                return str(storage).lower()
    # Fall back to container files on disk when the summary is missing or
    # has no frame_storage entry (for example after SIGKILL).
    for base in ("basler_frames", "lwir_frames"):
        for suffix, name in (
            (".bin", "blob"), (".tar", "tar"), (".mcap", "mcap")
        ):
            if (session / f"{base}{suffix}").is_file():
                return name
    return "directory"


def _decode_bytes(payload: bytes):
    if not payload:
        return None
    if payload.startswith(b"\x93NUMPY"):
        try:
            import io

            return np.load(io.BytesIO(payload), allow_pickle=False)
        except Exception:
            return None
    if cv2 is None:
        return None
    try:
        arr = np.frombuffer(payload, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    return image


def _sample_frames(session: Path, camera_rows, backend: str, decode_n: int):
    samples = []
    rows_by_cam = {0: [], 1: []}
    for row in camera_rows or []:
        cam_id = _parse_int(row.get("cam_id"))
        if cam_id in rows_by_cam:
            rows_by_cam[cam_id].append(row)
    for cam_id, typ in ((0, "frame_m"), (1, "frame_t")):
        rows = rows_by_cam.get(cam_id, [])
        if not rows or decode_n == 0:
            continue
        stride = max(1, len(rows) // max(1, decode_n))
        chosen = rows[::stride][:decode_n]
        for row in chosen:
            payload = None
            if backend == "directory":
                ts = _parse_int(row.get("ts_ns"))
                if ts is None:
                    continue
                folder = session / typ
                if folder.is_dir():
                    for ext in (".jpg", ".jpeg", ".png", ".npy"):
                        path = folder / f"{ts}{ext}"
                        if path.is_file():
                            try:
                                payload = path.read_bytes()
                            except OSError:
                                payload = None
                            break
            else:
                offset = _parse_int(row.get("byte_offset"))
                length = _parse_int(row.get("byte_length"))
                if offset is None or length is None:
                    continue
                base = "basler_frames" if typ == "frame_m" else "lwir_frames"
                for suffix in (".bin", ".tar", ".mcap"):
                    path = session / f"{base}{suffix}"
                    if not path.is_file():
                        continue
                    try:
                        size = path.stat().st_size
                        if offset < 0 or length <= 0 or offset + length > size:
                            continue
                        with path.open("rb") as handle:
                            handle.seek(offset)
                            payload = handle.read(length)
                        break
                    except OSError:
                        continue
            if payload is None:
                continue
            image = _decode_bytes(payload)
            if image is not None:
                samples.append((cam_id, image))
    return samples


# ------------------------------------------------------------------ main

def run_qa(
    session_dir,
    *,
    max_gap_factor: float = 1.5,
    decode_sample_n: int = 16,
    static_window_s: float = 10.0,
    allan_axes: Tuple[str, ...] = DEFAULT_AXES,
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    r"""Run dataset QA checks on one session folder.

    Args:
        session_dir: Session folder to audit.
        max_gap_factor: Allowed gap multiple of the nominal period.
        decode_sample_n: Maximum frames to decode per camera.
        static_window_s: Window length in seconds for static IMU analysis.
        allan_axes: IMU axis names to analyze.
        profile: Optional threshold overrides.

    Returns:
        dict: Report with ``checks``, ``passed``, ``failures``, and
        ``warnings`` fields. The function does not modify the session.
    """
    session = Path(session_dir)
    thresholds = {
        "max_gap_factor": float(max_gap_factor),
        "decode_sample_n": int(decode_sample_n),
        "static_window_s": float(static_window_s),
        "allan_axes": list(allan_axes),
    }
    if isinstance(profile, dict):
        profile_thresholds = profile.get("thresholds", {})
        if isinstance(profile_thresholds, dict):
            for key, value in profile_thresholds.items():
                if key in thresholds:
                    thresholds[key] = value
    max_gap_factor = float(thresholds["max_gap_factor"])
    decode_sample_n = int(thresholds["decode_sample_n"])
    static_window_s = float(thresholds["static_window_s"])
    allan_axes = tuple(thresholds["allan_axes"])

    checks: List[Dict[str, Any]] = []
    flat: Dict[str, Any] = {}
    report: Dict[str, Any] = {
        "session": str(session),
        "schema": "edgesyncdaq.qa.v1",
        "thresholds": thresholds,
        "checks": checks,
        "metrics": flat,
        "passed": False,
        "warnings": 0,
        "failures": 0,
    }
    summary_path = session / "record_summary.json"
    summary: Dict[str, Any] = {}
    try:
        loaded = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("record_summary.json root must be an object")
        summary = loaded
        _add(checks, "summary", PASS, "record_summary.json parsed")
    except FileNotFoundError:
        summary = {}
        _add(checks, "summary", FAIL, "record_summary.json is missing")
    except Exception as exc:
        summary = {}
        _add(checks, "summary", FAIL, f"record_summary.json invalid: {exc}")
    if not session.is_dir():
        _add(checks, "session_folder", FAIL, f"Folder not found: {session}")
        report["failures"] = sum(1 for c in checks if c["status"] == FAIL)
        return report

    backend = _storage_backend(session, summary)
    flat["storage_backend"] = backend
    report["storage_backend"] = backend

    # (1) IMU Allan deviation and PSD
    imu_fields, imu_rows = _read_csv(session / "imu.csv")
    if imu_rows:
        ts_vals = [_parse_int(row.get("ts_ns")) for row in imu_rows]
        ts_clean = [v for v in ts_vals if v is not None]
        nominal = 1_000_000.0
        if len(ts_clean) > 10:
            diffs = [b - a for a, b in zip(ts_clean, ts_clean[1:]) if b > a]
            if diffs:
                ordered = sorted(diffs)
                nominal = float(ordered[len(ordered) // 2])
        rate_hz = 1e9 / nominal if nominal > 0 else 1000.0
        allan = _allan_metrics(imu_rows, allan_axes, static_window_s, rate_hz)
        flat["imu_sample_rate_hz"] = rate_hz
        for axis, metrics in allan.items():
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    flat[f"allan_{axis}_{key}"] = value
        _add(
            checks, "imu_allan_psd", PASS,
            f"computed Allan/PSD for {len(allan)} axes at {rate_hz:.1f} Hz",
            metrics=allan,
        )
        # (2) Inter-sample gap histogram and monotonicity
        gaps = [
            b - a for a, b in zip(ts_clean, ts_clean[1:])
        ]
        negative = sum(1 for gap in gaps if gap < 0)
        duplicates = sum(1 for gap in gaps if gap == 0)
        gap_stats = {
            "nominal_period_ns": nominal,
            "p50_ns": _pct(gaps, 50),
            "p95_ns": _pct(gaps, 95),
            "p99_ns": _pct(gaps, 99),
            "p999_ns": _pct(gaps, 99.9),
            "max_ns": max(gaps) if gaps else None,
            "gaps_over_factor": sum(
                1 for gap in gaps if gap > max_gap_factor * nominal
            ),
            "monotonic_violations": negative,
            "duplicate_gaps": duplicates,
        }
        for key, value in gap_stats.items():
            if value is not None:
                flat[f"imu_gap_{key}"] = value
        if negative:
            _add(
                checks, "imu_timestamp_monotonic", FAIL,
                f"{negative} non-monotonic timestamp gaps",
            )
        else:
            _add(
                checks, "imu_timestamp_monotonic", PASS,
                "IMU timestamps are monotonic",
            )
        large_gap_fraction = (
            gap_stats["gaps_over_factor"] / len(gaps) if gaps else 0.0
        )
        status = PASS if large_gap_fraction <= 0.001 else WARN
        _add(
            checks, "imu_gap_histogram", status,
            f"p99 gap={gap_stats['p99_ns']} ns, "
            f"gaps > {max_gap_factor}x nominal={gap_stats['gaps_over_factor']}",
            metrics=gap_stats,
        )
    else:
        _add(checks, "imu_allan_psd", WARN, "imu.csv missing or empty")
        _add(checks, "imu_timestamp_monotonic", WARN, "imu.csv missing or empty")

    # (3) Frame-to-CSV bijection
    camera_fields, camera_rows = _read_csv(session / "camera.csv")
    camera_rows = camera_rows or []
    decoded_samples = _sample_frames(
        session, camera_rows, backend, decode_sample_n
    )
    counts = {0: 0, 1: 0}
    for row in camera_rows:
        cam_id = _parse_int(row.get("cam_id"))
        if cam_id in counts:
            counts[cam_id] += 1
    if backend == "directory":
        for cam_id, folder in ((0, "frame_m"), (1, "frame_t")):
            folder_path = session / folder
            files = (
                [p for p in folder_path.iterdir() if p.is_file()]
                if folder_path.is_dir() else []
            )
            stems = set()
            for path in files:
                try:
                    stems.add(str(int(path.stem)))
                except ValueError:
                    stems.add(path.stem)
            row_stamps = {
                str(_parse_int(row.get("ts_ns")))
                for row in camera_rows
                if _parse_int(row.get("cam_id")) == cam_id
            }
            files_count = len(files)
            if files_count == counts[cam_id] and stems == row_stamps:
                _add(
                    checks, f"frame_bijection_cam{cam_id}", PASS,
                    f"{folder}: {files_count} files match camera.csv rows",
                )
            else:
                _add(
                    checks, f"frame_bijection_cam{cam_id}", FAIL,
                    f"{folder}: {files_count} files vs {counts[cam_id]} rows",
                )
            flat[f"cam{cam_id}_frames"] = files_count
            flat[f"cam{cam_id}_rows"] = counts[cam_id]
    else:
        for cam_id, typ in ((0, "frame_m"), (1, "frame_t")):
            base = "basler_frames" if typ == "frame_m" else "lwir_frames"
            container = None
            for suffix in (".bin", ".tar", ".mcap"):
                path = session / f"{base}{suffix}"
                if path.is_file():
                    container = path
                    break
            rows = [
                row for row in camera_rows
                if _parse_int(row.get("cam_id")) == cam_id
            ]
            if container is None:
                if rows:
                    _add(
                        checks, f"frame_bijection_cam{cam_id}", FAIL,
                        f"container for {typ} is missing",
                    )
                else:
                    _add(
                        checks, f"frame_bijection_cam{cam_id}", PASS,
                        f"no {typ} rows and no container",
                    )
                continue
            size = container.stat().st_size
            bad = 0
            for row in rows:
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
                    checks, f"frame_bijection_cam{cam_id}", FAIL,
                    f"{bad} rows have invalid offset/length in {container.name}",
                )
            else:
                _add(
                    checks, f"frame_bijection_cam{cam_id}", PASS,
                    f"{len(rows)} rows have in-bounds offsets in {container.name}",
                )
            # Strided decode check.
            cam_samples = [img for cid, img in decoded_samples if cid == cam_id]
            expected = min(decode_sample_n, len(rows))
            if expected and len(cam_samples) < max(1, expected // 2):
                _add(
                    checks, f"frame_decode_cam{cam_id}", WARN,
                    f"decoded {len(cam_samples)} of ~{expected} sampled frames",
                )
            elif expected:
                _add(
                    checks, f"frame_decode_cam{cam_id}", PASS,
                    f"decoded {len(cam_samples)} sampled frames",
                )
            flat[f"cam{cam_id}_frames"] = len(rows)
            flat[f"cam{cam_id}_rows"] = len(rows)

    # (4) LWIR saturation/frozen frames and Basler exposure
    for cam_id, name in ((0, "basler"), (1, "lwir")):
        images = [img for cid, img in decoded_samples if cid == cam_id]
        if not images:
            _add(
                checks, f"{name}_frame_quality", WARN,
                "no decoded frames to inspect",
            )
            continue
        if cam_id == 1:
            sat = []
            frozen = 0
            previous = None
            for image in images:
                if image.dtype == np.uint16:
                    sat.append(float(np.mean(image >= 65535)) * 100.0)
                else:
                    sat.append(float(np.mean(image >= 250)) * 100.0)
                if previous is not None and previous.shape == image.shape:
                    if np.array_equal(previous, image):
                        frozen += 1
                previous = image
            mean_sat = sum(sat) / len(sat)
            flat["lwir_saturation_percent"] = mean_sat
            flat["lwir_frozen_pairs"] = frozen
            status = PASS
            if mean_sat > 5.0 or frozen > max(1, len(images) // 2):
                status = WARN
            _add(
                checks, "lwir_frame_quality", status,
                f"saturation={mean_sat:.2f}%, frozen pairs={frozen}",
            )
        else:
            under = []
            over = []
            for image in images:
                arr = image
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                if arr.dtype == np.uint16:
                    arr = arr / 257.0
                under.append(float(np.mean(arr <= 5)) * 100.0)
                over.append(float(np.mean(arr >= 250)) * 100.0)
            u = sum(under) / len(under)
            o = sum(over) / len(over)
            flat["basler_under_exposure_percent"] = u
            flat["basler_over_exposure_percent"] = o
            _add(
                checks, "basler_exposure", PASS if max(u, o) < 50 else WARN,
                f"under={u:.2f}%, over={o:.2f}%",
            )

    # (5) GPS quality
    gps_fields, gps_rows = _read_csv(session / "gps.csv")
    gps_rows = gps_rows or []
    if gps_rows:
        fixes = 0
        sats = []
        pdops = []
        haccs = []
        for row in gps_rows:
            qual = _parse_int(row.get("gps_qual"))
            is_ubx = bool((row.get("t_acc_ns") or "").strip())
            if is_ubx:
                valid_fix = qual in (2, 3, 4)
            else:
                valid_fix = qual is not None and qual >= 1
            if valid_fix:
                fixes += 1
            sats.append(_parse_float(row.get("num_sats")))
            pdops.append(_parse_float(row.get("pdop")) or _parse_float(row.get("horizontal_dil")))
            haccs.append(_parse_float(row.get("h_acc_mm")))
        sats = [v for v in sats if v is not None]
        pdops = [v for v in pdops if v is not None]
        haccs = [v for v in haccs if v is not None]
        coverage = 100.0 * fixes / len(gps_rows)
        flat.update({
            "gps_rows": len(gps_rows),
            "gps_3d_fix_coverage_percent": coverage,
            "gps_sat_mean": (sum(sats) / len(sats)) if sats else None,
            "gps_sat_min": min(sats) if sats else None,
            "gps_sat_max": max(sats) if sats else None,
            "gps_pdop_mean": (sum(pdops) / len(pdops)) if pdops else None,
            "gps_pdop_p95": _pct(pdops, 95),
            "gps_hacc_mm_mean": (sum(haccs) / len(haccs)) if haccs else None,
            "gps_hacc_mm_p95": _pct(haccs, 95),
        })
        _add(
            checks, "gps_quality",
            PASS if coverage >= 90.0 else WARN,
            f"fix coverage={coverage:.1f}%, rows={len(gps_rows)}, "
            f"sat mean={flat['gps_sat_mean']}",
        )
    else:
        _add(checks, "gps_quality", WARN, "gps.csv missing or empty")

    # (6) Pi 5 thermal peak and throttled bitmask
    board_fields, board_rows = _read_csv(session / "board.csv")
    board_rows = board_rows or []
    if board_rows:
        temps = []
        throttles = []
        for row in board_rows:
            temp = _parse_float(row.get("temp"))
            if temp is not None:
                temps.append(temp)
            text = (row.get("throttled") or "").strip().lower()
            if text:
                try:
                    throttles.append(int(text, 0))
                except ValueError:
                    pass
        peak = max(temps) if temps else None
        max_throttle = 0
        for value in throttles:
            max_throttle |= int(value)
        flags = _decode_throttled(max_throttle)
        flat.update({
            "thermal_peak_c": peak,
            "throttled_any": bool(max_throttle),
            "throttled_bitmask": max_throttle,
            "throttled_flags": flags,
        })
        status = PASS if (peak is None or peak < 80.0) and not max_throttle else WARN
        _add(
            checks, "thermal_throttle", status,
            f"thermal peak={peak} C, throttled=0x{max_throttle:x} ({','.join(flags) or 'none'})",
        )
    else:
        _add(checks, "thermal_throttle", WARN, "board.csv missing or empty")

    report["warnings"] = sum(1 for c in checks if c["status"] == WARN)
    report["failures"] = sum(1 for c in checks if c["status"] == FAIL)
    report["passed"] = report["failures"] == 0
    try:
        report_path = session / "qa_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path)
    except OSError:
        pass
    return report


def _decode_throttled(mask: int) -> List[str]:
    table = {
        0: "under_voltage_now", 1: "freq_capped_now",
        2: "throttled_now", 3: "soft_temp_limit_now",
        16: "under_voltage_occurred", 17: "freq_capped_occurred",
        18: "throttled_occurred", 19: "soft_temp_limit_occurred",
    }
    return [name for bit, name in table.items() if mask & (1 << bit)]


def format_qa(report: Dict[str, Any]) -> str:
    r"""Format a QA report as printable text lines.

    Args:
        report (dict): Report returned by :func:`run_qa`.

    Returns:
        str: Session header, one line per check, and the result summary.
    """
    lines = [f"Session QA: {report.get('session')}"]
    for check in report.get("checks", []):
        lines.append(
            f"[{check['status']:4s}] {check['name']}: {check['detail']}"
        )
    lines.append(
        f"Result: {'PASS' if report.get('passed') else 'FAIL'} "
        f"({report.get('failures', 0)} failures, "
        f"{report.get('warnings', 0)} warnings)"
    )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    r"""Run the ``edgesyncdaq`` command-line tool.

    Args:
        argv: Optional argument list; ``None`` uses ``sys.argv``.

    Returns:
        int: Process exit code (``0`` on success).
    """
    parser = argparse.ArgumentParser(
        prog="edgesyncdaq",
        description="EdgeSyncDAQ dataset verification and QA.",
    )
    sub = parser.add_subparsers(dest="command")
    verify_p = sub.add_parser("verify", help="Audit one session folder.")
    verify_p.add_argument("session", help="Session folder to audit.")
    verify_p.add_argument("--max-gap-factor", type=float, default=1.5)
    verify_p.add_argument("--decode-sample-n", type=int, default=16)
    verify_p.add_argument("--static-window", type=float, default=10.0)
    verify_p.add_argument(
        "--allan-axes", default=",".join(DEFAULT_AXES),
        help="Comma-separated IMU axes (default ax,ay,az,gx,gy,gz).",
    )
    verify_p.add_argument("--profile", default=None, help="Threshold JSON file.")
    verify_p.add_argument("--json", action="store_true", dest="as_json")
    verify_p.add_argument("--plots", action="store_true")
    export_p = sub.add_parser("export", help="Export a session to MCAP/HDF5/Parquet.")
    export_p.add_argument("session", help="Session folder to export.")
    export_p.add_argument("output", help="Output file or directory.")
    export_p.add_argument(
        "--format", choices=["mcap", "hdf5", "parquet", "euroc", "tum"],
        default="mcap"
    )
    export_p.add_argument("--no-frames", action="store_true")
    export_p.add_argument("--json", action="store_true", dest="as_json")
    hil_p = sub.add_parser(
        "hil-sim", help="Generate a deterministic synthetic HIL session."
    )
    hil_p.add_argument("output", help="Output session folder.")
    hil_p.add_argument("--duration", type=float, default=10.0)
    hil_p.add_argument("--seed", type=int, default=12345)
    hil_p.add_argument("--jitter-ns", type=int, default=50_000)
    hil_p.add_argument("--drift-ppm", type=float, default=5.0)
    hil_p.add_argument("--usb-stall-prob", type=float, default=0.0)
    hil_p.add_argument("--usb-stall-ms", type=float, default=120.0)
    hil_p.add_argument("--disk-latency-ms", type=float, default=0.5)
    hil_p.add_argument(
        "--storage", choices=["directory", "blob", "tar", "mcap"],
        default="directory",
    )
    repro_p = sub.add_parser(
        "reproduce-paper",
        help="Reproduce paper HIL sessions, QA figures, and tables.",
    )
    repro_p.add_argument("--output", default="paper_artifacts")
    repro_p.add_argument("--duration", type=float, default=1.0)
    repro_p.add_argument("--seeds", default="7,11,13")
    repro_p.add_argument("--camera-fps", type=float, default=10.0)
    args = parser.parse_args(argv)

    if args.command == "hil-sim":
        from .core.hil_simulator import HILSimulationConfig, HILSimulator
        try:
            config = HILSimulationConfig(
                duration=args.duration,
                seed=args.seed,
                jitter_ns=args.jitter_ns,
                clock_drift_ppm=args.drift_ppm,
                usb_stall_prob=args.usb_stall_prob,
                usb_stall_ms=args.usb_stall_ms,
                disk_latency_ms=args.disk_latency_ms,
                frame_storage=args.storage,
            )
            result = HILSimulator(args.output, config).run()
        except Exception as exc:
            print(f"HIL simulation failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2, default=str))
        return 0

    if args.command == "reproduce-paper":
        return reproduce_paper(args)

    if args.command == "export":
        from .dataset import export_session
        try:
            result = export_session(
                args.session, args.output, args.format,
                include_frames=not args.no_frames,
            )
        except Exception as exc:
            print(f"Export failed: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(result, default=str, indent=2))
        else:
            print(result)
        return 0

    if args.command == "verify":
        session = Path(args.session)
        profile = None
        if args.profile:
            try:
                profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"Invalid profile: {exc}", file=sys.stderr)
                return 2
        axes = tuple(a.strip() for a in args.allan_axes.split(",") if a.strip())
        report = run_qa(
            session,
            max_gap_factor=args.max_gap_factor,
            decode_sample_n=args.decode_sample_n,
            static_window_s=args.static_window,
            allan_axes=axes,
            profile=profile,
        )
        if args.plots:
            _write_plots(session, report)
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_qa(report))
        return 0 if report.get("passed") else 1

    # Backward-compatible direct session argument.
    if argv is None:
        argv = sys.argv[1:]
    if argv and Path(argv[0]).exists():
        report = run_qa(argv[0])
        print(format_qa(report))
        return 0 if report.get("passed") else 1
    parser.print_help()
    return 2


def _write_plots(session: Path, report: Dict[str, Any]) -> None:
    """Write a small dependency-free Allan summary SVG and CSV."""
    try:
        rows = ["axis,metric,value"]
        # Metrics are available through the flat summary; write a flat CSV.
        for key, value in report.get("metrics", {}).items():
            if "allan_" in key:
                parts = key.split("_", 2)
                if len(parts) == 3:
                    rows.append(f"{parts[1]},{parts[2]},{value}")
        (session / "qa_metrics.csv").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' width='640' height='240'>"
            "<text x='20' y='30'>EdgeSyncDAQ QA metrics (see qa_metrics.csv)</text>"
            "</svg>"
        )
        (session / "qa_allan.svg").write_text(svg, encoding="utf-8")
    except OSError:
        pass


def _basler_frame_count(result: Dict[str, Any]) -> int:
    rows = result.get("rows", {})
    frame_rows = rows.get("frame_m")
    if isinstance(frame_rows, int):
        return frame_rows
    if isinstance(frame_rows, list):
        return len(frame_rows)
    camera_rows = rows.get("camera")
    if isinstance(camera_rows, list):
        return sum(1 for row in camera_rows if row.get("cam_id") == 0)
    if isinstance(result.get("frames_written"), int):
        # Fall back only if no Basler-specific count is available.
        return int(result["frames_written"])
    return 0


def reproduce_paper(argv=None) -> int:
    r"""Run deterministic HIL simulations and regenerate QA artifacts.

    Args:
        argv (list[str] | argparse.Namespace | None, optional): CLI arguments
            or a parsed namespace. Default: ``None`` reads ``sys.argv``.

    Returns:
        int: ``0`` on success, or ``1`` when simulation or QA fails.
    """
    if argv is None or not hasattr(argv, "output"):
        parser = argparse.ArgumentParser(
            prog="edgesyncdaq reproduce-paper",
            description="Reproduce paper HIL, QA, and table artifacts.",
        )
        parser.add_argument("--output", default="paper_artifacts")
        parser.add_argument("--duration", type=float, default=1.0)
        parser.add_argument("--seeds", default="7,11,13")
        parser.add_argument("--camera-fps", type=float, default=10.0)
        args = parser.parse_args(argv)
    else:
        args = argv

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    seeds = [
        int(part.strip()) for part in str(args.seeds).split(",") if part.strip()
    ]
    rows = []
    try:
        from .core.hil_simulator import HILSimulationConfig, HILSimulator
    except Exception as exc:
        print(f"HIL simulator unavailable: {exc}", file=sys.stderr)
        return 1

    for seed in seeds:
        session = output / f"hil_seed_{seed}"
        session.mkdir(parents=True, exist_ok=True)
        try:
            config = HILSimulationConfig(
                duration=float(args.duration),
                seed=seed,
                camera_fps=float(args.camera_fps),
            )
            result = HILSimulator(session, config).run()
            report = run_qa(session)
            _write_plots(session, report)
        except Exception as exc:
            print(f"Reproduction failed for seed {seed}: {exc}", file=sys.stderr)
            return 1
        rows.append({
            "seed": seed,
            "session": str(session),
            "passed": bool(report.get("passed")),
            "imu_rows": result.get("rows", {}).get("imu"),
            "basler_frames": _basler_frame_count(result),
        })

    (output / "paper_results.json").write_text(
        json.dumps(rows, indent=2, default=str), encoding="utf-8"
    )
    lines = [
        "% Auto-generated by edgesyncdaq reproduce-paper",
        "\\begin{tabular}{rrrr}",
        "\\hline",
        "Seed & Passed & IMU rows & Basler frames \\\\",
        "\\hline",
    ]
    for row in rows:
        lines.append(
            f"{row['seed']} & {int(row['passed'])} & "
            f"{row['imu_rows']} & {row['basler_frames']} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", ""])
    (output / "table_results.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "sessions": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
