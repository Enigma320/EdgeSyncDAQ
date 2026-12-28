r"""Post-run statistics for camera clock deltas and record summary output."""
from __future__ import annotations

import csv
import logging
import statistics
from pathlib import Path

from ..utils.file_lock import write_json_file

logger = logging.getLogger(__name__)


def _parse_ns_text(value: object) -> int | None:
    r"""Parse a nanosecond cell as an exact int, with float-text fallback."""
    text = str(value).strip() if value is not None else ""
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return int(round(float(text)))
        except (ValueError, OverflowError):
            return None


class PostProcessor:
    r"""Compute camera clock-delta statistics and write the record summary.

    The post-processor reads ``camera.csv`` and computes the mean and
    standard deviation of ``delta`` for each camera. It then adds these
    values to ``record_summary.json``.

    Args:
        data_dir (str | os.PathLike): Folder of the recording session.
        offline_refine_method (str, optional): ``"none"``, ``"sliding_hull"``,
            or ``"piecewise_lp"``. Default: ``"none"``.
        offline_knot_interval_s (float, optional): Knot spacing in seconds
            for the piecewise refinement fit. Default: ``30.0``.
        offline_quantile (float, optional): Asymmetric quantile used by the
            piecewise refinement fit. Default: ``0.005``.
        imu_calibration (bool, optional): Run offline IMU bias and thermal
            calibration and add its result to the summary. Default: ``False``.

    Attributes:
        delta_avg_lwir (float | None): Mean LWIR clock delta in ns.
        delta_std_lwir (float | None): Standard deviation of the LWIR delta.
        delta_avg_basler (float | None): Mean Basler clock delta in ns.
        delta_std_basler (float | None): Standard deviation of the Basler delta.
    """
    def __init__(
        self,
        data_dir: str,
        offline_refine_method: str = "none",
        offline_knot_interval_s: float = 30.0,
        offline_quantile: float = 0.005,
        imu_calibration: bool = False,
    ) -> None:
        r"""Initialize the post-processor (see class docstring for settings)."""
        self.data_dir = data_dir
        self.offline_refine_method = str(
            offline_refine_method or "none"
        ).lower()
        self.offline_knot_interval_s = float(offline_knot_interval_s)
        self.offline_quantile = float(offline_quantile)
        self.imu_calibration = bool(imu_calibration)
        self.delta_avg_lwir = None
        self.delta_std_lwir = None
        self.delta_jitter_lwir = None
        self.delta_jitter_p99_lwir = None
        self.delta_avg_basler = None
        self.delta_std_basler = None
        self.delta_jitter_basler = None
        self.delta_jitter_p99_basler = None
        self.delivery = {0: None, 1: None}

    def process_delta(self) -> None:
        r"""Compute per-camera clock-delta mean and standard deviation.

        The method reads ``camera.csv`` and skips rows marked as outliers.
        Camera ID ``0`` is the Basler camera and camera ID ``1`` is the
        LWIR camera. Values are shifted before the float computation to keep
        nanosecond precision.

        Returns:
            None: Results are stored on the instance attributes.
        """
        self.delta_avg_lwir = None
        self.delta_std_lwir = None
        self.delta_jitter_lwir = None
        self.delta_jitter_p99_lwir = None
        self.delta_avg_basler = None
        self.delta_std_basler = None
        self.delta_jitter_basler = None
        self.delta_jitter_p99_basler = None
        self.delivery = {0: None, 1: None}
        file_path = Path(self.data_dir) / "camera.csv"
        if not file_path.exists():
            return
        deltas = {0: [], 1: []}
        delta_ts = {0: [], 1: []}
        deliveries = {0: [], 1: []}

        try:
            with open(file_path, "r", newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)

                for row in reader:
                    try:
                        cam_id = int(row["cam_id"])
                    except (ValueError, KeyError, TypeError):
                        # Skip a malformed row; keep the summary writeable.
                        continue
                    # Parse delta and timestamps as exact integer nanoseconds.
                    delta = _parse_ns_text(row.get("delta"))
                    if delta is None:
                        continue
                    is_outlier = (
                        str(row.get("is_outlier") or "").strip().lower()
                        in {"1", "true"}
                    )
                    ts_ns = _parse_ns_text(row.get("ts_ns"))
                    if cam_id in deltas and not is_outlier and ts_ns is not None:
                        deltas[cam_id].append(delta)
                        delta_ts[cam_id].append(ts_ns)

                    delivery = _parse_ns_text(row.get("delivery_ns"))
                    if cam_id in deliveries and delivery is not None:
                        deliveries[cam_id].append(delivery)
        except (OSError, csv.Error, UnicodeError) as exc:
            logger.warning(
                "[PostProcessor] Could not read %s: %s", file_path, exc
            )
            return

        for cam_id in (0, 1):
            values = deltas[cam_id]
            ts_values = delta_ts[cam_id]

            if values:
                # Shift to small integers before float statistics to keep
                # nanosecond precision in the standard deviation.
                base = values[0]
                shifted = [v - base for v in values]
                avg = base + statistics.mean(shifted)
                std = statistics.pstdev(shifted)
                # Detrended jitter: residual after a least-squares line fit
                # against the elapsed frame timestamp (ts_ns - ts_ns[0]),
                # so clock drift does not count as jitter.
                jitter_std = 0.0
                jitter_p99 = 0.0
                if len(values) > 1 and len(ts_values) == len(values):
                    xs = [ts - ts_values[0] for ts in ts_values]
                    mx = statistics.fmean(xs)
                    my = statistics.fmean(shifted)
                    denom = sum((x - mx) ** 2 for x in xs)
                    slope = (
                        sum((x - mx) * (v - my) for x, v in zip(xs, shifted))
                        / denom
                        if denom else 0.0
                    )
                    residuals = [
                        v - (my + slope * (x - mx))
                        for x, v in zip(xs, shifted)
                    ]
                    jitter_std = statistics.pstdev(residuals)
                    ordered = sorted(abs(r) for r in residuals)
                    idx = min(
                        len(ordered) - 1,
                        int(0.99 * (len(ordered) - 1)),
                    )
                    jitter_p99 = ordered[idx] if ordered else 0.0
                if cam_id == 0:
                    self.delta_avg_basler = avg
                    self.delta_std_basler = std
                    self.delta_jitter_basler = jitter_std
                    self.delta_jitter_p99_basler = jitter_p99
                else:
                    self.delta_avg_lwir = avg
                    self.delta_std_lwir = std
                    self.delta_jitter_lwir = jitter_std
                    self.delta_jitter_p99_lwir = jitter_p99

            else:
                logger.info("[PostProcessor] Camera %d: No valid samples.", cam_id)

            delivery_values = deliveries[cam_id]
            if delivery_values:
                base = delivery_values[0]
                shifted = [v - base for v in delivery_values]
                self.delivery[cam_id] = {
                    "mean_ns": base + statistics.mean(shifted),
                    "std_ns": statistics.pstdev(shifted),
                    "samples": len(delivery_values),
                }
            else:
                self.delivery[cam_id] = None

    def process_gps_clock_skew(self) -> dict[str, float | int] | None:
        r"""Return GPS receive-time minus UTC-fix-time statistics in seconds.

        ``gps.csv`` stores the session receive time in ``ts_ns`` and the
        NMEA UTC fix time in ``utc_ns``. The difference is the Pi-to-UTC
        clock skew plus GPS latency. Returns ``None`` when no row has both.
        """
        file_path = Path(self.data_dir) / "gps.csv"
        if not file_path.exists():
            return None
        values = []
        try:
            with open(file_path, "r", newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    utc_text = (row.get("utc_ns") or "").strip()
                    ts_text = (row.get("ts_ns") or "").strip()
                    if not utc_text or not ts_text:
                        continue
                    try:
                        utc_ns = int(utc_text)
                        ts_ns = int(ts_text)
                    except ValueError:
                        continue
                    values.append((ts_ns - utc_ns) / 1e9)
        except (OSError, csv.Error, UnicodeError):
            return None
        if not values:
            return None
        base = values[0]
        shifted = [v - base for v in values]
        return {
            "mean_s": base + statistics.mean(shifted),
            "std_s": statistics.pstdev(shifted),
            "samples": len(values),
        }

    def _attach_imu_clock_temperature(self, summary: dict) -> None:
        r"""Pair the IMU clock skew estimate with board temperature."""
        imu_clock = (summary.get("timestamping") or {}).get("imu")
        if not isinstance(imu_clock, dict) or not imu_clock:
            return
        temperature = summary.get("temperature") or {}
        imu_clock["board_temperature_c"] = {
            "start": temperature.get("start"),
            "end": temperature.get("end"),
            "avg": temperature.get("avg"),
        }
        history = imu_clock.get("skew_ppm_history") or []
        temp_history = (summary.get("monitoring") or {}).get(
            "board_temperature_history"
        ) or []
        if not history or not temp_history:
            return
        temp_times = [
            float(item.get("timestamp", 0.0)) for item in temp_history
        ]
        temp_values = [item.get("temp") for item in temp_history]
        first_ts_s = float(history[0].get("ts_ns", 0)) / 1e9
        step = max(1, len(history) // 600)
        paired = []
        j = 0
        for index in range(0, len(history), step):
            entry = history[index]
            ts_s = float(entry.get("ts_ns", 0)) / 1e9
            while j + 1 < len(temp_times) and temp_times[j + 1] <= ts_s:
                j += 1
            paired.append({
                "elapsed_s": ts_s - first_ts_s,
                "skew_ppm": entry.get("skew_ppm"),
                "temp_c": temp_values[j] if temp_values else None,
            })
        imu_clock["skew_ppm_vs_board_temperature"] = paired
        # The paired log carries the skew history with temperature context.
        imu_clock.pop("skew_ppm_history", None)

    def write_record_summary(self, summary: dict) -> bool:
        r"""Add delta statistics to a summary and write it to disk.

        For an LWIR backend that stamps frames at arrival time, or a V4L2
        backend where delta is delivery latency, the delta values do not
        describe a camera clock offset. In those cases the LWIR delta mean,
        standard deviation, and jitter are set to ``None``.

        Args:
            summary (dict): Record summary to complete and save.

        Returns:
            bool: ``True`` if the summary file was written.
        """
        summary_path = Path(self.data_dir) / "record_summary.json"
        imu_calibration_result = None
        if self.imu_calibration:
            try:
                from .imu_calibration import calibrate_imu_session
                imu_calibration_result = calibrate_imu_session(
                    self.data_dir
                )
            except Exception as exc:
                logger.warning(
                    "[PostProcessor] IMU calibration failed: %s", exc
                )
        offline_result = None
        if self.offline_refine_method != "none":
            try:
                from .offline_refine import refine_session_files
                offline_result = refine_session_files(
                    self.data_dir,
                    self.offline_refine_method,
                    self.offline_knot_interval_s,
                    self.offline_quantile,
                )
            except Exception as exc:
                logger.warning(
                    "[PostProcessor] Offline refinement failed: %s", exc
                )
        self.process_delta()
        summary["delta"]["avg"]["basler"] = self.delta_avg_basler
        summary["delta"]["avg"]["lwir"] = self.delta_avg_lwir
        summary["delta"]["std"]["basler"] = self.delta_std_basler
        summary["delta"]["std"]["lwir"] = self.delta_std_lwir
        summary["delta"].setdefault("jitter", {})["basler"] = (
            self.delta_jitter_basler
        )
        summary["delta"].setdefault("jitter", {})["lwir"] = (
            self.delta_jitter_lwir
        )
        summary["delta"].setdefault("jitter_p99", {})["basler"] = (
            self.delta_jitter_p99_basler
        )
        summary["delta"].setdefault("jitter_p99", {})["lwir"] = (
            self.delta_jitter_p99_lwir
        )
        # Flat aliases for readers that look for the named fields directly.
        summary["delta_jitter_basler"] = self.delta_jitter_basler
        summary["delta_jitter_p99_basler"] = self.delta_jitter_p99_basler
        summary["delta_jitter_lwir"] = self.delta_jitter_lwir
        summary["delta_jitter_p99_lwir"] = self.delta_jitter_p99_lwir

        # Arrival-time LWIR stamps carry no camera clock information, so the
        # delta values are read overhead only. Do not report them as clock
        # synchronization statistics.
        lwir_info = summary.get("timestamping", {}).get("lwir", {})
        # Arrival-time and V4L2 kernel-timestamp deltas are delivery latency,
        # not a camera clock offset. Do not report them with Basler offsets.
        if (
            lwir_info.get("arrival_time_only")
            or lwir_info.get("source") == "v4l2_capture_timestamp"
        ):
            summary["delta"]["avg"]["lwir"] = None
            summary["delta"]["std"]["lwir"] = None
            summary["delta"]["jitter"]["lwir"] = None
            summary["delta"]["jitter_p99"]["lwir"] = None
            summary["delta_jitter_lwir"] = None
            summary["delta_jitter_p99_lwir"] = None

        basler_delivery = self.delivery.get(0)
        lwir_delivery = self.delivery.get(1)
        camera_sync = summary.get("timestamping", {}).get(
            "camera_sync", {}
        ) or {}
        basler_semantics = (camera_sync.get("basler") or {}).get(
            "delivery_semantics"
        )
        lwir_semantics = (camera_sync.get("lwir") or {}).get(
            "delivery_semantics"
        )
        # Only subtract delivery means when both cameras measure the same
        # physical latency (kernel capture to userspace). Basler moving
        # average/raw modes record a residual around the filtered offset,
        # and OpenCV arrival mode records a constant zero.
        comparable = (
            basler_semantics == lwir_semantics
            == "kernel_capture_to_userspace_latency"
        )
        inter_camera_bias_ns = None
        if (
            comparable
            and basler_delivery is not None
            and lwir_delivery is not None
        ):
            inter_camera_bias_ns = (
                lwir_delivery["mean_ns"] - basler_delivery["mean_ns"]
            )
        summary.setdefault("timestamping", {})["delivery"] = {
            "basler": basler_delivery,
            "lwir": lwir_delivery,
            "delivery_semantics": {
                "basler": basler_semantics,
                "lwir": lwir_semantics,
            },
            "inter_camera_latency_bias_comparable": comparable,
            # Positive means the LWIR path delivers later than the Basler
            # path for the same capture instant. Only valid when both
            # cameras measure the same delivery-latency definition.
            "inter_camera_latency_bias_ns": inter_camera_bias_ns,
        }
        if offline_result is not None:
            summary["timestamping"]["offline_refinement"] = offline_result
        if imu_calibration_result is not None:
            summary.setdefault("sensors", {})["imu_calibration"] = (
                imu_calibration_result
            )
        summary["timestamping"]["gps_clock_skew"] = self.process_gps_clock_skew()
        self._attach_imu_clock_temperature(summary)

        if write_json_file(summary_path, summary):
            logger.info("[PostProcessor] Record summary saved: %s", summary_path)
            return True

        logger.error(
            "[PostProcessor] Failed to save record summary: %s", summary_path
        )
        return False
