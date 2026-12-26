r"""Post-run statistics for camera clock deltas and record summary output."""
from __future__ import annotations

import logging
from ..utils.file_lock import write_json_file
from pathlib import Path
import csv
import statistics

logger = logging.getLogger(__name__)


class PostProcessor:
    r"""Compute camera clock-delta statistics and write the record summary.

    The post-processor reads ``camera.csv`` and computes the mean and
    standard deviation of ``delta`` for each camera. It then adds these
    values to ``record_summary.json``.

    Args:
        data_dir (str | os.PathLike): Folder of the recording session.

    Attributes:
        delta_avg_lwir (float | None): Mean LWIR clock delta in ns.
        delta_std_lwir (float | None): Standard deviation of the LWIR delta.
        delta_avg_basler (float | None): Mean Basler clock delta in ns.
        delta_std_basler (float | None): Standard deviation of the Basler delta.
    """
    def __init__(
        self,
        data_dir: str
    ) -> None:
        self.data_dir = data_dir
        self.delta_avg_lwir = None
        self.delta_std_lwir = None
        self.delta_avg_basler = None
        self.delta_std_basler = None

    def process_delta(self):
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
        self.delta_avg_basler = None
        self.delta_std_basler = None
        file_path = Path(self.data_dir) / "camera.csv"
        if not file_path.exists():
            return
        deltas = {0: [], 1: []}

        with open(file_path, "r", newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                try:
                    cam_id = int(row["cam_id"])
                    # Parse delta as an exact integer nanosecond value.
                    delta_text = row["delta"].strip()
                    try:
                        delta = int(delta_text)
                    except ValueError:
                        delta = int(round(float(delta_text)))
                    is_outlier = row["is_outlier"].strip().lower() in {
                        "1", "true"
                    }
                except (ValueError, KeyError):
                    # Skip a malformed row; keep the summary writeable.
                    continue

                if cam_id in deltas and not is_outlier:
                    deltas[cam_id].append(delta)

        for cam_id in (0, 1):
            values = deltas[cam_id]

            if values:
                # Shift to small integers before float statistics to keep
                # nanosecond precision in the standard deviation.
                base = values[0]
                shifted = [v - base for v in values]
                avg = base + statistics.mean(shifted)
                std = statistics.pstdev(shifted)
                if cam_id == 0 :
                    self.delta_avg_basler = avg
                    self.delta_std_basler = std
                else :
                    self.delta_avg_lwir = avg
                    self.delta_std_lwir = std

            else:
                logger.info(f"[PostProcessor] Camera {cam_id}: No valid samples.")

    def write_record_summary(self, summary):
        r"""Add delta statistics to a summary and write it to disk.

        For an LWIR backend that stamps frames at arrival time, the delta
        values do not describe a camera clock. In that case the LWIR delta
        mean and standard deviation are set to ``None``.

        Args:
            summary (dict): Record summary to complete and save.

        Returns:
            bool: ``True`` if the summary file was written.
        """
        summary_path = Path(self.data_dir) / "record_summary.json"
        self.process_delta()
        summary["delta"]["avg"]["basler"] = self.delta_avg_basler
        summary["delta"]["avg"]["lwir"] = self.delta_avg_lwir
        summary["delta"]["std"]["basler"] = self.delta_std_basler
        summary["delta"]["std"]["lwir"] = self.delta_std_lwir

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

        if write_json_file(summary_path, summary):
            logger.info(f"[PostProcessor] Record summary saved: {summary_path}")
            return True

        logger.error(f"[PostProcessor] Failed to save record summary: {summary_path}")
        return False
