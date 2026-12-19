import logging
from ..utils.file_lock import write_json_file
from pathlib import Path
import csv
import statistics

logger = logging.getLogger(__name__)

class PostProcessor :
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
        # file_path = "data.csv"
        file_path = Path(self.data_dir) / "camera.csv"
        if not file_path.exists():
            return
        deltas = {0: [], 1: []}

        with open(file_path, "r", newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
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
                print(f"Camera {cam_id}: No valid samples.")

    def write_record_summary(self, summary):
        """Atomically write the final per-record summary."""
        summary_path = Path(self.data_dir) / "record_summary.json"
        self.process_delta()
        summary["delta"]["avg"]["basler"] = self.delta_avg_basler
        summary["delta"]["avg"]["lwir"] = self.delta_avg_lwir
        summary["delta"]["std"]["basler"] = self.delta_std_basler
        summary["delta"]["std"]["lwir"] = self.delta_std_lwir

        if write_json_file(summary_path, summary):
            logger.info(f"[DataWriter] Record summary saved: {summary_path}")
            return True

        logger.error(f"[DataWriter] Failed to save record summary: {summary_path}")
        return False
    