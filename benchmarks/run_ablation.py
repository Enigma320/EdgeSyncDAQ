import csv
import shutil
import time
from pathlib import Path

from edgesyncdaq import DataCollector

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"


# ============================================================
# Ablation parameters
# ============================================================
THREADS_LIST = [1, 2, 3, 4]
BUFFER_LIST = [50, 100, 500, 1000]
RUN_DURATION = 60  # seconds per experiment


# ============================================================
# Fixed parameters
# Only num_frame_saver_threads and sensor_write_buffer_size
# are varied by the ablation study.
# ============================================================
ABLATION_CONFIG = {
    # Session
    "duration": RUN_DURATION,

    # Sensors
    "enable_basler_cam": True,
    "enable_thermal_cam": True,
    "enable_imu": True,
    "enable_mag": True,
    "enable_bmp": True,
    "enable_gps": True,
    "enable_board_temperature": True,
    "enable_cpu_monitor": True,

    # Sampling
    "target_imu_rate": 1000,
    "target_mag_rate": 100,
    "target_bmp_rate": 10,
    "target_gps_rate": 1,
    "ensure_gps_lock": False,

    # Camera acquisition
    # Fixed rates make the workload comparable across all runs.
    "cam1_fps_limit": 30,
    "cam2_fps_limit": 30,
    "cam1_exposure": 5000,
    "cam1_gain": 0,

    # IMU FIFO
    "use_imu_FIFO": True,
    "fifo_max_samples": 40,

    # Timestamp correction
    "use_cam1_moving_average": True,
    "use_cam2_moving_average": True,
    "cam1_offset_avg_size": 200,
    "cam1_calibration_frames": 10,
    "cam2_offset_avg_size": 200,
    "cam2_calibration_frames": 10,

    # Timestamp outlier rejection
    "use_cam1_outlier_rejection": True,
    "use_cam2_outlier_rejection": True,

    # Queues
    "enable_sensor_queue": True,
    "enable_frame_queue": True,
    "sensor_queue_maxsize": 10000,
    "frame_queue_maxsize": 100,

    # Persistence
    "background_save_mode": "enabled",
    "frame_writer_batch_size": 16,
    "compress_frames": True,
    "compression_quality": 70,
    # Disable time-based flushes so the buffer-size ablation is meaningful.
    "max_flush_interval": None,

    # These two are overridden for each experiment.
    "num_frame_saver_threads": 2,
    "sensor_write_buffer_size": 1000,
}


def _average_history(history, value_key):
    """Average a diagnostics history safely."""
    values = [
        item[value_key]
        for item in history
        if isinstance(item, dict) and value_key in item
    ]
    return sum(values) / len(values) if values else 0.0


def _max_history(history, value_key):
    """Maximum value from a diagnostics history safely."""
    values = [
        item[value_key]
        for item in history
        if isinstance(item, dict) and value_key in item
    ]
    return max(values) if values else 0.0


def run_single_experiment(threads, buffer_size):
    print(f"\n{'=' * 50}")
    print(f"Testing Threads: {threads} | Buffer: {buffer_size}")
    print(f"{'=' * 50}")

    config = ABLATION_CONFIG.copy()
    config["num_frame_saver_threads"] = threads
    config["sensor_write_buffer_size"] = buffer_size

    collector = None

    try:
        collector = DataCollector(**config)

        if not collector.start_async():
            print("Failed to start collector")
            return None

        # Sample diagnostics during the experiment.
        # This is necessary because queue-size histories are populated
        # when get_diagnostics() is called.
        loop_started = time.monotonic()
        deadline = loop_started + RUN_DURATION

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break

            time.sleep(min(1.0, remaining))
            collector.get_diagnostics()

        # stop_async() joins the acquisition/writer threads and lets the
        # frame saver drain the queue before returning.
        stop_started = time.monotonic()
        recording_seconds = stop_started - loop_started
        collector.stop_async()
        shutdown_seconds = time.monotonic() - stop_started

        # Get the final diagnostics only after the run has actually stopped.
        diag = collector.get_diagnostics()

        actual_duration = max(recording_seconds, 1e-6)

        # frame_m_count/frame_t_count are enqueue-success counts, not
        # completed disk-write counts.
        frames_enqueued = (
            diag.get("frame_m_count", 0)
            + diag.get("frame_t_count", 0)
        )
        frames_dropped = diag.get("frames_dropped", 0)
        frames_queue_dropped = diag.get("frames_queue_dropped", 0)

        # Attempted frames = enqueued + rejected at the queue. Write and
        # drain failures happen after enqueue, so add them to the loss count.
        total_frame_events = frames_enqueued + frames_queue_dropped
        total_dropped = frames_dropped + frames_queue_dropped
        drop_rate = (
            total_dropped / total_frame_events * 100
            if total_frame_events > 0
            else 0.0
        )

        queue_history = list(diag.get("frame_queue_size_history", []))
        avg_queue_backlog = _average_history(queue_history, "size")
        max_queue_backlog = _max_history(queue_history, "size")

        write_history = list(diag.get("frame_write_fps_history", []))
        enqueue_history = list(diag.get("overall_enqueue_fps_history", []))
        cpu_history = list(diag.get("cpu_history", []))

        avg_enqueue_fps = _average_history(enqueue_history, "value")
        avg_write_fps = _average_history(write_history, "value")
        avg_cpu_percent = _average_history(cpu_history, "cpu")

        # Data stored during the run. This measures output data throughput,
        # not raw physical SD-card bandwidth.
        data_dir = Path(collector.data_dir)
        total_size_bytes = sum(
            f.stat().st_size
            for f in data_dir.rglob("*")
            if f.is_file()
        )
        # Include the shutdown drain in the sustained write rate.
        total_seconds = actual_duration + shutdown_seconds
        sustained_write = (
            total_size_bytes / (1024 * 1024) / total_seconds
            if total_seconds > 0
            else 0.0
        )

        result = {
            "threads": threads,
            "buffer_size": buffer_size,
            "frames_dropped": frames_dropped,
            "frames_queue_dropped": frames_queue_dropped,
            "drop_rate_percent": drop_rate,
            "shutdown_seconds": shutdown_seconds,
            "avg_queue_backlog": avg_queue_backlog,
            "max_queue_backlog": max_queue_backlog,
            "avg_enqueue_fps": avg_enqueue_fps,
            "avg_write_fps": avg_write_fps,
            "avg_cpu_percent": avg_cpu_percent,
            "sustained_write_mib_s": sustained_write,
            "write_bandwidth_mbs": sustained_write,
        }

        print(f"Result: {result}")
        return result

    except Exception as e:
        print(f"Experiment failed for T:{threads} B:{buffer_size} -> {e}")
        return None

    finally:
        if collector is not None and collector.is_running:
            try:
                collector.stop_async()
            except Exception as e:
                print(f"Failed to stop collector cleanly: {e}")

        if collector is not None:
            data_dir = Path(collector.data_dir)
            alive = [
                t.name
                for t in collector.threads
                if t is not None and t.is_alive()
            ]

            # Remove experiment data only after all writer threads have stopped.
            if alive:
                print(
                    f"Not removing {data_dir}: threads still alive: {alive}"
                )
            else:
                try:
                    if data_dir.exists():
                        shutil.rmtree(data_dir)
                        print(f"Cleaned up {data_dir}")
                except Exception as e:
                    print(f"Failed to cleanup {data_dir}: {e}")


def main():
    results = []

    for threads in THREADS_LIST:
        for buffer_size in BUFFER_LIST:
            result = run_single_experiment(threads, buffer_size)
            if result:
                results.append(result)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_file = RESULTS_DIR / "ablation_results.csv"

    fieldnames = [
        "threads",
        "buffer_size",
        "frames_dropped",
        "frames_queue_dropped",
        "drop_rate_percent",
        "shutdown_seconds",
        "avg_queue_backlog",
        "max_queue_backlog",
        "avg_enqueue_fps",
        "avg_write_fps",
        "avg_cpu_percent",
        "sustained_write_mib_s",
        "write_bandwidth_mbs",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nAblation study complete! Results saved to {csv_file}")


if __name__ == "__main__":
    main()
