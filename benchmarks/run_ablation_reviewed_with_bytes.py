"""Safer factorial ablation runner for RPL Recorder.

Does not delete recordings automatically. Requires the real hardware and
rpl_recorder package; this file has only been statically checked.
"""
import csv
import json
import math
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from edgesyncdaq import DataCollector

THREADS_LIST = (1, 2, 3, 4)
BUFFER_LIST = (50, 100, 500, 1000)
RUN_DURATION = 60.0
REPETITIONS = 3
SAMPLE_INTERVAL = 1.0
COOLDOWN_SECONDS = 3.0
RANDOM_SEED = 20261023
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / 'results'
RESULTS_CSV = RESULTS_DIR / 'ablation_results_reviewed.csv'
RESULTS_JSONL = RESULTS_DIR / 'ablation_results_reviewed.jsonl'

ABLATION_CONFIG = {
    'duration': RUN_DURATION,
    'enable_basler_cam': True,
    'enable_thermal_cam': True,
    'enable_imu': True,
    'enable_mag': True,
    'enable_bmp': True,
    'enable_gps': True,
    'enable_board_temperature': True,
    'enable_cpu_monitor': True,
    'target_imu_rate': 1000,
    'target_mag_rate': 100,
    'target_bmp_rate': 10,
    'target_gps_rate': 1,
    'ensure_gps_lock': False,
    'cam1_fps_limit': 30,
    'cam2_fps_limit': 30,
    'cam1_exposure': 5000,
    'cam1_gain': 0,
    'use_imu_FIFO': True,
    'fifo_max_samples': 40,
    'use_cam1_moving_average': True,
    'use_cam2_moving_average': True,
    'cam1_offset_avg_size': 200,
    'cam1_calibration_frames': 10,
    'cam2_offset_avg_size': 200,
    'cam2_calibration_frames': 10,
    'use_cam1_outlier_rejection': True,
    'use_cam2_outlier_rejection': True,
    'enable_sensor_queue': True,
    'enable_frame_queue': True,
    'sensor_queue_maxsize': 10000,
    'frame_queue_maxsize': 100,
    'background_save_mode': 'enabled',
    'frame_writer_batch_size': 16,
    'compress_frames': True,
    'compression_quality': 70,
    'num_frame_saver_threads': 2,
    'sensor_write_buffer_size': 1000,
    'max_flush_interval': None,
    'monitoring_deque_size': int(math.ceil(RUN_DURATION / SAMPLE_INTERVAL)) + 60,
}

FIELDS = [
    'timestamp_utc', 'trial', 'threads', 'buffer_size', 'status', 'error',
    'recording_seconds', 'shutdown_seconds', 'frame_m_enqueued',
    'frame_t_enqueued', 'frames_dropped', 'frames_queue_dropped',
    'drop_rate_percent',
    'sensors_dropped', 'cam1_grab_failures',
    'frames_written_reported', 'frames_found_on_disk',
    'saved_frame_deficit', 'mean_frame_queue', 'max_frame_queue',
    'mean_sensor_queue', 'max_sensor_queue', 'mean_enqueue_fps',
    'mean_write_fps', 'mean_cpu_percent', 'total_bytes_saved',
    'total_mib_saved', 'effective_output_mib_s', 'sustained_write_mib_s',
    'data_dir', 'remaining_threads', 'diagnostic_keys'
]


def numeric(x):
    if isinstance(x, bool):
        return None
    try:
        y = float(x)
        return y if math.isfinite(y) else None
    except (TypeError, ValueError):
        return None


def history_values(history, field):
    result = []
    for item in history or []:
        if isinstance(item, dict):
            x = numeric(item.get(field))
            if x is not None:
                result.append(x)
    return result


def mean_or_none(values):
    return sum(values) / len(values) if values else None


def counts_on_disk(root):
    """Counts regular files under frame_m/frame_t; verify writer layout."""
    return sum(
        1 for folder in ('frame_m', 'frame_t')
        for p in (root / folder).rglob('*')
        if p.is_file()
    )


def sample_queue_sizes(collector, snapshots):
    collector.get_diagnostics()
    for key, property_name in (('frame', 'frame_q_size'), ('sensor', 'sensor_q_size')):
        val = numeric(getattr(collector, property_name))
        if val is not None and val >= 0:
            snapshots[key].append(val)


def run_one(trial, threads, buffer_size):
    result = {field: None for field in FIELDS}
    result.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        trial=trial, threads=threads, buffer_size=buffer_size,
        status='failed', error='',
    )
    config = dict(ABLATION_CONFIG,
                  num_frame_saver_threads=threads,
                  sensor_write_buffer_size=buffer_size)
    collector = None
    snapshots = {'frame': [], 'sensor': []}
    t0 = None
    try:
        collector = DataCollector(**config)
        result['data_dir'] = str(Path(collector.data_dir).resolve())
        if not collector.start_async():
            raise RuntimeError('DataCollector.start_async() returned False')
        t0 = time.monotonic()
        # Skip the initial sample: queue/FPS histories start at zero.
        next_sample = t0 + SAMPLE_INTERVAL
        while True:
            now = time.monotonic()
            if now - t0 >= RUN_DURATION:
                break
            if now >= next_sample:
                sample_queue_sizes(collector, snapshots)
                next_sample += SAMPLE_INTERVAL
            else:
                time.sleep(min(0.1, next_sample - now, RUN_DURATION - (now - t0)))
        result['recording_seconds'] = time.monotonic() - t0
        t_stop = time.monotonic()
        collector.stop_async()
        result['shutdown_seconds'] = time.monotonic() - t_stop
        # Do not silently accept a join timeout.
        remaining = [t.name for t in collector.threads if t is not None and t.is_alive()]
        result['remaining_threads'] = ';'.join(remaining)
        if remaining:
            raise RuntimeError(f'Threads still running after stop: {remaining}')
        diag = collector.get_diagnostics()
        result['diagnostic_keys'] = ';'.join(sorted(diag.keys()))
        m, t = diag.get('frame_m_count'), diag.get('frame_t_count')
        drops = diag.get('frames_dropped')
        queue_drops = diag.get('frames_queue_dropped', 0)
        result['frame_m_enqueued'] = m
        result['frame_t_enqueued'] = t
        result['frames_dropped'] = drops
        result['frames_queue_dropped'] = queue_drops
        result['sensors_dropped'] = diag.get('sensors_dropped', 0)
        result['cam1_grab_failures'] = diag.get('cam1_grab_failures', 0)
        # Attempted frames = enqueued + rejected at the queue. Write and
        # drain failures are reported separately, not added here.
        if all(isinstance(v, (int, float)) for v in (m, t, queue_drops)):
            attempted = m + t + queue_drops
            result['drop_rate_percent'] = (
                (100 * queue_drops / attempted) if attempted else None
            )
        result['frames_written_reported'] = diag.get('write_count')
        root = Path(collector.data_dir)
        result['frames_found_on_disk'] = counts_on_disk(root)
        if isinstance(m, int) and isinstance(t, int):
            result['saved_frame_deficit'] = m + t - result['frames_found_on_disk']
        result['mean_frame_queue'] = mean_or_none(snapshots['frame'])
        result['max_frame_queue'] = max(snapshots['frame'], default=None)
        result['mean_sensor_queue'] = mean_or_none(snapshots['sensor'])
        result['max_sensor_queue'] = max(snapshots['sensor'], default=None)
        for dest, key, value_key in (
            ('mean_enqueue_fps', 'overall_enqueue_fps_history', 'value'),
            ('mean_write_fps', 'frame_write_fps_history', 'value'),
            ('mean_cpu_percent', 'cpu_history', 'cpu'),
        ):
            result[dest] = mean_or_none(history_values(diag.get(key), value_key))
        # Actual bytes present on disk after the writer threads have stopped.
        # Includes all files in the run directory (frames, sensor logs, summaries).
        byte_count = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        result['total_bytes_saved'] = byte_count
        result['total_mib_saved'] = byte_count / (1024 ** 2)
        # Production rate over the recording window (may include post-stop
        # drain of a backlogged queue).
        result['effective_output_mib_s'] = (
            result['total_mib_saved'] / result['recording_seconds']
        )
        # Sustained write rate including the shutdown drain time.
        total_seconds = (
            result['recording_seconds'] + result['shutdown_seconds']
        )
        result['sustained_write_mib_s'] = (
            result['total_mib_saved'] / total_seconds
            if total_seconds > 0 else None
        )
        if result['saved_frame_deficit'] != 0:
            result['status'] = 'verify_frame_count'
        elif result['sensors_dropped'] or result['cam1_grab_failures']:
            result['status'] = 'verify_drops'
        else:
            result['status'] = 'ok'
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    finally:
        if collector is not None and collector.is_running:
            try:
                collector.stop_async()
            except Exception as exc:
                result['error'] += f'; cleanup stop failed: {exc}'
        if collector is not None:
            remaining = [t.name for t in collector.threads if t is not None and t.is_alive()]
            if remaining:
                result['status'] = 'unsafe_shutdown'
                result['remaining_threads'] = ';'.join(remaining)
                result['error'] += f'; still running: {remaining}'
        # Recordings are deliberately preserved for auditing.
    return result


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_SEED)
    jobs = [(r, t, b) for r in range(1, REPETITIONS + 1)
            for t in THREADS_LIST for b in BUFFER_LIST]
    # Randomize within each repetition to minimize run-order confounding.
    jobs = [job for r in range(1, REPETITIONS + 1)
            for job in rng.sample([x for x in jobs if x[0] == r],
                                  len(THREADS_LIST) * len(BUFFER_LIST))]
    with RESULTS_CSV.open('w', newline='', encoding='utf-8') as csv_out, \
         RESULTS_JSONL.open('w', encoding='utf-8') as json_out:
        writer = csv.DictWriter(csv_out, fieldnames=FIELDS)
        writer.writeheader()
        for index, (trial, threads, buffer_size) in enumerate(jobs):
            print(f'[{index + 1}/{len(jobs)}] trial={trial} threads={threads} buffer={buffer_size}', flush=True)
            result = run_one(trial, threads, buffer_size)
            writer.writerow(result)
            csv_out.flush()
            json_out.write(json.dumps(result, default=str) + '\n')
            json_out.flush()
            print(f'  status={result["status"]}; data={result["data_dir"]}', flush=True)
            if result['status'] == 'unsafe_shutdown':
                raise RuntimeError('Aborting: background threads remain alive; inspect saved files.')
            if index + 1 < len(jobs):
                time.sleep(COOLDOWN_SECONDS)


if __name__ == '__main__':
    main()
