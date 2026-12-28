"""Safer factorial ablation runner for RPL Recorder.

Does not delete recordings automatically. Requires the real hardware and
rpl_recorder package; this file has only been statically checked.

The runner keeps the original threads x sensor_write_buffer_size sweep as its
default profile. Additional profiles cover the other publishable mechanisms
in DataCollector: IMU hardware FIFO, CPU pinning, clock-sync estimators,
and queue bypass. An optional stress mode runs a reproducible CPU/I/O
load during acquisition.

Sync-estimator columns evaluate the published offset
(``delta - delivery_ns``), not the raw ``delta`` input. ``*_jitter_ns`` is
the detrended published-offset jitter, ``*_input_jitter_ns`` is the raw
input baseline, and ``*_outlier_rate`` reports the rejected-row share.
"""
import argparse
import csv
import json
import math
import multiprocessing
import os
import random
import shutil
import statistics
import subprocess
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from page_cache import (
    page_cache_pressure_kb,
    sync_disks,
    wait_for_page_cache_settle,
)

from edgesyncdaq import DataCollector

THREADS_LIST = (1, 2, 3, 4)
BUFFER_LIST = (50, 100, 500, 1000)
RUN_DURATION = 60.0
WARMUP_SECONDS = 2.0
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
    'gps_rate_hz': 1,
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
    'pin_threads': True,
    'acquisition_cores': (0, 1),
    'frame_saver_cores': (2, 3),
    'elevate_imu_priority': True,
    # Ablation trials run after a manual connectivity check, so skip the
    # per-trial safe-mode preflight to keep timing comparable.
    'safe_mode': False,
    'dry_run': False,
}

FIELDS = [
    'timestamp_utc', 'trial', 'profile', 'variant', 'stress', 'threads',
    'buffer_size', 'status', 'error', 'recording_seconds', 'shutdown_seconds',
    'disk_sync_seconds', 'disk_shutdown_seconds', 'frame_m_enqueued',
    'frame_t_enqueued', 'frames_dropped', 'frames_queue_dropped',
    'drop_rate_percent', 'sensors_dropped', 'cam1_grab_failures',
    'frames_written_reported', 'frames_found_on_disk', 'saved_frame_deficit',
    'mean_frame_queue', 'max_frame_queue', 'mean_sensor_queue',
    'max_sensor_queue', 'mean_enqueue_fps', 'mean_write_fps',
    'mean_cpu_percent', 'total_bytes_saved', 'total_mib_saved',
    'effective_output_mib_s', 'sustained_write_mib_s', 'data_dir',
    'remaining_threads', 'diagnostic_keys', 'imu_hz', 'imu_fifo_overflows',
    'jitter_p50_ms', 'jitter_p99_ms', 'jitter_p999_ms',
    'camera_delta_mean_ns', 'camera_delta_std_ns', 'camera_delta_p99_ns',
    'camera_delta_std_raw_ns', 'camera_delta_jitter_ns',
    'camera_delta_input_jitter_ns', 'camera_delta_outlier_rate',
    'lwir_delta_mean_ns', 'lwir_delta_std_ns', 'lwir_delta_p99_ns',
    'lwir_delta_std_raw_ns', 'lwir_delta_jitter_ns',
    'lwir_delta_input_jitter_ns', 'lwir_delta_outlier_rate',
    'cpu_scheduling_mode', 'stress_workers',
    'warmup_seconds', 'pre_trial_dirty_kb', 'pre_trial_writeback_kb',
]


def numeric(x):
    if isinstance(x, bool):
        return None
    try:
        y = float(x)
        return y if math.isfinite(y) else None
    except (TypeError, ValueError):
        return None


def history_values(history, field, min_timestamp=None):
    result = []
    for item in history or []:
        if isinstance(item, dict):
            if min_timestamp is not None:
                ts = numeric(item.get('timestamp'))
                if ts is None or ts < min_timestamp:
                    continue
            x = numeric(item.get(field))
            if x is not None:
                result.append(x)
    return result


def mean_or_none(values):
    return sum(values) / len(values) if values else None


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    fraction = rank - lower
    return float(
        ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    )


def counts_on_disk(root):
    """Counts regular files under frame_m/frame_t; verify writer layout.

    Raises ValueError when an expected frame folder is missing, so a
    broken recording layout is not hidden as a zero count.
    """
    root = Path(root)
    total = 0
    for folder in ('frame_m', 'frame_t'):
        folder_path = root / folder
        if not folder_path.is_dir():
            raise ValueError(
                f"Expected frame folder not found: {folder_path}"
            )
        total += sum(
            1 for p in folder_path.rglob('*') if p.is_file()
        )
    return total


def sample_queue_sizes(collector, snapshots):
    collector.get_diagnostics()
    for key, property_name in (('frame', 'frame_q_size'), ('sensor', 'sensor_q_size')):
        val = numeric(getattr(collector, property_name))
        if val is not None and val >= 0:
            snapshots[key].append(val)


def imu_latency_percentiles_ms(data_dir, min_ts_ns=None):
    """Percentiles of per-sample latency from imu.csv after warm-up."""
    path = Path(data_dir) / 'imu.csv'
    latencies = []
    if path.exists():
        with path.open(newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                if min_ts_ns is not None:
                    ts = numeric(row.get('ts_ns'))
                    if ts is None or ts < min_ts_ns:
                        continue
                value = numeric(row.get('latency_s'))
                if value is not None:
                    latencies.append(value * 1000.0)
    return (
        percentile(latencies, 50),
        percentile(latencies, 99),
        percentile(latencies, 99.9),
    )


def _detrended_channel_stats(xs, values):
    """Return ``(mean, raw_std, jitter_std, jitter_p99)`` for one channel.

    ``jitter_std`` and ``jitter_p99`` are residuals from a least-squares
    line fitted against the frame timestamp in seconds, so a clock drift
    ramp does not count as jitter. ``raw_std`` keeps the un-detrended
    spread as the input-channel baseline.
    """
    n = len(values)
    base = values[0]
    shifted = [value - base for value in values]
    mean_shifted = statistics.fmean(shifted) if n else 0.0
    mean = base + mean_shifted
    raw_std = statistics.pstdev(shifted) if n > 1 else 0.0
    if n > 1:
        mx = statistics.fmean(xs)
        denom = sum((x - mx) ** 2 for x in xs)
        slope = (
            sum((x - mx) * (v - mean_shifted)
                for x, v in zip(xs, shifted)) / denom
            if denom else 0.0
        )
        residuals = [
            v - (mean_shifted + slope * (x - mx))
            for x, v in zip(xs, shifted)
        ]
        jitter_std = statistics.pstdev(residuals)
        jitter_p99 = percentile([abs(r) for r in residuals], 99)
    else:
        jitter_std = 0.0
        jitter_p99 = 0.0
    return (
        float(mean),
        float(raw_std),
        float(jitter_std),
        float(jitter_p99),
    )


def camera_delta_stats(data_dir, cam_id=0, min_ts_ns=None):
    """Evaluate the estimator's published offset against the raw input.

    The published offset is reconstructed from ``ts_ns``, ``delivery_ns``,
    and ``delta`` as ``delta - delivery_ns``, because ``delivery_ns`` is
    the read time minus the published timestamp. Detrended jitter on this
    offset measures the actual smoothing effect of the sync estimator.
    Outlier rows stay in the jitter calculation and the rejection rate is
    reported separately. Raw ``delta`` jitter is returned as an
    input-channel baseline for comparison.

    Returns:
        dict | None: Keys ``mean``, ``std``, ``jitter``, ``p99``,
        ``input_jitter``, and ``outlier_rate``; ``None`` when no rows.
    """
    path = Path(data_dir) / 'camera.csv'
    rows = []
    outliers = 0
    if path.exists():
        with path.open(newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                if str(row.get('cam_id', '')).strip() != str(cam_id):
                    continue
                try:
                    ts_ns = int(str(row.get('ts_ns', '')).strip())
                except (TypeError, ValueError):
                    continue
                if min_ts_ns is not None and ts_ns < min_ts_ns:
                    continue
                try:
                    delta = int(row['delta'].strip())
                except (KeyError, ValueError):
                    try:
                        delta_value = float(row['delta'].strip())
                        if not math.isfinite(delta_value):
                            continue
                        delta = int(round(delta_value))
                    except (KeyError, ValueError, OverflowError):
                        continue
                try:
                    delivery = int(
                        str(row.get('delivery_ns', '') or 0).strip()
                    )
                except (TypeError, ValueError):
                    delivery = 0
                is_outlier = (
                    row.get('is_outlier', '').strip().lower()
                    in {'1', 'true'}
                )
                if is_outlier:
                    outliers += 1
                rows.append((ts_ns, delta - delivery, delta))
    if not rows:
        return None
    t0_ns = rows[0][0]
    xs = [(ts_ns - t0_ns) / 1e9 for ts_ns, _, _ in rows]
    published = [offset for _, offset, _ in rows]
    raw = [delta for _, _, delta in rows]
    mean, raw_std, jitter, p99 = _detrended_channel_stats(xs, published)
    _, _, input_jitter, _ = _detrended_channel_stats(xs, raw)
    return {
        'mean': mean,
        'std': raw_std,
        'jitter': jitter,
        'p99': p99,
        'input_jitter': input_jitter,
        'outlier_rate': outliers / len(rows),
    }


def _stress_cpu_worker(stop_event):
    while not stop_event.is_set():
        x = 0
        for _ in range(100000):
            x = (x * 37 + 17) % 1000003
        _ = x


def _stress_io_worker(stop_event):
    temp_dir = Path(tempfile.mkdtemp(prefix='edgesyncdaq-stress-'))
    path = temp_dir / 'stress.bin'
    try:
        while not stop_event.is_set():
            with path.open('wb') as file:
                file.write(os.urandom(1024 * 1024))
                file.flush()
                os.fsync(file.fileno())
            with path.open('rb') as file:
                file.read()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


class Stressor:
    """Run a reproducible CPU and I/O load during a benchmark trial.

    The fallback uses separate processes, not Python threads, so CPU load is
    not limited by the GIL of the benchmark process.
    """

    def __init__(self, workers, io=True):
        self.workers = max(1, int(workers))
        self.io = bool(io)
        self.process = None
        self.stop_event = multiprocessing.Event()
        self.processes = []

    def start(self):
        stress_ng = shutil.which('stress-ng')
        if stress_ng:
            args = [
                stress_ng,
                '--cpu', str(self.workers),
                '--timeout', '0',
            ]
            if self.io:
                args += [
                    '--io', str(max(1, self.workers // 2)),
                    '--vm', str(max(1, self.workers // 2)), '--vm-bytes', '64M',
                ]
            self.process = subprocess.Popen(
                args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        targets = [_stress_cpu_worker] * self.workers
        if self.io:
            targets.append(_stress_io_worker)
        for target in targets:
            process = multiprocessing.Process(
                target=target,
                args=(self.stop_event,),
                daemon=True,
            )
            process.start()
            self.processes.append(process)

    def stop(self):
        self.stop_event.set()
        if self.process is not None:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
            self.process = None
        for process in self.processes:
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
            if process.is_alive():
                try:
                    process.kill()
                except Exception:
                    pass
        self.processes.clear()


def profile_variants(profile):
    """Return ``(variant, config overrides)`` pairs for one profile."""
    if profile == 'frame-concurrency':
        return [
            (f'threads={threads}_buffer={buffer_size}', {
                'num_frame_saver_threads': threads,
                'sensor_write_buffer_size': buffer_size,
            })
            for threads in THREADS_LIST for buffer_size in BUFFER_LIST
        ]
    if profile == 'imu-fifo':
        return [
            ('imu_fifo=true', {'use_imu_FIFO': True}),
            ('imu_fifo=false', {'use_imu_FIFO': False}),
        ]
    if profile == 'pin-threads':
        return [
            ('pin_threads=true', {'pin_threads': True}),
            ('pin_threads=false', {'pin_threads': False}),
        ]
    if profile == 'sync-estimator':
        return [
            ('raw', {
                'use_cam1_moving_average': False,
                'use_cam2_moving_average': False,
                'use_cam1_outlier_rejection': False,
                'use_cam2_outlier_rejection': False,
                'use_cam1_lower_envelope': False,
                'use_cam2_lower_envelope': False,
            }),
            ('moving_average', {
                'use_cam1_moving_average': True,
                'use_cam2_moving_average': True,
                'use_cam1_outlier_rejection': False,
                'use_cam2_outlier_rejection': False,
                'use_cam1_lower_envelope': False,
                'use_cam2_lower_envelope': False,
            }),
            ('moving_average_outlier_rejected', {
                'use_cam1_moving_average': True,
                'use_cam2_moving_average': True,
                'use_cam1_outlier_rejection': True,
                'use_cam2_outlier_rejection': True,
                'use_cam1_lower_envelope': False,
                'use_cam2_lower_envelope': False,
            }),
            ('lower_envelope_linear', {
                'use_cam1_moving_average': False,
                'use_cam2_moving_average': False,
                'use_cam1_outlier_rejection': True,
                'use_cam2_outlier_rejection': True,
                'use_cam1_lower_envelope': True,
                'use_cam2_lower_envelope': True,
            }),
        ]
    if profile == 'queue-bypass':
        return [
            ('queued', {
                'enable_sensor_queue': True,
                'background_save_mode': 'enabled',
            }),
            ('queue_bypass', {
                'enable_sensor_queue': False,
                'background_save_mode': 'disabled',
            }),
        ]
    raise ValueError(f'Unknown profile: {profile}')


def run_one(trial, profile, variant, overrides, stress=False, stress_workers=4):
    result = {field: None for field in FIELDS}
    result.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        trial=trial, profile=profile, variant=variant,
        stress='on' if stress else 'off',
        status='failed', error='',
        warmup_seconds=WARMUP_SECONDS,
    )
    pressure = page_cache_pressure_kb()
    if pressure is not None:
        result['pre_trial_dirty_kb'] = pressure[0]
        result['pre_trial_writeback_kb'] = pressure[1]
    config = dict(ABLATION_CONFIG)
    config.update(overrides)
    config['duration'] = RUN_DURATION
    config['monitoring_deque_size'] = int(
        math.ceil(RUN_DURATION / SAMPLE_INTERVAL) + 60
    )
    if profile != 'frame-concurrency':
        config.setdefault('num_frame_saver_threads', 2)
        config.setdefault('sensor_write_buffer_size', 1000)
    result['threads'] = config.get('num_frame_saver_threads')
    result['buffer_size'] = config.get('sensor_write_buffer_size')
    collector = None
    snapshots = {'frame': [], 'sensor': []}
    t0 = None
    stressor = None
    try:
        collector = DataCollector(**config)
        result['data_dir'] = str(Path(collector.data_dir).resolve())
        if not collector.start_async():
            raise RuntimeError('DataCollector.start_async() returned False')
        if stress:
            stressor = Stressor(stress_workers, io=True)
            stressor.start()
        # Discard the warm-up window (Page Cache fill, pipeline ramp).
        if WARMUP_SECONDS > 0:
            time.sleep(WARMUP_SECONDS)
        from edgesyncdaq.utils.common import TimeKeeper
        warm_end_ns = TimeKeeper.get_time_ns()
        warm_end_s = warm_end_ns / 1e9
        base_diag = collector.get_diagnostics()
        root = Path(collector.data_dir)
        t0 = time.monotonic()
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
        # stop_async already joins, but wait again in case it returned early.
        for thread in list(getattr(collector, 'threads', [])):
            if thread is not None and thread.is_alive():
                thread.join(timeout=60.0)
        result['shutdown_seconds'] = time.monotonic() - t_stop
        if stressor is not None:
            stressor.stop()
            stressor = None
        t_sync = time.monotonic()
        sync_disks()
        result['disk_sync_seconds'] = time.monotonic() - t_sync
        result['disk_shutdown_seconds'] = (
            result['shutdown_seconds'] + result['disk_sync_seconds']
        )
        remaining = [t.name for t in collector.threads if t is not None and t.is_alive()]
        result['remaining_threads'] = ';'.join(remaining)
        if remaining:
            raise RuntimeError(f'Threads still running after stop: {remaining}')
        diag = collector.get_diagnostics()
        result['diagnostic_keys'] = ';'.join(sorted(diag.keys()))

        def _delta(key, default=0):
            end = diag.get(key, default)
            start = base_diag.get(key, default)
            return (end or 0) - (start or 0)

        m, t = _delta('frame_m_count'), _delta('frame_t_count')
        drops = _delta('frames_dropped')
        queue_drops = _delta('frames_queue_dropped')
        result['frame_m_enqueued'] = m
        result['frame_t_enqueued'] = t
        result['frames_dropped'] = drops
        result['frames_queue_dropped'] = queue_drops
        result['sensors_dropped'] = _delta('sensors_dropped')
        result['cam1_grab_failures'] = _delta('cam1_grab_failures')
        if all(isinstance(v, (int, float)) for v in (m, t, queue_drops, drops)):
            # frames_dropped is writer-only (write failures + drain leftovers)
            # and excludes frames_queue_dropped, so add both to the numerator.
            # m and t count frames that entered the queue (or were written in
            # synchronous mode); queue_drops counts frames rejected at enqueue.
            attempted = m + t + queue_drops
            result['drop_rate_percent'] = (
                (100 * (queue_drops + drops) / attempted)
                if attempted else None
            )
        result['frames_written_reported'] = _delta('write_count')
        # Disk integrity uses full-session counters and files. A mid-run
        # snapshot races with warm-up frames still in the frame queue.
        full_m = int(diag.get('frame_m_count', 0) or 0)
        full_t = int(diag.get('frame_t_count', 0) or 0)
        full_drops = int(diag.get('frames_dropped', 0) or 0)
        total_found = counts_on_disk(root)
        expected_on_disk = full_m + full_t - full_drops
        result['frames_found_on_disk'] = total_found
        result['saved_frame_deficit'] = expected_on_disk - total_found
        result['mean_frame_queue'] = mean_or_none(snapshots['frame'])
        result['max_frame_queue'] = max(snapshots['frame'], default=None)
        result['mean_sensor_queue'] = mean_or_none(snapshots['sensor'])
        result['max_sensor_queue'] = max(snapshots['sensor'], default=None)
        for dest, key, value_key in (
            ('mean_enqueue_fps', 'overall_enqueue_fps_history', 'value'),
            ('mean_write_fps', 'frame_write_fps_history', 'value'),
            ('mean_cpu_percent', 'cpu_history', 'cpu'),
        ):
            result[dest] = mean_or_none(
                history_values(
                    diag.get(key), value_key, min_timestamp=warm_end_s
                )
            )
        # Measure full-session disk bytes. A mid-run base_bytes snapshot
        # races with warm-up data still buffered in the queues and memory.
        byte_count = sum(
            p.stat().st_size for p in root.rglob('*') if p.is_file()
        )
        result['total_bytes_saved'] = byte_count
        result['total_mib_saved'] = byte_count / (1024 ** 2)
        result['effective_output_mib_s'] = (
            result['total_mib_saved'] / result['recording_seconds']
        )
        total_seconds = (
            result['recording_seconds'] + result['disk_shutdown_seconds']
        )
        result['sustained_write_mib_s'] = (
            result['total_mib_saved'] / total_seconds
            if total_seconds > 0 else None
        )
        result['imu_hz'] = (
            _delta('imu_count') / result['recording_seconds']
            if result['recording_seconds'] else None
        )
        result['imu_fifo_overflows'] = _delta('imu_fifo_overflows')
        p50, p99, p999 = imu_latency_percentiles_ms(
            collector.data_dir, min_ts_ns=warm_end_ns
        )
        result['jitter_p50_ms'] = p50
        result['jitter_p99_ms'] = p99
        result['jitter_p999_ms'] = p999
        cam_stats = camera_delta_stats(
            collector.data_dir, cam_id=0, min_ts_ns=warm_end_ns
        ) or {}
        result['camera_delta_mean_ns'] = cam_stats.get('mean')
        result['camera_delta_std_ns'] = cam_stats.get('std')
        result['camera_delta_std_raw_ns'] = cam_stats.get('std')
        result['camera_delta_jitter_ns'] = cam_stats.get('jitter')
        result['camera_delta_p99_ns'] = cam_stats.get('p99')
        result['camera_delta_input_jitter_ns'] = cam_stats.get('input_jitter')
        result['camera_delta_outlier_rate'] = cam_stats.get('outlier_rate')
        lwir_stats = camera_delta_stats(
            collector.data_dir, cam_id=1, min_ts_ns=warm_end_ns
        ) or {}
        result['lwir_delta_mean_ns'] = lwir_stats.get('mean')
        result['lwir_delta_std_ns'] = lwir_stats.get('std')
        result['lwir_delta_std_raw_ns'] = lwir_stats.get('std')
        result['lwir_delta_jitter_ns'] = lwir_stats.get('jitter')
        result['lwir_delta_p99_ns'] = lwir_stats.get('p99')
        result['lwir_delta_input_jitter_ns'] = lwir_stats.get('input_jitter')
        result['lwir_delta_outlier_rate'] = lwir_stats.get('outlier_rate')
        result['cpu_scheduling_mode'] = (
            diag.get('cpu_scheduling', {}).get('mode')
        )
        result['stress_workers'] = stress_workers if stress else 0
        deficit = result['saved_frame_deficit']
        if deficit is not None and deficit != 0:
            result['status'] = 'verify_frame_count'
        elif (
            result['sensors_dropped']
            or result['cam1_grab_failures']
            or result['frames_dropped']
            or result['frames_queue_dropped']
            or deficit is None
        ):
            result['status'] = 'verify_drops'
        else:
            result['status'] = 'ok'
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    finally:
        if stressor is not None:
            stressor.stop()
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
    return result


def main():
    global RUN_DURATION, WARMUP_SECONDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--profile', default='frame-concurrency',
        choices=['frame-concurrency', 'imu-fifo', 'pin-threads',
                 'sync-estimator', 'queue-bypass', 'all'],
        help='Architectural ablation profile to run',
    )
    parser.add_argument('--stress', action='store_true',
                        help='Run a background CPU/I/O stressor during each trial')
    parser.add_argument('--stress-workers', type=int, default=4,
                        help='Number of stress workers')
    parser.add_argument('--duration', type=float, default=RUN_DURATION,
                        help='Recording length per trial (after warm-up)')
    parser.add_argument('--warmup', type=float, default=WARMUP_SECONDS,
                        help='Warm-up seconds discarded before each trial')
    trial_group = parser.add_mutually_exclusive_group()
    trial_group.add_argument('--trials', type=int, default=None,
                            help='Trials per variant (alias for --repetitions)')
    trial_group.add_argument('--repetitions', type=int, default=None,
                            help='Trials per variant')
    parser.add_argument('--no-randomize', action='store_true',
                        help='Keep trial order instead of shuffling it')
    parser.add_argument('--delete-recordings', action='store_true',
                        help='Delete each recording after its metrics are collected')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED,
                        help='Random seed')
    parser.add_argument('--output', type=Path, default=RESULTS_CSV,
                        help='Output CSV path')
    args = parser.parse_args()

    RUN_DURATION = float(args.duration)
    WARMUP_SECONDS = max(0.0, float(args.warmup))
    repetitions = (
        args.repetitions if args.repetitions is not None
        else (args.trials if args.trials is not None else 3)
    )

    profiles = (
        ['frame-concurrency', 'imu-fifo', 'pin-threads',
         'sync-estimator', 'queue-bypass']
        if args.profile == 'all' else [args.profile]
    )
    jobs = []
    rng = random.Random(args.seed)
    for profile in profiles:
        variants = profile_variants(profile)
        for _ in range(repetitions):
            for variant, overrides in variants:
                jobs.append((profile, variant, overrides))
    # Randomize run order within each repetition block size.
    if not args.no_randomize:
        rng.shuffle(jobs)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = args.output
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_csv.with_suffix('.jsonl')
    with output_csv.open('w', newline='', encoding='utf-8') as csv_out, \
         output_jsonl.open('w', encoding='utf-8') as json_out:
        writer = csv.DictWriter(csv_out, fieldnames=FIELDS)
        writer.writeheader()
        for index, (profile, variant, overrides) in enumerate(jobs):
            print(
                f'[{index + 1}/{len(jobs)}] profile={profile} '
                f'variant={variant} stress={args.stress}',
                flush=True,
            )
            result = run_one(
                index + 1, profile, variant, overrides,
                stress=args.stress, stress_workers=args.stress_workers,
            )
            writer.writerow(result)
            csv_out.flush()
            json_out.write(json.dumps(result, default=str) + '\n')
            json_out.flush()
            if args.delete_recordings and result.get('data_dir'):
                shutil.rmtree(result['data_dir'], ignore_errors=True)
            print(f'  status={result["status"]}; data={result["data_dir"]}', flush=True)
            if result['status'] == 'unsafe_shutdown':
                raise RuntimeError(
                    'Aborting: background threads remain alive; inspect saved files.'
                )
            if index + 1 < len(jobs):
                time.sleep(COOLDOWN_SECONDS)
                if not wait_for_page_cache_settle():
                    print(
                        '  warning: Page Cache did not settle before next trial',
                        flush=True,
                    )


if __name__ == '__main__':
    main()
