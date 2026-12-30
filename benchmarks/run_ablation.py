"""Safer factorial ablation runner for EdgeSyncDAQ.

Does not delete recordings unless ``--delete-recordings`` is set. Uses the
real hardware by default. With ``--hil`` it runs the deterministic HIL
simulator and needs no hardware.

The runner keeps the threads x sensor_write_buffer_size sweep as its default
profile. Other profiles cover the publishable mechanisms: IMU hardware FIFO,
CPU pinning, clock-sync estimators, queue bypass, runtime backend
(python/cpp/rust), CPU scheduling on native backends, and storage backend
(directory/blob). ``--native-backend {cpp,rust,both}`` selects the native
daemon or compares both. An optional stress mode runs a reproducible CPU/I/O
load during acquisition.

Each trial writes a CSV row and a JSONL record. The runner checks the session
with the verification tool and records ``verify_pass``, ``verify_failures``,
and ``verify_warnings``. Native profiles also record ``backend``,
``cpu_preset``, and ``frame_storage``.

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
import sys
import tempfile
import threading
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
    'target_bmp_rate': 25,
    'target_gps_rate': 5,
    'gps_rate_hz': 5,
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
    'jitter_p50_ms', 'jitter_p95_ms', 'jitter_p99_ms', 'jitter_p999_ms',
    'frame_jitter_p50_ns', 'frame_jitter_p95_ns', 'frame_jitter_p99_ns',
    'camera_delta_mean_ns', 'camera_delta_std_ns', 'camera_delta_p99_ns',
    'camera_delta_std_raw_ns', 'camera_delta_jitter_ns',
    'camera_delta_input_jitter_ns', 'camera_delta_outlier_rate',
    'lwir_delta_mean_ns', 'lwir_delta_std_ns', 'lwir_delta_p99_ns',
    'lwir_delta_std_raw_ns', 'lwir_delta_jitter_ns',
    'lwir_delta_input_jitter_ns', 'lwir_delta_outlier_rate',
    'cpu_scheduling_mode', 'stress_workers',
    'warmup_seconds', 'pre_trial_dirty_kb', 'pre_trial_writeback_kb',
    'backend', 'cpu_preset', 'frame_storage',
    'verify_pass', 'verify_failures', 'verify_warnings',
    'peak_cpu_percent', 'rss_mb', 'peak_rss_mb',
    'soc_temp_c', 'soc_temp_peak_c',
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
    """Return p50, p95, p99, and p99.9 IMU latency in ms."""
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
        percentile(latencies, 95),
        percentile(latencies, 99),
        percentile(latencies, 99.9),
    )


def _detrended_channel_stats(xs, values):
    """Return ``(mean, raw_std, jitter_std, p50, p95, p99)``.

    Jitter percentiles use absolute residuals from a least-squares line
    fitted against the frame timestamp in seconds, so a clock drift ramp
    does not count as jitter. ``raw_std`` keeps the un-detrended spread as
    the input-channel baseline.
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
        abs_residuals = [abs(r) for r in residuals]
        jitter_p50 = percentile(abs_residuals, 50)
        jitter_p95 = percentile(abs_residuals, 95)
        jitter_p99 = percentile(abs_residuals, 99)
    else:
        jitter_std = 0.0
        jitter_p50 = 0.0
        jitter_p95 = 0.0
        jitter_p99 = 0.0
    return (
        float(mean),
        float(raw_std),
        float(jitter_std),
        float(jitter_p50),
        float(jitter_p95),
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
    mean, raw_std, jitter, p50, p95, p99 = _detrended_channel_stats(
        xs, published
    )
    _, _, input_jitter, _, _, _ = _detrended_channel_stats(xs, raw)
    return {
        'mean': mean,
        'std': raw_std,
        'jitter_std': jitter,
        'jitter': jitter,
        'p50': p50,
        'p95': p95,
        'p99': p99,
        'input_jitter': input_jitter,
        'outlier_rate': outliers / len(rows),
    }


def fill_camera_delta_fields(result, prefix, stats):
    """Write one camera's delta statistics into the result row."""
    stats = stats or {}
    result[f'{prefix}_delta_mean_ns'] = stats.get('mean')
    result[f'{prefix}_delta_std_ns'] = stats.get('jitter_std')
    result[f'{prefix}_delta_std_raw_ns'] = stats.get('std')
    result[f'{prefix}_delta_jitter_ns'] = stats.get('jitter')
    result[f'{prefix}_delta_p99_ns'] = stats.get('p99')
    result[f'{prefix}_delta_input_jitter_ns'] = stats.get('input_jitter')
    result[f'{prefix}_delta_outlier_rate'] = stats.get('outlier_rate')


def frame_jitter_percentiles_ns(data_dir):
    """Return inter-frame jitter p50, p95, and p99 in ns.

    For each camera stream, the jitter is the absolute deviation of each
    frame-to-frame timestamp interval from that stream's median interval.
    Both cameras are combined before the percentiles are computed.
    """
    path = Path(data_dir) / 'camera.csv'
    if not path.exists():
        return (None, None, None)
    timestamps = {}
    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            cam_id = str(row.get('cam_id', '')).strip()
            try:
                ts_ns = int(str(row.get('ts_ns', '')).strip())
            except (TypeError, ValueError):
                continue
            timestamps.setdefault(cam_id, []).append(ts_ns)
    residuals = []
    for values in timestamps.values():
        ordered = sorted(values)
        intervals = [b - a for a, b in zip(ordered, ordered[1:])]
        if not intervals:
            continue
        reference = statistics.median(intervals)
        residuals.extend(abs(item - reference) for item in intervals)
    if not residuals:
        return (None, None, None)
    return (
        percentile(residuals, 50),
        percentile(residuals, 95),
        percentile(residuals, 99),
    )


def board_metrics(data_dir):
    """Read CPU utilization and SoC temperature from board.csv."""
    path = Path(data_dir) / 'board.csv'
    result = {
        'cpu_mean': None, 'cpu_peak': None,
        'temp_mean': None, 'temp_peak': None,
    }
    if not path.exists():
        return result
    cpus = []
    temps = []
    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            cpu = numeric(row.get('cpu_util'))
            if cpu is not None:
                cpus.append(cpu)
            temp = numeric(row.get('temp'))
            if temp is not None:
                temps.append(temp)
    result['cpu_mean'] = mean_or_none(cpus)
    result['cpu_peak'] = max(cpus) if cpus else None
    result['temp_mean'] = mean_or_none(temps)
    result['temp_peak'] = max(temps) if temps else None
    return result


def verify_session_result(data_dir):
    """Run scripts/verify_session.py and return pass/fail/warning counts."""
    script = HERE.parent / 'scripts' / 'verify_session.py'
    cmd = [
        sys.executable, str(script), str(data_dir),
        '--json', '--no-figures',
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120,
            check=False,
        )
        payload = json.loads(proc.stdout)
        if isinstance(payload, list):
            passed = bool(payload) and all(
                bool(item.get('passed')) for item in payload
            )
            failures = sum(int(item.get('failures', 0)) for item in payload)
            warnings = sum(int(item.get('warnings', 0)) for item in payload)
        else:
            passed = bool(payload.get('passed'))
            failures = int(payload.get('failures', 0))
            warnings = int(payload.get('warnings', 0))
        return bool(passed and proc.returncode == 0), failures, warnings
    except (OSError, ValueError, subprocess.SubprocessError):
        return False, None, None


def _read_rss_mb(pid):
    """Best-effort resident memory in MiB for one process."""
    try:
        import psutil
        process = psutil.Process(int(pid))
        return process.memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        status = Path(f'/proc/{int(pid)}/status').read_text(
            encoding='utf-8', errors='replace'
        )
        for line in status.splitlines():
            if line.startswith('VmRSS:'):
                parts = line.split()
                return float(parts[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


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


def profile_variants(profile, native_backend='cpp'):
    """Return ``(variant, config overrides)`` pairs for one profile.

    Args:
        profile: Ablation profile name.
        native_backend: ``cpp``, ``rust``, or ``both`` for the native
            profiles. Non-native profiles ignore this value.
    """
    if native_backend not in {'cpp', 'rust', 'both'}:
        raise ValueError(f'Unknown native backend: {native_backend}')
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
    if profile == 'runtime-backend':
        return [
            ('python', {
                'backend': 'python',
                'cpu_scheduling': {'preset': 'hybrid_recommended'},
            }),
            ('cpp', {
                'backend': 'cpp',
                'cpu_scheduling': {'preset': 'hybrid_recommended'},
            }),
            ('rust', {
                'backend': 'rust',
                'cpu_scheduling': {'preset': 'hybrid_recommended'},
            }),
            ('ros2', {'backend': 'ros2'}),
        ]
    if profile == 'cpu-pinning':
        backends = (
            ['cpp', 'rust'] if native_backend == 'both'
            else [native_backend]
        )
        variants = []
        for backend in backends:
            for preset in (
                'unpinned', 'subsystem', 'hybrid_recommended', 'pipeline'
            ):
                name = (
                    f'{preset}:{backend}'
                    if native_backend == 'both' else preset
                )
                variants.append((name, {
                    'backend': backend,
                    'cpu_scheduling': {'preset': preset},
                }))
        return variants
    if profile == 'storage-backend':
        backends = (
            ['cpp', 'rust'] if native_backend == 'both'
            else [native_backend]
        )
        variants = []
        for backend in backends:
            for storage in ('directory', 'blob'):
                name = (
                    f'{storage}:{backend}'
                    if native_backend == 'both' else storage
                )
                variants.append((name, {
                    'backend': backend,
                    'frame_storage': storage,
                    'cpu_scheduling': {'preset': 'hybrid_recommended'},
                }))
        return variants
    raise ValueError(f'Unknown profile: {profile}')



def apply_session_metrics(result, data_dir, elapsed, config):
    """Populate frame, sensor, jitter, CPU, and verification metrics."""
    data_dir = Path(data_dir)
    summary = json.loads(
        (data_dir / 'record_summary.json').read_text(encoding='utf-8')
    )
    frames = summary.get('frames', {}) or {}
    sensors = summary.get('sensors', {}) or {}
    dq = summary.get('data_quality', {}) or {}
    m = int(frames.get('basler_enqueued', 0) or 0)
    t = int(frames.get('thermal_enqueued', 0) or 0)
    written = (
        int(frames.get('basler_written', 0) or 0)
        + int(frames.get('thermal_written', 0) or 0)
    )
    drops = int(frames.get('dropped', dq.get('frames_dropped', 0)) or 0)
    q_drops = int(
        frames.get('queue_dropped', dq.get('frames_queue_dropped', 0)) or 0
    )
    result['frame_m_enqueued'] = m
    result['frame_t_enqueued'] = t
    result['frames_dropped'] = drops
    result['frames_queue_dropped'] = q_drops
    result['sensors_dropped'] = int(dq.get('sensors_dropped', 0) or 0)
    result['frames_written_reported'] = written
    attempted = m + t + q_drops
    result['drop_rate_percent'] = (
        (100.0 * (q_drops + drops) / attempted) if attempted else 0.0
    )
    storage = str(config.get('frame_storage', 'directory')).lower()
    if storage == 'directory':
        try:
            found = counts_on_disk(data_dir)
        except ValueError:
            found = written
    else:
        found = written
    result['frames_found_on_disk'] = found
    result['saved_frame_deficit'] = (m + t - drops) - found
    byte_count = sum(
        p.stat().st_size for p in data_dir.rglob('*') if p.is_file()
    )
    result['total_bytes_saved'] = byte_count
    result['total_mib_saved'] = byte_count / (1024 ** 2)
    result['effective_output_mib_s'] = (
        result['total_mib_saved'] / max(elapsed, 1e-6)
    )
    total_seconds = max(elapsed, 1e-6) + float(
        result.get('disk_sync_seconds') or 0.0
    )
    result['sustained_write_mib_s'] = result['total_mib_saved'] / total_seconds
    result['mean_enqueue_fps'] = (m + t) / max(elapsed, 1e-6)
    result['mean_write_fps'] = written / max(elapsed, 1e-6)
    result['imu_hz'] = (
        int(sensors.get('imu_count', 0) or 0) / max(elapsed, 1e-6)
    )
    result['imu_fifo_overflows'] = int(
        sensors.get('imu_fifo_overflows', 0) or 0
    )
    p50, p95, p99, p999 = imu_latency_percentiles_ms(data_dir)
    result['jitter_p50_ms'] = p50
    result['jitter_p95_ms'] = p95
    result['jitter_p99_ms'] = p99
    result['jitter_p999_ms'] = p999
    f_p50, f_p95, f_p99 = frame_jitter_percentiles_ns(data_dir)
    result['frame_jitter_p50_ns'] = f_p50
    result['frame_jitter_p95_ns'] = f_p95
    result['frame_jitter_p99_ns'] = f_p99
    for prefix, cam_id in (('camera', 0), ('lwir', 1)):
        stats = camera_delta_stats(data_dir, cam_id=cam_id)
        fill_camera_delta_fields(result, prefix, stats)
    board = board_metrics(data_dir)
    result['mean_cpu_percent'] = board['cpu_mean']
    result['peak_cpu_percent'] = board['cpu_peak']
    result['soc_temp_c'] = board['temp_mean']
    result['soc_temp_peak_c'] = board['temp_peak']
    result['cpu_scheduling_mode'] = (
        (summary.get('cpu_scheduling') or {}).get('preset')
    )
    passed, failures, warnings = verify_session_result(data_dir)
    result['verify_pass'] = passed
    result['verify_failures'] = failures
    result['verify_warnings'] = warnings
    deficit = result.get('saved_frame_deficit')
    if deficit != 0:
        result['status'] = 'verify_frame_count'
    elif not passed:
        result['status'] = 'verify_failed'
    elif drops or q_drops or result.get('sensors_dropped'):
        result['status'] = 'verify_drops'
    else:
        result['status'] = 'ok'


def _run_native_trial(result, config, stress=False, stress_workers=4):
    """Execute one ablation trial using a native C++20 or Rust daemon."""
    from edgesyncdaq.core.backend_dispatch import NativeDaemonProcess

    backend = str(config.get('backend', 'cpp')).lower()
    data_dir = Path(tempfile.mkdtemp(prefix=f'edgesyncdaq_{backend}_ablation_'))
    state_dir = Path(tempfile.mkdtemp(prefix=f'edgesyncdaq_{backend}_state_'))
    config = dict(config)
    result['data_dir'] = str(data_dir.resolve())
    stressor = None
    sampler = None
    stop_sampler = threading.Event()
    rss_samples = []
    try:
        if stress:
            stressor = Stressor(stress_workers, io=True)
            stressor.start()
        daemon = NativeDaemonProcess(
            backend, config, state_dir=state_dir, data_dir=data_dir
        )
        t0 = time.monotonic()
        daemon.start()
        child = daemon.process

        def _sample_rss():
            while not stop_sampler.is_set():
                if child is not None and child.poll() is None:
                    value = _read_rss_mb(child.pid)
                    if value is not None:
                        rss_samples.append(value)
                stop_sampler.wait(0.02)

        sampler = threading.Thread(
            target=_sample_rss, name='rss-sampler', daemon=True
        )
        sampler.start()
        timeout = max(15.0, float(config.get('duration', 1.0)) + 30.0)
        rc = daemon.wait(timeout=timeout)
        elapsed = time.monotonic() - t0
        stop_sampler.set()
        sampler.join(timeout=2.0)
        sampler = None
        if rc != 0:
            raise RuntimeError(
                f'{backend} native daemon exited with status {rc}'
            )
        result['recording_seconds'] = elapsed
        result['shutdown_seconds'] = 0.0
        result['stress_workers'] = stress_workers if stress else 0
        t_sync = time.monotonic()
        sync_disks()
        result['disk_sync_seconds'] = time.monotonic() - t_sync
        result['disk_shutdown_seconds'] = result['disk_sync_seconds']
        if rss_samples:
            result['rss_mb'] = sum(rss_samples) / len(rss_samples)
            result['peak_rss_mb'] = max(rss_samples)
        apply_session_metrics(result, data_dir, elapsed, config)
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        result['status'] = 'failed'
    finally:
        stop_sampler.set()
        if sampler is not None:
            sampler.join(timeout=2.0)
        if stressor is not None:
            stressor.stop()
        shutil.rmtree(state_dir, ignore_errors=True)
    return result


def _run_ros2_trial(result, config, trial, stress=False, stress_workers=4):
    """Execute one ablation trial through the real ROS 2 rosbag2 bridge."""
    result['backend'] = 'ros2'
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from run_ros2_comparison import run_condition

    if shutil.which('ros2') is None:
        result['status'] = 'skipped'
        result['error'] = 'ros2 CLI not installed on this host'
        return result
    check = subprocess.run(
        [sys.executable, '-c', 'import rclpy, rosbag2_py'],
        capture_output=True,
        check=False,
    )
    if check.returncode != 0:
        result['status'] = 'skipped'
        result['error'] = 'ROS 2 Python packages are not installed'
        return result
    if config.get('hil_simulate'):
        result['status'] = 'skipped'
        result['error'] = (
            'ROS 2 bridge does not support --hil simulation; '
            'run ROS 2 trials on hardware without --hil'
        )
        return result

    root = Path(tempfile.mkdtemp(prefix='edgesyncdaq_ros2_ablation_'))
    results_dir = root / 'results'
    data_root = root / 'data'
    results_dir.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    result['data_dir'] = str(root)
    condition = {
        'name': 'ros2_sqlite3_reliable_none',
        'system': 'ros2',
        'storage': 'sqlite3',
        'qos': 'reliable',
        'compression': 'none',
    }
    stressor = None
    try:
        if stress:
            stressor = Stressor(stress_workers, io=True)
            stressor.start()
        ros_duration = float(config.get('duration') or RUN_DURATION)
        target_fps = float(config.get('cam1_fps_limit') or 30)
        override = dict(config)
        override['duration'] = ros_duration
        row = run_condition(
            condition, target_fps, trial, ros_duration,
            data_root, results_dir, sys.executable,
            config_override=override,
        )
        result['frame_storage'] = condition['storage']
        result['recording_seconds'] = row.get('duration_s')
        result['shutdown_seconds'] = row.get('flush_seconds')
        result['disk_sync_seconds'] = row.get('disk_sync_seconds')
        if result['shutdown_seconds'] is not None:
            result['disk_shutdown_seconds'] = float(
                result['shutdown_seconds']
            ) + float(result['disk_sync_seconds'] or 0.0)
        elapsed = max(ros_duration, 1e-6)
        payload = row.get('payload_bytes')
        if payload is not None:
            result['total_bytes_saved'] = payload
            result['total_mib_saved'] = payload / (1024.0 ** 2)
            result['effective_output_mib_s'] = result['total_mib_saved'] / elapsed
            result['sustained_write_mib_s'] = result['total_mib_saved'] / (
                elapsed + float(result['disk_sync_seconds'] or 0.0)
            )
        result['mean_cpu_percent'] = row.get('cpu_mean_percent')
        result['peak_cpu_percent'] = row.get('cpu_p95_percent')
        result['rss_mb'] = row.get('rss_mean_mb')
        result['peak_rss_mb'] = row.get('rss_max_mb')
        result['soc_temp_c'] = row.get('soc_temp_mean_c')
        result['soc_temp_peak_c'] = row.get('soc_temp_max_c')
        published_m = row.get('published_basler_frames')
        published_t = row.get('published_lwir_frames')
        written_m = int(row.get('basler_frames') or 0)
        written_t = int(row.get('lwir_frames') or 0)
        result['frame_m_enqueued'] = int(published_m or written_m)
        result['frame_t_enqueued'] = int(published_t or written_t)
        result['frames_written_reported'] = written_m + written_t
        result['frames_dropped'] = int(row.get('frames_dropped') or 0)
        result['frames_queue_dropped'] = int(
            row.get('frames_queue_dropped') or 0
        )
        attempted = (
            int(result['frame_m_enqueued']) + int(result['frame_t_enqueued'])
        )
        result['drop_rate_percent'] = (
            100.0 * (
                result['frames_dropped'] + result['frames_queue_dropped']
            ) / attempted
            if attempted else 0.0
        )
        result['imu_hz'] = row.get('imu_mean_hz')
        for field, key in (
            ('jitter_p50_ms', 'imu_p50_jitter_ns'),
            ('jitter_p95_ms', 'imu_p95_jitter_ns'),
            ('jitter_p99_ms', 'imu_p99_jitter_ns'),
            ('jitter_p999_ms', 'imu_p999_jitter_ns'),
        ):
            jitter_ns = row.get(key)
            if jitter_ns is not None:
                result[field] = float(jitter_ns) / 1e6
        for field in (
            'frame_jitter_p50_ns', 'frame_jitter_p95_ns',
            'frame_jitter_p99_ns',
        ):
            value = row.get(field)
            if value is not None:
                result[field] = float(value)
        result['sensors_dropped'] = int(row.get('sensors_dropped') or 0)
        result['cam1_grab_failures'] = int(
            row.get('cam1_grab_failures') or 0
        )
        result['stress_workers'] = stress_workers if stress else 0
        status = str(row.get('status') or 'failed')
        if status == 'ok':
            result['status'] = 'ok'
        elif status == 'skipped':
            result['status'] = 'skipped'
            result['error'] = str(row.get('error') or 'ROS 2 trial skipped')
        else:
            result['status'] = 'failed'
            result['error'] = str(row.get('error') or 'ROS 2 trial failed')
    except Exception as exc:
        result['status'] = 'failed'
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if stressor is not None:
            stressor.stop()
    return result


def run_one(trial, profile, variant, overrides, stress=False, stress_workers=4, hil=False):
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
    backend = str(config.get('backend', 'python')).lower()
    result['backend'] = backend
    sched = config.get('cpu_scheduling') or {}
    result['cpu_preset'] = (
        sched.get('preset')
        if isinstance(sched, dict) and sched.get('preset')
        else 'hybrid_recommended'
    )
    result['frame_storage'] = config.get('frame_storage', 'directory')
    if hil:
        config['hil_simulate'] = True
        if isinstance(config.get('cpu_scheduling'), dict):
            config['cpu_scheduling'] = dict(config['cpu_scheduling'], mlock_ram=False)
    if backend == 'ros2':
        return _run_ros2_trial(
            result, config, trial, stress=stress,
            stress_workers=stress_workers,
        )
    if backend in {'cpp', 'rust'}:
        if not hil:
            # Native daemons use the baseline camera exposure and gain. The
            # Python ablation baseline sets cam1_gain=0, which native
            # settings validation rejects outside HIL mode.
            config['cam1_exposure'] = 5000.0
            config['cam1_gain'] = 10.0
        return _run_native_trial(
            result, config, stress=stress, stress_workers=stress_workers
        )
    if hil and backend == 'python':
        from edgesyncdaq.core.config import CollectorConfig
        from edgesyncdaq.core.hil_simulator import HILSimulator
        data_dir = Path(tempfile.mkdtemp(prefix='edgesyncdaq_py_hil_'))
        result['data_dir'] = str(data_dir.resolve())
        duration = max(0.0, float(config.get('duration') or RUN_DURATION))
        rss_samples = []
        stop_sampler = threading.Event()

        def _sample_hil_rss():
            while not stop_sampler.is_set():
                value = _read_rss_mb(os.getpid())
                if value is not None:
                    rss_samples.append(value)
                stop_sampler.wait(0.02)

        sampler = threading.Thread(
            target=_sample_hil_rss, name='rss-sampler', daemon=True
        )
        sampler.start()
        stressor = None
        try:
            if stress:
                stressor = Stressor(stress_workers, io=True)
                stressor.start()
            t0_hil = time.monotonic()
            # Match the native HIL 64x48 frame size and pace the run to the
            # nominal duration so throughput metrics compare like for like.
            HILSimulator(
                data_dir,
                CollectorConfig.from_dict(config),
                overrides={'frame_width': 64, 'frame_height': 48},
            ).run()
            elapsed_hil = time.monotonic() - t0_hil
            remaining = duration - elapsed_hil
            if remaining > 0:
                time.sleep(remaining)
            elapsed_total = max(elapsed_hil, duration)
            stop_sampler.set()
            sampler.join(timeout=2.0)
            if stressor is not None:
                stressor.stop()
                stressor = None
            result['recording_seconds'] = elapsed_total
            result['shutdown_seconds'] = 0.0
            result['disk_sync_seconds'] = 0.0
            result['disk_shutdown_seconds'] = 0.0
            result['stress_workers'] = stress_workers if stress else 0
            if rss_samples:
                result['rss_mb'] = sum(rss_samples) / len(rss_samples)
                result['peak_rss_mb'] = max(rss_samples)
            apply_session_metrics(result, data_dir, elapsed_total, config)
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
            result['status'] = 'failed'
        finally:
            stop_sampler.set()
            sampler.join(timeout=2.0)
            if stressor is not None:
                stressor.stop()
        return result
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
        rss_samples = []
        rss_start = _read_rss_mb(os.getpid())
        if rss_start is not None:
            rss_samples.append(rss_start)
        next_sample = t0 + SAMPLE_INTERVAL
        while True:
            now = time.monotonic()
            if now - t0 >= RUN_DURATION:
                break
            if now >= next_sample:
                sample_queue_sizes(collector, snapshots)
                value = _read_rss_mb(os.getpid())
                if value is not None:
                    rss_samples.append(value)
                next_sample += SAMPLE_INTERVAL
            else:
                time.sleep(min(0.1, next_sample - now, RUN_DURATION - (now - t0)))
        rss_end = _read_rss_mb(os.getpid())
        if rss_end is not None:
            rss_samples.append(rss_end)
        if rss_samples:
            result['rss_mb'] = sum(rss_samples) / len(rss_samples)
            result['peak_rss_mb'] = max(rss_samples)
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
        p50, p95, p99, p999 = imu_latency_percentiles_ms(
            collector.data_dir, min_ts_ns=warm_end_ns
        )
        result['jitter_p50_ms'] = p50
        result['jitter_p95_ms'] = p95
        result['jitter_p99_ms'] = p99
        result['jitter_p999_ms'] = p999
        f_p50, f_p95, f_p99 = frame_jitter_percentiles_ns(
            collector.data_dir
        )
        result['frame_jitter_p50_ns'] = f_p50
        result['frame_jitter_p95_ns'] = f_p95
        result['frame_jitter_p99_ns'] = f_p99
        fill_camera_delta_fields(
            result, 'camera',
            camera_delta_stats(
                collector.data_dir, cam_id=0, min_ts_ns=warm_end_ns
            ),
        )
        fill_camera_delta_fields(
            result, 'lwir',
            camera_delta_stats(
                collector.data_dir, cam_id=1, min_ts_ns=warm_end_ns
            ),
        )
        result['cpu_scheduling_mode'] = (
            diag.get('cpu_scheduling', {}).get('mode')
        )
        result['stress_workers'] = stress_workers if stress else 0
        board = board_metrics(collector.data_dir)
        if result.get('mean_cpu_percent') is None:
            result['mean_cpu_percent'] = board['cpu_mean']
        result['peak_cpu_percent'] = board['cpu_peak']
        result['soc_temp_c'] = board['temp_mean']
        result['soc_temp_peak_c'] = board['temp_peak']
        p_ok, p_fail, p_warn = verify_session_result(collector.data_dir)
        result['verify_pass'] = p_ok
        result['verify_failures'] = p_fail
        result['verify_warnings'] = p_warn
        deficit = result['saved_frame_deficit']
        if deficit is not None and deficit != 0:
            result['status'] = 'verify_frame_count'
        elif not p_ok:
            result['status'] = 'verify_failed'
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
                 'sync-estimator', 'queue-bypass',
                 'runtime-backend', 'cpu-pinning', 'storage-backend', 'all'],
        help='Architectural ablation profile to run',
    )
    parser.add_argument('--hil', action='store_true',
                        help='Run deterministic HIL simulation mode (no physical hardware needed)')
    parser.add_argument('--native-backend', default='cpp',
                        choices=['cpp', 'rust', 'both'],
                        help='Native backend(s) for cpu-pinning and storage-backend profiles')
    parser.add_argument('--cooldown', type=float, default=COOLDOWN_SECONDS,
                        help='Seconds to wait between trials')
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
         'sync-estimator', 'queue-bypass',
         'runtime-backend', 'cpu-pinning', 'storage-backend']
        if args.profile == 'all' else [args.profile]
    )
    jobs = []
    rng = random.Random(args.seed)
    for profile in profiles:
        variants = profile_variants(profile, native_backend=args.native_backend)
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
                hil=args.hil,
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
                cooldown = max(0.0, float(args.cooldown))
                if cooldown > 0:
                    time.sleep(cooldown)
                    if not wait_for_page_cache_settle():
                        print(
                            '  warning: Page Cache did not settle before next trial',
                            flush=True,
                        )


if __name__ == '__main__':
    main()
