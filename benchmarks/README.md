# Benchmarking suite

This folder holds every ablation, comparison, and fault-test tool and its
output in one place.

| Path | Purpose |
| :--- | :--- |
| `run_ablation.py` | Randomized, multi-trial ablation runner with disk verification. Keeps recordings. Supports architectural profiles, native backends, HIL mode, an optional stressor, and sync-estimator metrics. |
| `plot_ablation.py` | Headless Matplotlib heatmaps and `ablation_summary.csv` from ablation results. |
| `paper_analysis.py` | Paper deliverables: descriptive tables, comparisons (median, IQR, bootstrap 95% CI, Cliff's delta, Mann-Whitney U with Holm-Bonferroni correction), figures, `paper_tables.tex`, Markdown tables, and `analysis_manifest.json`. |
| `run_fault_tests.py` | Scripted fault-injection and stress runner: CPU/I/O stress, clock jumps, USB disconnect, SIGTERM versus SIGKILL. |
| `run_ros2_comparison.py` | EdgeSyncDAQ versus ROS 2 rosbag2 comparison with external telemetry and Page Cache settling. |
| `ros2_bridge.py` | ROS 2 publisher and rosbag2 writer used by the comparison. |
| `session_worker.py` | Runs one `DataCollector` session from a JSON config for benchmark and fault-test scripts. |
| `telemetry_monitor.py` | Low-overhead 1 Hz telemetry monitor: CPU, memory, thermal zones, SD sectors, and throttling. |
| `page_cache.py` | Page Cache pressure and `sync_disks()` helpers for benchmark timers. |
| `results/` | Ablation and comparison results (`ablation_results*.csv`, `.jsonl`, `native_ablation_*.csv`, `native_ablation_*.jsonl`). |
| `plots/` | Generated heatmaps and `ablation_summary.csv`. |
| `paper/` | Generated paper tables, figures, `paper_tables.tex`, and `analysis_manifest.json` (created by `paper_analysis.py`). |

The scripts write to `results/`, `plots/`, and `paper/` inside this folder, so
you can run them from any directory.

## Run

```bash
# Run one profile with 3 trials per cell
python3 benchmarks/run_ablation.py --profile frame-concurrency --trials 3

# Run all architectural profiles
python3 benchmarks/run_ablation.py --profile all

# Run one profile with a reproducible CPU/I/O stressor
python3 benchmarks/run_ablation.py --profile pin-threads --stress

# Runtime backend comparison (python, cpp, rust)
python3 benchmarks/run_ablation.py --profile runtime-backend

# CPU scheduling ablation across the 5 presets on both native backends
python3 benchmarks/run_ablation.py --profile cpu-pinning --native-backend both

# Storage backend comparison (directory, blob)
python3 benchmarks/run_ablation.py --profile storage-backend --native-backend both

# Deterministic HIL run without physical hardware
python3 benchmarks/run_ablation.py --profile cpu-pinning --native-backend both --hil --duration 0.5 --repetitions 3 --cooldown 0

# Plots for the reviewed results
python3 benchmarks/plot_ablation.py

# Paper tables, comparisons, and figures
python3 benchmarks/paper_analysis.py

# EdgeSyncDAQ versus ROS 2 comparison
python3 benchmarks/run_ros2_comparison.py --duration 900 --trials 3

# Fault-injection and stress tests
python3 benchmarks/run_fault_tests.py --help
```

The runners need the full hardware. `run_ablation.py` keeps the recordings so
it can compare queued frames with files on disk.

Plot the reviewed results only if the run status is `ok` or the run passed a
manual check. Use `--include-unverified` to keep `verify_frame_count` runs.

## Result fields

`run_ablation.py` evaluates the sync estimator on the published offset
(`delta - delivery_ns`), not on the raw `delta` input:

| Column | Meaning |
| :--- | :--- |
| `camera_delta_jitter_ns`, `lwir_delta_jitter_ns` | Detrended jitter of the published offset (after the filter). |
| `camera_delta_input_jitter_ns`, `lwir_delta_input_jitter_ns` | Detrended jitter of raw `delta` (input-channel baseline). |
| `camera_delta_outlier_rate`, `lwir_delta_outlier_rate` | Share of rows marked `is_outlier=1`. |
| `camera_delta_p99_ns`, `lwir_delta_p99_ns` | 99th percentile of the absolute detrended residual. |
| `disk_sync_seconds` | Time spent flushing dirty pages after the worker exits. |
| `backend`, `cpu_preset`, `frame_storage` | Runtime backend, CPU scheduling preset, and frame store used by the trial. |
| `cpu_scheduling_mode` | Scheduling mode recorded by the collector diagnostics. |
| `verify_pass`, `verify_failures`, `verify_warnings` | Result of the post-run session verification. |
| `drop_rate_percent` | Share of enqueued frames that were not written. |
| `jitter_p50_ms`, `jitter_p95_ms`, `jitter_p99_ms` | Sensor queue wait-time percentiles. |
| `frame_jitter_p50_ns`, `frame_jitter_p95_ns`, `frame_jitter_p99_ns` | Frame timestamp jitter percentiles. |
| `peak_cpu_percent` | Peak CPU use during the trial. |
| `rss_mb`, `peak_rss_mb` | Mean and peak process-tree RSS in MiB. |
| `soc_temp_c`, `soc_temp_peak_c` | Mean and peak SoC temperature in Celsius. |

`--profile` accepts `frame-concurrency`, `imu-fifo`, `pin-threads`,
`sync-estimator`, `queue-bypass`, `runtime-backend`, `cpu-pinning`,
`storage-backend`, and `all`. `--native-backend` selects `cpp`, `rust`, or
`both` for the native profiles. `--hil` runs the deterministic simulator
instead of physical hardware. The runner writes a CSV and a JSONL file
with the same stem next to each other under `results/`.

`telemetry_monitor.py` writes one row per second:

| Column | Meaning |
| :--- | :--- |
| `cpu_percent`, `sample_interval_s` | CPU use between samples. |
| `rss_used_mb` | Summed VmRSS of the worker process tree (from `--pid` or `--pid-file`). |
| `sys_mem_used_mb` | Whole-system used memory from `/proc/meminfo` (`MemTotal - MemAvailable`). |
| `mem_total_kb`, `mem_available_kb` | Raw `/proc/meminfo` values. |
| `soc_temp_c`, `thermal_zones_*` | SoC temperature and per-zone readings. |
| `sectors_read`, `sectors_written` | SD block counters used for the write delta. |
| `throttled` | Raw `vcgencmd get_throttled` bitmask. |

See `docs/measurements.rst` for the full description of the ablation columns,
telemetry fields, native scheduling fields, HIL mode, GPS latency statistics,
and the asymmetric clock gate.
