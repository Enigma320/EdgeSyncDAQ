# Benchmarking suite

This folder holds every ablation, comparison, and fault-test tool and its
output in one place.

| Path | Purpose |
| :--- | :--- |
| `run_ablation.py` | Randomized, multi-trial ablation runner with disk verification. Keeps recordings. Supports architectural profiles, an optional stressor, and sync-estimator metrics. |
| `plot_ablation.py` | Headless Matplotlib heatmaps and `ablation_summary.csv` from ablation results. |
| `paper_analysis.py` | Paper tables and figures: median, IQR, bootstrap 95% CI, Cliff's delta, Mann-Whitney U with Holm-Bonferroni correction. |
| `run_fault_tests.py` | Scripted fault-injection and stress runner: CPU/I/O stress, clock jumps, USB disconnect, SIGTERM versus SIGKILL. |
| `run_ros2_comparison.py` | EdgeSyncDAQ versus ROS 2 rosbag2 comparison with external telemetry and Page Cache settling. |
| `ros2_bridge.py` | ROS 2 publisher and rosbag2 writer used by the comparison. |
| `session_worker.py` | Runs one `DataCollector` session from a JSON config for benchmark and fault-test scripts. |
| `telemetry_monitor.py` | Low-overhead 1 Hz telemetry monitor: CPU, memory, thermal zones, SD sectors, and throttling. |
| `page_cache.py` | Page Cache pressure and `sync_disks()` helpers for benchmark timers. |
| `results/` | Ablation and comparison results (`ablation_results*.csv`, `.jsonl`). |
| `plots/` | Generated heatmaps and `ablation_summary.csv`. |
| `paper/` | Generated paper tables and figures (created by `paper_analysis.py`). |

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

# Plots for the reviewed results
python3 benchmarks/plot_ablation.py

# Paper tables and figures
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
telemetry fields, GPS latency statistics, and the asymmetric clock gate.
