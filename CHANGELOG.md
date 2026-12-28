# Changelog

All notable changes to EdgeSyncDAQ are recorded in this file.

## [2.6.0] - 2026-12-28

### Added

- Online and offline IMU clock period tracking with lower-envelope FIFO skew estimation and SPI spike rejection.
- IMU clock skew logged with board temperature in `record_summary.json`.
- EuRoC, TUM-VI, MCAP, HDF5, and Parquet dataset exports with both cameras and calibrated IMU columns.
- Typed `CollectorConfig`, HIL simulator, preflight checks, session verification, and structured logging.
- Ablation results now report the sync estimator's published offset jitter.
  New columns: `camera_delta_input_jitter_ns`, `camera_delta_outlier_rate`,
  `lwir_delta_input_jitter_ns`, and `lwir_delta_outlier_rate`.
  `camera_delta_jitter_ns` and `lwir_delta_jitter_ns` are computed on the
  published offset (`delta - delivery_ns`), so raw and filtered runs show the
  real smoothing effect. Raw `delta` jitter stays in the
  `*_input_jitter_ns` baseline column.
- Telemetry monitor accepts the worker PID (`--pid` or `--pid-file`).
  `rss_used_mb` is the summed VmRSS of the worker process tree, and
  `/proc/meminfo` usage is reported as `sys_mem_used_mb`. Benchmark rows
  record `disk_sync_seconds`.
- GPS delivery-latency statistics are recorded in NMEA mode too.
  `get_stats()` reports `latency_samples`, `latency_median_ns`,
  `latency_p99_ns`, and `latency_jitter_ns` for both NMEA
  (`rx_ts_ns - utc_ns`) and UBX fixes.
- The lower-envelope clock filter accepts negative residuals down to
  `max_negative_residual_ns` while gating upward jitter at `upper_gate`.
  Re-anchoring is kept for persistent positive level shifts and for
  downward steps beyond `max_negative_residual_ns`.
- `imu_fifo_clamp_count` is added to `record_summary.json` when the FIFO
  overlap clamp uses the 1 ns step.

### Changed

- Dataset exporters use EuRoC `camX/data/` layout and consistent seconds timestamps for TUM-VI.
- `DataCollector` validates settings before opening hardware and copies HIL config instead of mutating it.
- Sensor queue and frame queue handling, GPS UBX fallback, and ROS 2 bridge skew limits are improved.

### Fixed

- FIFO magnetometer register restore, FIFO watermark clamping, and direct-mode IMU backoff.
- MCAP unsigned timestamps and `verify_session.py` container bounds checks.
- Configuration keys now match the `DataCollector` constructor signature.
- Sync-estimator ablation no longer skips outlier rows or reports identical
  raw and filtered jitter.
- ROS 2 comparison flushes dirty Page Cache pages before stopping telemetry.
- First-frame delay spikes no longer poison lower-envelope calibration.
- Shared-memory frame pipeline counts leftover frames as dropped, guards the
  crash timer with the pending lock, and uses a queue timeout in workers.
- Start and stop no longer race during GPS lock or camera calibration;
  concurrent starts are rejected.
- UBX parser handles `0xB5 0xB5 0x62` and rejects invalid NAV-PVT lengths
  without swallowing real fixes.
- Magnetometer keeps stationary readings; the SLV4 delay is clamped to 31.
- Offline camera refinement evaluates outlier rows on the fitted envelope;
  `piecewise_lp()` sorts unsorted input before fitting.
- IMU FIFO overlap clamp now keeps strictly increasing timestamps.
- Ablation byte counts use full-session disk bytes instead of a racing
  mid-run snapshot.
- External telemetry monitor reports process-tree RSS instead of whole-system
  memory.
- ROS 2 bridge counts full-queue IMU drops and flushes and calibrates at
  startup.
- Streamlit UI resets stale `running` state after a daemon crash; autostart
  helpers use a subprocess timeout.
- `verify.py` detects blob, tar, and mcap stores when `record_summary.json`
  is missing.
- One-shot CLI daemon runs no longer overwrite the saved UI settings.
- Sensor saver flushes the final batch in the same iteration.
- `DiagnosticsManager.reset()` restores boolean fields and
  `background_save_mode`.
- NMEA GPS records latency statistics; redundant UART reopen calls are
  removed.
- Paced LWIR capture drains skipped frames without decoding; the live viewer
  reads container stores.
- Camera close wakes the exposure worker with a sentinel.
- Windows file locking uses `msvcrt` when the `fcntl` module lacks
  `LOCK_EX`; JPEG encoding falls back to Pillow when OpenCV is unavailable.

## [2.5.0] - 2026-12-26

### Added

- `--minimal` mode in `live_demo.py`: newest monochrome frame and a 2-panel IMU plot.
- Sensor tabs in the full live viewer for IMU, magnetometer, environment, system, and GPS data.
- PEP 561 `py.typed` marker and package data entry.

### Changed

- `live_demo_enhanced.py` is merged into `live_demo.py`; the enhanced file is removed.
- `background_save_mode` is the single frame-save setting. The old `enable_frame_queue=False` flag maps to `"disabled"`.
- `DataCollector.start()` and `stop()` now use `start_async()` and `stop_async()`.
- `BoardHandler.read_cpu_usage()` is merged into `read_cpu_telemetry()`.
- Unused helpers, exports, imports, session keys, and dead code are removed.
- `from __future__ import annotations` is used in all package modules.
- README and changelog updated. CI workflow added.

### Fixed

- Daemon state key corruption, config save order, PID ownership checks, and state-field duplication.
- Writer shutdown now drains queued data on the end-of-stream sentinel.
- GPS read loop no longer stops on an empty line.
- Camera sync timestamp and exposure validation fixes.
- Lower-envelope timestamp filter handles resets, `t_cam`, and unsorted samples.
- CLI config cleanup, log trimming, Windows file locking, and safer `force_release` calls.
- Benchmark drop-rate, sustained-write, sample-rate, history-size, and heatmap contrast fixes.

## [2.4.0] - 2026-12-26

### Added

- New `live_demo_enhanced.py` viewer: mono and thermal frames, IMU, magnetometer, barometer, board telemetry, GPS track, session selection, and pause/reset keys.

### Changed

- The package now uses the `src/edgesyncdaq` layout and the import name `edgesyncdaq`.
- The version lives in `src/edgesyncdaq/_version.py`; `pyproject.toml` and the docs read it from there.
- Main entry points (`app.py`, `collect.py`, `collector_daemon.py`) stay at the repository root; ablation and helper tools are in `scripts/`.
- `live_demo.py` and `live_demo2.py` are merged into one viewer, `live_demo.py`.
- `lwir_handlerV4L2.py` renamed to `lwir_handler_v4l2.py`.
- Project license changed from MIT to MITNC-1.0 (MIT + NO CLAUDE).

## [2.3.0] - 2026-12-25

### Fixed

- All timestamps (Basler, LWIR, IMU/mag/BMP, GPS) now come from one session clock.
- GPS data carries the UTC time from the NMEA sentence, plus the receive time.
- IMU/mag/BMP reads use the SPI FIFO with a limit of 42 samples, even sample spacing and per-sample latency.
- Mag values are reported in microtesla, corrected with the FUSE ROM sensitivity values.
- Stop no longer loses data: thread shutdown timeouts are logged, and leftover queue items are counted as dropped.
- GPS start waits for a lock and can be cancelled.
- Diagnostic counters use one shared lock, so counts no longer race.
- The Basler grab result is released on error, so camera buffers are not leaked.
- Startup delay and the autostart toggle are saved and loaded again on restart.

### Changed

- Unknown config keys now raise a clear error instead of being ignored.
- Dependencies are pinned to fixed versions for a repeatable install.
- Dead code, duplicate UI blocks and stale comments are removed.

### Notes

- Code was checked with `py_compile`. No Raspberry Pi hardware test was done for this release.

[2.6.0]: https://github.com/Enigma320/EdgeSyncDAQ/releases/tag/v2.6.0
[2.5.0]: https://github.com/Enigma320/EdgeSyncDAQ/releases/tag/v2.5.0
[2.4.0]: https://github.com/Enigma320/EdgeSyncDAQ/releases/tag/v2.4.0
[2.3.0]: https://github.com/Enigma320/EdgeSyncDAQ/releases/tag/v2.3.0
