# Changelog

All notable changes to EdgeSyncDAQ are recorded in this file.

## [2.6.0] - 2026-12-27

### Added

- Online and offline IMU clock period tracking with lower-envelope FIFO skew estimation and SPI spike rejection.
- IMU clock skew logged with board temperature in `record_summary.json`.
- EuRoC, TUM-VI, MCAP, HDF5, and Parquet dataset exports with both cameras and calibrated IMU columns.
- Typed `CollectorConfig`, HIL simulator, preflight checks, session verification, and structured logging.

### Changed

- Dataset exporters use EuRoC `camX/data/` layout and consistent seconds timestamps for TUM-VI.
- `DataCollector` validates settings before opening hardware and copies HIL config instead of mutating it.
- Sensor queue and frame queue handling, GPS UBX fallback, and ROS 2 bridge skew limits are improved.

### Fixed

- FIFO magnetometer register restore, FIFO watermark clamping, and direct-mode IMU backoff.
- MCAP unsigned timestamps and `verify_session.py` container bounds checks.
- Configuration keys now match the `DataCollector` constructor signature.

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

[2.4.0]: https://github.com/Enigma320/EdgeSyncDAQ/releases/tag/v2.4.0
[2.3.0]: https://github.com/Enigma320/EdgeSyncDAQ/releases/tag/v2.3.0
