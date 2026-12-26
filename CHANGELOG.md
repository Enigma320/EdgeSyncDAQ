# Changelog

All notable changes to EdgeSyncDAQ are recorded in this file.

## [Unreleased]

### Changed

- All ablation runners, plotting scripts and their results now live in the `benchmarks/` folder. Results go to `benchmarks/results/` and plots go to `benchmarks/plots/`.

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
