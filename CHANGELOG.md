# Changelog

All notable changes to EdgeSyncDAQ are recorded in this file.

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

[2.3.0]: https://github.com/Enigma320/EdgeSyncDAQ/releases/tag/v2.3.0
