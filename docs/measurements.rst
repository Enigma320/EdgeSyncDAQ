Measurements and Estimator Semantics
====================================

This page explains the measurement fields that the API reference does not
cover in prose.

Native backends, CPU scheduling, and HIL mode
---------------------------------------------

The ``backend`` setting selects the runtime: ``python`` (default), ``cpp``,
or ``rust``. ``backend_dispatch.py`` writes the expanded configuration to
the public ``state/native_config.json`` file and starts the native binary
with this contract:

.. code-block:: text

   <binary> --config state/native_config.json \
            --state-dir state/native/<session> \
            --data-dir <session> [--hil]

Native PID, state, commands, and history files stay in the private
``state/native/<session>`` folder, away from the Python daemon's public IPC
files. A stop request writes a ``stop`` command into that private
``commands/`` folder; signal termination is only a fallback. Native final
state is written after the writer closes: ``stopped`` for a user stop,
``completed`` for a natural finish, and ``error`` when closing fails.

Native configuration parsing is strict: booleans must be JSON booleans,
integer fields must be integers in range, and GPS rate and baud-rate values
must be from their allowed sets. Sensor enable flags are honored by both
native daemons. Unsupported native options, such as non-default garbage
collector tuning, calibration, offline refinement, dry-run mode, and frame
storage other than ``directory`` or ``blob``, are rejected before launch.
After a successful native run, Python appends one public run-history record
from ``record_summary.json``.

The ``cpu_scheduling`` object has ``preset``, ``mlock_ram``,
``spi0_shared_thread``, and a ``handlers`` map. Each handler has ``cores``
(in the range 0 to 3), ``policy`` (``OTHER``, ``FIFO``, or ``RR``), and
``priority``. ``OTHER`` requires priority 0. ``FIFO`` and ``RR`` require a
priority from 1 to 99. ``spi0_shared_thread`` is accepted for schema
compatibility; the native backends always run separate ``imu``, ``mag``, and
``bmp`` threads that share one SPI0 bus behind a mutex, and run separate
encoder and writer threads.

``record_summary.json`` adds an ``applied`` map to ``cpu_scheduling``. Each
handler entry records ``cores``, ``policy``, ``priority``,
``effective_policy``, ``affinity_applied``, ``realtime_applied``,
``fallback``, and ``threads``.

.. list-table:: CPU scheduling presets
   :header-rows: 1

   * - Preset
     - Handler placement
   * - ``unpinned``
     - All 12 handlers use cores 0 to 3 with ``SCHED_OTHER``.
   * - ``subsystem``
     - ``board`` and ``state_ipc`` on core 0. Sensor handlers (``imu``,
       ``mag``, ``bmp``, ``gps``) on core 1. Camera handlers (``basler_grab``,
       ``lwir_grab``, ``basler_encode``, ``lwir_encode``) on core 2. Writers
       (``sensor_writer``, ``frame_writer``) on core 3.
   * - ``hybrid_recommended``
     - Default. ``board`` and ``state_ipc`` on core 0. Sensors on core 1.
       Grab handlers on core 2. Encode handlers and writers on core 3.
   * - ``pipeline``
     - ``board`` and ``state_ipc`` on core 0. Sensors and grab handlers on
       core 1. Encode handlers on core 2. Writers on core 3.
   * - ``custom``
     - Starts from ``hybrid_recommended`` and applies the ``handlers``
       overrides.

When the process lacks ``CAP_SYS_NICE``, the native daemons fall back to
``SCHED_OTHER`` and continue. ``mlock_ram`` calls
``mlockall(MCL_CURRENT | MCL_FUTURE)`` after native buffers are allocated.
Before locking, it requires ``RLIM_INFINITY`` or at least 256 MiB and the
working set in ``RLIMIT_MEMLOCK``. Use ``prepare_daq.py --setcap`` to grant
``cap_sys_nice,cap_ipc_lock=eip``.

HIL mode uses ``hil_simulate`` and these settings:

.. list-table::
   :header-rows: 1

   * - Setting
     - Meaning
   * - ``hil_simulate``
     - Run the deterministic simulator instead of opening hardware.
   * - ``hil_seed``
     - Random seed for deterministic samples.
   * - ``hil_jitter_ns``
     - Sensor timestamp jitter in nanoseconds.
   * - ``hil_clock_drift_ppm``
     - Camera clock drift in parts per million.
   * - ``hil_usb_stall_prob``, ``hil_usb_stall_ms``
     - Probability and duration of simulated USB stalls.
   * - ``hil_disk_latency_ms``
     - Simulated disk latency in milliseconds.

HIL sessions write the same files as normal sessions: the six sensor CSVs,
the camera CSV, frames, ``record_summary.json``, and the manifest.

Ablation result columns
-----------------------

``benchmarks/run_ablation.py`` writes one row per trial. The sync-estimator
columns use the published offset, not the raw input:

.. math::

   \text{published\_offset} = \delta - \text{delivery\_ns}

``delivery_ns`` is the host read time minus the published timestamp, so this
difference is the offset that the estimator actually applied. ``delta`` is
the raw input channel.

.. list-table::
   :header-rows: 1

   * - Column
     - Meaning
   * - ``camera_delta_mean_ns``, ``lwir_delta_mean_ns``
     - Mean of the published offset.
   * - ``camera_delta_std_ns``, ``lwir_delta_std_ns``
     - Standard deviation of the detrended residuals of the published offset.
       This is the detrended jitter value used for comparison.
   * - ``camera_delta_jitter_ns``, ``lwir_delta_jitter_ns``
     - Detrended jitter of the published offset. Residuals come from a
       least-squares line fitted against frame time in seconds, so clock
       drift does not count as jitter. It equals ``*_delta_std_ns``.
   * - ``camera_delta_p99_ns``, ``lwir_delta_p99_ns``
     - 99th percentile of the absolute detrended residual.
   * - ``camera_delta_input_jitter_ns``, ``lwir_delta_input_jitter_ns``
     - Detrended jitter of raw ``delta``. This is the input-channel baseline.
   * - ``camera_delta_outlier_rate``, ``lwir_delta_outlier_rate``
     - Share of rows marked ``is_outlier=1``.
   * - ``camera_delta_std_raw_ns``, ``lwir_delta_std_raw_ns``
     - Standard deviation of the published offset before detrending. This is
       the raw spread baseline for the published channel.
   * - ``backend``, ``cpu_preset``, ``frame_storage``
     - Runtime backend, CPU scheduling preset, and frame store for the trial.
   * - ``cpu_scheduling_mode``
     - Scheduling mode reported by the collector diagnostics.
   * - ``drop_rate_percent``
     - Share of enqueued frames that were not written.
   * - ``jitter_p50_ms``, ``jitter_p95_ms``, ``jitter_p99_ms``
     - Sensor queue wait-time percentiles.
   * - ``frame_jitter_p50_ns``, ``frame_jitter_p95_ns``,
       ``frame_jitter_p99_ns``
     - Frame timestamp jitter percentiles.
   * - ``mean_cpu_percent``, ``peak_cpu_percent``
     - Mean and peak CPU use during the trial.
   * - ``rss_mb``, ``peak_rss_mb``
     - Mean and peak process-tree resident memory in MiB.
   * - ``soc_temp_c``, ``soc_temp_peak_c``
     - Mean and peak SoC temperature in Celsius.
   * - ``verify_pass``, ``verify_failures``, ``verify_warnings``
     - Post-run session verification result.

Outlier rows stay in the jitter calculation. The rejection rate is reported
as a separate column. A raw run and a filtered run therefore have different
``*_jitter_ns`` values, and the ``*_input_jitter_ns`` column shows the
unsmoothed USB input jitter for comparison. ``total_bytes_saved`` is the
full-session disk size; the runner does not subtract a mid-run snapshot.
``disk_sync_seconds`` is the time spent flushing dirty pages after the
worker exits. Failed and skipped rows (for example a skipped ROS 2 run) have
no metrics. Completed rows with drops or verification problems keep their
metrics and use ``verify_drops``, ``verify_failed``, or
``verify_frame_count`` as the status.

Profiles are ``frame-concurrency``, ``imu-fifo``, ``pin-threads``,
``sync-estimator``, ``queue-bypass``, ``runtime-backend``, ``cpu-pinning``,
``storage-backend``, and ``all``. For ``cpu-pinning`` and ``storage-backend``,
``--native-backend both`` compares the C++ and Rust daemons. Variant names
for combined native runs use the form ``<setting>:<backend>``, for example
``hybrid_recommended:cpp`` and ``blob:rust``.

``paper_analysis.py`` writes ``benchmarks/paper/`` with:

* ``paper_summary.csv`` and ``paper_tables.md`` / ``paper_tables.tex``:
  descriptive statistics with bootstrap 95% confidence intervals.
* ``paper_comparisons.csv`` and ``paper_comparisons.md``: Cliff's delta and
  Mann-Whitney U tests with Holm-Bonferroni correction against the matched
  control variant of each profile. Grouped variants use their own backend
  control, for example ``pipeline:cpp`` against ``unpinned:cpp``. The
  ``runtime-backend`` profile also compares ``rust`` directly with ``cpp``.
* ``figures/``: metric plots with readable labels.
* ``session_index.csv``: session path audit for every trial.
* ``analysis_manifest.json``: input files, run descriptors, and settings.

Telemetry fields
----------------

``benchmarks/telemetry_monitor.py`` samples the system at 1 Hz. It accepts
``--pid`` or ``--pid-file`` to identify the worker process:

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``timestamp``
     - Sample wall time in seconds.
   * - ``cpu_percent``
     - CPU use between this sample and the previous sample.
   * - ``sample_interval_s``
     - Time between the two CPU samples.
   * - ``rss_used_mb``
     - Summed ``VmRSS`` in MiB for the worker process and all its children.
       The value is ``None`` until the PID is available.
   * - ``sys_mem_used_mb``
     - Whole-system used memory in MiB from ``/proc/meminfo``
       (``MemTotal - MemAvailable``). It includes kernel cache and other
       processes.
   * - ``mem_total_kb``, ``mem_available_kb``
     - Raw ``/proc/meminfo`` values in KiB.
   * - ``soc_temp_c``, ``thermal_zones_*``
     - SoC temperature and per-zone temperatures in Celsius.
   * - ``sectors_read``, ``sectors_written``
     - SD block counters. ``summarize_telemetry()`` reports
       ``sectors_written_delta``.
   * - ``throttled``
     - Raw ``vcgencmd get_throttled`` bitmask.

``summarize_telemetry()`` reduces the CSV to ``cpu_mean_percent``,
``cpu_p95_percent``, ``rss_mean_mb``, ``rss_max_mb``,
``soc_temp_mean_c``, ``soc_temp_max_c``, ``sectors_written_delta``,
``throttled_any``, and ``throttled_max``. ``run_ros2_comparison.py`` calls
``sync_disks()`` and waits for the Page Cache to settle before it stops the
monitor, so the sector delta includes all writes and does not leak into the
next trial. The time is recorded in ``disk_sync_seconds``.

GPS latency statistics
----------------------

``GPSHandler.read_gps_data()`` reports ``rx_ts_ns`` (receive time on the
session clock) and ``utc_ns`` (UTC fix time for the fix). Both NMEA and UBX
modes append ``rx_ts_ns - utc_ns`` to the latency sample buffer whenever
``utc_ns`` is present. ``GPSHandler.get_stats()`` returns:

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``protocol``, ``baudrate``, ``configured_baudrate``
     - Active protocol and serial rate.
   * - ``checksum_errors``, ``ubx_frames``, ``fixes_parsed``
     - Parser counters.
   * - ``latency_samples``
     - Number of latency samples, from NMEA and UBX fixes together.
   * - ``latency_median_ns``, ``latency_p99_ns``, ``latency_jitter_ns``
     - Delivery-latency statistics in nanoseconds.
   * - ``effective_hz``
     - Fix rate from receive timestamps.

NMEA fixes use the GGA UTC time and the optional ``nmea_latency_offset_s``.
UBX fixes use the ``UBX-NAV-PVT`` UTC time. In UBX mode the parser also
validates the sync bytes, message class, message ID, and the 92-byte
``NAV-PVT`` length before it reads the payload. UBX configuration is RAM
only. The software never sends ``UBX-CFG-CFG`` (class 0x06, ID 0x09), so it
does not change stored receiver settings.

Asymmetric clock gate
---------------------

``MovingAverageWithOutlierRejection`` in lower-envelope mode gates each
residual against the fitted line:

.. math::

   -\text{max\_negative\_residual\_ns} \le \text{residual} \le \text{upper\_gate}

``upper_gate`` is ``outlier_threshold * max(min_std_ns, 1.4826 * MAD)`` over
the accepted residuals. True minimum-delay samples sit at the lower edge of
the delay distribution, so negative residuals mean a faster arrival, not an
outlier. A first-frame OS delay spike therefore cannot reject the normal
frames that follow it.

The lower bound ``max_negative_residual_ns`` (default ``1e9`` ns) limits how
far a negative residual is accepted. Persistent rejected values re-anchor the
filter after ``max_consecutive_rejections`` samples when their internal MAD is
small. This handles a real positive level shift and a downward clock step
larger than ``max_negative_residual_ns`` without moving the filter for wide
OS jitter.
