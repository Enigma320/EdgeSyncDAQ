Measurements and Estimator Semantics
====================================

This page explains the measurement fields that the API reference does not
cover in prose.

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
     - Standard deviation of the published offset before detrending.
   * - ``camera_delta_jitter_ns``, ``lwir_delta_jitter_ns``
     - Detrended jitter of the published offset. Residuals come from a
       least-squares line fitted against frame time in seconds, so clock
       drift does not count as jitter.
   * - ``camera_delta_p99_ns``, ``lwir_delta_p99_ns``
     - 99th percentile of the absolute detrended residual.
   * - ``camera_delta_input_jitter_ns``, ``lwir_delta_input_jitter_ns``
     - Detrended jitter of raw ``delta``. This is the input-channel baseline.
   * - ``camera_delta_outlier_rate``, ``lwir_delta_outlier_rate``
     - Share of rows marked ``is_outlier=1``.
   * - ``camera_delta_std_raw_ns``, ``lwir_delta_std_raw_ns``
     - Same as the ``*_std_ns`` published-offset value, kept for older
       analysis scripts.

Outlier rows stay in the jitter calculation. The rejection rate is reported
as a separate column. A raw run and a filtered run therefore have different
``*_jitter_ns`` values, and the ``*_input_jitter_ns`` column shows the
unsmoothed USB input jitter for comparison. ``total_bytes_saved`` is the
full-session disk size; the runner does not subtract a mid-run snapshot.
``disk_sync_seconds`` is the time spent flushing dirty pages after the
worker exits.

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
``NAV-PVT`` length before it reads the payload.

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
