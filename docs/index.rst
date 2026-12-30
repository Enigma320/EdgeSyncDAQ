EdgeSyncDAQ
===========

EdgeSyncDAQ is an asynchronous, synchronized multimodal data acquisition
framework for edge computing on Raspberry Pi 5.

It records a monochrome Basler camera, an LWIR thermal camera, a 1000 Hz
IMU, a magnetometer, a barometer, a GNSS receiver, and board telemetry. All
streams share one session clock.

The framework has three runtime backends:

* ``python``: the reference ``DataCollector``. This is the default.
* ``cpp``: the C++20 daemon ``edgesyncdaqd``.
* ``rust``: the Rust 2021 daemon ``edgesyncdaq-rs``.

The native daemons use the same configuration schema as the Python backend.
They map 12 handlers (``board``, ``state_ipc``, ``imu``, ``mag``, ``bmp``,
``gps``, ``basler_grab``, ``lwir_grab``, ``basler_encode``, ``lwir_encode``,
``sensor_writer``, ``frame_writer``) to CPU cores and scheduler policies.
Five presets are available: ``unpinned``, ``subsystem``,
``hybrid_recommended``, ``pipeline``, and ``custom``.

A deterministic hardware-in-the-loop (HIL) mode runs complete sessions
without physical hardware for CI, audits, and ablations.

Documentation
-------------

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   api
   measurements
