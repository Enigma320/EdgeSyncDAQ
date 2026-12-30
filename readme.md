# EdgeSyncDAQ

**An Asynchronous, Synchronized Multimodal Data Acquisition Framework for Edge Computing on Raspberry Pi 5**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%205-C51A4A.svg)](https://www.raspberrypi.com/)
[![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Tests](https://github.com/Enigma320/EdgeSyncDAQ/actions/workflows/tests.yml/badge.svg)](https://github.com/Enigma320/EdgeSyncDAQ/actions/workflows/tests.yml)

**EdgeSyncDAQ** is a decoupled, multi-threaded data acquisition (DAQ) software framework designed for reliable, high-throughput, temporally synchronized multimodal dataset collection on resource-constrained embedded Linux platforms. Running on a Raspberry Pi 5, it concurrently captures and aligns data from a thermal infrared camera, a high-speed monochrome industrial camera, a 1000 Hz inertial measurement unit (IMU), a magnetometer, a barometer, a GNSS receiver, and onboard system telemetry while mitigating SD card I/O and CPU bottlenecks.

---

## Key Features

- **1000 Hz SPI Hardware FIFO IMU Acquisition:** Interfaces directly with MPU-9250 registers over 8 MHz SPI, exploiting the 512-byte hardware FIFO (42 samples of 12 bytes; default `fifo_max_samples` = 40) for configurable burst reads (`fifo_max_samples`) with a toggleable direct-register polling mode (`use_imu_FIFO=False`) for ablation benchmarking.
- **Concurrent Dual-Camera Capture & Auto-Exposure:** Dedicated threads stream free-run frames from a Basler monochrome camera (via Pylon SDK with central-ROI proportional auto-exposure control) and a DatumVision Ivaster LWIR thermal camera (via OpenCV V4L2, plus an optional native `linuxpy` V4L2 buffer-timestamp backend).
- **Robust Software-Defined Timestamp Synchronization:** Aligns heterogeneous streams to a single system clock using an $O(N \log N)$ rolling-MAD `MovingAverageWithOutlierRejection` filter for camera clock offsets (rejecting Linux OS scheduling jitter) and backward time interpolation for FIFO IMU bursts.
- **Decoupled Persistence Layer (`DataWriter`):** Mitigates Raspberry Pi SD card I/O limits through zero-flush memory-buffered batch writes (relying on the Linux Page Cache; default `sensor_write_buffer_size` = 1,000 samples per write) for scalar sensors and a configurable multi-threaded worker pool (`num_frame_saver_threads`, `frame_writer_batch_size`) for JPEG/NumPy frame persistence. Supports synchronous queue-bypass modes for controlled ablation studies.
- **Real-Time Diagnostics & Automated Post-Processing:** `DiagnosticsManager` tracks per-second enqueue/write FPS, queue depths, CPU utilization, SoC temperature, and clock-offset outliers; `PostProcessor` automatically computes clock-delta statistics and writes an atomic `record_summary.json` upon completion.
- **Decoupled Daemon, Systemd Auto-Start & Web Control UI:** Runs the acquisition pipeline in a persistent background daemon (`collector_daemon.py`) controlled remotely through a Streamlit web interface (`app.py`) via atomic, file-locked IPC (`StateManager`), with built-in `systemd` boot auto-start controls.
- **Automated Factorial Ablation & Plotting Suite:** Includes randomized, multi-repetition ablation runners (`run_ablation.py`) with disk-integrity verification, headless heatmap generators (`plot_ablation.py`), and paper table/figure generators (`paper_analysis.py`).
- **Native C++20 and Rust Backends:** Two native daemons (`edgesyncdaqd` in C++20 and `edgesyncdaq-rs` in Rust 2021) implement the same 12 handoff stages as the Python collector. Select them with `backend` in the settings or `--backend` on the CLI.
- **12-Handler CPU Scheduling:** Maps `board`, `state_ipc`, `imu`, `mag`, `bmp`, `gps`, `basler_grab`, `lwir_grab`, `basler_encode`, `lwir_encode`, `sensor_writer`, and `frame_writer` to CPU cores and scheduler policies. Presets: `unpinned`, `subsystem`, `hybrid_recommended`, `pipeline`, and `custom`.
- **Deterministic HIL Mode:** Runs full sessions without physical hardware for CI, audits, and ablations. Control it with `hil_simulate` and the `hil_*` settings.

---

## System Architecture

EdgeSyncDAQ separates user control, hardware acquisition, runtime diagnostics, and disk persistence into modular components:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                             Application Layer                               │
│   Streamlit Web UI (app.py) ◄═══ Atomic File-Locked IPC ═══► Daemon         │
│   (Control, Live Plots,     (StateManager + sidecar flock)  (collector_     │
│    History, Systemd)                                         daemon.py)     │
└────────────────────────────────────────────────────────────────────┬────────┘
                                                                     │
┌────────────────────────────────────────────────────────────────────▼────────┐
│                       DataCollector (Orchestrator)                          │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                     Hardware Acquisition Layer                        │  │
│  │  [CameraHandler]  [LwirCameraHandler]  [SensorHandler]  [GPSHandler]  │  │
│  │   Basler/Pylon     OpenCV / V4L2        SPI FIFO IMU,    UART NMEA    │  │
│  │   + Auto-Exp       + Outlier-Filtered   Mag, BMP280     [BoardHandler]│  │
│  │                      Clock Sync                          SoC Temp/CPU │  │
│  └────────┬───────────────────┬──────────────────┬────────────────┬──────┘  │
│           ▼                   ▼                  ▼                ▼         │
│    ┌──────────────────────────────┐      ┌──────────────────────────────┐   │
│    │    frame_q (Thread-Safe)     │      │    sensor_q (Thread-Safe)    │   │
│    └──────────────┬───────────────┘      └──────────────┬───────────────┘   │
│                   │                                     │                   │
│  ┌────────────────▼─────────────────────────────────────▼────────────────┐  │
│  │                   DataWriter (Persistence Layer)                      │  │
│  │   Multi-Threaded Frame Saver Pool        Zero-Flush Batched CSV Saver │  │
│  │   (JPEG / .npy + optional sync mode)     (Linux Page Cache Coalescing)│  │
│  └────────────────┬─────────────────────────────────────┬────────────────┘  │
│                   │                                     │                   │
│  ┌────────────────▼─────────────────────────────────────▼────────────────┐  │
│  │              DiagnosticsManager  ──►  PostProcessor                   │  │
│  │        (Live Rates, Histories)      (Delta Stats & record_summary.json)│  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Reference Hardware Platform

EdgeSyncDAQ was developed and benchmarked on a compact, self-contained enclosure (**150 mm × 140 mm × 86 mm**) powered by a **24 V DC** supply stepped down to **5.1 V** via an XL4016 buck converter, with active cooling provided by two counter-flowing 24 V fans and dedicated heatsinks on the compute board and cameras.

| Component | Model / Spec | Interface | Acquisition Method |
| :--- | :--- | :--- | :--- |
| **Compute & Storage** | Raspberry Pi 5 + 256 GB SanDisk Extreme SD | — | Linux (Raspberry Pi OS) + `BoardHandler` (`psutil` / sysfs) |
| **Thermal IR Camera** | DatumVision Ivaster LWIR (60 Hz, 4.1 mm, 90° FOV) | USB | OpenCV V4L2 (`lwir_handler.py`) or `linuxpy` (`lwir_handler_v4l2.py`) |
| **Monochrome Camera** | Basler acA1920-155um Grayscale (30° FOV) | USB 3.0 | Basler Pylon SDK (`Mono8`, free-run + ROI auto-exposure) |
| **IMU & Magnetometer** | GY-91 (MPU-9250 + AK8963) | GPIO SPI0 (CE0, 8 MHz) | Low-level `spidev` FIFO burst (1000 Hz IMU / 100 Hz Mag) |
| **Barometer** | GY-91 (BMP280) | GPIO SPI0 (CE1, 500 kHz) | Low-level `spidev` forced polling (10 Hz) |
| **GNSS Receiver** | U-blox NEO-M8N | GPIO UART (`/dev/ttyAMA0`, 9600 baud) | Serial NMEA GGA parsing (`pynmea2`) |

---

## Repository Structure

```text
EdgeSyncDAQ/
├── pyproject.toml                       # Packaging metadata, dependencies, and tool config
├── readme.md
├── CHANGELOG.md
├── LICENSE
├── app.py                               # Streamlit Web UI (Control Panel, Live Dashboard, History, System Info)
├── collector_daemon.py                  # Persistent background DAQ daemon (--config, --stop, --backend, --cpu-preset)
├── collect.py                           # CLI entrypoint (standalone or --daemon mode, --backend, --cpu-preset)
├── prepare_daq.py                       # Trims the daemon log and builds native backends (--build-cpp, --build-rust, --setcap)
├── live_demo.py                         # Live viewer: camera frames, tabbed sensor plots, --minimal mode
├── docs/                                # Sphinx API documentation
│   ├── conf.py
│   ├── index.rst
│   ├── api.rst
│   ├── measurements.rst                 # Measurement, estimator, and scheduler semantics
│   └── Makefile
├── benchmarks/                          # Unified benchmarking suite
│   ├── README.md                        # How to run the suite
│   ├── run_ablation.py                  # Randomized, multi-trial ablation runner with disk verification
│   ├── plot_ablation.py                 # Headless Matplotlib heatmap & summary generator
│   ├── paper_analysis.py                # Paper tables, comparisons, and figures
│   ├── results/                         # Ablation CSV and JSONL results
│   ├── plots/                           # Generated heatmaps and summary statistics
│   └── paper/                           # Generated paper tables, figures, and manifest
├── scripts/                             # Helper tools
│   └── fix_thermal_camera.sh            # Raspberry Pi UVC driver reset helper
├── src/
│   ├── edgesyncdaq/
│   │   ├── __init__.py                  # Package exports and version
│   │   ├── _version.py                  # Single source of truth for __version__
│   │   ├── dataset.py                   # Session loader and MCAP/HDF5/Parquet exporters
│   │   ├── verify.py                    # Dataset quality audit and `edgesyncdaq verify` command
│   │   ├── core/
│   │   │   ├── backend_dispatch.py      # Launcher for the C++20 and Rust daemons
│   │   │   ├── config.py                # Typed CollectorConfig, 12 handlers, 5 CPU presets
│   │   │   ├── data_collector.py        # Central multi-threaded pipeline orchestrator
│   │   │   ├── data_writer.py           # Async batched & sync ablation persistence layer
│   │   │   ├── diagnostics.py           # Real-time rate, queue, thermal, and CPU telemetry
│   │   │   ├── frame_storage.py         # Directory, blob, tar, and MCAP frame stores
│   │   │   ├── gc_controller.py         # GC pause control and event recording
│   │   │   ├── hil_simulator.py         # Deterministic hardware-in-the-loop simulator
│   │   │   ├── imu_calibration.py       # Offline IMU bias and thermal-drift calibration
│   │   │   ├── manifest.py              # Reproducible run manifest
│   │   │   ├── offline_refine.py        # Offline camera timestamp refinement
│   │   │   ├── post_processor.py        # Post-run clock-delta statistics & summary writer
│   │   │   ├── preflight.py             # Preflight hardware and capacity checks
│   │   │   ├── state_manager.py         # Atomic file-based IPC between UI and daemon
│   │   │   └── hardware/
│   │   │       ├── camera_handler.py    # Basler Pylon SDK driver, clock sync & auto-exposure
│   │   │       ├── lwir_handler.py      # LWIR thermal OpenCV V4L2 driver & clock sync
│   │   │       ├── lwir_handler_v4l2.py # Native linuxpy V4L2 buffer-timestamp LWIR driver
│   │   │       ├── sensor_handler.py    # Low-level SPI driver (MPU-9250 FIFO/direct, AK8963, BMP280)
│   │   │       ├── gps_handler.py       # Serial UART NMEA/UBX reader
│   │   │       ├── ubx_protocol.py      # Pure-Python UBX frame builder, checksum, and NAV-PVT parser
│   │   │       └── board_handler.py     # Raspberry Pi SoC temperature & CPU monitor
│   │   └── utils/
│   │       ├── common.py                # TimeKeeper, MovingAverageWithOutlierRejection, helpers
│   │       ├── connectivity_check.py    # Sequential hardware connectivity diagnostics
│   │       ├── file_lock.py             # Cross-process sidecar flock & POSIX atomic JSON I/O
│   │       ├── process_check.py         # Stale PID identity check
│   │       ├── sensory.py               # Pylon exposure/gain & camera availability utilities
│   │       ├── session_reader.py        # Shared session CSV and frame readers
│   │       ├── structured_log.py        # JSON-lines structured logging
│   │       └── force_release.py         # Emergency USB/process reset for locked Basler cameras
│   └── native/
│       ├── cpp/                         # C++20 daemon (edgesyncdaqd), CMake, tests, ASAN/UBSAN/TSAN options
│       └── rust/                        # Rust 2021 daemon (edgesyncdaq-rs), Cargo, Pylon C-ABI shim
├── tests/                               # Unit and integration tests
└── state/                               # Runtime IPC state (local, not tracked)
    ├── collector_settings.json          # Default acquisition, backend, and CPU scheduling configuration
    ├── native_config.json               # Last expanded config sent to a native daemon
    ├── collector_state.json             # Live daemon telemetry & status IPC file
    ├── collector_pid.txt                # Active daemon process ID
    ├── run_history.json                 # Historical session metadata (last 50 runs)
    ├── commands/                        # Queued IPC command files (start/stop)
    └── native/<session>/                # Private per-run state/commands for native daemons
```

---

## Installation

### 1. Enable Hardware Interfaces on Raspberry Pi 5
Enable **SPI** and **Serial (UART)** via `raspi-config`:

```bash
sudo raspi-config
# Interface Options -> SPI -> Enable
# Interface Options -> Serial Port -> Login shell: No, Hardware enabled: Yes
sudo reboot
```

### 2. Install Basler Pylon SDK
Download and install the **Basler Pylon Camera Software Suite** for Linux ARM64 from the [Basler website](https://www.baslerweb.com/) before installing `pypylon`.

### 3. Clone and Install Python Dependencies

```bash
git clone https://github.com/<your-username>/EdgeSyncDAQ.git
cd EdgeSyncDAQ

# All runtime dependencies are pinned in pyproject.toml
pip install -e .

# Optional: ablation plotting and native V4L2 LWIR driver
pip install -e ".[all]"
```

Install the Basler Pylon SDK first. `pypylon` does not include the SDK.

---

## Usage

### Option A: Background Daemon + Streamlit Web UI (Recommended)

1. **Start the background acquisition daemon:**
   ```bash
   python3 collector_daemon.py
   ```
2. **Launch the Streamlit control interface** (in a second terminal or via SSH):
   ```bash
   streamlit run app.py --server.address 0.0.0.0
   ```
3. Open `http://<raspberry-pi-ip>:8501` in a browser on the same network to configure sensors, adjust pipeline/ablation flags, monitor live Plotly dashboards, or enable `systemd` auto-start on boot.

   **Network trust boundary:** the Streamlit UI has no login. It can start
   recordings and run `sudo systemctl` for auto-start. Bind it to `0.0.0.0`
   only on a trusted, isolated LAN. For other networks, use a firewall or an
   SSH tunnel and bind the server to `127.0.0.1` instead.

### Option B: Standalone or Daemon CLI

```bash
# Run standalone blocking capture for 60 seconds
python3 collect.py 60

# Trigger a 120-second recording via the background daemon
python3 collect.py 120 --daemon

# Use a native backend and a CPU scheduling preset
python3 collect.py 60 --backend cpp --cpu-preset hybrid_recommended
python3 collect.py 60 --backend rust --cpu-preset pipeline

# Stop an active daemon recording
python3 collect.py --stop
```

### Option C: Live Viewers

Watch a recording while it is written, or view a finished session. The viewer follows the newest folder in `data/`.

```bash
# Lightweight mode: newest monochrome frame + 2-panel IMU plot
python3 live_demo.py --minimal

# Full mode: mono and thermal frames, plus tabbed IMU, magnetometer,
# environment, system, and GPS plots
python3 live_demo.py

# View one session, or list the sessions
python3 live_demo.py --session data/YYYY-MM-DD_HH-MM-SS
python3 live_demo.py --list

# Show only the plots
python3 live_demo.py --no-camera
```

Use the tab buttons above the plots, or keys `1` to `5`, to switch sensor tabs. Keys: `q` or `Esc` quits. `p` pauses or resumes updates. `r` reads the files again from the start.

---

## Configuration

Parameters are configured via `state/collector_settings.json` or directly in the Streamlit **Control Panel** (matching `DataCollector.__init__`):

```json
{
  "duration": 60.0,
  "enable_basler_cam": true,
  "enable_thermal_cam": true,
  "enable_imu": true,
  "enable_mag": true,
  "enable_bmp": true,
  "enable_gps": true,
  "enable_board_temperature": true,
  "enable_cpu_monitor": true,
  "target_imu_rate": 1000,
  "target_mag_rate": 100,
  "target_bmp_rate": 10,
  "target_gps_rate": 1,
  "ensure_gps_lock": true,
  "cam1_fps_limit": null,
  "cam2_fps_limit": null,
  "cam1_exposure": 5000,
  "enable_auto_exposure": false,
  "cam1_gain": 10,
  "lwir_backend": "opencv",
  "use_imu_FIFO": true,
  "fifo_max_samples": 40,
  "enable_sensor_queue": true,
  "enable_frame_queue": true,
  "sensor_queue_maxsize": 10000,
  "frame_queue_maxsize": 100,
  "sensor_write_buffer_size": 1000,
  "frame_writer_batch_size": 1,
  "num_frame_saver_threads": 2,
  "compress_frames": true,
  "compression_quality": 70,
  "background_save_mode": "enabled",
  "use_cam1_moving_average": true,
  "use_cam2_moving_average": true,
  "cam1_offset_avg_size": 200,
  "cam1_calibration_frames": 10,
  "cam2_offset_avg_size": 200,
  "cam2_calibration_frames": 10,
  "use_cam1_outlier_rejection": true,
  "use_cam2_outlier_rejection": true,
  "backend": "python",
  "native_binary_path": null,
  "cpu_scheduling": {
    "preset": "hybrid_recommended",
    "mlock_ram": true,
    "spi0_shared_thread": true
  },
  "hil_simulate": false,
  "hil_seed": 12345,
  "hil_jitter_ns": 50000,
  "hil_clock_drift_ppm": 5.0,
  "hil_usb_stall_prob": 0.0,
  "hil_usb_stall_ms": 120.0,
  "hil_disk_latency_ms": 0.5
}
```

The Streamlit UI also exposes the same settings in the **Native Backend &
CPU Scheduling** and **HIL Simulation** panels.

### Native Backends and CPU Scheduling

`backend` selects `python` (default), `cpp`, or `rust`. The native daemons
receive the same validated configuration. `backend_dispatch.py` writes the
expanded config to the public `state/native_config.json` and starts the binary
with a private native state folder:

```text
<binary> --config state/native_config.json --state-dir state/native/<session> --data-dir <session> [--hil]
```

Native PID, state, commands, and history live in that private folder, so they
cannot collide with the Python daemon's public files. Stop requests are sent
as a `stop` command file; SIGTERM/kill is only a fallback. Unsupported native
settings are rejected before launch (including non-default HIL jitter, clock
drift, USB stall, and disk latency values, which the native daemons do not
simulate), and `safe_mode` runs the Python preflight before a native HIL-off
start. After a successful run, Python adds one public history record from
`record_summary.json`.

WSL note: on Windows, `backend_dispatch.py` wraps a Linux ELF native binary
with `wsl.exe` and converts path arguments to `/mnt/<drive>` paths. This
wrapper applies only to ELF binaries. A SIGTERM sent to `wsl.exe` may not
reach the Linux daemon, so the launcher writes a `stop` command file into the
private native state folder before it falls back to signals. Keep the daemon
state folder until the process exits so that clean stop can work.

Build the native daemons before you select them:

```bash
python3 prepare_daq.py --build-cpp     # CMake Release build -> src/native/cpp/build/edgesyncdaqd
python3 prepare_daq.py --build-rust    # Cargo Release build -> src/native/rust/target/release/edgesyncdaq-rs
python3 prepare_daq.py --build-all
python3 prepare_daq.py --setcap --binary path/to/edgesyncdaqd  # optional cap_sys_nice, cap_ipc_lock
```

`native_binary_path` overrides the default binary path. `cpu_scheduling`
accepts `mlock_ram`, `spi0_shared_thread`, and a `handlers` map for custom
per-handler cores, policy (`OTHER`, `FIFO`, `RR`), and priority. The five
presets are:

| Preset | Intent |
| :--- | :--- |
| `unpinned` | All 12 handlers may run on cores 0–3 with `SCHED_OTHER`. |
| `subsystem` | Sensors on core 1, cameras on core 2, writers on core 3. |
| `hybrid_recommended` | Default. Sensors on core 1, grab threads on core 2, encode/writers on core 3. |
| `pipeline` | Sensors and grab threads share core 1; encode on core 2; writers on core 3. |
| `custom` | Start from `hybrid_recommended` and override selected handlers. |

All 12 handlers run on separate threads in the native backends: `imu`, `mag`,
and `bmp` share one SPI0 bus behind a mutex; `basler_encode` and
`lwir_encode` each own an encoder; and `frame_writer` and `sensor_writer`
write independently. Python maps its worker threads to the same handlers.
`record_summary.json` reports the configured mapping plus an `applied` map
under `cpu_scheduling`. Each applied entry records `cores`, `policy`,
`priority`, `effective_policy`, `affinity_applied`, `realtime_applied`,
`fallback`, and the thread names that used the mapping.

---

## Output Dataset Format

Each recording session creates a timestamped directory under `data/`:

```text
data/YYYY-MM-DD_HH-MM-SS/
├── frame_m/             # Monochrome frames (<synced_ts_ns>.jpg or .npy)
├── frame_t/             # Thermal LWIR frames (<ts_ns>.jpg or .npy)
├── imu.csv              # ts_ns,ax,ay,az,gx,gy,gz,latency_s
├── mag.csv              # ts_ns,mx_uT,my_uT,mz_uT,latency_s (µT, FUSE ROM sensitivity corrected)
├── bmp.csv              # ts_ns,temp,pressure,latency_s
├── gps.csv              # ts_ns,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil,rx_ts_ns,utc_ns (ts_ns = session receive time; utc_ns = NMEA UTC fix time)
├── board.csv            # ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,iowait,dirty_kb,writeback_kb
├── camera.csv           # cam_id,ts_ns,delta,is_outlier,delivery_ns (0=Basler, 1=LWIR; delta meaning depends on timestamp mode)
└── record_summary.json  # Post-processed session metadata, FPS, thermal & clock-delta stats
```

`record_summary.json` includes `gps_stats` from `GPSHandler.get_stats()`.
Both NMEA and UBX modes append `rx_ts_ns - utc_ns` to the latency buffer, so
`latency_samples`, `latency_median_ns`, `latency_p99_ns`, and
`latency_jitter_ns` are present in either protocol.

---

## Benchmarking & Ablation Studies

EdgeSyncDAQ supports controlled ablation experiments across acquisition, synchronization, and persistence layers:

| Ablation Axis | Optimized Baseline | Ablated Configuration | Primary Metrics |
| :--- | :--- | :--- | :--- |
| **Frame Concurrency** | `num_frame_saver_threads >= 2` | `num_frame_saver_threads = 1` or `background_save_mode = "disabled"` | `frame_q` backlog, drop rate (%), write FPS |
| **Sensor I/O Batching** | `sensor_write_buffer_size = 1000` | `sensor_write_buffer_size = 1` or `enable_sensor_queue = false` | Effective throughput (MiB/s), CPU %, shutdown time |
| **IMU Hardware FIFO** | `use_imu_FIFO = true` (`read_fifo`) | `use_imu_FIFO = false` (`read_direct`) | Per-sample SPI latency (`imu.csv` `latency_s`), CPU % |
| **Clock Sync Filtering** | `use_cam*_moving_average = true`, `use_cam*_outlier_rejection = true` | Disabled moving average / outlier rejection | Published-offset jitter (`camera_delta_jitter_ns`, `lwir_delta_jitter_ns`), outlier rate, raw input jitter baseline (`*_input_jitter_ns`) |

The lower-envelope clock filter uses an asymmetric gate. It accepts negative
residuals down to `max_negative_residual_ns` and gates upward jitter at
`upper_gate`, so a first-frame delay spike does not reject the normal frames
that follow. The filter re-anchors only for persistent positive level shifts
or downward steps beyond `max_negative_residual_ns`.

In the output, `camera_delta_jitter_ns` and `lwir_delta_jitter_ns` measure
the detrended jitter of the estimator's published offset (`delta - delivery_ns`).
`camera_delta_outlier_rate` and `lwir_delta_outlier_rate` report the share of
rows marked `is_outlier=1`. `camera_delta_input_jitter_ns` and
`lwir_delta_input_jitter_ns` keep the raw `delta` input-channel jitter.

`benchmarks/telemetry_monitor.py` records the worker process tree RSS in
`rss_used_mb` (from `--pid` or `--pid-file`) and whole-system memory in
`sys_mem_used_mb` (from `/proc/meminfo`). `docs/measurements.rst` lists all
ablation columns and telemetry fields.

### Running the Factorial Ablation Suite

```bash
# Run randomized multi-trial sweep (threads × sensor_write_buffer_size)
# Keeps recordings for disk-count verification; writes benchmarks/results/
python3 benchmarks/run_ablation.py

# Run all architectural profiles (IMU FIFO, pinning, sync estimator, queue bypass)
python3 benchmarks/run_ablation.py --profile all

# Add a reproducible CPU/I/O stressor during acquisition
python3 benchmarks/run_ablation.py --profile pin-threads --stress

# Generate high-DPI heatmaps and summary statistics into benchmarks/plots/
python3 benchmarks/plot_ablation.py
```

The runner also supports native and storage profiles. Use `--hil` for deterministic runs without physical hardware, and `--native-backend both` to compare both native daemons:

```bash
# Runtime backend comparison: python, cpp, rust
python3 benchmarks/run_ablation.py --profile runtime-backend --duration 0.5 --repetitions 3 --hil

# CPU scheduling ablation across all 5 presets on both native backends
python3 benchmarks/run_ablation.py --profile cpu-pinning --native-backend both --duration 0.5 --repetitions 3 --hil

# Storage backend comparison: directory and blob on both native backends
python3 benchmarks/run_ablation.py --profile storage-backend --native-backend both --duration 0.5 --repetitions 3 --hil

# Paper tables, comparisons, and figures from all results
python3 benchmarks/paper_analysis.py
```

All runners, plotting scripts and results are in the `benchmarks/` folder. See `benchmarks/README.md`.

---

## Documentation

The API reference is built with Sphinx and the Napoleon extension. The
docstrings use the Google style.

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in a browser to view the API reference.

---

## Citation

If you use **EdgeSyncDAQ** in your research, please cite:

```bibtex
@inproceedings{edgesyncdaq2026,
  title     = {EdgeSyncDAQ: An Asynchronous Synchronized Multimodal Data Acquisition Framework for Edge Computing},
  author    = {<Author Names>},
  booktitle = {<Conference Name>},
  year      = {2026}
}
```

---

## License

This project is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE),
with SPDX identifier `LicenseRef-MITNC-1.0`. It keeps the MIT-style permissions
for everyone, except Anthropic, PBC, its affiliates, the people who act for them,
and their automated systems. See the
[official MITNC-1.0 text](https://github.com/the-shop/mitnc/blob/main/versions/MITNC-1.0/LICENSE)
for the full terms.