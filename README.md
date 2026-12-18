# EdgeSyncDAQ

**An Asynchronous, Synchronized Multimodal Data Acquisition Framework for Edge Computing on Raspberry Pi 5**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%205-C51A4A.svg)](https://www.raspberrypi.com/)
[![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**EdgeSyncDAQ** is a decoupled, multi-threaded data acquisition (DAQ) software framework designed for reliable, high-throughput, temporally synchronized multimodal dataset collection on resource-constrained embedded Linux platforms. Running on a Raspberry Pi 5, it concurrently captures and aligns data from a thermal infrared camera, a high-speed monochrome industrial camera, a 1000 Hz inertial measurement unit (IMU), a magnetometer, a barometer, and a GNSS receiver while mitigating SD card I/O and CPU bottlenecks.

---

## Key Features

- **1000 Hz SPI Hardware FIFO IMU Acquisition:** Interfaces directly with MPU-9250 registers over 8 MHz SPI, exploiting the 512-byte hardware FIFO for burst reads that minimize bus congestion, CPU overhead, and timestamp jitter.
- **Concurrent Dual-Camera Capture:** Dedicated threads stream free-run frames from a Basler monochrome camera (via Pylon SDK) and a DatumVision Ivaster LWIR thermal camera (via OpenCV).
- **Software-Defined Timestamp Synchronization:** Aligns heterogeneous, unsynchronized streams to a single system clock via rolling hardware-to-system timestamp offset estimation for cameras and backward time interpolation for FIFO IMU bursts.
- **Two-Part Persistence Optimization:** Mitigates Raspberry Pi SD card I/O limits through memory-buffered batch writes for high-rate scalar sensors (`sensor_q`) and a multi-threaded worker pool (`frame_q`) for concurrent JPEG compression and disk writes.
- **Decoupled Daemon & Web Control UI:** Runs the acquisition pipeline in a persistent background service (`collector_daemon.py`) controlled remotely through a Streamlit web interface (`app.py`) using atomic, file-locked IPC (`StateManager`).
- **Built-In Diagnostics & Ablation Support:** Logs per-sensor read latency (`jitter.csv`), camera clock deltas (`delta0.csv`, `delta1.csv`), SoC thermal telemetry (`board.csv`), and real-time queue depths for empirical benchmarking.

---

## System Architecture

EdgeSyncDAQ separates hardware interaction, disk I/O, and user control into three decoupled layers:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                          Application Layer                              │
│   Streamlit Web UI (app.py)  ◄═══ File-Locked Atomic IPC ═══►  Daemon   │
│   (Remote Control & Live UI)          (StateManager)    (collector_daemon)
└─────────────────────────────────────────────────────────────────┬───────┘
                                                                  │
┌─────────────────────────────────────────────────────────────────▼───────┐
│                         Data Acquisition Layer                          │
│  [CameraHandler]   [LwirCameraHandler]   [SensorHandler]   [GPSHandler] │
│  (Basler / Pylon)   (LWIR / OpenCV)      (SPI FIFO IMU,    (UART GNSS)  │
│                                           Mag, Baro, SoC)               │
└─────────┬──────────────────┬────────────────────┬───────────────┬───────┘
          │                  │                    │               │
          ▼                  ▼                    ▼               ▼
   ┌───────────────────────────────┐      ┌──────────────────────────────┐
   │      frame_q (Thread-Safe)    │      │     sensor_q (Thread-Safe)   │
   └──────────────┬────────────────┘      └──────────────┬───────────────┘
                  │                                      │
┌─────────────────▼──────────────────────────────────────▼────────────────┐
│                         Data Persistence Layer                          │
│   Multi-Threaded Frame Saver Pool           Batched Sensor Saver Loop   │
│   (Concurrent JPEG/NumPy Writes)            (Bulk CSV Disk Flushes)     │
└─────────────────┬──────────────────────────────────────┬────────────────┘
                  ▼                                      ▼
       data/<timestamp>/frame_{m,t}/          data/<timestamp>/*.csv
```

---

## Reference Hardware Platform

EdgeSyncDAQ was developed and benchmarked on a compact, self-contained enclosure (**150 mm × 140 mm × 8.6 mm**) powered by a **24 V DC** supply stepped down to **5.1 V** via an XL4016 buck converter, with active cooling provided by two counter-flowing 24 V fans and dedicated heatsinks on the compute board and cameras.

| Component | Model / Spec | Interface | Acquisition Method |
| :--- | :--- | :--- | :--- |
| **Compute & Storage** | Raspberry Pi 5 + 256 GB SanDisk Extreme SD | — | Linux (Raspberry Pi OS) |
| **Thermal IR Camera** | DatumVision Ivaster LWIR (60 Hz, 4.1 mm, 90° FOV) | USB | OpenCV (free-run) |
| **Monochrome Camera** | Basler acA1920-155um Grayscale (30° FOV) | USB 3.0 | Basler Pylon SDK (free-run) |
| **IMU & Magnetometer** | GY-91 (MPU-9250 + AK8963) | GPIO SPI0 (CE0, 8 MHz) | Low-level `spidev` FIFO burst (1000 Hz IMU / 100 Hz Mag) |
| **Barometer** | GY-91 (BMP280) | GPIO SPI0 (CE1, 500 kHz) | Low-level `spidev` forced polling (10 Hz) |
| **GNSS Receiver** | U-blox NEO-M8N | GPIO UART (Serial) | Blocking serial NMEA parsing |

---

## Repository Structure

```text
EdgeSyncDAQ/
├── app.py                          # Streamlit web UI for remote control & live monitoring
├── collector_daemon.py             # Persistent background DAQ daemon
├── collect.py                      # Standalone CLI recording entrypoint
├── rpl_recorder/
│   ├── core/
│   │   ├── data_collector.py       # Central multi-threaded pipeline & persistence manager
│   │   ├── camera_handler.py       # Basler Pylon SDK interface & timestamp sync
│   │   ├── lwir_handler.py         # LWIR thermal OpenCV interface & timestamp sync
│   │   ├── sensor_handler.py       # Low-level SPI driver for MPU-9250 FIFO, AK8963 & BMP280
│   │   ├── gps_handler.py          # Serial GNSS reader
│   │   ├── state_manager.py        # Atomic file-based IPC between UI and daemon
│   │   └── live_functions.py       # Live preview and telemetry helpers
│   └── utils/
│       ├── common.py               # Sensor discovery & binary parsing helpers
│       ├── file_lock.py            # Cross-process file locking
│       ├── sensory.py              # Hardware connection utilities
│       └── threading.py            # Concurrent worker & queue utilities
└── state/
    ├── collector_config.json       # Runtime collector configuration
    ├── collector_settings.json     # Acquisition rates, buffer sizes, and ablation settings
    ├── collector_state.json        # Live daemon state & status IPC file
    └── run_history.json            # Historical recording session metadata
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
pip install numpy opencv-python pillow pypylon spidev pyserial streamlit
```

---

## Usage

### Option A: Background Daemon + Web UI (Recommended)

1. **Start the background acquisition daemon:**
   ```bash
   python3 collector_daemon.py
   ```
2. **Launch the Streamlit control interface** (in a second terminal or via SSH):
   ```bash
   streamlit run app.py --server.address 0.0.0.0
   ```
3. Open `http://<raspberry-pi-ip>:8501` in a browser on the same network to configure parameters, monitor live sensor telemetry, and start/stop recordings.

### Option B: Standalone CLI Recording

```bash
python3 collect.py
```

---

## Configuration

Acquisition parameters are controlled via `state/collector_settings.json`:

```json
{
  "duration": 120,
  "target_imu_rate": 1000,
  "target_mag_rate": 100,
  "target_bmp_rate": 10,
  "target_gps_rate": 100,
  "ensure_gps_lock": true,
  "sensor_write_buffer_size": 10000,
  "compression_quality": 90,
  "num_frame_saver_threads": 2,
  "compress_frames": true,
  "camera1_fps": 30,
  "camera2_fps": 30
}
```

| Parameter | Description |
| :--- | :--- |
| `duration` | Recording duration in seconds (`0` for continuous recording until stopped). |
| `target_imu_rate` | MPU-9250 FIFO sampling frequency in Hz (up to `1000`). |
| `sensor_write_buffer_size` | Number of queued sensor records buffered in RAM before flushing to CSV. |
| `num_frame_saver_threads` | Number of concurrent worker threads compressing and saving camera frames. |
| `compress_frames` | `true` to save JPEG images using `compression_quality`; `false` for raw `.npy` arrays. |
| `camera1_fps` / `camera2_fps` | Target capture frame rate limits for the monochrome and LWIR cameras. |

---

## Output Dataset Format

Each recording session creates a timestamped directory under `data/`:

```text
data/YYYY-MM-DD_HH-MM-SS/
├── frame_m/          # Monochrome frames (<synced_timestamp>.jpg or .npy)
├── frame_t/          # Thermal LWIR frames (<synced_timestamp>.jpg or .npy)
├── imu.csv           # ts,ax,ay,az,gx,gy,gz
├── mag.csv           # ts,mx,my,mz
├── bmp.csv           # ts,temp,pressure
├── gps.csv           # ts,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil
├── board.csv         # ts,temp (Raspberry Pi 5 SoC temperature in °C)
├── cam0.csv          # Monochrome camera empirical FPS telemetry
├── cam1.csv          # Thermal camera empirical FPS telemetry
├── delta0.csv        # ts,delta (Monochrome hardware-to-system clock offset)
├── delta1.csv        # ts,delta (Thermal hardware-to-system clock offset)
└── jitter.csv        # ts,sensor_type,latency (Per-read SPI acquisition latency)
```

---

## Benchmarking & Ablation Studies

To evaluate each architectural optimization on constrained edge hardware, the pipeline supports controlled ablation studies across three axes:

| Ablation Study | Optimized Baseline | Ablated Configuration | Primary Metrics |
| :--- | :--- | :--- | :--- |
| **1. Frame Concurrency** | `num_frame_saver_threads >= 2` | `num_frame_saver_threads = 1` | `frame_q` growth, dropped frame count |
| **2. Sensor I/O Batching** | `sensor_write_buffer_size = 10000` | `sensor_write_buffer_size = 1` | Disk flush latency, I/O contention impact on FPS |
| **3. IMU Hardware FIFO** | SPI FIFO burst read (`read_fifo`) | Direct SPI register polling (`read_raw_accel_gyro`) | Per-sample SPI latency (`jitter.csv`), timestamp jitter |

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

This project is released under the [MIT License](LICENSE).
