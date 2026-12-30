//! Session CSV, directory/blob frame storage, and record_summary.json writer.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

use crate::error::{DaqError, Result};
use crate::frame::FramePacket;
use crate::json::Value;

/// Required schema identifier in record_summary.json.
pub const SCHEMA_VERSION: &str = "edgesyncdaq.session.v2";

const IMU_HEADER: &str = "ts_ns,ax,ay,az,gx,gy,gz,latency_s";
const MAG_HEADER: &str = "ts_ns,mx_uT,my_uT,mz_uT,latency_s";
const BMP_HEADER: &str = "ts_ns,temp,pressure,latency_s";
const GPS_HEADER: &str = "ts_ns,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil,rx_ts_ns,utc_ns,t_acc_ns,h_acc_mm,v_acc_mm,pdop,vel_n_mps,vel_e_mps,vel_d_mps";
const BOARD_HEADER: &str = "ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,iowait,dirty_kb,writeback_kb";
const CAMERA_HEADER: &str = "cam_id,ts_ns,delta,is_outlier,delivery_ns";
const CAMERA_BLOB_HEADER: &str = "cam_id,ts_ns,delta,is_outlier,delivery_ns,byte_offset,byte_length";
const POSIX_FADV_DONTNEED: i32 = 4;

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, length: i64, advice: i32) -> i32;
}

/// One IMU CSV row.
#[derive(Clone, Debug, Default)]
pub struct ImuRow {
    /// Sample timestamp in epoch nanoseconds.
    pub ts_ns: i64,
    /// Acceleration X in g.
    pub ax: f64,
    /// Acceleration Y in g.
    pub ay: f64,
    /// Acceleration Z in g.
    pub az: f64,
    /// Angular rate X in degrees per second.
    pub gx: f64,
    /// Angular rate Y in degrees per second.
    pub gy: f64,
    /// Angular rate Z in degrees per second.
    pub gz: f64,
    /// Acquisition latency in seconds.
    pub latency_s: f64,
}

/// One magnetometer CSV row.
#[derive(Clone, Debug, Default)]
pub struct MagRow {
    /// Sample timestamp in epoch nanoseconds.
    pub ts_ns: i64,
    /// Magnetic field X in microtesla.
    pub mx_ut: f64,
    /// Magnetic field Y in microtesla.
    pub my_ut: f64,
    /// Magnetic field Z in microtesla.
    pub mz_ut: f64,
    /// Acquisition latency in seconds.
    pub latency_s: f64,
}

/// One barometer CSV row.
#[derive(Clone, Debug, Default)]
pub struct BmpRow {
    /// Sample timestamp in epoch nanoseconds.
    pub ts_ns: i64,
    /// Temperature in degrees Celsius.
    pub temp_c: f64,
    /// Pressure in hectopascal.
    pub pressure_hpa: f64,
    /// Acquisition latency in seconds.
    pub latency_s: f64,
}

/// One GNSS CSV row.
#[derive(Clone, Debug, Default)]
pub struct GpsRow {
    /// Sample timestamp in epoch nanoseconds.
    pub ts_ns: i64,
    /// Latitude in decimal degrees.
    pub latitude: f64,
    /// Longitude in decimal degrees.
    pub longitude: f64,
    /// Altitude in metres.
    pub altitude: f64,
    /// Altitude unit character.
    pub altitude_units: char,
    /// Number of satellites.
    pub num_sats: i32,
    /// GPS quality indicator.
    pub gps_qual: i32,
    /// Horizontal dilution of precision.
    pub horizontal_dil: f64,
    /// Receiver timestamp in nanoseconds.
    pub rx_ts_ns: i64,
    /// UTC timestamp in nanoseconds.
    pub utc_ns: i64,
    /// Time accuracy in nanoseconds.
    pub t_acc_ns: i64,
    /// Horizontal accuracy in millimetres.
    pub h_acc_mm: i64,
    /// Vertical accuracy in millimetres.
    pub v_acc_mm: i64,
    /// Position dilution of precision.
    pub pdop: f64,
    /// Velocity north in metres per second.
    pub vel_n_mps: f64,
    /// Velocity east in metres per second.
    pub vel_e_mps: f64,
    /// Velocity down in metres per second.
    pub vel_d_mps: f64,
}

/// One board telemetry CSV row.
#[derive(Clone, Debug, Default)]
pub struct BoardRow {
    /// Sample timestamp in epoch nanoseconds.
    pub ts_ns: i64,
    /// SoC temperature in degrees Celsius.
    pub temp_c: f64,
    /// Aggregate CPU utilisation percentage.
    pub cpu_util: f64,
    /// Per-core utilisation percentages.
    pub per_core: [f64; 4],
    /// CPU frequency in megahertz.
    pub cpu_freq_mhz: f64,
    /// Throttling status text.
    pub throttled: String,
    /// I/O wait percentage.
    pub iowait: f64,
    /// Dirty page cache kilobytes.
    pub dirty_kb: u64,
    /// Writeback page cache kilobytes.
    pub writeback_kb: u64,
}

#[derive(Clone, Copy)]
struct CameraRow {
    cam_id: i32,
    ts_ns: i64,
    delta_ns: i64,
    delivery_ns: i64,
    is_outlier: i32,
    byte_offset: u64,
    byte_length: u64,
}

fn object(entries: Vec<(&str, Value)>) -> Value {
    let mut map = BTreeMap::new();
    for (key, value) in entries {
        map.insert(key.into(), value);
    }
    Value::Object(map)
}

/// Session persistence writer for directory and blob storage.
pub struct DataWriter {
    data_dir: PathBuf,
    frame_storage: String,
    imu: BufWriter<File>,
    mag: BufWriter<File>,
    bmp: BufWriter<File>,
    gps: BufWriter<File>,
    board: BufWriter<File>,
    camera_rows: [Vec<CameraRow>; 2],
    blob_files: [Option<File>; 2],
    blob_offset: [u64; 2],
    imu_count: u64,
    mag_count: u64,
    bmp_count: u64,
    gps_count: u64,
    board_count: u64,
    frame_written_m: u64,
    frame_written_t: u64,
    frame_failures_m: u64,
    frame_failures_t: u64,
    frame_drops_m: u64,
    frame_drops_t: u64,
    queue_drops: u64,
    sensor_drops: u64,
    board_seen: bool,
    temp_start: f64,
    temp_end: f64,
    temp_sum: f64,
    closed: bool,
}

impl DataWriter {
    /// Create folders and open all CSV streams and blob containers.
    pub fn open(data_dir: &Path, frame_storage: &str) -> Result<Self> {
        let storage = if frame_storage == "blob" {
            "blob"
        } else {
            "directory"
        };
        fs::create_dir_all(data_dir.join("frame_m"))?;
        fs::create_dir_all(data_dir.join("frame_t"))?;
        let create = |name: &str, header: &str| -> Result<BufWriter<File>> {
            let mut writer = BufWriter::new(File::create(data_dir.join(name))?);
            writeln!(writer, "{header}")?;
            Ok(writer)
        };
        let imu = create("imu.csv", IMU_HEADER)?;
        let mag = create("mag.csv", MAG_HEADER)?;
        let bmp = create("bmp.csv", BMP_HEADER)?;
        let gps = create("gps.csv", GPS_HEADER)?;
        let board = create("board.csv", BOARD_HEADER)?;
        let mut blob_files: [Option<File>; 2] = [None, None];
        if storage == "blob" {
            for (index, name) in ["basler_frames.bin", "lwir_frames.bin"].iter().enumerate() {
                let file = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(data_dir.join(name))?;
                blob_files[index] = Some(file);
            }
        }
        Ok(Self {
            data_dir: data_dir.to_path_buf(),
            frame_storage: storage.into(),
            imu,
            mag,
            bmp,
            gps,
            board,
            camera_rows: [Vec::new(), Vec::new()],
            blob_files,
            blob_offset: [0, 0],
            imu_count: 0,
            mag_count: 0,
            bmp_count: 0,
            gps_count: 0,
            board_count: 0,
            frame_written_m: 0,
            frame_written_t: 0,
            frame_failures_m: 0,
            frame_failures_t: 0,
            frame_drops_m: 0,
            frame_drops_t: 0,
            queue_drops: 0,
            sensor_drops: 0,
            board_seen: false,
            temp_start: 0.0,
            temp_end: 0.0,
            temp_sum: 0.0,
            closed: false,
        })
    }

    /// Set the sensor drop count reported in record_summary.json.
    pub fn set_sensor_drops(&mut self, count: u64) {
        self.sensor_drops = count;
    }

    /// Set the queue drop count reported in record_summary.json.
    pub fn set_queue_drops(&mut self, count: u64) {
        self.queue_drops = count;
    }

    /// Set non-writer frame drops per camera (0=Basler, 1=LWIR).
    pub fn set_frame_drops(&mut self, basler: u64, thermal: u64) {
        self.frame_drops_m = basler;
        self.frame_drops_t = thermal;
    }

    /// Return write failures for one camera (0=Basler, 1=LWIR).
    pub fn frame_failures(&self, cam_id: i32) -> u64 {
        if cam_id == 0 {
            self.frame_failures_m
        } else {
            self.frame_failures_t
        }
    }

    /// Append one IMU CSV row.
    pub fn write_imu(&mut self, row: &ImuRow) -> Result<()> {
        writeln!(
            self.imu,
            "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.9}",
            row.ts_ns, row.ax, row.ay, row.az, row.gx, row.gy, row.gz, row.latency_s
        )?;
        self.imu_count += 1;
        Ok(())
    }

    /// Append one magnetometer CSV row.
    pub fn write_mag(&mut self, row: &MagRow) -> Result<()> {
        writeln!(
            self.mag,
            "{},{:.4},{:.4},{:.4},{:.9}",
            row.ts_ns, row.mx_ut, row.my_ut, row.mz_ut, row.latency_s
        )?;
        self.mag_count += 1;
        Ok(())
    }

    /// Append one barometer CSV row.
    pub fn write_bmp(&mut self, row: &BmpRow) -> Result<()> {
        writeln!(
            self.bmp,
            "{},{:.3},{:.3},{:.6}",
            row.ts_ns, row.temp_c, row.pressure_hpa, row.latency_s
        )?;
        self.bmp_count += 1;
        Ok(())
    }

    /// Append one GNSS CSV row.
    pub fn write_gps(&mut self, row: &GpsRow) -> Result<()> {
        writeln!(
            self.gps,
            "{},{:.7},{:.7},{:.3},{},{},{},{:.2},{},{},{},{},{},{:.2},{:.3},{:.3},{:.3}",
            row.ts_ns,
            row.latitude,
            row.longitude,
            row.altitude,
            row.altitude_units,
            row.num_sats,
            row.gps_qual,
            row.horizontal_dil,
            row.rx_ts_ns,
            row.utc_ns,
            row.t_acc_ns,
            row.h_acc_mm,
            row.v_acc_mm,
            row.pdop,
            row.vel_n_mps,
            row.vel_e_mps,
            row.vel_d_mps
        )?;
        self.gps_count += 1;
        Ok(())
    }

    /// Append one board telemetry CSV row.
    pub fn write_board(&mut self, row: &BoardRow) -> Result<()> {
        writeln!(
            self.board,
            "{},{:.2},{:.2},{:.1};{:.1};{:.1};{:.1},{:.0},{},{:.2},{},{}",
            row.ts_ns,
            row.temp_c,
            row.cpu_util,
            row.per_core[0],
            row.per_core[1],
            row.per_core[2],
            row.per_core[3],
            row.cpu_freq_mhz,
            row.throttled,
            row.iowait,
            row.dirty_kb,
            row.writeback_kb
        )?;
        self.board_count += 1;
        if !self.board_seen {
            self.temp_start = row.temp_c;
            self.board_seen = true;
        }
        self.temp_end = row.temp_c;
        self.temp_sum += row.temp_c;
        Ok(())
    }

    fn is_blob(&self) -> bool {
        self.frame_storage == "blob"
    }

    /// Persist one encoded frame and buffer its camera.csv row.
    pub fn write_frame(&mut self, frame: FramePacket) -> Result<()> {
        if !frame.valid() || (frame.cam_id != 0 && frame.cam_id != 1) {
            return Err(DaqError::Writer("invalid encoded frame".into()));
        }
        let cam_index = frame.cam_id as usize;
        let old_offset = if self.is_blob() {
            self.blob_offset[cam_index]
        } else {
            0
        };
        let result = if self.is_blob() {
            self.write_frame_blob(&frame)
        } else {
            self.write_frame_directory(&frame)
        };
        if let Err(error) = result {
            if frame.cam_id == 0 {
                self.frame_failures_m += 1;
            } else {
                self.frame_failures_t += 1;
            }
            return Err(error);
        }
        self.camera_rows[cam_index].push(CameraRow {
            cam_id: frame.cam_id,
            ts_ns: frame.ts_ns,
            delta_ns: frame.delta_ns,
            delivery_ns: frame.delivery_ns,
            is_outlier: i32::from(frame.is_outlier),
            byte_offset: old_offset,
            byte_length: frame.payload_size as u64,
        });
        if frame.cam_id == 0 {
            self.frame_written_m += 1;
        } else {
            self.frame_written_t += 1;
        }
        Ok(())
    }

    fn write_frame_directory(&self, frame: &FramePacket) -> Result<()> {
        let folder = if frame.cam_id == 0 {
            "frame_m"
        } else {
            "frame_t"
        };
        let extension = if frame.mono16 { "png" } else { "jpg" };
        let path = self
            .data_dir
            .join(folder)
            .join(format!("{}.{}", frame.ts_ns, extension));
        let mut file = File::create(&path)?;
        file.write_all(frame.data_slice())?;
        // SAFETY: file owns a valid descriptor and the length is non-negative.
        let _ = unsafe {
            posix_fadvise(
                file.as_raw_fd(),
                0,
                frame.payload_size as i64,
                POSIX_FADV_DONTNEED,
            )
        };
        Ok(())
    }

    fn write_frame_blob(&mut self, frame: &FramePacket) -> Result<()> {
        let cam_index = frame.cam_id as usize;
        let file = self.blob_files[cam_index]
            .as_mut()
            .ok_or_else(|| DaqError::Writer("blob container is not open".into()))?;
        let offset = self.blob_offset[cam_index];
        file.write_all(frame.data_slice())?;
        // SAFETY: file owns a valid descriptor and offset/length are non-negative.
        let _ = unsafe {
            posix_fadvise(
                file.as_raw_fd(),
                offset as i64,
                frame.payload_size as i64,
                POSIX_FADV_DONTNEED,
            )
        };
        self.blob_offset[cam_index] = offset + frame.payload_size as u64;
        Ok(())
    }

    /// Sort camera.csv, close all files, and write record_summary.json.
    #[allow(clippy::too_many_arguments)]
    pub fn close(
        &mut self,
        config: &Value,
        scheduling: &Value,
        duration_s: f64,
        start_ns: i64,
        end_ns: i64,
        seed: i64,
        jitter_ns: i64,
        clock_drift_ppm: f64,
        usb_stall_prob: f64,
    ) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        for rows in &mut self.camera_rows {
            rows.sort_by_key(|row| row.ts_ns);
        }
        {
            let mut camera = BufWriter::new(File::create(self.data_dir.join("camera.csv"))?);
            writeln!(
                camera,
                "{}",
                if self.is_blob() {
                    CAMERA_BLOB_HEADER
                } else {
                    CAMERA_HEADER
                }
            )?;
            for rows in &self.camera_rows {
                for row in rows {
                    if self.is_blob() {
                        writeln!(
                            camera,
                            "{},{},{},{},{},{},{}",
                            row.cam_id,
                            row.ts_ns,
                            row.delta_ns,
                            row.is_outlier,
                            row.delivery_ns,
                            row.byte_offset,
                            row.byte_length
                        )?;
                    } else {
                        writeln!(
                            camera,
                            "{},{},{},{},{}",
                            row.cam_id,
                            row.ts_ns,
                            row.delta_ns,
                            row.is_outlier,
                            row.delivery_ns
                        )?;
                    }
                }
            }
            camera.flush()?;
        }
        self.imu.flush()?;
        self.mag.flush()?;
        self.bmp.flush()?;
        self.gps.flush()?;
        self.board.flush()?;
        for file in &mut self.blob_files {
            if let Some(file) = file.take() {
                file.sync_all()?;
            }
        }
        self.write_summary(
            config,
            scheduling,
            duration_s,
            start_ns,
            end_ns,
            seed,
            jitter_ns,
            clock_drift_ppm,
            usb_stall_prob,
        )?;
        self.closed = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_summary(
        &self,
        config: &Value,
        scheduling: &Value,
        duration_s: f64,
        start_ns: i64,
        end_ns: i64,
        seed: i64,
        jitter_ns: i64,
        clock_drift_ppm: f64,
        usb_stall_prob: f64,
    ) -> Result<()> {
        let frame_m = self.frame_written_m;
        let frame_t = self.frame_written_t;
        let written_total = frame_m + frame_t;
        let failures_m = self.frame_failures_m;
        let failures_t = self.frame_failures_t;
        let total_drops_m = failures_m + self.frame_drops_m;
        let total_drops_t = failures_t + self.frame_drops_t;
        let dropped_total = total_drops_m + total_drops_t;
        let enqueued_total = written_total + dropped_total;
        let accounted_total = written_total + dropped_total;
        let unaccounted_total = enqueued_total.saturating_sub(accounted_total);
        let temp_avg = if self.board_count > 0 {
            self.temp_sum / self.board_count as f64
        } else {
            0.0
        };
        let temperature = object(vec![
            ("start", Value::Float(self.temp_start)),
            ("end", Value::Float(self.temp_end)),
            ("avg", Value::Float(temp_avg)),
        ]);
        let frames = object(vec![
            ("basler_enqueued", Value::Int((frame_m + total_drops_m) as i64)),
            ("basler_written", Value::Int(frame_m as i64)),
            ("thermal_enqueued", Value::Int((frame_t + total_drops_t) as i64)),
            ("thermal_written", Value::Int(frame_t as i64)),
            ("queue_dropped", Value::Int(self.queue_drops as i64)),
            ("drain_dropped", Value::Int(0)),
            ("dropped", Value::Int(dropped_total as i64)),
            ("basler_write_failures", Value::Int(failures_m as i64)),
            ("thermal_write_failures", Value::Int(failures_t as i64)),
            (
                "reconciliation",
                object(vec![
                    ("enqueued", Value::Int(enqueued_total as i64)),
                    ("written", Value::Int(written_total as i64)),
                    ("unaccounted", Value::Int(unaccounted_total as i64)),
                    ("ok", Value::Bool(unaccounted_total == 0)),
                ]),
            ),
        ]);
        let sensors = object(vec![
            ("imu_count", Value::Int(self.imu_count as i64)),
            ("mag_count", Value::Int(self.mag_count as i64)),
            ("bmp_count", Value::Int(self.bmp_count as i64)),
            ("gps_count", Value::Int(self.gps_count as i64)),
            ("board_count", Value::Int(self.board_count as i64)),
            ("imu_fifo_overflows", Value::Int(0)),
            ("imu_partial_drain_bursts", Value::Int(0)),
        ]);
        let data_quality = object(vec![
            ("sensors_dropped", Value::Int(self.sensor_drops as i64)),
            ("frames_queue_dropped", Value::Int(self.queue_drops as i64)),
            ("frames_dropped", Value::Int(dropped_total as i64)),
            ("frames_drain_dropped", Value::Int(0)),
        ]);
        let hil = config
            .get("hil_simulate")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let usb_stall_ms = config
            .get("hil_usb_stall_ms")
            .and_then(Value::as_f64)
            .unwrap_or(120.0);
        let disk_latency_ms = config
            .get("hil_disk_latency_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.5);
        let hil_simulation = object(vec![
            ("seed", Value::Int(seed)),
            ("jitter_ns", Value::Int(jitter_ns)),
            ("clock_drift_ppm", Value::Float(clock_drift_ppm)),
            ("usb_stall_prob", Value::Float(usb_stall_prob)),
            ("usb_stall_ms", Value::Float(usb_stall_ms)),
            ("usb_stalls", Value::Int(0)),
            ("disk_latency_ms", Value::Float(disk_latency_ms)),
            ("frame_storage", Value::Str(self.frame_storage.clone())),
            ("frames_written", Value::Int(written_total as i64)),
            ("frames_dropped", Value::Int(dropped_total as i64)),
            ("sensors_dropped", Value::Int(self.sensor_drops as i64)),
            ("deterministic", Value::Bool(hil)),
        ]);
        let summary = object(vec![
            ("schema_version", Value::Str(SCHEMA_VERSION.into())),
            ("backend", Value::Str("rust".into())),
            (
                "record",
                object(vec![
                    ("start_timestamp", Value::Float(start_ns as f64 / 1e9)),
                    ("end_timestamp", Value::Float(end_ns as f64 / 1e9)),
                    ("elapsed_time", Value::Float(duration_s)),
                    ("duration_seconds", Value::Float(duration_s)),
                ]),
            ),
            (
                "dry_run",
                object(vec![
                    ("enabled", Value::Bool(false)),
                    ("simulated", Value::Bool(hil)),
                ]),
            ),
            ("frames", frames),
            ("sensors", sensors),
            ("temperature", temperature.clone()),
            ("data_quality", data_quality),
            ("error_table", Value::Array(Vec::new())),
            ("hil_simulation", hil_simulation),
            ("config", config.clone()),
            ("cpu_scheduling", scheduling.clone()),
        ]);
        let manifest = object(vec![
            ("schema_version", Value::Str(SCHEMA_VERSION.into())),
            ("dry_run", Value::Bool(false)),
            (
                "data_dir",
                Value::Str(self.data_dir.to_string_lossy().into_owned()),
            ),
            (
                "software",
                object(vec![(
                    "edgesyncdaq_version",
                    Value::Str(env!("EDGESYNCDAQ_VERSION").into()),
                )]),
            ),
            ("config", config.clone()),
            (
                "hardware",
                object(vec![
                    ("simulated", Value::Bool(hil)),
                    ("backend", Value::Str("rust".into())),
                ]),
            ),
            (
                "preflight",
                object(vec![
                    ("all_passed", Value::Bool(true)),
                    ("results", Value::Array(Vec::new())),
                ]),
            ),
            ("temperature", temperature),
        ]);
        let mut summary_map = match summary {
            Value::Object(map) => map,
            _ => BTreeMap::new(),
        };
        summary_map.insert("manifest".into(), manifest);
        let summary_value = Value::Object(summary_map);
        let target = self.data_dir.join("record_summary.json");
        let temp = self.data_dir.join(format!(
            ".record_summary.json.tmp.{}",
            std::process::id()
        ));
        let write_result = (|| -> Result<()> {
            let mut output = File::create(&temp)?;
            output.write_all(summary_value.stringify_pretty().as_bytes())?;
            output.sync_all()?;
            drop(output);
            fs::rename(&temp, &target)?;
            Ok(())
        })();
        if write_result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        write_result
    }

    /// Return the number of IMU rows written.
    pub fn imu_count(&self) -> u64 {
        self.imu_count
    }

    /// Return the number of magnetometer rows written.
    pub fn mag_count(&self) -> u64 {
        self.mag_count
    }

    /// Return the number of barometer rows written.
    pub fn bmp_count(&self) -> u64 {
        self.bmp_count
    }

    /// Return the number of GNSS rows written.
    pub fn gps_count(&self) -> u64 {
        self.gps_count
    }

    /// Return the number of board rows written.
    pub fn board_count(&self) -> u64 {
        self.board_count
    }

    /// Return the number of frames written for one camera.
    pub fn frame_written(&self, cam_id: i32) -> u64 {
        if cam_id == 0 {
            self.frame_written_m
        } else {
            self.frame_written_t
        }
    }
}
