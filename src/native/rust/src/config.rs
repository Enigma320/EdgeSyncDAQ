//! Configuration types, 12-handler CPU scheduling presets, and JSON parsing.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;

use crate::error::{DaqError, Result};
use crate::json::Value;

/// Authoritative 12 CPU scheduling handler names.
pub const HANDLER_NAMES: [&str; 12] = [
    "board",
    "state_ipc",
    "imu",
    "mag",
    "bmp",
    "gps",
    "basler_grab",
    "lwir_grab",
    "basler_encode",
    "lwir_encode",
    "sensor_writer",
    "frame_writer",
];

/// Authoritative five CPU scheduling preset names.
pub const CPU_PRESETS: [&str; 5] = [
    "unpinned",
    "subsystem",
    "hybrid_recommended",
    "pipeline",
    "custom",
];

/// Scheduler policy for one handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulingPolicy {
    /// Normal Linux SCHED_OTHER policy.
    Other,
    /// Real-time SCHED_FIFO policy.
    Fifo,
    /// Real-time SCHED_RR policy.
    Rr,
}

impl SchedulingPolicy {
    /// Return the canonical JSON policy name.
    pub fn as_str(self) -> &'static str {
        match self {
            SchedulingPolicy::Other => "OTHER",
            SchedulingPolicy::Fifo => "FIFO",
            SchedulingPolicy::Rr => "RR",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text.to_ascii_uppercase().as_str() {
            "OTHER" => Some(SchedulingPolicy::Other),
            "FIFO" => Some(SchedulingPolicy::Fifo),
            "RR" => Some(SchedulingPolicy::Rr),
            _ => None,
        }
    }
}

impl fmt::Display for SchedulingPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// CPU affinity and scheduler policy for one handler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandlerAffinity {
    /// Allowed CPU core identifiers in the range 0..=3.
    pub cores: Vec<u32>,
    /// Scheduler policy.
    pub policy: SchedulingPolicy,
    /// Scheduler priority (0 for OTHER, 1..=99 for FIFO/RR).
    pub priority: i32,
}

impl HandlerAffinity {
    /// Validate and construct a handler affinity.
    pub fn new(cores: Vec<u32>, policy: SchedulingPolicy, priority: i32) -> Result<Self> {
        if cores.is_empty() {
            return Err(DaqError::Config("cores must not be empty".into()));
        }
        let mut normalized = Vec::new();
        for core in cores {
            if core > 3 {
                return Err(DaqError::Config(
                    "core identifiers must be in 0..3".into(),
                ));
            }
            if !normalized.contains(&core) {
                normalized.push(core);
            }
        }
        normalized.sort_unstable();
        match policy {
            SchedulingPolicy::Other => {
                if priority != 0 {
                    return Err(DaqError::Config(
                        "SCHED_OTHER priority must be 0".into(),
                    ));
                }
            }
            SchedulingPolicy::Fifo | SchedulingPolicy::Rr => {
                if !(1..=99).contains(&priority) {
                    return Err(DaqError::Config(
                        "SCHED_FIFO/SCHED_RR priority must be in 1..99".into(),
                    ));
                }
            }
        }
        Ok(Self {
            cores: normalized,
            policy,
            priority,
        })
    }

    /// Serialize this affinity to its canonical JSON object.
    pub fn to_json(&self) -> Value {
        let mut map = BTreeMap::new();
        map.insert(
            "cores".into(),
            Value::Array(self.cores.iter().map(|core| Value::Int(i64::from(*core))).collect()),
        );
        map.insert("policy".into(), Value::Str(self.policy.as_str().into()));
        map.insert("priority".into(), Value::Int(i64::from(self.priority)));
        Value::Object(map)
    }
}

/// Complete 12-handler CPU scheduling configuration.
#[derive(Clone, Debug)]
pub struct CpuSchedulingConfig {
    /// Preset name, or ``"custom"``.
    pub preset: String,
    /// Whether to call mlockall after native buffer allocation.
    pub mlock_ram: bool,
    /// Whether MPU-9250 and BMP280 share one SPI0 thread.
    pub spi0_shared_thread: bool,
    /// Handler affinity mapping.
    pub handlers: BTreeMap<String, HandlerAffinity>,
}

impl CpuSchedulingConfig {
    /// Build a validated preset with all 12 handlers.
    pub fn build_preset(name: &str) -> Result<Self> {
        let preset = name.to_ascii_lowercase();
        let mut handlers = BTreeMap::new();
        match preset.as_str() {
            "unpinned" => {
                for handler in HANDLER_NAMES {
                    handlers.insert(
                        handler.into(),
                        HandlerAffinity::new(
                            vec![0, 1, 2, 3],
                            SchedulingPolicy::Other,
                            0,
                        )?,
                    );
                }
            }
            "hybrid_recommended" | "custom" => {
                let entries: [(&str, Vec<u32>, SchedulingPolicy, i32); 12] = [
                    ("board", vec![0], SchedulingPolicy::Other, 0),
                    ("state_ipc", vec![0], SchedulingPolicy::Other, 0),
                    ("imu", vec![1], SchedulingPolicy::Fifo, 80),
                    ("mag", vec![1], SchedulingPolicy::Fifo, 80),
                    ("bmp", vec![1], SchedulingPolicy::Fifo, 80),
                    ("gps", vec![1], SchedulingPolicy::Fifo, 70),
                    ("basler_grab", vec![2], SchedulingPolicy::Fifo, 75),
                    ("lwir_grab", vec![2], SchedulingPolicy::Fifo, 72),
                    ("basler_encode", vec![3], SchedulingPolicy::Rr, 55),
                    ("lwir_encode", vec![3], SchedulingPolicy::Rr, 55),
                    ("sensor_writer", vec![3], SchedulingPolicy::Other, 0),
                    ("frame_writer", vec![3], SchedulingPolicy::Other, 0),
                ];
                for (handler, cores, policy, priority) in entries {
                    handlers.insert(
                        handler.into(),
                        HandlerAffinity::new(cores, policy, priority)?,
                    );
                }
            }
            "subsystem" => {
                let entries: [(&str, Vec<u32>, SchedulingPolicy, i32); 12] = [
                    ("board", vec![0], SchedulingPolicy::Other, 0),
                    ("state_ipc", vec![0], SchedulingPolicy::Other, 0),
                    ("imu", vec![1], SchedulingPolicy::Fifo, 80),
                    ("mag", vec![1], SchedulingPolicy::Fifo, 80),
                    ("bmp", vec![1], SchedulingPolicy::Fifo, 80),
                    ("gps", vec![1], SchedulingPolicy::Fifo, 70),
                    ("basler_grab", vec![2], SchedulingPolicy::Fifo, 75),
                    ("lwir_grab", vec![2], SchedulingPolicy::Fifo, 72),
                    ("basler_encode", vec![2], SchedulingPolicy::Rr, 55),
                    ("lwir_encode", vec![2], SchedulingPolicy::Rr, 55),
                    ("sensor_writer", vec![3], SchedulingPolicy::Other, 0),
                    ("frame_writer", vec![3], SchedulingPolicy::Other, 0),
                ];
                for (handler, cores, policy, priority) in entries {
                    handlers.insert(
                        handler.into(),
                        HandlerAffinity::new(cores, policy, priority)?,
                    );
                }
            }
            "pipeline" => {
                let entries: [(&str, Vec<u32>, SchedulingPolicy, i32); 12] = [
                    ("board", vec![0], SchedulingPolicy::Other, 0),
                    ("state_ipc", vec![0], SchedulingPolicy::Other, 0),
                    ("imu", vec![1], SchedulingPolicy::Fifo, 80),
                    ("mag", vec![1], SchedulingPolicy::Fifo, 80),
                    ("bmp", vec![1], SchedulingPolicy::Fifo, 80),
                    ("gps", vec![1], SchedulingPolicy::Fifo, 70),
                    ("basler_grab", vec![1], SchedulingPolicy::Fifo, 75),
                    ("lwir_grab", vec![1], SchedulingPolicy::Fifo, 72),
                    ("basler_encode", vec![2], SchedulingPolicy::Rr, 55),
                    ("lwir_encode", vec![2], SchedulingPolicy::Rr, 55),
                    ("sensor_writer", vec![3], SchedulingPolicy::Other, 0),
                    ("frame_writer", vec![3], SchedulingPolicy::Other, 0),
                ];
                for (handler, cores, policy, priority) in entries {
                    handlers.insert(
                        handler.into(),
                        HandlerAffinity::new(cores, policy, priority)?,
                    );
                }
            }
            _ => {
                return Err(DaqError::Config(format!(
                    "unknown CPU scheduling preset: {name}; expected one of {}",
                    CPU_PRESETS.join(", ")
                )));
            }
        }
        Ok(Self {
            preset,
            mlock_ram: true,
            spi0_shared_thread: true,
            handlers,
        })
    }

    /// Parse and validate a scheduling JSON object.
    pub fn from_json(value: &Value) -> Result<Self> {
        let map = value
            .as_object()
            .ok_or_else(|| DaqError::Config("cpu_scheduling must be a JSON object".into()))?;
        let preset = match map.get("preset") {
            None => "hybrid_recommended",
            Some(Value::Str(value)) => value.as_str(),
            Some(_) => {
                return Err(DaqError::Config(
                    "cpu_scheduling.preset must be a string".into(),
                ))
            }
        };
        let mut config = Self::build_preset(preset)?;
        if let Some(flag) = map.get("mlock_ram") {
            config.mlock_ram = flag.as_bool().ok_or_else(|| {
                DaqError::Config("cpu_scheduling.mlock_ram must be a boolean".into())
            })?;
        }
        if let Some(flag) = map.get("spi0_shared_thread") {
            config.spi0_shared_thread = flag.as_bool().ok_or_else(|| {
                DaqError::Config(
                    "cpu_scheduling.spi0_shared_thread must be a boolean".into(),
                )
            })?;
        }
        if let Some(handlers_value) = map.get("handlers") {
            let override_map = handlers_value
                .as_object()
                .ok_or_else(|| DaqError::Config("cpu_scheduling.handlers must be an object".into()))?;
            for (name, spec) in override_map {
                if !HANDLER_NAMES.contains(&name.as_str()) {
                    return Err(DaqError::Config(format!(
                        "unknown CPU scheduling handler: {name}"
                    )));
                }
                let spec_map = spec.as_object().ok_or_else(|| {
                    DaqError::Config(format!("handler {name} must be an object"))
                })?;
                let cores_value = spec_map.get("cores").and_then(Value::as_array).ok_or_else(|| {
                    DaqError::Config(format!("handler {name} needs a cores array"))
                })?;
                let mut cores = Vec::new();
                for item in cores_value {
                    let number = match item {
                        Value::Int(value) => *value,
                        _ => {
                            return Err(DaqError::Config(
                                "core identifiers must be integers".into(),
                            ))
                        }
                    };
                    if !(0..=3).contains(&number) {
                        return Err(DaqError::Config(
                            "core identifiers must be in 0..3".into(),
                        ));
                    }
                    cores.push(number as u32);
                }
                let policy_text = match spec_map.get("policy") {
                    None => "OTHER",
                    Some(Value::Str(value)) => value.as_str(),
                    Some(_) => {
                        return Err(DaqError::Config(
                            "handler policy must be a string".into(),
                        ))
                    }
                };
                let policy = SchedulingPolicy::parse(policy_text)
                    .ok_or_else(|| DaqError::Config("policy must be OTHER, FIFO, or RR".into()))?;
                let priority = match spec_map.get("priority") {
                    None => 0,
                    Some(Value::Int(value)) => *value,
                    Some(_) => {
                        return Err(DaqError::Config(
                            "handler priority must be an integer".into(),
                        ))
                    }
                };
                let priority = i32::try_from(priority)
                    .map_err(|_| DaqError::Config("priority out of range".into()))?;
                config.handlers.insert(
                    name.clone(),
                    HandlerAffinity::new(cores, policy, priority)?,
                );
            }
        }
        Ok(config)
    }

    /// Serialize this scheduling configuration to JSON.
    pub fn to_json(&self) -> Value {
        let mut handlers = BTreeMap::new();
        for name in HANDLER_NAMES {
            if let Some(affinity) = self.handlers.get(name) {
                handlers.insert(name.into(), affinity.to_json());
            }
        }
        let mut map = BTreeMap::new();
        map.insert("preset".into(), Value::Str(self.preset.clone()));
        map.insert("mlock_ram".into(), Value::Bool(self.mlock_ram));
        map.insert(
            "spi0_shared_thread".into(),
            Value::Bool(self.spi0_shared_thread),
        );
        map.insert("handlers".into(), Value::Object(handlers));
        Value::Object(map)
    }

    /// Return the affinity for one handler.
    pub fn find(&self, name: &str) -> Option<&HandlerAffinity> {
        self.handlers.get(name)
    }
}

/// Complete parsed configuration for one native daemon session.
#[derive(Clone, Debug)]
pub struct DaemonConfig {
    /// Session duration in seconds.
    pub duration: f64,
    /// Target IMU sample rate in hertz.
    pub imu_rate: u32,
    /// Target magnetometer rate in hertz.
    pub mag_rate: u32,
    /// Target barometer rate in hertz.
    pub bmp_rate: u32,
    /// Target GNSS rate in hertz.
    pub gps_rate: u32,
    /// UART baud rate for the GNSS receiver.
    pub gps_baudrate: u32,
    /// Whether the Basler camera is enabled.
    pub enable_basler_cam: bool,
    /// Whether the thermal camera is enabled.
    pub enable_thermal_cam: bool,
    /// Whether the IMU is enabled.
    pub enable_imu: bool,
    /// Whether the magnetometer is enabled.
    pub enable_mag: bool,
    /// Whether the barometer is enabled.
    pub enable_bmp: bool,
    /// Whether GNSS sampling is enabled.
    pub enable_gps: bool,
    /// Whether board temperature sampling is enabled.
    pub enable_board_temperature: bool,
    /// Whether CPU telemetry sampling is enabled.
    pub enable_cpu_monitor: bool,
    /// Basler free-run FPS limit.
    pub cam1_fps: u32,
    /// LWIR free-run FPS limit.
    pub cam2_fps: u32,
    /// JPEG quality 0..=100.
    pub compression_quality: i32,
    /// Storage mode: directory or blob.
    pub frame_storage: String,
    /// Deterministic HIL seed.
    pub seed: i64,
    /// Deterministic HIL jitter in nanoseconds.
    pub jitter_ns: i64,
    /// Deterministic HIL clock drift in ppm.
    pub clock_drift_ppm: f64,
    /// Deterministic HIL USB stall probability.
    pub usb_stall_prob: f64,
    /// Whether HIL simulation is enabled.
    pub hil: bool,
    /// Resolved 12-handler scheduling.
    pub scheduling: CpuSchedulingConfig,
    /// Raw JSON configuration preserved in record_summary.json.
    pub raw: Value,
}

impl DaemonConfig {
    /// Parse daemon configuration from a JSON file.
    pub fn load(path: &str, force_hil: bool) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let raw = Value::parse(&text)?;
        Self::from_json(raw, force_hil)
    }

    /// Parse daemon configuration from a JSON value.
    pub fn from_json(raw: Value, force_hil: bool) -> Result<Self> {
        let map = raw.as_object().cloned().ok_or_else(|| {
            DaqError::Config("config file is not a JSON object".into())
        })?;
        let duration = number_field(&map, "duration", 10.0, 0.0, f64::INFINITY)?;
        let imu_rate = u32_field(&map, "target_imu_rate", 1000, 1)?;
        let mag_rate = u32_field(&map, "target_mag_rate", 100, 1)?;
        let bmp_rate = u32_field(&map, "target_bmp_rate", 10, 1)?;
        let gps_rate = if map.contains_key("gps_rate_hz") {
            let rate = u32_field(&map, "gps_rate_hz", 1, 1)?;
            if !matches!(rate, 1 | 2 | 5 | 10) {
                return Err(DaqError::Config(
                    "gps_rate_hz must be 1, 2, 5, or 10".into(),
                ));
            }
            rate
        } else {
            u32_field(&map, "target_gps_rate", 1, 1)?
        };
        let gps_baudrate = u32_field(&map, "gps_baudrate", 9600, 1)?;
        if !matches!(gps_baudrate, 9600 | 38400 | 115200) {
            return Err(DaqError::Config(
                "gps_baudrate must be 9600, 38400, or 115200".into(),
            ));
        }
        let cam1_fps = fps_field(&map, "cam1_fps_limit", 30)?;
        let cam2_fps = fps_field(&map, "cam2_fps_limit", 30)?;
        let compression_quality = integer_field(&map, "compression_quality", 70, 0, 100)?;
        let frame_storage = match map.get("frame_storage") {
            None => "directory".to_string(),
            Some(Value::Str(value)) => value.clone(),
            Some(_) => {
                return Err(DaqError::Config(
                    "frame_storage must be a string".into(),
                ))
            }
        };
        if frame_storage != "directory" && frame_storage != "blob" {
            return Err(DaqError::Config(
                "native backend supports only directory or blob storage".into(),
            ));
        }
        let seed = integer_field(&map, "hil_seed", 12345, 0, i64::MAX)?;
        let jitter_ns = integer_field(&map, "hil_jitter_ns", 50_000, 0, i64::MAX)?;
        let clock_drift_ppm =
            number_field(&map, "hil_clock_drift_ppm", 5.0, -1e9, 1e9)?;
        let usb_stall_prob =
            number_field(&map, "hil_usb_stall_prob", 0.0, 0.0, 1.0)?;
        let usb_stall_ms = number_field(&map, "hil_usb_stall_ms", 120.0, 0.0, 1e9)?;
        let disk_latency_ms =
            number_field(&map, "hil_disk_latency_ms", 0.5, 0.0, 1e9)?;
        let hil = force_hil || bool_field(&map, "hil_simulate", false)?;
        if hil
            && (jitter_ns != 50_000
                || clock_drift_ppm != 5.0
                || usb_stall_prob != 0.0
                || usb_stall_ms != 120.0
                || disk_latency_ms != 0.5)
        {
            return Err(DaqError::Config(
                "native HIL does not simulate jitter, clock drift, USB stalls, or disk latency; use default hil_* values or backend='python'".into(),
            ));
        }
        reject_unsupported_bool(&map, "compress_frames", true)?;
        reject_unsupported_bool(&map, "enable_sensor_queue", true)?;
        reject_unsupported_bool(&map, "enable_frame_queue", true)?;
        reject_unsupported_number(&map, "starting_delay", 0.0)?;
        reject_unsupported_number(&map, "num_frame_saver_threads", 2.0)?;
        reject_unsupported_number(&map, "storage_buffer_bytes", 4194304.0)?;
        reject_unsupported_number(&map, "shm_ring_slots", 32.0)?;
        reject_unsupported_string(&map, "fsync_mode", "end")?;
        reject_unsupported_string(&map, "frame_worker_backend", "thread")?;
        reject_unsupported_string(&map, "jpeg_encoder", "opencv")?;
        reject_unsupported_string(&map, "background_save_mode", "enabled")?;
        reject_unsupported_string(&map, "camera_sync_mode", "auto")?;
        reject_unsupported_string(&map, "lwir_backend", "opencv")?;
        let enable_basler_cam = bool_field(&map, "enable_basler_cam", true)?;
        let enable_thermal_cam = bool_field(&map, "enable_thermal_cam", true)?;
        let enable_imu = bool_field(&map, "enable_imu", true)?;
        let enable_mag = bool_field(&map, "enable_mag", true)?;
        let enable_bmp = bool_field(&map, "enable_bmp", true)?;
        let enable_gps = bool_field(&map, "enable_gps", true)?;
        let enable_board_temperature =
            bool_field(&map, "enable_board_temperature", true)?;
        let enable_cpu_monitor = bool_field(&map, "enable_cpu_monitor", true)?;
        let scheduling = match map.get("cpu_scheduling") {
            Some(value) if !value.is_null() => CpuSchedulingConfig::from_json(value)?,
            _ => CpuSchedulingConfig::build_preset("hybrid_recommended")?,
        };
        let duration = if hil && duration <= 0.0 { 1.0 } else { duration };
        Ok(Self {
            duration,
            imu_rate,
            mag_rate,
            bmp_rate,
            gps_rate,
            gps_baudrate,
            enable_basler_cam,
            enable_thermal_cam,
            enable_imu,
            enable_mag,
            enable_bmp,
            enable_gps,
            enable_board_temperature,
            enable_cpu_monitor,
            cam1_fps,
            cam2_fps,
            compression_quality: compression_quality as i32,
            frame_storage,
            seed,
            jitter_ns,
            clock_drift_ppm,
            usb_stall_prob,
            hil,
            scheduling,
            raw,
        })
    }
}

fn reject_unsupported_bool(
    map: &BTreeMap<String, Value>,
    key: &str,
    expected: bool,
) -> Result<()> {
    match map.get(key) {
        None => Ok(()),
        Some(Value::Bool(value)) if *value == expected => Ok(()),
        Some(_) => Err(DaqError::Config(format!(
            "{key} is not supported by the native backend"
        ))),
    }
}

fn reject_unsupported_number(
    map: &BTreeMap<String, Value>,
    key: &str,
    expected: f64,
) -> Result<()> {
    let value = match map.get(key) {
        None => return Ok(()),
        Some(Value::Int(value)) => *value as f64,
        Some(Value::Float(value)) => *value,
        Some(_) => {
            return Err(DaqError::Config(format!(
                "{key} is not supported by the native backend"
            )))
        }
    };
    if value == expected {
        Ok(())
    } else {
        Err(DaqError::Config(format!(
            "{key} is not supported by the native backend"
        )))
    }
}

fn reject_unsupported_string(
    map: &BTreeMap<String, Value>,
    key: &str,
    expected: &str,
) -> Result<()> {
    match map.get(key) {
        None => Ok(()),
        Some(Value::Str(value)) if value == expected => Ok(()),
        Some(_) => Err(DaqError::Config(format!(
            "{key} is not supported by the native backend"
        ))),
    }
}

fn integer_field(
    map: &BTreeMap<String, Value>,
    key: &str,
    fallback: i64,
    minimum: i64,
    maximum: i64,
) -> Result<i64> {
    match map.get(key) {
        None => Ok(fallback),
        Some(Value::Int(value)) => {
            if *value < minimum || *value > maximum {
                Err(DaqError::Config(format!("{key} is out of range")))
            } else {
                Ok(*value)
            }
        }
        Some(_) => Err(DaqError::Config(format!("{key} must be an integer"))),
    }
}

fn u32_field(
    map: &BTreeMap<String, Value>,
    key: &str,
    fallback: u32,
    minimum: i64,
) -> Result<u32> {
    let value = integer_field(
        map,
        key,
        i64::from(fallback),
        minimum,
        i64::from(u32::MAX),
    )?;
    u32::try_from(value).map_err(|_| DaqError::Config(format!("{key} is out of range")))
}

fn bool_field(
    map: &BTreeMap<String, Value>,
    key: &str,
    fallback: bool,
) -> Result<bool> {
    match map.get(key) {
        None => Ok(fallback),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(DaqError::Config(format!("{key} must be a boolean"))),
    }
}

fn number_field(
    map: &BTreeMap<String, Value>,
    key: &str,
    fallback: f64,
    minimum: f64,
    maximum: f64,
) -> Result<f64> {
    let value = match map.get(key) {
        None => return Ok(fallback),
        Some(Value::Int(value)) => *value as f64,
        Some(Value::Float(value)) => *value,
        Some(_) => return Err(DaqError::Config(format!("{key} must be a number"))),
    };
    if !value.is_finite() || value < minimum || value > maximum {
        return Err(DaqError::Config(format!("{key} is out of range")));
    }
    Ok(value)
}

fn fps_field(
    map: &BTreeMap<String, Value>,
    key: &str,
    fallback: u32,
) -> Result<u32> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(Value::Int(value)) => {
            let number = *value as f64;
            if number <= 0.0 || number > f64::from(u32::MAX) {
                Err(DaqError::Config(format!("{key} is out of range")))
            } else {
                Ok(number.round() as u32)
            }
        }
        Some(Value::Float(value)) => {
            if !value.is_finite() || *value <= 0.0 || *value > f64::from(u32::MAX) {
                Err(DaqError::Config(format!("{key} is out of range")))
            } else {
                let rounded = value.round();
                if rounded < 1.0 {
                    Err(DaqError::Config(format!("{key} is out of range")))
                } else {
                    Ok(rounded as u32)
                }
            }
        }
        Some(_) => Err(DaqError::Config(format!(
            "{key} must be a number or null"
        ))),
    }
}
