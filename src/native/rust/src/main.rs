//! Twelve-handler ownership-safe Rust 2021 acquisition daemon (edgesyncdaq-rs).

#![deny(warnings)]

use edgesyncdaq_rs::basler::{BaslerHandler, ClockOffsetEstimator};
use edgesyncdaq_rs::board::{self, BoardHandler};
use edgesyncdaq_rs::config::DaemonConfig;
use edgesyncdaq_rs::cpu_affinity::{
    apply_handler, lock_process_memory, SchedulingReport,
};
use edgesyncdaq_rs::encoder::FrameEncoder;
use edgesyncdaq_rs::frame::FramePacket;
use edgesyncdaq_rs::gps::GpsHandler;
use edgesyncdaq_rs::json::Value;
use edgesyncdaq_rs::lwir::LwirHandler;
use edgesyncdaq_rs::metrics::{
    note_frame_drop_cam, note_queue_drop_cam, Metrics,
};
use edgesyncdaq_rs::slab_pool::SlabPool;
use edgesyncdaq_rs::spi0::Spi0Handler;
use edgesyncdaq_rs::spsc::Spsc;
use edgesyncdaq_rs::state_ipc::StateIpc;
use edgesyncdaq_rs::writer::{BmpRow, BoardRow, DataWriter, GpsRow, ImuRow, MagRow};

use std::collections::BTreeMap;
use std::ffi::c_int;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const HIL_BASE_EPOCH_NS: i64 = 1_700_000_000_000_000_000;
const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;
const HIL_WIDTH: u32 = 64;
const HIL_HEIGHT: u32 = 48;
const HIL_FRAME_RETRIES: usize = 100;
const HIL_FRAME_RETRY_DELAY: Duration = Duration::from_micros(200);
const PIPELINE_POLL_INTERVAL: Duration = Duration::from_micros(200);
const WAIT_BASE_POLL_INTERVAL: Duration = Duration::from_millis(2);
const MAIN_WAIT_POLL_INTERVAL: Duration = Duration::from_millis(20);
const STATE_POLL_INTERVAL: Duration = Duration::from_millis(50);
const STATE_SNAPSHOT_INTERVAL: Duration = Duration::from_secs(1);
const BOARD_SAMPLE_INTERVAL: Duration = Duration::from_secs(1);
const DEVICE_RETRY_INTERVAL: Duration = Duration::from_millis(1);
const MAG_SAMPLE_INTERVAL: Duration = Duration::from_millis(10);
const BMP_SAMPLE_INTERVAL: Duration = Duration::from_millis(100);
const GPS_READ_TIMEOUT_MS: i32 = 250;
const HIL_IMU_ACCEL_AMPLITUDE: f64 = 0.02;
const HIL_IMU_ACCEL_FREQUENCY_Z: f64 = 0.5;
const HIL_IMU_ACCEL_FREQUENCY_Y: f64 = 0.3;
const HIL_IMU_ACCEL_Z: f64 = 1.0;
const HIL_IMU_GYRO_AMPLITUDE: f64 = 0.001;
const HIL_IMU_GYRO_FREQUENCY_X: f64 = 11.0;
const HIL_IMU_GYRO_FREQUENCY_Y: f64 = 13.0;
const HIL_IMU_LATENCY_BASE_S: f64 = 0.0001;
const HIL_IMU_LATENCY_STEP_S: f64 = 0.00001;
const HIL_MAG_CENTER_X: f64 = 20.0;
const HIL_MAG_AMPLITUDE_X: f64 = 2.0;
const HIL_MAG_CENTER_Y: f64 = -10.0;
const HIL_MAG_AMPLITUDE_Y: f64 = 1.5;
const HIL_MAG_CENTER_Z: f64 = 42.0;
const HIL_MAG_LATENCY_S: f64 = 0.00005;
const HIL_BMP_TEMP_C: f64 = 24.5;
const HIL_BMP_PRESSURE_HPA: f64 = 1013.25;
const HIL_BMP_LATENCY_S: f64 = 0.0005;
const HIL_GPS_LATITUDE: f64 = 35.0;
const HIL_GPS_LONGITUDE: f64 = 51.0;
const HIL_GPS_ALTITUDE: f64 = 120.0;
const HIL_GPS_UTC_OFFSET_NS: i64 = 700_000;
const HIL_GPS_POSITION_STEP: f64 = 1e-6;
const HIL_GPS_SATELLITES: i32 = 10;
const HIL_GPS_QUALITY: i32 = 1;
const HIL_GPS_HORIZONTAL_DIL: f64 = 0.9;
const HIL_GPS_PDOP: f64 = 1.1;
const HIL_GPS_TIME_ACCURACY_NS: i64 = 15_000_000;
const HIL_GPS_HORIZONTAL_ACCURACY_MM: i64 = 2500;
const HIL_GPS_VERTICAL_ACCURACY_MM: i64 = 4000;
const HIL_GPS_VELOCITY_NORTH: f64 = 0.01;
const HIL_GPS_VELOCITY_EAST: f64 = -0.02;
const HIL_GPS_VELOCITY_DOWN: f64 = 0.0;
const REAL_IMU_LATENCY_S: f64 = 0.001;
const REAL_MAG_LATENCY_S: f64 = 0.001;
const REAL_BMP_LATENCY_S: f64 = 0.003;

static SIGNAL_STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_signum: c_int) {
    SIGNAL_STOP.store(true, Ordering::SeqCst);
}

extern "C" {
    fn signal(signum: c_int, handler: Option<extern "C" fn(c_int)>) -> usize;
}

struct SensorQueues {
    imu: Spsc<ImuRow>,
    mag: Spsc<MagRow>,
    bmp: Spsc<BmpRow>,
    gps: Spsc<GpsRow>,
    board: Spsc<BoardRow>,
}

struct FrameQueues {
    raw_basler: Spsc<FramePacket>,
    raw_lwir: Spsc<FramePacket>,
    encoded: Spsc<FramePacket>,
}

fn now_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as i64)
        .unwrap_or(0)
}

fn timestamped_session_name() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("session_{nanos}")
}

fn object(entries: Vec<(&str, Value)>) -> Value {
    let mut map = BTreeMap::new();
    for (key, value) in entries {
        map.insert(key.into(), value);
    }
    Value::Object(map)
}

fn print_usage() {
    eprintln!(
        "Usage: edgesyncdaq-rs --config PATH [--state-dir DIR] [--data-dir DIR] [--hil] [--version]"
    );
}

fn push_or_drop<T>(queue: &Spsc<T>, value: T, dropped: &AtomicU64) {
    if queue.try_push(value).is_err() {
        dropped.fetch_add(1, Ordering::Relaxed);
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn board_row_from_sample(
    sample: board::BoardSample,
    ts_ns: i64,
    enable_board_temperature: bool,
    enable_cpu_monitor: bool,
) -> BoardRow {
    let sample = board::apply_flags(sample, enable_board_temperature, enable_cpu_monitor);
    let effective_ts = if sample.ts_ns != 0 { sample.ts_ns } else { ts_ns };
    BoardRow {
        ts_ns: effective_ts,
        temp_c: sample.temp_c,
        cpu_util: sample.cpu_util,
        per_core: sample.per_core,
        cpu_freq_mhz: sample.cpu_freq_mhz,
        throttled: sample.throttled,
        iowait: sample.iowait,
        dirty_kb: sample.dirty_kb,
        writeback_kb: sample.writeback_kb,
    }
}

fn run() -> i32 {
    let mut config_path = String::new();
    let mut state_dir: Option<String> = None;
    let mut data_dir: Option<String> = None;
    let mut cli_hil = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--version" => {
                println!("edgesyncdaq-rs {}", env!("EDGESYNCDAQ_VERSION"));
                return 0;
            }
            "--hil" => cli_hil = true,
            "--config" | "--state-dir" | "--data-dir" => {
                let Some(value) = args.next() else {
                    eprintln!("edgesyncdaq-rs: missing value for {arg}");
                    return 2;
                };
                match arg.as_str() {
                    "--config" => config_path = value,
                    "--state-dir" => state_dir = Some(value),
                    _ => data_dir = Some(value),
                }
            }
            other => {
                eprintln!("edgesyncdaq-rs: unknown argument {other}");
                print_usage();
                return 2;
            }
        }
    }
    if config_path.is_empty() {
        print_usage();
        return 2;
    }
    let config = match DaemonConfig::load(&config_path, cli_hil) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("edgesyncdaq-rs: {error}");
            return 2;
        }
    };
    let confirm_hil = config.hil;
    let duration = if confirm_hil && config.duration <= 0.0 {
        1.0
    } else {
        config.duration
    };
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let state_path = state_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| cwd.join("state"));
    let data_path = match data_dir {
        Some(path) => PathBuf::from(path),
        None => cwd.join("data").join(timestamped_session_name()),
    };
    if let Err(error) = fs::create_dir_all(&data_path) {
        eprintln!("edgesyncdaq-rs: cannot create data directory: {error}");
        return 1;
    }
    let ipc = StateIpc::new(state_path);
    if let Err(error) = ipc.ensure_directories() {
        eprintln!("edgesyncdaq-rs: cannot create state directories: {error}");
        return 1;
    }
    let pid = std::process::id() as i64;
    if let Err(error) = ipc.save_pid(pid) {
        eprintln!("edgesyncdaq-rs: cannot save PID: {error}");
        return 1;
    }

    let raw_slot_size = if confirm_hil { 64 * 1024 } else { 1920 * 1200 * 2 };
    let encoded_slot_size = if confirm_hil {
        256 * 1024
    } else {
        2 * 1024 * 1024
    };
    let raw_pool = match SlabPool::new(raw_slot_size, if confirm_hil { 16 } else { 4 }) {
        Ok(pool) => pool,
        Err(error) => {
            eprintln!("edgesyncdaq-rs: {error}");
            ipc.clear_pid();
            return 1;
        }
    };
    let encoded_pool = match SlabPool::new(encoded_slot_size, if confirm_hil { 32 } else { 8 }) {
        Ok(pool) => pool,
        Err(error) => {
            eprintln!("edgesyncdaq-rs: {error}");
            ipc.clear_pid();
            return 1;
        }
    };
    let working_set = raw_pool.total_bytes() + encoded_pool.total_bytes();
    match lock_process_memory(config.scheduling.mlock_ram, working_set) {
        Ok((false, message)) => eprintln!("edgesyncdaq-rs: {message}"),
        Err(error) => eprintln!("edgesyncdaq-rs: {error}"),
        Ok((true, _)) => {}
    }

    let writer = match DataWriter::open(&data_path, &config.frame_storage) {
        Ok(writer) => writer,
        Err(error) => {
            eprintln!("edgesyncdaq-rs: {error}");
            ipc.clear_pid();
            return 1;
        }
    };

    let sensors = SensorQueues {
        imu: Spsc::new(4096),
        mag: Spsc::new(512),
        bmp: Spsc::new(128),
        gps: Spsc::new(128),
        board: Spsc::new(64),
    };
    let frames = FrameQueues {
        raw_basler: Spsc::new(16),
        raw_lwir: Spsc::new(16),
        encoded: Spsc::new(32),
    };
    let stop_requested = AtomicBool::new(false);
    let user_stopped = AtomicBool::new(false);
    let encode_stop = AtomicBool::new(false);
    let writer_stop = AtomicBool::new(false);
    let metrics = Metrics::default();

    let steady_start = Instant::now();
    let scheduling_report = SchedulingReport::new();
    let spi_handler = if confirm_hil {
        None
    } else {
        match Spi0Handler::open("/dev/spidev0.0", "/dev/spidev0.1") {
            Ok(handler) => Some(Mutex::new(handler)),
            Err(error) => {
                eprintln!("edgesyncdaq-rs: {error}");
                None
            }
        }
    };
    let encoded_push = Mutex::new(());
    let writer = Mutex::new(writer);
    let base_epoch_ns = if confirm_hil {
        HIL_BASE_EPOCH_NS
    } else {
        now_ns()
    };
    let duration_ns = (duration * 1e9).round() as i64;
    let scheduling = &config.scheduling;
    let raw_pool_ref = &raw_pool;
    let encoded_pool_ref = &encoded_pool;

    let wait_until_base = |offset_ns: i64| {
        if offset_ns <= 0 {
            return;
        }
        let Some(target) = steady_start.checked_add(Duration::from_nanos(offset_ns as u64))
        else {
            return;
        };
        loop {
            if stop_requested.load(Ordering::Relaxed) || SIGNAL_STOP.load(Ordering::SeqCst) {
                return;
            }
            let now = Instant::now();
            if now >= target {
                break;
            }
            let remaining = target.saturating_duration_since(now);
            thread::sleep(remaining.min(WAIT_BASE_POLL_INTERVAL));
        }
    };

    std::thread::scope(|scope| {
        // Thread 1: board telemetry.
        let board_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "board");
            if !config.enable_board_temperature && !config.enable_cpu_monitor {
                return;
            }
            if confirm_hil {
                let count = ((duration).round() as i64).max(1);
                for index in 0..count {
                    if SIGNAL_STOP.load(Ordering::SeqCst)
                        || stop_requested.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let offset_ns = index * 1_000_000_000;
                    wait_until_base(offset_ns);
                    let sample =
                        BoardHandler::hil_sample(base_epoch_ns + offset_ns, index as u64);
                    let row = board_row_from_sample(
                        sample,
                        base_epoch_ns + offset_ns,
                        config.enable_board_temperature,
                        config.enable_cpu_monitor,
                    );
                    push_or_drop(&sensors.board, row, &metrics.sensors_dropped);
                }
            } else {
                let mut handler = BoardHandler::new();
                let mut last_ts = 0i64;
                let mut next = Instant::now();
                while !stop_requested.load(Ordering::Relaxed)
                    && !SIGNAL_STOP.load(Ordering::SeqCst)
                {
                    let sample = handler.sample();
                    let now = now_ns();
                    let ts = if now <= last_ts { last_ts + 1 } else { now };
                    last_ts = ts;
                    let row = board_row_from_sample(
                        sample,
                        ts,
                        config.enable_board_temperature,
                        config.enable_cpu_monitor,
                    );
                    push_or_drop(&sensors.board, row, &metrics.sensors_dropped);
                    next += BOARD_SAMPLE_INTERVAL;
                    while Instant::now() < next {
                        if stop_requested.load(Ordering::Relaxed)
                            || SIGNAL_STOP.load(Ordering::SeqCst)
                        {
                            break;
                        }
                        thread::sleep(MAIN_WAIT_POLL_INTERVAL);
                    }
                }
            }
        });

        // Thread 2: state IPC polling and 1 Hz snapshots.
        let state_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "state_ipc");
            let mut last_update = Instant::now();
            while !stop_requested.load(Ordering::Relaxed)
                && !SIGNAL_STOP.load(Ordering::SeqCst)
            {
                for command in ipc.poll_commands() {
                    if matches!(
                        command.get("type").and_then(Value::as_str),
                        Some("stop") | Some("shutdown")
                    ) {
                        user_stopped.store(true, Ordering::Relaxed);
                        stop_requested.store(true, Ordering::Relaxed);
                        break;
                    }
                }
                let now = Instant::now();
                if now.duration_since(last_update) >= STATE_SNAPSHOT_INTERVAL {
                    last_update = now;
                    let writer_failures = {
                        let active_writer = lock_unpoisoned(&writer);
                        active_writer.frame_failures(0) + active_writer.frame_failures(1)
                    };
                    let total_dropped =
                        metrics.frames_dropped.load(Ordering::Relaxed) + writer_failures;
                    let state = object(vec![
                        ("status", Value::Str("running".into())),
                        ("backend", Value::Str("rust".into())),
                        (
                            "data_dir",
                            Value::Str(data_path.to_string_lossy().into_owned()),
                        ),
                        ("pid", Value::Int(pid)),
                        (
                            "elapsed_time",
                            Value::Float(now.duration_since(steady_start).as_secs_f64()),
                        ),
                        ("duration", Value::Float(duration)),
                        ("imu_count", Value::Int(metrics.imu.load(Ordering::Relaxed) as i64)),
                        ("mag_count", Value::Int(metrics.mag.load(Ordering::Relaxed) as i64)),
                        ("bmp_count", Value::Int(metrics.bmp.load(Ordering::Relaxed) as i64)),
                        ("gps_count", Value::Int(metrics.gps.load(Ordering::Relaxed) as i64)),
                        (
                            "board_count",
                            Value::Int(metrics.board.load(Ordering::Relaxed) as i64),
                        ),
                        (
                            "frame_m_count",
                            Value::Int(metrics.frames_m.load(Ordering::Relaxed) as i64),
                        ),
                        (
                            "frame_t_count",
                            Value::Int(metrics.frames_t.load(Ordering::Relaxed) as i64),
                        ),
                        (
                            "frames_dropped",
                            Value::Int(total_dropped as i64),
                        ),
                        (
                            "frames_queue_dropped",
                            Value::Int(metrics.queue_drops.load(Ordering::Relaxed) as i64),
                        ),
                        ("errors", Value::Array(Vec::new())),
                    ]);
                    let _ = ipc.save_state(&state);
                }
                thread::sleep(STATE_POLL_INTERVAL);
            }
        });

        // Thread 3: IMU acquisition (MPU-9250 over SPI0).
        let imu_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "imu");
            if !config.enable_imu {
                return;
            }
            if confirm_hil {
                let n_imu = ((duration * config.imu_rate as f64).round() as u64).max(1);
                let period = 1_000_000_000i64 / i64::from(config.imu_rate);
                for index in 0u64..n_imu {
                    if SIGNAL_STOP.load(Ordering::SeqCst)
                        || stop_requested.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let offset = index as i64 * period;
                    wait_until_base(offset);
                    let t = index as f64 / f64::from(config.imu_rate);
                    let row = ImuRow {
                        ts_ns: base_epoch_ns + offset,
                        ax: HIL_IMU_ACCEL_AMPLITUDE * (2.0 * std::f64::consts::PI * HIL_IMU_ACCEL_FREQUENCY_Z * t).sin(),
                        ay: HIL_IMU_ACCEL_AMPLITUDE * (2.0 * std::f64::consts::PI * HIL_IMU_ACCEL_FREQUENCY_Y * t).cos(),
                        az: HIL_IMU_ACCEL_Z,
                        gx: HIL_IMU_GYRO_AMPLITUDE * (t * HIL_IMU_GYRO_FREQUENCY_X).sin(),
                        gy: HIL_IMU_GYRO_AMPLITUDE * (t * HIL_IMU_GYRO_FREQUENCY_Y).cos(),
                        gz: 0.0,
                        latency_s: HIL_IMU_LATENCY_BASE_S + HIL_IMU_LATENCY_STEP_S * (index % 7) as f64,
                    };
                    push_or_drop(&sensors.imu, row, &metrics.sensors_dropped);
                }
            } else if let Some(spi) = &spi_handler {
                let mut last_ts = 0i64;
                while !stop_requested.load(Ordering::Relaxed)
                    && !SIGNAL_STOP.load(Ordering::SeqCst)
                {
                    let sample = lock_unpoisoned(spi).read_imu();
                    if let Ok(sample) = sample {
                        let now = now_ns();
                        let ts = if now <= last_ts { last_ts + 1 } else { now };
                        last_ts = ts;
                        let row = ImuRow {
                            ts_ns: ts,
                            ax: sample.ax,
                            ay: sample.ay,
                            az: sample.az,
                            gx: sample.gx,
                            gy: sample.gy,
                            gz: sample.gz,
                            latency_s: REAL_IMU_LATENCY_S,
                        };
                        push_or_drop(&sensors.imu, row, &metrics.sensors_dropped);
                    }
                    thread::sleep(DEVICE_RETRY_INTERVAL);
                }
            }
        });

        // Thread 4: magnetometer acquisition (AK8963 over SPI0).
        let mag_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "mag");
            if !config.enable_mag {
                return;
            }
            if confirm_hil {
                let n_mag = ((duration * config.mag_rate as f64).round() as u64).max(1);
                let period = 1_000_000_000i64 / i64::from(config.mag_rate);
                for index in 0u64..n_mag {
                    if SIGNAL_STOP.load(Ordering::SeqCst)
                        || stop_requested.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let offset = index as i64 * period;
                    wait_until_base(offset);
                    let t = index as f64 / f64::from(config.mag_rate);
                    let row = MagRow {
                        ts_ns: base_epoch_ns + offset,
                        mx_ut: HIL_MAG_CENTER_X + HIL_MAG_AMPLITUDE_X * t.sin(),
                        my_ut: HIL_MAG_CENTER_Y + HIL_MAG_AMPLITUDE_Y * t.cos(),
                        mz_ut: HIL_MAG_CENTER_Z,
                        latency_s: HIL_MAG_LATENCY_S,
                    };
                    push_or_drop(&sensors.mag, row, &metrics.sensors_dropped);
                }
            } else if let Some(spi) = &spi_handler {
                let mut last_ts = 0i64;
                let mut next = Instant::now();
                while !stop_requested.load(Ordering::Relaxed)
                    && !SIGNAL_STOP.load(Ordering::SeqCst)
                {
                    if Instant::now() >= next {
                        let sample = lock_unpoisoned(spi).read_mag();
                        if let Ok(sample) = sample {
                            let now = now_ns();
                            let ts = if now <= last_ts { last_ts + 1 } else { now };
                            last_ts = ts;
                            let row = MagRow {
                                ts_ns: ts,
                                mx_ut: sample.x_ut,
                                my_ut: sample.y_ut,
                                mz_ut: sample.z_ut,
                                latency_s: REAL_MAG_LATENCY_S,
                            };
                            push_or_drop(&sensors.mag, row, &metrics.sensors_dropped);
                        }
                        next += MAG_SAMPLE_INTERVAL;
                    }
                    thread::sleep(DEVICE_RETRY_INTERVAL);
                }
            }
        });

        // Thread 5: barometer acquisition (BMP280 over SPI0).
        let bmp_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "bmp");
            if !config.enable_bmp {
                return;
            }
            if confirm_hil {
                let n_bmp = ((duration * config.bmp_rate as f64).round() as u64).max(1);
                let period = 1_000_000_000i64 / i64::from(config.bmp_rate);
                for index in 0u64..n_bmp {
                    if SIGNAL_STOP.load(Ordering::SeqCst)
                        || stop_requested.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let offset = index as i64 * period;
                    wait_until_base(offset);
                    let row = BmpRow {
                        ts_ns: base_epoch_ns + offset,
                        temp_c: HIL_BMP_TEMP_C,
                        pressure_hpa: HIL_BMP_PRESSURE_HPA,
                        latency_s: HIL_BMP_LATENCY_S,
                    };
                    push_or_drop(&sensors.bmp, row, &metrics.sensors_dropped);
                }
            } else if let Some(spi) = &spi_handler {
                let mut last_ts = 0i64;
                let mut next = Instant::now();
                while !stop_requested.load(Ordering::Relaxed)
                    && !SIGNAL_STOP.load(Ordering::SeqCst)
                {
                    if Instant::now() >= next {
                        let result = lock_unpoisoned(spi).read_bmp();
                        if let Ok(result) = result {
                            let now = now_ns();
                            let ts = if now <= last_ts { last_ts + 1 } else { now };
                            last_ts = ts;
                            let row = BmpRow {
                                ts_ns: ts,
                                temp_c: result.temperature_c,
                                pressure_hpa: result.pressure_hpa,
                                latency_s: REAL_BMP_LATENCY_S,
                            };
                            push_or_drop(&sensors.bmp, row, &metrics.sensors_dropped);
                        }
                        next += BMP_SAMPLE_INTERVAL;
                    }
                    thread::sleep(DEVICE_RETRY_INTERVAL);
                }
            }
        });

        // Thread 6: GNSS receiver.
        let gps_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "gps");
            if !config.enable_gps {
                return;
            }
            if confirm_hil {
                let count = ((duration * config.gps_rate as f64).round() as i64).max(1);
                let period_ns = 1_000_000_000i64 / i64::from(config.gps_rate);
                for index in 0..count {
                    if SIGNAL_STOP.load(Ordering::SeqCst)
                        || stop_requested.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let offset_ns = index * period_ns;
                    wait_until_base(offset_ns);
                    let ts = base_epoch_ns + offset_ns;
                    let row = GpsRow {
                        ts_ns: ts,
                        rx_ts_ns: ts,
                        utc_ns: ts + HIL_GPS_UTC_OFFSET_NS,
                        latitude: HIL_GPS_LATITUDE + index as f64 * HIL_GPS_POSITION_STEP,
                        longitude: HIL_GPS_LONGITUDE + index as f64 * HIL_GPS_POSITION_STEP,
                        altitude: HIL_GPS_ALTITUDE,
                        altitude_units: 'M',
                        num_sats: HIL_GPS_SATELLITES,
                        gps_qual: HIL_GPS_QUALITY,
                        horizontal_dil: HIL_GPS_HORIZONTAL_DIL,
                        t_acc_ns: HIL_GPS_TIME_ACCURACY_NS,
                        h_acc_mm: HIL_GPS_HORIZONTAL_ACCURACY_MM,
                        v_acc_mm: HIL_GPS_VERTICAL_ACCURACY_MM,
                        pdop: HIL_GPS_PDOP,
                        vel_n_mps: HIL_GPS_VELOCITY_NORTH,
                        vel_e_mps: HIL_GPS_VELOCITY_EAST,
                        vel_d_mps: HIL_GPS_VELOCITY_DOWN,
                    };
                    push_or_drop(&sensors.gps, row, &metrics.sensors_dropped);
                }
            } else {
                let mut handler = match GpsHandler::open(
                    "/dev/ttyAMA0",
                    config.gps_baudrate,
                    config.gps_rate,
                ) {
                    Ok(value) => value,
                    Err(error) => {
                        eprintln!("edgesyncdaq-rs: {error}");
                        return;
                    }
                };
                let mut last_ts = 0i64;
                while !stop_requested.load(Ordering::Relaxed)
                    && !SIGNAL_STOP.load(Ordering::SeqCst)
                {
                    if let Ok(fix) = handler.read_fix(GPS_READ_TIMEOUT_MS) {
                        let ts = if fix.rx_ts_ns <= last_ts {
                            last_ts + 1
                        } else {
                            fix.rx_ts_ns
                        };
                        last_ts = ts;
                        let row = GpsRow {
                            ts_ns: ts,
                            latitude: fix.latitude,
                            longitude: fix.longitude,
                            altitude: fix.altitude,
                            altitude_units: 'M',
                            num_sats: fix.num_sats,
                            gps_qual: fix.gps_qual,
                            horizontal_dil: fix.horizontal_dil,
                            rx_ts_ns: fix.rx_ts_ns,
                            utc_ns: if fix.utc_valid { fix.utc_ns } else { fix.rx_ts_ns },
                            t_acc_ns: fix.t_acc_ns,
                            h_acc_mm: fix.h_acc_mm,
                            v_acc_mm: fix.v_acc_mm,
                            pdop: fix.pdop,
                            vel_n_mps: fix.vel_n_mps,
                            vel_e_mps: fix.vel_e_mps,
                            vel_d_mps: fix.vel_d_mps,
                        };
                        push_or_drop(&sensors.gps, row, &metrics.sensors_dropped);
                    }
                }
            }
        });

        // Thread 7: Basler grabber.
        let basler_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "basler_grab");
            if !config.enable_basler_cam {
                return;
            }


            if confirm_hil {
                let count = ((duration * config.cam1_fps as f64).round() as i64).max(1);
                let period_ns = 1_000_000_000i64 / i64::from(config.cam1_fps);
                let mut clock = ClockOffsetEstimator::new();
                for index in 0..count {
                    if SIGNAL_STOP.load(Ordering::SeqCst)
                        || stop_requested.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let offset_ns = index * period_ns;
                    wait_until_base(offset_ns);
                    let ts = base_epoch_ns + offset_ns;
                    let mut made = None;
                    for _ in 0..HIL_FRAME_RETRIES {
                        made = BaslerHandler::make_hil_frame(
                            index as u64,
                            HIL_WIDTH,
                            HIL_HEIGHT,
                            config.seed,
                            ts,
                            raw_pool_ref,
                        );
                        if made.is_some() {
                            break;
                        }
                        thread::sleep(HIL_FRAME_RETRY_DELAY);
                    }
                    let Some(mut packet) = made else {
                        note_frame_drop_cam(&metrics, 0);
                        continue;
                    };
                    packet.delta_ns = period_ns;
                    let bias = clock.observe(ts - (base_epoch_ns + offset_ns));
                    packet.delivery_ns = 500_000 + bias;
                    if frames.raw_basler.try_push(packet).is_err() {
                        note_queue_drop_cam(&metrics, 0);
                    }
                }
            } else {
                let mut handler = match BaslerHandler::open() {
                    Ok(value) => value,
                    Err(error) => {
                        eprintln!("edgesyncdaq-rs: {error}");
                        return;
                    }
                };
                let period_ns = 1_000_000_000i64 / i64::from(config.cam1_fps);
                while !stop_requested.load(Ordering::Relaxed)
                    && !SIGNAL_STOP.load(Ordering::SeqCst)
                {
                    match handler.grab(raw_pool_ref, now_ns()) {
                        Ok(mut packet) => {
                            packet.delta_ns = period_ns;
                            if frames.raw_basler.try_push(packet).is_err() {
                                note_queue_drop_cam(&metrics, 0);
                            }
                        }
                        Err(_) => thread::sleep(DEVICE_RETRY_INTERVAL),
                    }
                }
                handler.close();
            }
        });

        // Thread 8: LWIR grabber.
        let lwir_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "lwir_grab");
            if !config.enable_thermal_cam {
                return;
            }


            if confirm_hil {
                let count = ((duration * config.cam2_fps as f64).round() as i64).max(1);
                let period_ns = 1_000_000_000i64 / i64::from(config.cam2_fps);
                for index in 0..count {
                    if SIGNAL_STOP.load(Ordering::SeqCst)
                        || stop_requested.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let offset_ns = index * period_ns;
                    wait_until_base(offset_ns);
                    let ts = base_epoch_ns + offset_ns;
                    let mut made = None;
                    for _ in 0..HIL_FRAME_RETRIES {
                        made = LwirHandler::make_hil_frame(
                            index as u64,
                            HIL_WIDTH,
                            HIL_HEIGHT,
                            config.seed,
                            ts,
                            raw_pool_ref,
                        );
                        if made.is_some() {
                            break;
                        }
                        thread::sleep(HIL_FRAME_RETRY_DELAY);
                    }
                    let Some(mut packet) = made else {
                        note_frame_drop_cam(&metrics, 1);
                        continue;
                    };
                    packet.delta_ns = period_ns;
                    packet.delivery_ns = 500_000;
                    if frames.raw_lwir.try_push(packet).is_err() {
                        note_queue_drop_cam(&metrics, 1);
                    }
                }
            } else {
                let mut handler = match LwirHandler::open("/dev/video0") {
                    Ok(value) => value,
                    Err(error) => {
                        eprintln!("edgesyncdaq-rs: {error}");
                        return;
                    }
                };
                let period_ns = 1_000_000_000i64 / i64::from(config.cam2_fps);
                while !stop_requested.load(Ordering::Relaxed)
                    && !SIGNAL_STOP.load(Ordering::SeqCst)
                {
                    match handler.grab(raw_pool_ref, now_ns()) {
                        Ok(mut packet) => {
                            packet.delta_ns = period_ns;
                            if frames.raw_lwir.try_push(packet).is_err() {
                                note_queue_drop_cam(&metrics, 1);
                            }
                        }
                        Err(_) => thread::sleep(DEVICE_RETRY_INTERVAL),
                    }
                }
                handler.close();
            }
        });

        // Thread 9: Basler encoder.
        let basler_encode_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "basler_encode");
            if !config.enable_basler_cam {
                return;
            }
            let mut encoder = match FrameEncoder::new(config.compression_quality) {
                Ok(value) => value,
                Err(error) => {
                    eprintln!("edgesyncdaq-rs: {error}");
                    return;
                }
            };
            while !encode_stop.load(Ordering::Acquire) || !frames.raw_basler.is_empty() {
                let Some(raw) = frames.raw_basler.try_pop() else {
                    thread::sleep(PIPELINE_POLL_INTERVAL);
                    continue;
                };
                match encoder.encode(&raw, encoded_pool_ref) {
                    Ok(encoded) => {
                        drop(raw);
                        let _guard = lock_unpoisoned(&encoded_push);
                        let cam_id = encoded.cam_id;
                        if frames.encoded.try_push(encoded).is_err() {
                            note_queue_drop_cam(&metrics, cam_id);
                        }
                    }
                    Err(_) => {
                        drop(raw);
                        note_frame_drop_cam(&metrics, 0);
                    }
                }
            }
        });

        // Thread 10: LWIR encoder.
        let lwir_encode_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "lwir_encode");
            if !config.enable_thermal_cam {
                return;
            }
            let mut encoder = match FrameEncoder::new(config.compression_quality) {
                Ok(value) => value,
                Err(error) => {
                    eprintln!("edgesyncdaq-rs: {error}");
                    return;
                }
            };
            while !encode_stop.load(Ordering::Acquire) || !frames.raw_lwir.is_empty() {
                let Some(raw) = frames.raw_lwir.try_pop() else {
                    thread::sleep(PIPELINE_POLL_INTERVAL);
                    continue;
                };
                match encoder.encode(&raw, encoded_pool_ref) {
                    Ok(encoded) => {
                        drop(raw);
                        let _guard = lock_unpoisoned(&encoded_push);
                        let cam_id = encoded.cam_id;
                        if frames.encoded.try_push(encoded).is_err() {
                            note_queue_drop_cam(&metrics, cam_id);
                        }
                    }
                    Err(_) => {
                        drop(raw);
                        note_frame_drop_cam(&metrics, 1);
                    }
                }
            }
        });

        // Thread 11: frame writer (encoded frames and camera.csv).
        let frame_writer_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "frame_writer");
            loop {
                let mut did_work = false;
                while let Some(encoded) = frames.encoded.try_pop() {
                    did_work = true;
                    let cam_id = encoded.cam_id;
                    if lock_unpoisoned(&writer).write_frame(encoded).is_ok() {
                        if cam_id == 0 {
                            metrics.frames_m.fetch_add(1, Ordering::Relaxed);
                        } else {
                            metrics.frames_t.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                if writer_stop.load(Ordering::Acquire) && frames.encoded.is_empty() {
                    break;
                }
                if !did_work {
                    thread::sleep(PIPELINE_POLL_INTERVAL);
                }
            }
        });

        // Thread 12: sensor writer (six sensor CSV files).
        let sensor_writer_handle = scope.spawn(|| {
            apply_handler(scheduling, &scheduling_report, "sensor_writer");
            loop {
                let mut did_work = false;
                while let Some(row) = sensors.imu.try_pop() {
                    did_work = true;
                    if lock_unpoisoned(&writer).write_imu(&row).is_ok() {
                        metrics.imu.fetch_add(1, Ordering::Relaxed);
                    }
                }
                while let Some(row) = sensors.mag.try_pop() {
                    did_work = true;
                    if lock_unpoisoned(&writer).write_mag(&row).is_ok() {
                        metrics.mag.fetch_add(1, Ordering::Relaxed);
                    }
                }
                while let Some(row) = sensors.bmp.try_pop() {
                    did_work = true;
                    if lock_unpoisoned(&writer).write_bmp(&row).is_ok() {
                        metrics.bmp.fetch_add(1, Ordering::Relaxed);
                    }
                }
                while let Some(row) = sensors.gps.try_pop() {
                    did_work = true;
                    if lock_unpoisoned(&writer).write_gps(&row).is_ok() {
                        metrics.gps.fetch_add(1, Ordering::Relaxed);
                    }
                }
                while let Some(row) = sensors.board.try_pop() {
                    did_work = true;
                    if lock_unpoisoned(&writer).write_board(&row).is_ok() {
                        metrics.board.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if writer_stop.load(Ordering::Acquire)
                    && sensors.imu.is_empty()
                    && sensors.mag.is_empty()
                    && sensors.bmp.is_empty()
                    && sensors.gps.is_empty()
                    && sensors.board.is_empty()
                {
                    break;
                }
                if !did_work {
                    thread::sleep(PIPELINE_POLL_INTERVAL);
                }
            }
        });

        // SAFETY: signal installs a valid extern "C" handler for SIGINT/SIGTERM.
        unsafe {
            signal(SIGINT, Some(handle_signal));
            signal(SIGTERM, Some(handle_signal));
        }

        loop {
            if SIGNAL_STOP.load(Ordering::SeqCst) || stop_requested.load(Ordering::Relaxed) {
                user_stopped.store(true, Ordering::Relaxed);
                break;
            }
            if duration > 0.0
                && duration_ns > 0
                && steady_start.elapsed() >= Duration::from_nanos(duration_ns as u64)
            {
                break;
            }
            thread::sleep(MAIN_WAIT_POLL_INTERVAL);
        }
        stop_requested.store(true, Ordering::Relaxed);

        let _ = board_handle.join();
        let _ = imu_handle.join();
        let _ = mag_handle.join();
        let _ = bmp_handle.join();
        let _ = gps_handle.join();
        let _ = basler_handle.join();
        let _ = lwir_handle.join();
        encode_stop.store(true, Ordering::Release);
        let _ = basler_encode_handle.join();
        let _ = lwir_encode_handle.join();
        writer_stop.store(true, Ordering::Release);
        let _ = frame_writer_handle.join();
        let _ = sensor_writer_handle.join();
        let _ = state_handle.join();
    });
    let mut writer = match writer.into_inner() {
        Ok(value) => value,
        Err(poisoned) => poisoned.into_inner(),
    };

    let end_epoch_ns = if confirm_hil {
        base_epoch_ns + duration_ns
    } else {
        now_ns()
    };
    let mut summary_config = match config.raw.clone() {
        Value::Object(map) => map,
        _ => BTreeMap::new(),
    };
    summary_config.insert(
        "frame_storage".into(),
        Value::Str(config.frame_storage.clone()),
    );
    summary_config.insert("backend".into(), Value::Str("rust".into()));
    summary_config.insert("hil_simulate".into(), Value::Bool(confirm_hil));
    let summary_config = Value::Object(summary_config);
    writer.set_sensor_drops(metrics.sensors_dropped.load(Ordering::Relaxed));
    writer.set_queue_drops(metrics.queue_drops.load(Ordering::Relaxed));
    writer.set_frame_drops(
        metrics.camera_drops[0].load(Ordering::Relaxed),
        metrics.camera_drops[1].load(Ordering::Relaxed),
    );
    let mut close_error: Option<String> = None;
    let closed = match writer.close(
        &summary_config,
        &scheduling_report.with_applied(&config.scheduling),
        duration,
        base_epoch_ns,
        end_epoch_ns,
        config.seed,
        config.jitter_ns,
        config.clock_drift_ppm,
        config.usb_stall_prob,
    ) {
        Ok(()) => true,
        Err(error) => {
            eprintln!("edgesyncdaq-rs: {error}");
            close_error = Some(error.to_string());
            false
        }
    };
    let elapsed_s = steady_start.elapsed().as_secs_f64();
    let stopped = user_stopped.load(Ordering::Relaxed);
    let total_dropped = metrics.frames_dropped.load(Ordering::Relaxed)
        + writer.frame_failures(0)
        + writer.frame_failures(1);
    let final_state = object(vec![
        (
            "status",
            Value::Str(
                if !closed {
                    "error"
                } else if stopped {
                    "stopped"
                } else {
                    "completed"
                }
                .into(),
            ),
        ),
        ("backend", Value::Str("rust".into())),
        (
            "data_dir",
            Value::Str(data_path.to_string_lossy().into_owned()),
        ),
        ("pid", Value::Int(pid)),
        (
            "elapsed_time",
            Value::Float(if stopped { elapsed_s } else { duration }),
        ),
        ("duration", Value::Float(duration)),
        (
            "progress",
            Value::Float(if closed && !stopped { 1.0 } else { 0.0 }),
        ),
        ("imu_count", Value::Int(writer.imu_count() as i64)),
        ("mag_count", Value::Int(writer.mag_count() as i64)),
        ("bmp_count", Value::Int(writer.bmp_count() as i64)),
        ("gps_count", Value::Int(writer.gps_count() as i64)),
        ("board_count", Value::Int(writer.board_count() as i64)),
        ("frame_m_count", Value::Int(writer.frame_written(0) as i64)),
        ("frame_t_count", Value::Int(writer.frame_written(1) as i64)),
        (
            "frames_dropped",
            Value::Int(total_dropped as i64),
        ),
        (
            "frames_queue_dropped",
            Value::Int(metrics.queue_drops.load(Ordering::Relaxed) as i64),
        ),
        (
            "sensors_dropped",
            Value::Int(metrics.sensors_dropped.load(Ordering::Relaxed) as i64),
        ),
        (
            "errors",
            Value::Array(match close_error {
                Some(error) => vec![Value::Str(error)],
                None => Vec::new(),
            }),
        ),
    ]);
    let _ = ipc.save_state(&final_state);
    let history = object(vec![
        ("Timestamp", Value::Int(now_ns())),
        ("Backend", Value::Str("rust".into())),
        (
            "Data Dir",
            Value::Str(data_path.to_string_lossy().into_owned()),
        ),
        ("Duration", Value::Float(duration)),
        ("IMU Samples", Value::Int(writer.imu_count() as i64)),
        ("Mag Samples", Value::Int(writer.mag_count() as i64)),
        ("BMP Samples", Value::Int(writer.bmp_count() as i64)),
        ("Board Samples", Value::Int(writer.board_count() as i64)),
        ("GPS Points", Value::Int(writer.gps_count() as i64)),
        (
            "Frames",
            Value::Int((writer.frame_written(0) + writer.frame_written(1)) as i64),
        ),
        (
            "Frames Dropped",
            Value::Int(total_dropped as i64),
        ),
        (
            "Sensors Dropped",
            Value::Int(metrics.sensors_dropped.load(Ordering::Relaxed) as i64),
        ),
    ]);
    if let Err(error) = ipc.append_history(history) {
        eprintln!("edgesyncdaq-rs: {error}");
    }
    if ipc.load_pid() == Some(pid) {
        ipc.clear_pid();
    }
    if closed {
        0
    } else {
        1
    }
}

fn main() {
    let code = run();
    std::process::exit(code);
}
