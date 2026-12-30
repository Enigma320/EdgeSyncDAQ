//! Unit and golden-vector tests for the Rust acquisition daemon.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_ulong, c_void};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crate::basler::ClockOffsetEstimator;
use crate::board::BoardHandler;
use crate::config::CpuSchedulingConfig;
use crate::encoder::FrameEncoder;
use crate::frame::FramePacket;
use crate::gps::{
    build_ubx_frame, build_ubx_ram_config, find_ubx_frames, parse_nmea_gga, parse_ubx_nav_pvt,
    ubx_checksum, UBX_CLASS_CFG, UBX_CLASS_NAV, UBX_CFG_MSG_ID, UBX_CFG_PRT_ID, UBX_CFG_RATE_ID,
    UBX_NAV_PVT_ID,
};
use crate::json::Value;
use crate::metrics::{note_frame_drop, note_queue_drop, Metrics};
use crate::slab_pool::SlabPool;
use crate::spi0::{
    ak8963_scale, bmp280_compensate, decode_mpu_axes, parse_ak8963_sample, BmpCalibration,
};
use crate::spsc::Spsc;
use crate::state_ipc::StateIpc;
use crate::writer::{BmpRow, BoardRow, DataWriter, GpsRow, ImuRow, MagRow};

extern "C" {
    fn tjInitDecompress() -> *mut c_void;
    fn tjDecompressHeader3(
        handle: *mut c_void,
        jpeg_buf: *const u8,
        jpeg_size: c_ulong,
        width: *mut c_int,
        height: *mut c_int,
        subsamp: *mut c_int,
        colorspace: *mut c_int,
    ) -> c_int;
    fn tjDestroy(handle: *mut c_void) -> c_int;
}

fn temp_dir(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "edgesyncdaq_rs_test_{}_{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).expect("create temp directory");
    path
}

fn object(entries: Vec<(&str, Value)>) -> Value {
    let mut map = BTreeMap::new();
    for (key, value) in entries {
        map.insert(key.into(), value);
    }
    Value::Object(map)
}

fn near(left: f64, right: f64, tolerance: f64) -> bool {
    (left - right).abs() <= tolerance
}

fn check_summary_schema(summary: &Value) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../summary_schema.json");
    let schema = Value::parse(&fs::read_to_string(path).expect("read summary schema"))
        .expect("parse summary schema");
    assert_eq!(
        summary.get("schema_version").and_then(Value::as_str),
        schema.get("schema_version").and_then(Value::as_str)
    );
    let keys = |value: &Value| -> Vec<String> {
        value
            .as_object()
            .map(|map| map.keys().cloned().collect())
            .unwrap_or_default()
    };
    let mut expected_top: Vec<String> = schema
        .get("top_level")
        .and_then(Value::as_array)
        .expect("top level schema")
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    expected_top.sort();
    assert_eq!(keys(summary), expected_top);
    let sections = schema
        .get("sections")
        .and_then(Value::as_object)
        .expect("summary sections schema");
    for (path, expected) in sections {
        let mut node = Some(summary);
        for part in path.split('.') {
            node = node.and_then(|value| value.get(part));
        }
        let node = node.unwrap_or_else(|| panic!("missing summary section {path}"));
        let mut expected_keys: Vec<String> = expected
            .as_array()
            .expect("section keys")
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        expected_keys.sort();
        assert_eq!(keys(node), expected_keys, "section {path} keys differ");
    }
}

fn put_u16_le(buffer: &mut [u8], offset: usize, value: u16) {
    buffer[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32_le(buffer: &mut [u8], offset: usize, value: u32) {
    buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn make_sensor_calibration() -> BmpCalibration {
    BmpCalibration {
        dig_t1: 27504,
        dig_t2: 26435,
        dig_t3: -1000,
        dig_p1: 36477,
        dig_p2: -10685,
        dig_p3: 3024,
        dig_p4: 2855,
        dig_p5: 14074,
        dig_p6: -7,
        dig_p7: 15500,
        dig_p8: -14600,
        dig_p9: 6000,
    }
}

#[test]
fn test_json_roundtrip() {
    let text = r#"{"a":[1,2.5,true,null,"x\n\"y\""],"b":{"c":-3}}"#;
    let value = Value::parse(text).expect("parse json");
    assert_eq!(value.get("a").and_then(Value::as_array).map(|items| items.len()), Some(5));
    let reparsed = Value::parse(&value.stringify()).expect("reparse compact");
    assert_eq!(value, reparsed);
    let pretty = Value::parse(&value.stringify_pretty()).expect("reparse pretty");
    assert_eq!(value, pretty);
    assert!(Value::parse("{bad").is_err());
}

#[test]
fn test_config_presets() {
    for name in crate::config::CPU_PRESETS {
        let config = CpuSchedulingConfig::build_preset(name).expect("preset");
        assert_eq!(config.handlers.len(), 12);
        assert!(config.find("basler_grab").is_some());
        assert!(config.find("frame_writer").is_some());
    }
    let hybrid = CpuSchedulingConfig::build_preset("hybrid_recommended").expect("hybrid");
    let imu = hybrid.find("imu").expect("imu affinity");
    assert_eq!(imu.cores, vec![1]);
    assert_eq!(imu.priority, 80);
    assert_eq!(imu.policy.as_str(), "FIFO");
    let encode = hybrid.find("basler_encode").expect("encode affinity");
    assert_eq!(encode.cores, vec![3]);
    assert_eq!(encode.policy.as_str(), "RR");
    assert_eq!(hybrid.find("sensor_writer").expect("writer").policy.as_str(), "OTHER");
    let parsed = CpuSchedulingConfig::from_json(&hybrid.to_json()).expect("roundtrip");
    assert_eq!(parsed.to_json(), hybrid.to_json());
    assert!(CpuSchedulingConfig::build_preset("turbo").is_err());
    let invalid = Value::parse(
        r#"{"preset":"hybrid_recommended","handlers":{"imu":{"cores":[4],"policy":"FIFO","priority":80}}}"#,
    )
    .expect("parse");
    assert!(CpuSchedulingConfig::from_json(&invalid).is_err());
    let custom = Value::parse(
        r#"{"preset":"custom","handlers":{"gps":{"cores":[2],"policy":"FIFO","priority":60}}}"#,
    )
    .expect("parse");
    let parsed = CpuSchedulingConfig::from_json(&custom).expect("custom");
    assert_eq!(parsed.handlers.len(), 12);
    assert_eq!(parsed.find("gps").expect("gps").cores, vec![2]);
    assert_eq!(parsed.find("gps").expect("gps").priority, 60);
}

#[test]
fn test_cpu_memory_lock_disabled() {
    let (locked, message) = crate::cpu_affinity::lock_process_memory(false, 1024).expect("lock");
    assert!(!locked);
    assert!(message.contains("disabled"));
}

#[test]
fn test_spsc() {
    let queue: Spsc<u64> = Spsc::new(64);
    assert!(queue.is_empty());
    for value in 0..64 {
        assert!(queue.try_push(value).is_ok());
    }
    assert_eq!(queue.len(), 64);
    assert!(queue.try_push(999).is_err());
    for value in 0..64 {
        assert_eq!(queue.try_pop(), Some(value));
    }
    assert!(queue.try_pop().is_none());
    assert!(std::mem::align_of::<Spsc<u64>>() >= 64);

    let threaded: Spsc<u64> = Spsc::new(128);
    let ok = AtomicBool::new(true);
    const ITEMS: u64 = 100_000;
    thread::scope(|scope| {
        scope.spawn(|| {
            for index in 0..ITEMS {
                while threaded.try_push(index).is_err() {
                    thread::yield_now();
                }
            }
        });
        scope.spawn(|| {
            for index in 0..ITEMS {
                let mut value = None;
                while value.is_none() {
                    value = threaded.try_pop();
                    if value.is_none() {
                        thread::yield_now();
                    }
                }
                if value != Some(index) {
                    ok.store(false, Ordering::Relaxed);
                }
            }
        });
    });
    assert!(ok.load(Ordering::Relaxed));
    assert!(threaded.is_empty());
}

#[test]
fn test_slab_pool() {
    let pool = SlabPool::new(5000, 4).expect("pool");
    assert_eq!(pool.slot_size(), 8192);
    assert_eq!(pool.free_count(), 4);
    let mut slots = Vec::new();
    for _ in 0..4 {
        let slot = pool.acquire().expect("slot");
        assert_eq!(slot.as_ptr() as usize % 4096, 0);
        assert_eq!(slot.as_slice()[0], 0);
        slots.push(slot);
    }
    assert_eq!(pool.free_count(), 0);
    assert!(pool.acquire().is_none());
    drop(slots);
    assert_eq!(pool.free_count(), 4);
    assert!(SlabPool::new(0, 0).is_err());
}

#[test]
fn test_state_ipc() {
    let dir = temp_dir("state");
    let ipc = StateIpc::new(dir.join("state"));
    ipc.ensure_directories().expect("dirs");
    ipc.save_pid(4321).expect("save pid");
    assert_eq!(ipc.load_pid(), Some(4321));
    ipc.clear_pid();
    assert_eq!(ipc.load_pid(), None);

    let state = object(vec![
        ("status", Value::Str("running".into())),
        ("imu_count", Value::Int(7)),
    ]);
    ipc.save_state(&state).expect("save state");
    let loaded = ipc.load_state();
    assert_eq!(loaded.get("status").and_then(Value::as_str), Some("running"));
    assert_eq!(loaded.get("imu_count").and_then(Value::as_i64), Some(7));
    assert!(loaded.get("last_update").is_some());

    for index in 0..60 {
        ipc.append_history(object(vec![("index", Value::Int(index))]))
            .expect("history");
    }
    let history = ipc.load_history();
    let items = history.as_array().expect("array");
    assert_eq!(items.len(), 50);
    assert_eq!(items[0].get("index").and_then(Value::as_i64), Some(10));
    assert_eq!(items[49].get("index").and_then(Value::as_i64), Some(59));

    ipc.write_json_atomic(
        &ipc.commands_dir().join("cmd_200_b.json"),
        &object(vec![
            ("id", Value::Str("b".into())),
            ("type", Value::Str("stop".into())),
        ]),
        true,
    )
    .expect("command b");
    ipc.write_json_atomic(
        &ipc.commands_dir().join("cmd_100_a.json"),
        &object(vec![
            ("id", Value::Str("a".into())),
            ("type", Value::Str("start".into())),
        ]),
        true,
    )
    .expect("command a");
    let commands = ipc.poll_commands();
    assert_eq!(commands.len(), 2);
    assert_eq!(commands[0].get("id").and_then(Value::as_str), Some("a"));
    assert_eq!(commands[1].get("id").and_then(Value::as_str), Some("b"));
    assert!(ipc
        .commands_dir()
        .join("processed")
        .join("cmd_100_a.json")
        .exists());
    assert!(ipc.poll_commands().is_empty());

    fs::write(ipc.state_file(), "{not-json").expect("corrupt state");
    assert_eq!(ipc.load_state().get("status").and_then(Value::as_str), Some("idle"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_mpu_golden() {
    let bytes: [u8; 12] = [
        0x08, 0x00, 0xF8, 0x00, 0x00, 0x00, 0x06, 0x68, 0xF9, 0x98, 0x00, 0x00,
    ];
    let sample = decode_mpu_axes(&bytes);
    assert!(near(sample.ax, 1.0, 1e-12));
    assert!(near(sample.ay, -1.0, 1e-12));
    assert!(near(sample.az, 0.0, 1e-12));
    assert!(near(sample.gx, 100.0, 1e-12));
    assert!(near(sample.gy, -100.0, 1e-12));
    assert!(near(sample.gz, 0.0, 1e-12));
}

#[test]
fn test_ak8963_golden() {
    let unit = ak8963_scale([128, 128, 128]);
    assert!(near(unit[0], 1.0, 1e-12));
    let scale = ak8963_scale([200, 56, 128]);
    assert!(near(scale[0], ((200.0 - 128.0) * 0.5) / 128.0 + 1.0, 1e-12));
    assert!(near(scale[1], ((56.0 - 128.0) * 0.5) / 128.0 + 1.0, 1e-12));
    let good = [0x01, 0x64, 0x00, 0x9C, 0xFF, 0xE8, 0x03, 0x00];
    let sample = parse_ak8963_sample(&good, [128, 128, 128]).expect("sample");
    assert!(near(sample.x_ut, 15.0, 1e-9));
    assert!(near(sample.y_ut, -15.0, 1e-9));
    assert!(near(sample.z_ut, 150.0, 1e-9));
    let no_drdy = [0x00, 0x64, 0x00, 0x9C, 0xFF, 0xE8, 0x03, 0x00];
    assert!(parse_ak8963_sample(&no_drdy, [128, 128, 128]).is_none());
    let overflow = [0x01, 0x64, 0x00, 0x9C, 0xFF, 0xE8, 0x03, 0x08];
    assert!(parse_ak8963_sample(&overflow, [128, 128, 128]).is_none());
}

#[test]
fn test_bmp280_bosch_vector() {
    let calibration = make_sensor_calibration();
    let result = bmp280_compensate(519_888, 415_148, &calibration);
    assert!(near(result.temperature_c, 25.082_477_930_816_82, 1e-9));
    assert!(near(result.pressure_hpa, 1_005.912_730_418_531_2, 1e-9));

    let mut raw = [0u8; 24];
    put_u16_le(&mut raw, 0, 27504);
    put_u16_le(&mut raw, 2, 26435u16);
    put_u16_le(&mut raw, 4, (-1000i16) as u16);
    put_u16_le(&mut raw, 6, 36477);
    put_u16_le(&mut raw, 8, (-10685i16) as u16);
    put_u16_le(&mut raw, 10, 3024u16);
    put_u16_le(&mut raw, 12, 2855u16);
    put_u16_le(&mut raw, 14, 14074u16);
    put_u16_le(&mut raw, 16, (-7i16) as u16);
    put_u16_le(&mut raw, 18, 15500u16);
    put_u16_le(&mut raw, 20, (-14600i16) as u16);
    put_u16_le(&mut raw, 22, 6000u16);
    let parsed = BmpCalibration::from_bytes(&raw).expect("calibration");
    assert_eq!(parsed, calibration);
    assert!(BmpCalibration::from_bytes(&raw[..23]).is_none());
}

#[test]
fn test_nmea_golden() {
    let sentence = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47";
    let fix = parse_nmea_gga(sentence).expect("nmea");
    assert!(near(fix.latitude, 48.0 + 7.038 / 60.0, 1e-9));
    assert!(near(fix.longitude, 11.0 + 31.0 / 60.0, 1e-9));
    assert_eq!(fix.gps_qual, 1);
    assert_eq!(fix.num_sats, 8);
    assert!(near(fix.horizontal_dil, 0.9, 1e-12));
    assert!(near(fix.altitude, 545.4, 1e-12));
    assert_eq!(fix.altitude_units, 'M');
    assert!(near(fix.time_of_day_s, 12.0 * 3600.0 + 35.0 * 60.0 + 19.0, 1e-9));
    let bad = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*48";
    assert!(parse_nmea_gga(bad).is_none());
    assert!(parse_nmea_gga("not-a-sentence").is_none());
}

#[test]
fn test_ubx_golden() {
    let body = [0x01u8, 0x07, 0x04, 0x00, 0x11, 0x22, 0x33, 0x44];
    assert_eq!(ubx_checksum(&body), (0xB6, 0xA5));
    let built = build_ubx_frame(0x01, 0x07, &body[4..]);
    assert_eq!(built.len(), 12);
    assert_eq!(built[0], 0xB5);
    assert_eq!(built[1], 0x62);

    let mut payload = [0u8; 92];
    put_u32_le(&mut payload, 0, 1000);
    put_u16_le(&mut payload, 4, 2026);
    payload[6] = 12;
    payload[7] = 29;
    payload[8] = 12;
    payload[9] = 0;
    payload[10] = 0;
    payload[11] = 0x07;
    put_u32_le(&mut payload, 12, 15_000_000);
    put_u32_le(&mut payload, 16, 500_000_000);
    payload[20] = 3;
    payload[23] = 10;
    put_u32_le(&mut payload, 24, 510_000_000);
    put_u32_le(&mut payload, 28, 350_000_000);
    put_u32_le(&mut payload, 32, 125_000);
    put_u32_le(&mut payload, 36, 120_000);
    put_u32_le(&mut payload, 40, 2500);
    put_u32_le(&mut payload, 44, 4000);
    put_u32_le(&mut payload, 48, 10);
    put_u32_le(&mut payload, 52, (-20i32) as u32);
    put_u32_le(&mut payload, 56, 0);
    put_u32_le(&mut payload, 76, 110);
    let rx_ts = 1_798_545_601_000_000_000i64;
    let fix = parse_ubx_nav_pvt(&payload, rx_ts, 5.0).expect("fix");
    assert!(near(fix.latitude, 35.0, 1e-12));
    assert!(near(fix.longitude, 51.0, 1e-12));
    assert!(near(fix.altitude, 120.0, 1e-12));
    assert_eq!(fix.num_sats, 10);
    assert_eq!(fix.gps_qual, 3);
    assert!(near(fix.horizontal_dil, 1.1, 1e-12));
    assert!(near(fix.pdop, 1.1, 1e-12));
    assert_eq!(fix.t_acc_ns, 15_000_000);
    assert_eq!(fix.h_acc_mm, 2500);
    assert_eq!(fix.v_acc_mm, 4000);
    assert!(near(fix.vel_n_mps, 0.01, 1e-12));
    assert!(near(fix.vel_e_mps, -0.02, 1e-12));
    assert!(near(fix.vel_d_mps, 0.0, 1e-12));
    assert!(fix.utc_valid);
    assert_eq!(fix.utc_ns, 1_798_545_600_500_000_000);
    let skewed = parse_ubx_nav_pvt(&payload, 1_798_545_700_000_000_000, 5.0).expect("skewed");
    assert!(!skewed.utc_valid);
    assert!(parse_ubx_nav_pvt(&payload[..91], rx_ts, 5.0).is_none());

    let frame = build_ubx_frame(UBX_CLASS_NAV, UBX_NAV_PVT_ID, &payload);
    let mut stream: Vec<u8> = vec![0x00, 0xB5, 0x62, 0x01, 0x07, 0xFF, 0xFF];
    stream.extend_from_slice(&frame);
    stream.extend_from_slice(&[0xB5, 0x62]);
    let (frames, remainder) = find_ubx_frames(&stream);
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].payload.len(), 92);
    assert_eq!(remainder.len(), 2);

    let config = build_ubx_ram_config(115_200, 5, 0x01);
    let (config_frames, _) = find_ubx_frames(&config);
    assert_eq!(config_frames.len(), 3);
    assert_eq!(config_frames[0].msg_class, UBX_CLASS_CFG);
    assert_eq!(config_frames[0].msg_id, UBX_CFG_PRT_ID);
    assert_eq!(config_frames[1].msg_id, UBX_CFG_RATE_ID);
    assert_eq!(config_frames[2].msg_id, UBX_CFG_MSG_ID);
    for frame in &config_frames {
        assert!(!(frame.msg_class == UBX_CLASS_CFG && frame.msg_id == 0x09));
    }
}

#[test]
fn test_board_hil_estimator_and_encoder() {
    let sample = BoardHandler::hil_sample(1_000_000_000, 0);
    let masked = crate::board::apply_flags(sample.clone(), false, false);
    assert_eq!(masked.temp_c, 0.0);
    assert_eq!(masked.cpu_util, 0.0);
    assert_eq!(masked.per_core, [0.0; 4]);
    assert_eq!(masked.cpu_freq_mhz, 0.0);
    assert_eq!(masked.throttled, "0x0");
    assert_eq!(masked.iowait, 0.0);
    assert_eq!(masked.dirty_kb, 0);
    assert_eq!(masked.writeback_kb, 0);
    let temp_only = crate::board::apply_flags(sample.clone(), true, false);
    assert!(near(temp_only.temp_c, sample.temp_c, 1e-12));
    assert_eq!(temp_only.cpu_util, 0.0);
    let cpu_only = crate::board::apply_flags(sample.clone(), false, true);
    assert_eq!(cpu_only.temp_c, 0.0);
    assert_eq!(cpu_only.per_core, sample.per_core);
    assert!(near(sample.temp_c, 44.0, 1e-9));
    assert_eq!(sample.per_core, [8.5, 9.0, 7.5, 8.0]);
    assert_eq!(sample.throttled, "0x0");

    let mut estimator = ClockOffsetEstimator::new();
    assert_eq!(estimator.estimate_ns(), None);
    assert_eq!(estimator.observe(500), 500);
    assert_eq!(estimator.observe(300), 300);
    assert_eq!(estimator.observe(700), 300);
    assert_eq!(estimator.observations(), 3);
    estimator.reset();
    assert_eq!(estimator.estimate_ns(), None);

    let raw_pool = SlabPool::new(64 * 1024, 4).expect("raw pool");
    let encoded_pool = SlabPool::new(64 * 1024, 4).expect("encoded pool");
    let mut encoder = FrameEncoder::new(75).expect("encoder");

    let mut raw_slot = raw_pool.acquire().expect("slot");
    for (index, byte) in raw_slot.as_mut_slice().iter_mut().enumerate() {
        *byte = ((index * 37) % 256) as u8;
    }
    let mut raw = FramePacket::new(0, 32, 24, 1_700_000_000_000_000_000, raw_slot);
    raw.payload_size = 32 * 24;
    let encoded = encoder.encode(&raw, &encoded_pool).expect("jpeg");
    assert_eq!(&encoded.data_slice()[..2], &[0xFF, 0xD8]);
    // SAFETY: tjInitDecompress returns a valid decompressor handle or null.
    let decompressor = unsafe { tjInitDecompress() };
    assert!(!decompressor.is_null());
    let mut width = 0;
    let mut height = 0;
    let mut subsampling = 0;
    let mut colorspace = 0;
    // SAFETY: all pointers are valid and the JPEG buffer/size come from encode.
    let rc = unsafe {
        tjDecompressHeader3(
            decompressor,
            encoded.data_slice().as_ptr(),
            encoded.payload_size as c_ulong,
            &mut width,
            &mut height,
            &mut subsampling,
            &mut colorspace,
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(width, 32);
    assert_eq!(height, 24);
    // SAFETY: decompressor was initialized by tjInitDecompress and is destroyed once.
    unsafe {
        tjDestroy(decompressor);
    }
    drop(encoded);
    drop(raw);

    let mut thermal_slot = raw_pool.acquire().expect("thermal slot");
    for (index, byte) in thermal_slot.as_mut_slice().iter_mut().enumerate() {
        *byte = ((index * 11) % 256) as u8;
    }
    let mut thermal = FramePacket::new(1, 16, 8, 1_700_000_000_000_000_000, thermal_slot);
    thermal.mono16 = true;
    thermal.payload_size = 16 * 8 * 2;
    let png = encoder.encode(&thermal, &encoded_pool).expect("png");
    let png_bytes = png.data_slice();
    assert_eq!(&png_bytes[..8], &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
    assert_eq!(&png_bytes[16..24], &[0, 0, 0, 16, 0, 0, 0, 8]);
    assert_eq!(png_bytes[24], 16);
    assert_eq!(png_bytes[25], 0);
    drop(png);
    drop(thermal);

    let mut mjpeg_slot = raw_pool.acquire().expect("mjpeg slot");
    let marker = [0xFFu8, 0xD8, 1, 2, 3, 4, 0xFF];
    mjpeg_slot.as_mut_slice()[..marker.len()].copy_from_slice(&marker);
    let mut mjpeg = FramePacket::new(1, 4, 4, 1_700_000_000_000_000_000, mjpeg_slot);
    mjpeg.mjpeg = true;
    mjpeg.payload_size = marker.len();
    let pass = encoder.encode(&mjpeg, &encoded_pool).expect("pass");
    assert!(pass.mjpeg);
    assert_eq!(pass.data_slice(), &marker);
    drop(pass);
    drop(mjpeg);
}

fn make_writer_frame(
    pool: &SlabPool,
    cam_id: i32,
    width: u32,
    height: u32,
    mono16: bool,
    ts_ns: i64,
) -> FramePacket {
    let bytes = width as usize * height as usize * if mono16 { 2 } else { 1 };
    let mut slot = pool.acquire().expect("frame slot");
    for (index, byte) in slot.as_mut_slice()[..bytes].iter_mut().enumerate() {
        *byte = ((index * 13) % 256) as u8;
    }
    let mut packet = FramePacket::new(cam_id, width, height, ts_ns, slot);
    packet.payload_size = bytes;
    packet.mono16 = mono16;
    packet.delta_ns = 1_000_000;
    packet.delivery_ns = 500_000;
    packet
}

#[test]
fn test_writer_directory_and_blob() {
    let dir = temp_dir("writer_dir");
    let pool = SlabPool::new(32 * 1024, 4).expect("pool");
    let config = object(vec![
        ("frame_storage", Value::Str("directory".into())),
        ("hil_seed", Value::Int(12345)),
    ]);
    let scheduling = object(vec![("preset", Value::Str("hybrid_recommended".into()))]);
    let mut writer = DataWriter::open(&dir, "directory").expect("open");
    writer
        .write_imu(&ImuRow {
            ts_ns: 1_000_000_000,
            ax: 0.1,
            ay: 0.2,
            az: 1.0,
            gx: 0.0,
            gy: 0.0,
            gz: 0.0,
            latency_s: 0.001,
        })
        .expect("imu");
    writer
        .write_mag(&MagRow {
            ts_ns: 1_000_000_000,
            mx_ut: 20.0,
            my_ut: -10.0,
            mz_ut: 42.0,
            latency_s: 0.0001,
        })
        .expect("mag");
    writer
        .write_bmp(&BmpRow {
            ts_ns: 1_000_000_000,
            temp_c: 24.5,
            pressure_hpa: 1013.25,
            latency_s: 0.0005,
        })
        .expect("bmp");
    writer
        .write_gps(&GpsRow {
            ts_ns: 1_000_000_000,
            latitude: 35.0,
            longitude: 51.0,
            altitude: 120.0,
            altitude_units: 'M',
            num_sats: 10,
            gps_qual: 1,
            horizontal_dil: 0.9,
            rx_ts_ns: 1_000_000_000,
            utc_ns: 1_700_000_700_000_000_000,
            t_acc_ns: 15_000_000,
            h_acc_mm: 2500,
            v_acc_mm: 4000,
            pdop: 1.1,
            vel_n_mps: 0.01,
            vel_e_mps: -0.02,
            vel_d_mps: 0.0,
        })
        .expect("gps");
    writer
        .write_board(&BoardRow {
            ts_ns: 1_000_000_000,
            temp_c: 45.0,
            cpu_util: 32.0,
            per_core: [8.5, 9.0, 7.5, 8.0],
            cpu_freq_mhz: 1500.0,
            throttled: "0x0".into(),
            iowait: 0.1,
            dirty_kb: 1,
            writeback_kb: 2,
        })
        .expect("board");
    writer
        .write_frame(make_writer_frame(&pool, 0, 16, 16, false, 2_000_000_000))
        .expect("late frame");
    writer
        .write_frame(make_writer_frame(&pool, 0, 16, 16, false, 1_000_000_000))
        .expect("early frame");
    writer
        .write_frame(make_writer_frame(&pool, 1, 16, 8, true, 1_500_000_000))
        .expect("thermal frame");
    writer
        .close(&config, &scheduling, 1.0, 500_000_000, 3_000_000_000, 12345, 50000, 5.0, 0.0)
        .expect("close");

    assert!(fs::read_to_string(dir.join("imu.csv"))
        .expect("imu csv")
        .starts_with("ts_ns,ax,ay,az,gx,gy,gz,latency_s\n"));
    assert!(fs::read_to_string(dir.join("mag.csv"))
        .expect("mag csv")
        .starts_with("ts_ns,mx_uT,my_uT,mz_uT,latency_s\n"));
    assert!(fs::read_to_string(dir.join("bmp.csv"))
        .expect("bmp csv")
        .starts_with("ts_ns,temp,pressure,latency_s\n"));
    assert!(fs::read_to_string(dir.join("gps.csv"))
        .expect("gps csv")
        .starts_with("ts_ns,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil,rx_ts_ns,utc_ns,t_acc_ns,h_acc_mm,v_acc_mm,pdop,vel_n_mps,vel_e_mps,vel_d_mps\n"));
    assert!(fs::read_to_string(dir.join("board.csv"))
        .expect("board csv")
        .starts_with("ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,iowait,dirty_kb,writeback_kb\n"));
    let camera = fs::read_to_string(dir.join("camera.csv")).expect("camera csv");
    assert!(camera.starts_with("cam_id,ts_ns,delta,is_outlier,delivery_ns\n"));
    let early = camera.find("0,1000000000,").expect("early row");
    let late = camera.find("0,2000000000,").expect("late row");
    assert!(early < late);
    assert!(dir.join("frame_m").join("1000000000.jpg").exists());
    assert!(dir.join("frame_m").join("2000000000.jpg").exists());
    assert!(dir.join("frame_t").join("1500000000.png").exists());
    let summary = Value::parse(&fs::read_to_string(dir.join("record_summary.json")).expect("summary"))
        .expect("summary json");
    check_summary_schema(&summary);
    assert_eq!(
        summary.get("schema_version").and_then(Value::as_str),
        Some("edgesyncdaq.session.v2")
    );
    assert_eq!(
        summary
            .get("sensors")
            .and_then(|value| value.get("imu_count"))
            .and_then(Value::as_i64),
        Some(1)
    );
    assert_eq!(
        summary
            .get("frames")
            .and_then(|value| value.get("basler_written"))
            .and_then(Value::as_i64),
        Some(2)
    );
    assert_eq!(
        summary
            .get("frames")
            .and_then(|value| value.get("reconciliation"))
            .and_then(|value| value.get("ok"))
            .and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        summary
            .get("manifest")
            .and_then(|value| value.get("schema_version"))
            .and_then(Value::as_str),
        Some("edgesyncdaq.session.v2")
    );
    assert_eq!(
        summary
            .get("dry_run")
            .and_then(|value| value.get("simulated"))
            .and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        summary
            .get("manifest")
            .and_then(|value| value.get("hardware"))
            .and_then(|value| value.get("simulated"))
            .and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        summary
            .get("hil_simulation")
            .and_then(|value| value.get("deterministic"))
            .and_then(Value::as_bool),
        Some(false)
    );
    let _ = fs::remove_dir_all(&dir);

    let blob_dir = temp_dir("writer_blob");
    let blob_config = object(vec![
        ("frame_storage", Value::Str("blob".into())),
        ("hil_seed", Value::Int(1)),
    ]);
    let blob_scheduling = object(vec![("preset", Value::Str("unpinned".into()))]);
    let mut writer = DataWriter::open(&blob_dir, "blob").expect("open blob");
    writer.set_sensor_drops(3);
    writer.set_queue_drops(2);
    writer.set_frame_drops(1, 2);
    writer
        .write_frame(make_writer_frame(&pool, 0, 16, 16, false, 1_000_000_000))
        .expect("blob frame");
    writer
        .write_frame(make_writer_frame(&pool, 1, 16, 8, true, 1_500_000_000))
        .expect("blob thermal");
    writer
        .close(&blob_config, &blob_scheduling, 1.0, 0, 2_000_000_000, 1, 50_000, 5.0, 0.0)
        .expect("close blob");
    let camera = fs::read_to_string(blob_dir.join("camera.csv")).expect("blob csv");
    assert!(camera
        .starts_with("cam_id,ts_ns,delta,is_outlier,delivery_ns,byte_offset,byte_length\n"));
    let blob_summary = Value::parse(
        &fs::read_to_string(blob_dir.join("record_summary.json")).expect("blob summary"),
    )
    .expect("blob summary json");
    assert_eq!(
        blob_summary
            .get("frames")
            .and_then(|value| value.get("queue_dropped"))
            .and_then(Value::as_i64),
        Some(2)
    );
    assert_eq!(
        blob_summary
            .get("frames")
            .and_then(|value| value.get("dropped"))
            .and_then(Value::as_i64),
        Some(3)
    );
    assert_eq!(
        blob_summary
            .get("frames")
            .and_then(|value| value.get("reconciliation"))
            .and_then(|value| value.get("unaccounted"))
            .and_then(Value::as_i64),
        Some(0)
    );
    assert_eq!(
        blob_summary
            .get("frames")
            .and_then(|value| value.get("reconciliation"))
            .and_then(|value| value.get("ok"))
            .and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        blob_summary
            .get("data_quality")
            .and_then(|value| value.get("frames_dropped"))
            .and_then(Value::as_i64),
        Some(3)
    );
    assert_eq!(
        blob_summary
            .get("data_quality")
            .and_then(|value| value.get("frames_queue_dropped"))
            .and_then(Value::as_i64),
        Some(2)
    );
    assert_eq!(
        blob_summary
            .get("data_quality")
            .and_then(|value| value.get("sensors_dropped"))
            .and_then(Value::as_i64),
        Some(3)
    );
    assert_eq!(
        blob_summary
            .get("hil_simulation")
            .and_then(|value| value.get("sensors_dropped"))
            .and_then(Value::as_i64),
        Some(3)
    );
    assert_eq!(
        fs::metadata(blob_dir.join("basler_frames.bin"))
            .expect("basler blob")
            .len(),
        256
    );
    assert_eq!(
        fs::metadata(blob_dir.join("lwir_frames.bin"))
            .expect("lwir blob")
            .len(),
        256
    );
    let _ = fs::remove_dir_all(&blob_dir);
}

#[test]
fn test_drop_helpers() {
    let metrics = Metrics::default();
    note_frame_drop(&metrics);
    note_queue_drop(&metrics);
    assert_eq!(metrics.frames_dropped.load(Ordering::Relaxed), 2);
    assert_eq!(metrics.queue_drops.load(Ordering::Relaxed), 1);
}

#[test]
fn test_frame_and_lwir_hil() {
    let pool = SlabPool::new(64 * 1024, 4).expect("pool");
    let mut basler = crate::basler::BaslerHandler::make_hil_frame(
        0,
        32,
        24,
        12345,
        1_700_000_000_000_000_000,
        &pool,
    )
    .expect("basler hil");
    basler.delta_ns = 33_333_333;
    assert_eq!(basler.payload_size, 32 * 24);
    assert_eq!(basler.slot.as_ref().expect("slot").as_ptr() as usize % 4096, 0);
    let lwir = crate::lwir::LwirHandler::make_hil_frame(
        0,
        32,
        24,
        12345,
        1_700_000_000_000_000_000,
        &pool,
    )
    .expect("lwir hil");
    assert!(lwir.mono16);
    assert_eq!(lwir.payload_size, 32 * 24 * 2);
}
