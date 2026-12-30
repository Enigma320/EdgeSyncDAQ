//! GNSS protocols: NMEA GGA, UBX-NAV-PVT, and RAM-only UBX configuration.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, IntoRawFd, RawFd};

use crate::error::{DaqError, Result};

/// UBX sync byte one.
pub const UBX_SYNC_1: u8 = 0xB5;
/// UBX sync byte two.
pub const UBX_SYNC_2: u8 = 0x62;
/// UBX NAV class identifier.
pub const UBX_CLASS_NAV: u8 = 0x01;
/// UBX-NAV-PVT message identifier.
pub const UBX_NAV_PVT_ID: u8 = 0x07;
/// UBX CFG class identifier.
pub const UBX_CLASS_CFG: u8 = 0x06;
/// UBX-CFG-PRT message identifier (RAM-only port configuration).
pub const UBX_CFG_PRT_ID: u8 = 0x00;
/// UBX-CFG-RATE message identifier (RAM-only rate configuration).
pub const UBX_CFG_RATE_ID: u8 = 0x08;
/// UBX-CFG-MSG message identifier (RAM-only message configuration).
pub const UBX_CFG_MSG_ID: u8 = 0x01;
/// Required UBX-NAV-PVT payload length.
pub const UBX_NAV_PVT_LENGTH: usize = 92;
/// Maximum accepted UBX payload length.
pub const UBX_MAX_PAYLOAD: usize = 8192;

const B9600: u32 = 13;
const B38400: u32 = 15;
const B57600: u32 = 4097;
const B115200: u32 = 4098;
const CS8: u32 = 0x30;
const CLOCAL: u32 = 0x800;
const CREAD: u32 = 0x80;
const PARENB: u32 = 0x100;
const PARODD: u32 = 0x200;
const CSTOPB: u32 = 0x40;
const CRTSCTS: u32 = 0x8000_0000;
const IXON: u32 = 0x400;
const IXOFF: u32 = 0x1000;
const IXANY: u32 = 0x800;
const TCSANOW: i32 = 0;
const TCIOFLUSH: i32 = 0;
const F_GETFL: i32 = 3;
const F_SETFL: i32 = 4;
const O_NONBLOCK: i32 = 0x800;
const POLLIN: i16 = 0x001;

extern "C" {
    fn tcgetattr(fd: RawFd, termios: *mut Termios) -> i32;
    fn tcsetattr(fd: RawFd, actions: i32, termios: *const Termios) -> i32;
    fn cfmakeraw(termios: *mut Termios);
    fn cfsetispeed(termios: *mut Termios, speed: u32) -> i32;
    fn cfsetospeed(termios: *mut Termios, speed: u32) -> i32;
    fn tcflush(fd: RawFd, selector: i32) -> i32;
    fn fcntl(fd: RawFd, command: i32, ...) -> i32;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
}

#[repr(C)]
#[allow(dead_code)]
struct Termios {
    c_iflag: u32,
    c_oflag: u32,
    c_cflag: u32,
    c_lflag: u32,
    c_line: u8,
    c_cc: [u8; 32],
    c_ispeed: u32,
    c_ospeed: u32,
}

#[repr(C)]
struct PollFd {
    fd: RawFd,
    events: i16,
    revents: i16,
}

/// Parsed NMEA GGA sentence.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NmeaFix {
    /// Latitude in decimal degrees.
    pub latitude: f64,
    /// Longitude in decimal degrees.
    pub longitude: f64,
    /// Altitude above mean sea level.
    pub altitude: f64,
    /// Altitude unit character, normally `M`.
    pub altitude_units: char,
    /// GPS quality indicator.
    pub gps_qual: i32,
    /// Number of satellites in use.
    pub num_sats: i32,
    /// Horizontal dilution of precision.
    pub horizontal_dil: f64,
    /// UTC time of day in seconds.
    pub time_of_day_s: f64,
}

/// Parsed UBX-NAV-PVT fix.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UbxNavPvt {
    /// Local receive timestamp in nanoseconds.
    pub rx_ts_ns: i64,
    /// UTC epoch nanoseconds when valid.
    pub utc_ns: i64,
    /// Whether `utc_ns` passed the validity and skew checks.
    pub utc_valid: bool,
    /// Latitude in decimal degrees.
    pub latitude: f64,
    /// Longitude in decimal degrees.
    pub longitude: f64,
    /// Altitude above mean sea level in metres.
    pub altitude: f64,
    /// Number of satellites used.
    pub num_sats: i32,
    /// Fix type presented as GPS quality.
    pub gps_qual: i32,
    /// Horizontal dilution derived from pDOP.
    pub horizontal_dil: f64,
    /// Position dilution of precision.
    pub pdop: f64,
    /// Time accuracy estimate in nanoseconds.
    pub t_acc_ns: i64,
    /// Horizontal accuracy estimate in millimetres.
    pub h_acc_mm: i64,
    /// Vertical accuracy estimate in millimetres.
    pub v_acc_mm: i64,
    /// Velocity north in metres per second.
    pub vel_n_mps: f64,
    /// Velocity east in metres per second.
    pub vel_e_mps: f64,
    /// Velocity down in metres per second.
    pub vel_d_mps: f64,
    /// Raw UBX validity flags.
    pub valid: u8,
}

/// Extracted UBX frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UbxFrame {
    /// Message class.
    pub msg_class: u8,
    /// Message identifier.
    pub msg_id: u8,
    /// Payload bytes.
    pub payload: Vec<u8>,
}

/// Compute the NMEA XOR checksum over the body between `$` and `*`.
pub fn nmea_xor_checksum(body: &str) -> u8 {
    body.bytes().fold(0u8, |checksum, byte| checksum ^ byte)
}

fn parse_double_field(text: &str) -> Option<f64> {
    if text.is_empty() {
        return None;
    }
    text.parse::<f64>().ok().filter(|value| value.is_finite())
}

fn parse_int_field(text: &str) -> Option<i32> {
    text.parse::<i32>().ok()
}

fn parse_coordinate(text: &str, hemisphere: &str) -> Option<f64> {
    if text.is_empty() || hemisphere.len() != 1 {
        return None;
    }
    let raw = parse_double_field(text)?;
    let degrees = (raw / 100.0).floor();
    let minutes = raw - degrees * 100.0;
    let mut value = degrees + minutes / 60.0;
    match hemisphere.as_bytes()[0] {
        b'S' | b's' | b'W' | b'w' => value = -value,
        b'N' | b'n' | b'E' | b'e' => {}
        _ => return None,
    }
    Some(value)
}

/// Parse one `$xxGGA,...*HH` sentence with XOR checksum validation.
pub fn parse_nmea_gga(sentence: &str) -> Option<NmeaFix> {
    let bytes = sentence.as_bytes();
    if bytes.len() < 12 || bytes[0] != b'$' {
        return None;
    }
    let star = sentence.rfind('*')?;
    if star + 3 != sentence.len() {
        return None;
    }
    let expected = u8::from_str_radix(&sentence[star + 1..], 16).ok()?;
    let body = &sentence[1..star];
    if nmea_xor_checksum(body) != expected {
        return None;
    }
    let fields: Vec<&str> = body.split(',').collect();
    if fields.len() < 11 || !fields[0].ends_with("GGA") {
        return None;
    }
    let latitude = parse_coordinate(fields[2], fields[3])?;
    let longitude = parse_coordinate(fields[4], fields[5])?;
    let gps_qual = parse_int_field(fields[6])?;
    let num_sats = parse_int_field(fields[7])?;
    let horizontal_dil = parse_double_field(fields[8])?;
    let altitude = parse_double_field(fields[9])?;
    let altitude_units = fields[10].chars().next().unwrap_or('M');
    let mut time_of_day_s = 0.0;
    if !fields[1].is_empty() {
        let dot = fields[1].find('.');
        let whole = match dot {
            Some(position) => &fields[1][..position],
            None => fields[1],
        };
        if whole.len() >= 6 {
            let hours = whole[0..2].parse::<f64>().ok()?;
            let minutes = whole[2..4].parse::<f64>().ok()?;
            let seconds = match dot {
                Some(_) => fields[1][4..].parse::<f64>().ok()?,
                None => whole[4..].parse::<f64>().ok()?,
            };
            time_of_day_s = hours * 3600.0 + minutes * 60.0 + seconds;
        }
    }
    Some(NmeaFix {
        latitude,
        longitude,
        altitude,
        altitude_units,
        gps_qual,
        num_sats,
        horizontal_dil,
        time_of_day_s,
    })
}

/// Compute the UBX Fletcher-8 checksum.
pub fn ubx_checksum(data: &[u8]) -> (u8, u8) {
    let mut ck_a = 0u8;
    let mut ck_b = 0u8;
    for byte in data {
        ck_a = ck_a.wrapping_add(*byte);
        ck_b = ck_b.wrapping_add(ck_a);
    }
    (ck_a, ck_b)
}

/// Build one complete UBX frame.
pub fn build_ubx_frame(msg_class: u8, msg_id: u8, payload: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(payload.len() + 8);
    frame.push(UBX_SYNC_1);
    frame.push(UBX_SYNC_2);
    frame.push(msg_class);
    frame.push(msg_id);
    frame.push((payload.len() & 0xFF) as u8);
    frame.push(((payload.len() >> 8) & 0xFF) as u8);
    frame.extend_from_slice(payload);
    let (ck_a, ck_b) = ubx_checksum(&frame[2..]);
    frame.push(ck_a);
    frame.push(ck_b);
    frame
}

fn read_u16_le(data: &[u8], offset: usize) -> u16 {
    let low = data.get(offset).copied().unwrap_or(0);
    let high = data.get(offset + 1).copied().unwrap_or(0);
    u16::from(low) | (u16::from(high) << 8)
}

fn read_u32_le(data: &[u8], offset: usize) -> u32 {
    let mut bytes = [0u8; 4];
    if let Some(slice) = data.get(offset..offset + 4) {
        bytes.copy_from_slice(slice);
    }
    u32::from_le_bytes(bytes)
}

fn read_i32_le(data: &[u8], offset: usize) -> i32 {
    read_u32_le(data, offset) as i32
}

fn days_from_civil(mut year: i64, month: u32, day: u32) -> i64 {
    if month <= 2 {
        year -= 1;
    }
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = (year - era * 400) as u32;
    let adjusted_month = if month > 2 { month as i32 - 3 } else { month as i32 + 9 } as u32;
    let doy = (153 * adjusted_month + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + i64::from(doe) - 719_468
}

fn compute_utc_ns(
    year: i64,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    nano: i32,
) -> Option<i64> {
    if !(1970..=2200).contains(&year)
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
        || !(-999_999_999..=999_999_999).contains(&nano)
    {
        return None;
    }
    let mut limits = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    if leap {
        limits[1] = 29;
    }
    if day > limits[(month - 1) as usize] {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let seconds = days * 86_400 + i64::from(hour) * 3600 + i64::from(minute) * 60 + i64::from(second);
    Some(seconds * 1_000_000_000 + i64::from(nano))
}

/// Parse the first 92 bytes of a UBX-NAV-PVT payload.
pub fn parse_ubx_nav_pvt(
    payload: &[u8],
    rx_ts_ns: i64,
    max_clock_skew_s: f64,
) -> Option<UbxNavPvt> {
    if payload.len() < UBX_NAV_PVT_LENGTH {
        return None;
    }
    let valid = payload[11];
    let fix_type = payload[20];
    let num_sv = payload[23];
    let lon = read_i32_le(payload, 24);
    let lat = read_i32_le(payload, 28);
    let hmsl_mm = read_i32_le(payload, 36);
    let h_acc_mm = read_u32_le(payload, 40);
    let v_acc_mm = read_u32_le(payload, 44);
    let vel_n = read_i32_le(payload, 48);
    let vel_e = read_i32_le(payload, 52);
    let vel_d = read_i32_le(payload, 56);
    let p_dop = read_u16_le(payload, 76);
    let t_acc = read_u32_le(payload, 12);
    let nano = read_i32_le(payload, 16);
    let pdop = if p_dop == 0xFFFF {
        0.0
    } else {
        f64::from(p_dop) / 100.0
    };
    let mut fix = UbxNavPvt {
        rx_ts_ns,
        utc_ns: 0,
        utc_valid: false,
        latitude: f64::from(lat) * 1e-7,
        longitude: f64::from(lon) * 1e-7,
        altitude: f64::from(hmsl_mm) / 1000.0,
        num_sats: i32::from(num_sv),
        gps_qual: i32::from(fix_type),
        horizontal_dil: pdop,
        pdop,
        t_acc_ns: i64::from(t_acc),
        h_acc_mm: i64::from(h_acc_mm),
        v_acc_mm: i64::from(v_acc_mm),
        vel_n_mps: f64::from(vel_n) / 1000.0,
        vel_e_mps: f64::from(vel_e) / 1000.0,
        vel_d_mps: f64::from(vel_d) / 1000.0,
        valid,
    };
    let date_valid = valid & 0x01 != 0;
    let time_valid = valid & 0x02 != 0;
    let fully_resolved = valid & 0x04 != 0;
    if (date_valid || fully_resolved) && (time_valid || fully_resolved) {
        let year = i64::from(read_u16_le(payload, 4));
        let month = u32::from(payload[6]);
        let day = u32::from(payload[7]);
        let hour = u32::from(payload[8]);
        let minute = u32::from(payload[9]);
        let second = u32::from(payload[10]);
        if let Some(utc_ns) =
            compute_utc_ns(year, month, day, hour, minute, second, nano)
        {
            let skew_s = (utc_ns as f64 - rx_ts_ns as f64) / 1e9;
            if max_clock_skew_s < 0.0 || skew_s.abs() <= max_clock_skew_s {
                fix.utc_ns = utc_ns;
                fix.utc_valid = true;
            }
        }
    }
    Some(fix)
}

/// Extract valid UBX frames from a byte stream and return the remainder.
pub fn find_ubx_frames(buffer: &[u8]) -> (Vec<UbxFrame>, Vec<u8>) {
    let mut frames = Vec::new();
    let mut index = 0usize;
    while index < buffer.len() {
        if buffer[index] != UBX_SYNC_1 {
            index += 1;
            continue;
        }
        if index + 1 >= buffer.len() {
            break;
        }
        if buffer[index + 1] != UBX_SYNC_2 {
            index += 1;
            continue;
        }
        if index + 6 > buffer.len() {
            break;
        }
        let length = usize::from(buffer[index + 4]) | (usize::from(buffer[index + 5]) << 8);
        if length > UBX_MAX_PAYLOAD {
            index += 1;
            continue;
        }
        let end = index + 8 + length;
        if end > buffer.len() {
            break;
        }
        let (ck_a, ck_b) = ubx_checksum(&buffer[index + 2..index + 6 + length]);
        if buffer[index + 6 + length] != ck_a || buffer[index + 7 + length] != ck_b {
            index += 1;
            continue;
        }
        frames.push(UbxFrame {
            msg_class: buffer[index + 2],
            msg_id: buffer[index + 3],
            payload: buffer[index + 6..index + 6 + length].to_vec(),
        });
        index = end;
    }
    let mut remainder = if index < buffer.len() {
        buffer[index..].to_vec()
    } else {
        Vec::new()
    };
    if remainder.first() != Some(&UBX_SYNC_1) {
        if let Some(position) = remainder.iter().rposition(|byte| *byte == UBX_SYNC_1) {
            remainder.drain(0..position);
        } else {
            remainder.clear();
        }
    }
    (frames, remainder)
}

/// Build RAM-only CFG-PRT, CFG-RATE, and CFG-MSG frames.
///
/// This function never emits a flash configuration command; all settings live
/// only in the receiver's volatile RAM.
pub fn build_ubx_ram_config(baudrate: u32, rate_hz: u32, out_proto_mask: u16) -> Vec<u8> {
    let mut stream = Vec::new();
    let mut prt = Vec::with_capacity(20);
    prt.push(1);
    prt.push(0);
    prt.extend_from_slice(&0u16.to_le_bytes());
    prt.extend_from_slice(&0x0000_08D0u32.to_le_bytes());
    prt.extend_from_slice(&baudrate.to_le_bytes());
    prt.extend_from_slice(&0x0003u16.to_le_bytes());
    prt.extend_from_slice(&out_proto_mask.to_le_bytes());
    prt.extend_from_slice(&0u16.to_le_bytes());
    prt.extend_from_slice(&0u16.to_le_bytes());
    stream.extend_from_slice(&build_ubx_frame(UBX_CLASS_CFG, UBX_CFG_PRT_ID, &prt));

    let clamped_rate = rate_hz.max(1);
    let meas_ms = ((1000 + clamped_rate / 2) / clamped_rate).clamp(1, u32::from(u16::MAX)) as u16;
    let mut rate = Vec::with_capacity(6);
    rate.extend_from_slice(&meas_ms.to_le_bytes());
    rate.extend_from_slice(&1u16.to_le_bytes());
    rate.extend_from_slice(&0u16.to_le_bytes());
    stream.extend_from_slice(&build_ubx_frame(UBX_CLASS_CFG, UBX_CFG_RATE_ID, &rate));

    let msg = [UBX_CLASS_NAV, UBX_NAV_PVT_ID, 0, 1, 0, 0, 0, 0];
    stream.extend_from_slice(&build_ubx_frame(UBX_CLASS_CFG, UBX_CFG_MSG_ID, &msg));
    stream
}

/// Serial GNSS receiver handler for `/dev/ttyAMA0`.
pub struct GpsHandler {
    file: Option<File>,
    buffer: Vec<u8>,
}

impl GpsHandler {
    /// Open the serial port and send RAM-only UBX configuration.
    pub fn open(device: &str, baudrate: u32, rate_hz: u32) -> Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(device)?;
        let fd = file.as_raw_fd();
        let mut tty = Termios {
            c_iflag: 0,
            c_oflag: 0,
            c_cflag: 0,
            c_lflag: 0,
            c_line: 0,
            c_cc: [0u8; 32],
            c_ispeed: 0,
            c_ospeed: 0,
        };
        // SAFETY: `file` owns a valid fd and `tty` is writable for tcgetattr.
        if unsafe { tcgetattr(fd, &mut tty) } != 0 {
            return Err(DaqError::Gps("tcgetattr failed".into()));
        }
        // SAFETY: `tty` is a valid termios structure for cfmakeraw.
        unsafe {
            cfmakeraw(&mut tty);
        }
        tty.c_cflag = (tty.c_cflag & !CS8) | CS8 | CLOCAL | CREAD;
        tty.c_cflag &= !(PARENB | PARODD | CSTOPB | CRTSCTS);
        tty.c_iflag &= !(IXON | IXOFF | IXANY);
        let speed = match baudrate {
            38_400 => B38400,
            57_600 => B57600,
            115_200 => B115200,
            _ => B9600,
        };
        // SAFETY: `tty` is a valid mutable termios structure.
        let rc_in = unsafe { cfsetispeed(&mut tty, speed) };
        // SAFETY: `tty` is a valid mutable termios structure.
        let rc_out = unsafe { cfsetospeed(&mut tty, speed) };
        // SAFETY: `file` owns a valid fd and `tty` is initialized.
        let rc_set = unsafe { tcsetattr(fd, TCSANOW, &tty) };
        if rc_in != 0 || rc_out != 0 || rc_set != 0 {
            return Err(DaqError::Gps("tcsetattr failed".into()));
        }
        // SAFETY: fd is valid; TCIOFLUSH discards pending input and output.
        unsafe {
            tcflush(fd, TCIOFLUSH);
        }
        // SAFETY: fcntl with F_GETFL takes no extra argument and returns flags.
        let flags = unsafe { fcntl(fd, F_GETFL) };
        if flags >= 0 {
            // SAFETY: fd is valid and O_NONBLOCK is a valid flag value.
            unsafe {
                fcntl(fd, F_SETFL, flags | O_NONBLOCK);
            }
        }
        let raw_fd = file.into_raw_fd();
        // SAFETY: raw_fd was just returned by into_raw_fd and is owned by File.
        let mut file = unsafe { <File as std::os::fd::FromRawFd>::from_raw_fd(raw_fd) };
        let config = build_ubx_ram_config(baudrate, rate_hz, 0x01);
        file.write_all(&config)?;
        Ok(Self {
            file: Some(file),
            buffer: Vec::new(),
        })
    }

    /// Wait up to `timeout_ms` for one complete UBX-NAV-PVT frame.
    pub fn read_fix(&mut self, timeout_ms: i32) -> Result<UbxNavPvt> {
        let Some(file) = self.file.as_mut() else {
            return Err(DaqError::Gps("GPS device is not open".into()));
        };
        let fd = file.as_raw_fd();
        let start = std::time::Instant::now();
        let limit = std::time::Duration::from_millis(timeout_ms.max(1) as u64);
        loop {
            let mut poll_fd = PollFd {
                fd,
                events: POLLIN,
                revents: 0,
            };
            // SAFETY: poll_fd is a valid pollfd array of length one.
            let ready = unsafe { poll(&mut poll_fd, 1, 50) };
            if ready > 0 && (poll_fd.revents & POLLIN) != 0 {
                let mut chunk = [0u8; 256];
                loop {
                    match file.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(count) => self.buffer.extend_from_slice(&chunk[..count]),
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(error) => return Err(DaqError::Gps(error.to_string())),
                    }
                }
                let (frames, remainder) = find_ubx_frames(&self.buffer);
                self.buffer = remainder;
                let rx_ts_ns = realtime_now_ns();
                for frame in frames {
                    if frame.msg_class == UBX_CLASS_NAV && frame.msg_id == UBX_NAV_PVT_ID {
                        if let Some(parsed) =
                            parse_ubx_nav_pvt(&frame.payload, rx_ts_ns, 5.0)
                        {
                            return Ok(parsed);
                        }
                    }
                }
            }
            if start.elapsed() >= limit {
                return Err(DaqError::Gps("GPS fix timeout".into()));
            }
        }
    }
}

/// Return wall-clock epoch nanoseconds.
pub fn realtime_now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as i64)
        .unwrap_or(0)
}
