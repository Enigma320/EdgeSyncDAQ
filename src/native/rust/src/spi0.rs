//! GY-91 SPI0 hardware protocol: MPU-9250, AK8963, and BMP280.

use std::fs::OpenOptions;
use std::io;
use std::os::fd::{IntoRawFd, RawFd};
use std::thread;
use std::time::Duration;

use crate::error::{DaqError, Result};

/// MPU-9250 accelerometer scale at +/-16g.
pub const MPU_ACCEL_LSB_PER_G: f64 = 2048.0;
/// MPU-9250 gyroscope scale at +/-2000 dps.
pub const MPU_GYRO_LSB_PER_DPS: f64 = 16.4;
/// AK8963 sensitivity.
pub const AK8963_UT_PER_LSB: f64 = 0.15;
/// AK8963 I2C address on the MPU-9250 auxiliary bus.
pub const AK8963_ADDRESS: u8 = 0x0C;
/// MPU-9250 SPI clock in hertz.
pub const MPU_SPI_SPEED_HZ: u32 = 8_000_000;
/// BMP280 SPI clock in hertz.
pub const BMP_SPI_SPEED_HZ: u32 = 500_000;

const SPI_IOC_WR_MODE: usize = 0x4001_6b01;
const SPI_IOC_WR_BITS_PER_WORD: usize = 0x4001_6b03;
const SPI_IOC_WR_MAX_SPEED_HZ: usize = 0x4004_6b05;
const SPI_IOC_MESSAGE_1: usize = 0x4020_6b00;

const REG_SMPLRT_DIV: u8 = 0x19;
const REG_CONFIG: u8 = 0x1A;
const REG_GYRO_CONFIG: u8 = 0x1B;
const REG_ACCEL_CONFIG: u8 = 0x1C;
const REG_ACCEL_CONFIG2: u8 = 0x1D;
const REG_FIFO_EN: u8 = 0x23;
const REG_I2C_MST_CTRL: u8 = 0x24;
const REG_I2C_SLV0_ADDR: u8 = 0x25;
const REG_I2C_SLV0_REG: u8 = 0x26;
const REG_I2C_SLV0_CTRL: u8 = 0x27;
const REG_I2C_SLV0_DO: u8 = 0x63;
const REG_I2C_MST_DELAY_CTRL: u8 = 0x67;
const REG_USER_CTRL: u8 = 0x6A;
const REG_PWR_MGMT_1: u8 = 0x6B;
const REG_WHO_AM_I: u8 = 0x75;
const REG_EXT_SENS_DATA_00: u8 = 0x49;
const REG_ACCEL_XOUT_H: u8 = 0x3B;

const AK_CNTL1: u8 = 0x0A;
const AK_ST1: u8 = 0x02;
const AK_ASAX: u8 = 0x10;
const AK_WIA: u8 = 0x00;

const BMP_CALIB_REG: u8 = 0x88;
const BMP_CHIP_ID_REG: u8 = 0xD0;
const BMP_RESET_REG: u8 = 0xE0;
const BMP_CTRL_MEAS_REG: u8 = 0xF4;
const BMP_CONFIG_REG: u8 = 0xF5;
const BMP_STATUS_REG: u8 = 0xF3;
const BMP_DATA_REG: u8 = 0xF7;

extern "C" {
    fn ioctl(fd: RawFd, request: usize, ...) -> i32;
    fn close(fd: RawFd) -> i32;
}

#[repr(C)]
struct SpiIocTransfer {
    tx_buf: u64,
    rx_buf: u64,
    len: u32,
    speed_hz: u32,
    delay_usecs: u16,
    bits_per_word: u8,
    cs_change: u8,
    tx_nbits: u8,
    rx_nbits: u8,
    word_delay: u8,
    pad: u8,
}

/// One decoded IMU sample in physical units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImuSample {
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
}

/// One decoded magnetometer sample in microtesla.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MagSample {
    /// Magnetic field X in microtesla.
    pub x_ut: f64,
    /// Magnetic field Y in microtesla.
    pub y_ut: f64,
    /// Magnetic field Z in microtesla.
    pub z_ut: f64,
}

/// Bosch BMP280 factory calibration coefficients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BmpCalibration {
    /// Temperature calibration T1.
    pub dig_t1: u16,
    /// Temperature calibration T2.
    pub dig_t2: i16,
    /// Temperature calibration T3.
    pub dig_t3: i16,
    /// Pressure calibration P1.
    pub dig_p1: u16,
    /// Pressure calibration P2.
    pub dig_p2: i16,
    /// Pressure calibration P3.
    pub dig_p3: i16,
    /// Pressure calibration P4.
    pub dig_p4: i16,
    /// Pressure calibration P5.
    pub dig_p5: i16,
    /// Pressure calibration P6.
    pub dig_p6: i16,
    /// Pressure calibration P7.
    pub dig_p7: i16,
    /// Pressure calibration P8.
    pub dig_p8: i16,
    /// Pressure calibration P9.
    pub dig_p9: i16,
}

impl BmpCalibration {
    /// Parse the 24-byte Bosch calibration block.
    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        if raw.len() < 24 {
            return None;
        }
        Some(Self {
            dig_t1: read_u16_le(raw, 0)?,
            dig_t2: read_i16_le(raw, 2)?,
            dig_t3: read_i16_le(raw, 4)?,
            dig_p1: read_u16_le(raw, 6)?,
            dig_p2: read_i16_le(raw, 8)?,
            dig_p3: read_i16_le(raw, 10)?,
            dig_p4: read_i16_le(raw, 12)?,
            dig_p5: read_i16_le(raw, 14)?,
            dig_p6: read_i16_le(raw, 16)?,
            dig_p7: read_i16_le(raw, 18)?,
            dig_p8: read_i16_le(raw, 20)?,
            dig_p9: read_i16_le(raw, 22)?,
        })
    }
}

/// Compensated BMP280 temperature and pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BmpResult {
    /// Temperature in degrees Celsius.
    pub temperature_c: f64,
    /// Pressure in hectopascal.
    pub pressure_hpa: f64,
}

fn read_u16_le(raw: &[u8], offset: usize) -> Option<u16> {
    let low = *raw.get(offset)?;
    let high = *raw.get(offset + 1)?;
    Some(u16::from(low) | (u16::from(high) << 8))
}

fn read_i16_le(raw: &[u8], offset: usize) -> Option<i16> {
    read_u16_le(raw, offset).map(|value| value as i16)
}

fn read_i16_be(raw: &[u8], offset: usize) -> Option<i16> {
    let high = *raw.get(offset)?;
    let low = *raw.get(offset + 1)?;
    Some(i16::from_be_bytes([high, low]))
}

/// Decode 12 big-endian MPU-9250 accelerometer and gyroscope bytes.
pub fn decode_mpu_axes(bytes: &[u8; 12]) -> ImuSample {
    let raw = |offset: usize| read_i16_be(bytes, offset).unwrap_or(0) as f64;
    ImuSample {
        ax: raw(0) / MPU_ACCEL_LSB_PER_G,
        ay: raw(2) / MPU_ACCEL_LSB_PER_G,
        az: raw(4) / MPU_ACCEL_LSB_PER_G,
        gx: raw(6) / MPU_GYRO_LSB_PER_DPS,
        gy: raw(8) / MPU_GYRO_LSB_PER_DPS,
        gz: raw(10) / MPU_GYRO_LSB_PER_DPS,
    }
}

/// Convert AK8963 factory ASA bytes to per-axis sensitivity scale factors.
pub fn ak8963_scale(asa: [u8; 3]) -> [f64; 3] {
    let mut scale = [1.0f64; 3];
    for (index, value) in asa.iter().enumerate() {
        scale[index] = ((f64::from(*value) - 128.0) * 0.5) / 128.0 + 1.0;
    }
    scale
}

/// Decode an AK8963 burst with ST1 DRDY and ST2 HOFL checks.
pub fn parse_ak8963_sample(raw: &[u8; 8], asa: [u8; 3]) -> Option<MagSample> {
    if raw[0] & 0x01 == 0 || raw[7] & 0x08 != 0 {
        return None;
    }
    let scale = ak8963_scale(asa);
    Some(MagSample {
        x_ut: f64::from(read_i16_le(raw, 1)?) * scale[0] * AK8963_UT_PER_LSB,
        y_ut: f64::from(read_i16_le(raw, 3)?) * scale[1] * AK8963_UT_PER_LSB,
        z_ut: f64::from(read_i16_le(raw, 5)?) * scale[2] * AK8963_UT_PER_LSB,
    })
}

/// Bosch floating-point compensation identical to `sensor_handler.py`.
pub fn bmp280_compensate(adc_t: u32, adc_p: u32, cal: &BmpCalibration) -> BmpResult {
    let adc_temp = f64::from(adc_t);
    let adc_press = f64::from(adc_p);
    let t1 = f64::from(cal.dig_t1);
    let t2 = f64::from(cal.dig_t2);
    let t3 = f64::from(cal.dig_t3);
    let mut var1 = ((adc_temp / 16384.0) - (t1 / 1024.0)) * t2;
    let offset = (adc_temp / 131072.0) - (t1 / 8192.0);
    let var2 = offset * offset * t3;
    let t_fine = var1 + var2;
    let temperature_c = t_fine / 5120.0;

    var1 = (t_fine / 2.0) - 64000.0;
    let mut var2 = var1 * var1 * f64::from(cal.dig_p6) / 32768.0;
    var2 += var1 * f64::from(cal.dig_p5) * 2.0;
    var2 = (var2 / 4.0) + f64::from(cal.dig_p4) * 65536.0;
    var1 = (f64::from(cal.dig_p3) * var1 * var1 / 524288.0
        + f64::from(cal.dig_p2) * var1)
        / 524288.0;
    var1 = (1.0 + var1 / 32768.0) * f64::from(cal.dig_p1);
    if var1 == 0.0 {
        return BmpResult {
            temperature_c,
            pressure_hpa: 0.0,
        };
    }
    let mut p = 1048576.0 - adc_press;
    p = (p - (var2 / 4096.0)) * 6250.0 / var1;
    var1 = f64::from(cal.dig_p9) * p * p / 2147483648.0;
    var2 = p * f64::from(cal.dig_p8) / 32768.0;
    let pressure_hpa =
        (p + (var1 + var2 + f64::from(cal.dig_p7)) / 16.0) / 100.0;
    BmpResult {
        temperature_c,
        pressure_hpa,
    }
}

fn open_spidev(device: &str, speed_hz: u32) -> Result<RawFd> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(device)
        .map_err(|error| DaqError::Sensor(format!("cannot open {device}: {error}")))?;
    let fd = file.into_raw_fd();
    let mode: u8 = 0;
    let bits: u8 = 8;
    let speed = speed_hz;
    // SAFETY: fd is an open spidev descriptor and each pointer is valid for its ioctl.
    let rc_mode = unsafe { ioctl(fd, SPI_IOC_WR_MODE, &mode) };
    // SAFETY: fd is valid and `bits` is a readable u8 for this ioctl.
    let rc_bits = unsafe { ioctl(fd, SPI_IOC_WR_BITS_PER_WORD, &bits) };
    // SAFETY: fd is valid and `speed` is a readable u32 for this ioctl.
    let rc_speed = unsafe { ioctl(fd, SPI_IOC_WR_MAX_SPEED_HZ, &speed) };
    if rc_mode < 0 || rc_bits < 0 || rc_speed < 0 {
        // SAFETY: fd was returned by into_raw_fd and is not otherwise owned.
        unsafe {
            close(fd);
        }
        return Err(DaqError::Sensor(format!(
            "SPI configuration failed for {device}: {}",
            io::Error::last_os_error()
        )));
    }
    Ok(fd)
}

fn transfer(fd: RawFd, tx: &mut [u8], rx: &mut [u8]) -> bool {
    if fd < 0 || tx.len() > 4096 || tx.len() != rx.len() {
        return false;
    }
    let mut request = SpiIocTransfer {
        tx_buf: tx.as_ptr() as u64,
        rx_buf: rx.as_mut_ptr() as u64,
        len: tx.len() as u32,
        speed_hz: 0,
        delay_usecs: 0,
        bits_per_word: 8,
        cs_change: 0,
        tx_nbits: 0,
        rx_nbits: 0,
        word_delay: 0,
        pad: 0,
    };
    loop {
        // SAFETY: request points to a valid spi_ioc_transfer for the ioctl call.
        let rc = unsafe { ioctl(fd, SPI_IOC_MESSAGE_1, &mut request) };
        if rc >= 0 {
            return true;
        }
        let error = io::Error::last_os_error();
        if error.raw_os_error() == Some(4) {
            continue;
        }
        return false;
    }
}

fn spi_write(fd: RawFd, reg: u8, value: u8) -> bool {
    let mut tx = [reg & 0x7F, value];
    let mut rx = [0u8; 2];
    transfer(fd, &mut tx, &mut rx)
}

fn spi_read(fd: RawFd, reg: u8, out: &mut [u8]) -> bool {
    if out.len() > 4095 {
        return false;
    }
    let length = out.len() + 1;
    let mut tx = [0u8; 4096];
    let mut rx = [0u8; 4096];
    tx[0] = reg | 0x80;
    if !transfer(fd, &mut tx[..length], &mut rx[..length]) {
        return false;
    }
    out.copy_from_slice(&rx[1..length]);
    true
}

fn sleep_ms(milliseconds: u64) {
    thread::sleep(Duration::from_millis(milliseconds));
}

/// Hardware SPI0 handler for the GY-91 sensor board.
pub struct Spi0Handler {
    mpu_fd: RawFd,
    bmp_fd: RawFd,
    asa: [u8; 3],
    bmp_cal: BmpCalibration,
    bmp_calibrated: bool,
    mpu_who_am_i: u8,
}

impl Spi0Handler {
    /// Open both spidev nodes and initialize all three sensors.
    pub fn open(mpu_device: &str, bmp_device: &str) -> Result<Self> {
        let mpu_fd = open_spidev(mpu_device, MPU_SPI_SPEED_HZ)?;
        let bmp_fd = match open_spidev(bmp_device, BMP_SPI_SPEED_HZ) {
            Ok(fd) => fd,
            Err(error) => {
                // SAFETY: mpu_fd was returned by into_raw_fd and is owned here.
                unsafe {
                    close(mpu_fd);
                }
                return Err(error);
            }
        };
        let mut handler = Self {
            mpu_fd,
            bmp_fd,
            asa: [128, 128, 128],
            bmp_cal: BmpCalibration::default(),
            bmp_calibrated: false,
            mpu_who_am_i: 0,
        };
        handler.initialize()?;
        Ok(handler)
    }

    fn initialize(&mut self) -> Result<()> {
        let mut who = [0u8; 1];
        if spi_read(self.mpu_fd, REG_WHO_AM_I, &mut who) {
            self.mpu_who_am_i = who[0];
        }
        if !spi_write(self.mpu_fd, REG_PWR_MGMT_1, 0x80) {
            return Err(DaqError::Sensor("MPU-9250 reset write failed".into()));
        }
        sleep_ms(100);
        let init_writes = [
            (REG_PWR_MGMT_1, 0x01),
            (REG_SMPLRT_DIV, 0x00),
            (REG_CONFIG, 0x03),
            (REG_GYRO_CONFIG, 0x18),
            (REG_ACCEL_CONFIG, 0x18),
            (REG_ACCEL_CONFIG2, 0x03),
            (REG_FIFO_EN, 0x78),
            (REG_USER_CTRL, 0x04),
        ];
        for (reg, value) in init_writes {
            if !spi_write(self.mpu_fd, reg, value) {
                return Err(DaqError::Sensor("MPU-9250 configuration write failed".into()));
            }
        }
        sleep_ms(10);
        let master_writes = [
            (REG_USER_CTRL, 0x60),
            (REG_I2C_MST_CTRL, 0x0D),
            (REG_I2C_MST_DELAY_CTRL, 0x81),
            (0x54, 0x04),
        ];
        for (reg, value) in master_writes {
            if !spi_write(self.mpu_fd, reg, value) {
                return Err(DaqError::Sensor("MPU-9250 I2C master setup failed".into()));
            }
        }
        self.init_mag()?;
        self.init_bmp()
    }

    fn ak_write(&self, reg: u8, value: u8) -> bool {
        let ok = spi_write(self.mpu_fd, REG_I2C_SLV0_ADDR, AK8963_ADDRESS)
            && spi_write(self.mpu_fd, REG_I2C_SLV0_REG, reg)
            && spi_write(self.mpu_fd, REG_I2C_SLV0_DO, value)
            && spi_write(self.mpu_fd, REG_I2C_SLV0_CTRL, 0x81);
        if !ok {
            return false;
        }
        sleep_ms(10);
        spi_write(self.mpu_fd, REG_I2C_SLV0_CTRL, 0x00)
    }

    fn ak_read(&self, reg: u8, out: &mut [u8]) -> bool {
        if out.len() > 31 {
            return false;
        }
        let ok = spi_write(self.mpu_fd, REG_I2C_SLV0_ADDR, AK8963_ADDRESS | 0x80)
            && spi_write(self.mpu_fd, REG_I2C_SLV0_REG, reg)
            && spi_write(self.mpu_fd, REG_I2C_SLV0_CTRL, 0x80 | out.len() as u8);
        if !ok {
            return false;
        }
        sleep_ms(10);
        let read_ok = spi_read(self.mpu_fd, REG_EXT_SENS_DATA_00, out);
        let disabled = spi_write(self.mpu_fd, REG_I2C_SLV0_CTRL, 0x00);
        read_ok && disabled
    }

    fn init_mag(&mut self) -> Result<()> {
        let mut wia = [0u8; 1];
        let _ = self.ak_read(AK_WIA, &mut wia);
        if !self.ak_write(AK_CNTL1, 0x00) {
            return Err(DaqError::Sensor("AK8963 power-down write failed".into()));
        }
        sleep_ms(10);
        if !self.ak_write(AK_CNTL1, 0x0F) {
            return Err(DaqError::Sensor("AK8963 FUSE ROM mode write failed".into()));
        }
        sleep_ms(20);
        let mut asa = [128u8; 3];
        if self.ak_read(AK_ASAX, &mut asa) && asa.iter().all(|value| *value != 0 && *value != 0xFF) {
            self.asa = asa;
        }
        if !self.ak_write(AK_CNTL1, 0x00) {
            return Err(DaqError::Sensor("AK8963 power-down write failed".into()));
        }
        sleep_ms(10);
        if !self.ak_write(AK_CNTL1, 0x16) {
            return Err(DaqError::Sensor("AK8963 continuous mode write failed".into()));
        }
        if !spi_write(self.mpu_fd, REG_I2C_SLV0_ADDR, AK8963_ADDRESS | 0x80)
            || !spi_write(self.mpu_fd, REG_I2C_SLV0_REG, AK_ST1)
            || !spi_write(self.mpu_fd, REG_I2C_SLV0_CTRL, 0x88)
        {
            return Err(DaqError::Sensor("AK8963 autonomous polling setup failed".into()));
        }
        let _ = spi_write(self.mpu_fd, REG_I2C_MST_DELAY_CTRL, 0x81);
        Ok(())
    }

    fn init_bmp(&mut self) -> Result<()> {
        let mut chip_id = [0u8; 1];
        if !spi_read(self.bmp_fd, BMP_CHIP_ID_REG, &mut chip_id) {
            return Err(DaqError::Sensor("BMP280 chip ID read failed".into()));
        }
        let _ = spi_write(self.bmp_fd, BMP_RESET_REG, 0xB6);
        sleep_ms(20);
        if !spi_write(self.bmp_fd, BMP_CONFIG_REG, 0x10)
            || !spi_write(self.bmp_fd, BMP_CTRL_MEAS_REG, 0x3F)
        {
            return Err(DaqError::Sensor("BMP280 configuration failed".into()));
        }
        let mut cal = [0u8; 24];
        if !spi_read(self.bmp_fd, BMP_CALIB_REG, &mut cal) {
            return Err(DaqError::Sensor("BMP280 calibration read failed".into()));
        }
        let parsed = BmpCalibration::from_bytes(&cal)
            .ok_or_else(|| DaqError::Sensor("BMP280 calibration parse failed".into()))?;
        self.bmp_cal = parsed;
        self.bmp_calibrated = chip_id[0] != 0;
        Ok(())
    }

    /// Read one accelerometer/gyroscope sample.
    pub fn read_imu(&self) -> Result<ImuSample> {
        let mut data = [0u8; 14];
        if self.mpu_fd < 0 || !spi_read(self.mpu_fd, REG_ACCEL_XOUT_H, &mut data) {
            return Err(DaqError::Sensor("MPU-9250 direct read failed".into()));
        }
        let mut axes = [0u8; 12];
        axes[0..6].copy_from_slice(&data[0..6]);
        axes[6..12].copy_from_slice(&data[8..14]);
        Ok(decode_mpu_axes(&axes))
    }

    /// Read one magnetometer sample when DRDY is high and HOFL is clear.
    pub fn read_mag(&self) -> Result<MagSample> {
        if self.mpu_fd < 0 {
            return Err(DaqError::Sensor("MPU-9250 is not open".into()));
        }
        let mut raw = [0u8; 8];
        if !spi_read(self.mpu_fd, REG_EXT_SENS_DATA_00, &mut raw) {
            return Err(DaqError::Sensor("AK8963 burst read failed".into()));
        }
        parse_ak8963_sample(&raw, self.asa)
            .ok_or_else(|| DaqError::Sensor("AK8963 sample not ready or overflow".into()))
    }

    /// Trigger one BMP280 conversion and return compensated values.
    pub fn read_bmp(&self) -> Result<BmpResult> {
        if self.bmp_fd < 0 || !self.bmp_calibrated {
            return Err(DaqError::Sensor("BMP280 is not calibrated".into()));
        }
        if !spi_write(self.bmp_fd, BMP_CTRL_MEAS_REG, 0x55) {
            return Err(DaqError::Sensor("BMP280 trigger failed".into()));
        }
        sleep_ms(2);
        let mut ready = false;
        for _ in 0..100 {
            let mut status = [0u8; 1];
            if !spi_read(self.bmp_fd, BMP_STATUS_REG, &mut status) {
                break;
            }
            if status[0] & 0x08 == 0 {
                ready = true;
                break;
            }
            sleep_ms(1);
        }
        if !ready {
            return Err(DaqError::Sensor("BMP280 conversion timeout".into()));
        }
        let mut data = [0u8; 6];
        if !spi_read(self.bmp_fd, BMP_DATA_REG, &mut data) {
            return Err(DaqError::Sensor("BMP280 data read failed".into()));
        }
        let adc_p = (u32::from(data[0]) << 12) | (u32::from(data[1]) << 4) | u32::from(data[2] >> 4);
        let adc_t = (u32::from(data[3]) << 12) | (u32::from(data[4]) << 4) | u32::from(data[5] >> 4);
        Ok(bmp280_compensate(adc_t, adc_p, &self.bmp_cal))
    }

    /// Return the MPU-9250 WHO_AM_I value read during initialization.
    pub fn who_am_i(&self) -> u8 {
        self.mpu_who_am_i
    }
}

impl Drop for Spi0Handler {
    fn drop(&mut self) {
        if self.mpu_fd >= 0 {
            // SAFETY: mpu_fd is an owned descriptor and not closed elsewhere.
            unsafe {
                close(self.mpu_fd);
            }
        }
        if self.bmp_fd >= 0 {
            // SAFETY: bmp_fd is an owned descriptor and not closed elsewhere.
            unsafe {
                close(self.bmp_fd);
            }
        }
    }
}
