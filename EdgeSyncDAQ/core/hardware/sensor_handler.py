import spidev
from ...utils.common import to_int16
import time
import logging
import threading

logger = logging.getLogger(__name__)



MPU_CS = 0
BMP_CS = 1

# SPI config
SPI_BUS = 0
MPU_SPI_SPEED = 8000000    # 1 MHz default; you can increase if wiring allows
BMP_SPI_SPEED = 500000

# MPU registers (used)
REG_PWR_MGMT_1 = 0x6B
REG_SMPLRT_DIV = 0x19
REG_CONFIG = 0x1A
REG_GYRO_CONFIG = 0x1B
REG_ACCEL_CONFIG = 0x1C
REG_FIFO_EN = 0x23
REG_USER_CTRL = 0x6A
REG_FIFO_COUNT_H = 0x72
REG_FIFO_COUNT_L = 0x73
REG_FIFO_R_W = 0x74
REG_INT_STATUS = 0x3A

# Magnetometer inside AK8963 (access via I2C bypass)
AK8963_HXL = 0x03
AK8963_CNTL1 = 0x0A
AK8963_WHOAMI = 0x00


# --- NEW REGISTERS for No FIFO version---
REG_ACCEL_XOUT_H = 0x3B
REG_GYRO_XOUT_H = 0x43

"""
implemented for GY-91 module with the MPU-9250 IMU

"""
# ---------------------------
# Sensor handler optimized
# ---------------------------
class SensorHandler:
    # Target IMU rate is needed here because of FIFO burst-polling method
    # Mag and BMP are polled sequentially - Rate is controlled by the collector
    def __init__(self, imu_rate, use_fifo=True, fifo_max_samples=200):  # <--- Added use_fifo parameter
        self.imu_rate = imu_rate
        self.use_fifo = use_fifo                   # <--- Save the configuration
        self.fifo_max_samples = max(1, int(fifo_max_samples))

        # Shared SPI0 lock: imu and mag loops use the same bus
        self._lock = threading.Lock()

        self.spi = spidev.SpiDev()
        self.spi.open(SPI_BUS, MPU_CS)
        self.spi.max_speed_hz = MPU_SPI_SPEED
        # use SPI mode 0 (datasheet default)
        self.spi.mode = 0

        # BMP SPI separate handle
        self.spi_bmp = spidev.SpiDev()
        self.spi_bmp.open(SPI_BUS, BMP_CS)
        self.spi_bmp.max_speed_hz = BMP_SPI_SPEED
        self.spi_bmp.mode = 0

        # initialize devices
        self._init_mpu()
        self._init_mag()   # configure AK8963 via MPU bypass
        self._init_bmp()

        # precompute scales
        self.accel_scale = 2048.0  # ±16g => 2048 LSB/g
        self.gyro_scale = 16.4     # ±2000 dps => 16.4 LSB/dps

        # to help FIFO reads: one sample size in bytes (accel6 + gyro6)
        self.bytes_per_sample = 12
        
        mode_str = "FIFO Burst" if self.use_fifo else "Direct Register"
        logger.info(f"[Sensors] Initialized in {mode_str} mode")

        self._last_sample_ts = None

    def write_reg(self, spi_handle, reg, value):
        reg &= 0x7F  # Always mask for write
        spi_handle.xfer2([reg, value])

    def read_regs(self, spi_handle, reg, length):
        reg = (reg & 0x7F) | 0x80  # Mask + set read bit
        out = [reg] + [0x00] * length
        resp = spi_handle.xfer2(out)
        return resp[1:]

    def _init_mpu(self):
        # Reset
        self.write_reg(self.spi, REG_PWR_MGMT_1, 0x80)
        time.sleep(0.1)
        # Wake + set clock source
        self.write_reg(self.spi, REG_PWR_MGMT_1, 0x01)
        # DLPF config for stability (set to 1 -> 184Hz)
        self.write_reg(self.spi, REG_CONFIG, 0x01)
        # sample rate divider: sampleRate = gyroOutputRate / (1 + SMPLRT_DIV)
        smplrt_div = max(0, int(1000.0 / self.imu_rate) - 1)
        self.write_reg(self.spi, REG_SMPLRT_DIV, smplrt_div)
        # gyro & accel full scale
        self.write_reg(self.spi, REG_GYRO_CONFIG, 0x18)   # ±2000 dps
        self.write_reg(self.spi, REG_ACCEL_CONFIG, 0x18)  # ±16g
        
        if self.use_fifo:
            # 0x78 enables ACCEL (bit 3) and all GYRO axes (bits 4-6)
            self.write_reg(self.spi, REG_FIFO_EN, 0x78)
            # Reset FIFO then enable
            self.write_reg(self.spi, REG_USER_CTRL, 0x04)  # FIFO reset
            time.sleep(0.01)
            # Enable FIFO + I2C master
            self.write_reg(self.spi, REG_USER_CTRL, 0x60)  # FIFO_EN (bit6) + I2C_MST_EN (bit5)
        else:
            # Disable FIFO if we are in direct read mode
            self.write_reg(self.spi, REG_FIFO_EN, 0x00)
            # Keep I2C_MST_EN (bit 5) active so AK8963 reads still work
            self.write_reg(self.spi, REG_USER_CTRL, 0x20)
            
        # I2C master clock
        self.write_reg(self.spi, 0x24, 0x0D)  # I2C_MST_CTRL (400kHz)
        # Bypass off
        self.write_reg(self.spi, 0x37, 0x00)

    def _init_mag(self):
        # Set AK8963 to continuous 16-bit 100Hz via SLV0 write
        self.write_reg(self.spi, 0x25, 0x0C)  # SLV0_ADDR write (0x0C)
        self.write_reg(self.spi, 0x26, 0x0A)  # SLV0_REG CNTL1
        self.write_reg(self.spi, 0x63, 0x16)  # SLV0_DO value
        self.write_reg(self.spi, 0x27, 0x81)  # SLV0_CTRL en + 1 byte
        time.sleep(0.01)
        # disable SLV0 afterwards so it doesn't interfere with FIFO
        self.write_reg(self.spi, 0x27, 0x00)
    def _parse_bmp_cal(self, cal):
        """Parse the BMP280 compensation coefficients from the calibration block."""
        if len(cal) < 24:
            raise ValueError(f"BMP280 calibration block too short: {len(cal)} bytes")

        # Datasheet: 24 bytes, little-endian, signed/unsigned ints
        self.dig_T1 = int.from_bytes(cal[0:2], byteorder='little', signed=False)
        self.dig_T2 = int.from_bytes(cal[2:4], byteorder='little', signed=True)
        self.dig_T3 = int.from_bytes(cal[4:6], byteorder='little', signed=True)

        self.dig_P1 = int.from_bytes(cal[6:8], byteorder='little', signed=False)
        self.dig_P2 = int.from_bytes(cal[8:10], byteorder='little', signed=True)
        self.dig_P3 = int.from_bytes(cal[10:12], byteorder='little', signed=True)
        self.dig_P4 = int.from_bytes(cal[12:14], byteorder='little', signed=True)
        self.dig_P5 = int.from_bytes(cal[14:16], byteorder='little', signed=True)
        self.dig_P6 = int.from_bytes(cal[16:18], byteorder='little', signed=True)
        self.dig_P7 = int.from_bytes(cal[18:20], byteorder='little', signed=True)
        self.dig_P8 = int.from_bytes(cal[20:22], byteorder='little', signed=True)
        self.dig_P9 = int.from_bytes(cal[22:24], byteorder='little', signed=True)
        self._bmp_calibrated = True
    def _init_bmp(self):
        self._bmp_calibrated = False
        logger.info("[Sensors] Initializing BMP280...")
        try:
            # Check chip ID (should be 0x58)
            data = self.read_regs(self.spi_bmp, 0xD0, 1)
            chip_id = data[0] if data else None
            logger.info(f"[Sensors] BMP280 chip ID: 0x{chip_id:02X} (expected 0x58)")

            if chip_id != 0x58:
                logger.warning("[Sensors] Unexpected BMP280 chip ID – check wiring/CS/SPI speed")

            # Soft reset
            self.write_reg(self.spi_bmp, 0xE0, 0xB6)
            time.sleep(0.02)

            # Config register: standby 0.5ms, filter x16, no 3-wire SPI
            self.write_reg(self.spi_bmp, 0xF5, 0x14)  # t_sb=000, filter=100 (x16), spi3w_en=0
            time.sleep(0.02)

            # ctrl_meas: sleep mode (to prepare for forced polling), temp x2, pressure x16
            self.write_reg(self.spi_bmp, 0xF4, 0x54)  # osrs_t=010 (x2), osrs_p=101 (x16), mode=00 (sleep)
            time.sleep(0.02)

            # Read calibration data
            cal = self.read_regs(self.spi_bmp, 0x88, 24)
            if len(cal) >= 24:
                self._parse_bmp_cal(cal)
                logger.info("[Sensors] BMP280 calibration data loaded")
            else:
                logger.error("[Sensors] Failed to read BMP280 calibration")
        except Exception as e:
            logger.exception(f"[Sensors] BMP280 init failed: {e}")

    # ----------------------------
    # High-level read methods
    # ----------------------------
    # def read_fifo(self, max_samples=None):
    #     """
    #     Dispatcher: If use_fifo is True, reads from FIFO.
    #     If False, reads single sample directly from registers.
    #     The `max_samples` argument allows software ablation studies for burst-size sweeps.
    #     Returns list of (ts, ax, ay, az, gx, gy, gz, latency)
    #     """
    #     # if not self.use_fifo:
    #     #     return self.read_direct()

    #     try:
    #         # read FIFO count (two registers)
    #         cnt_h = self.read_regs(self.spi, REG_FIFO_COUNT_H, 1)[0]
    #         cnt_l = self.read_regs(self.spi, REG_FIFO_COUNT_L, 1)[0]
    #         count = (cnt_h << 8) | cnt_l
    #     except Exception as e:
    #         # SPI hiccup
    #         logger.exception(f"[IMU] FIFO count read error {e}")
    #         return []

    #     if count < self.bytes_per_sample:
    #         return []

    #     limit = self.fifo_max_samples if max_samples is None else min(int(max_samples), self.fifo_max_samples)
    #     n_samples = count // self.bytes_per_sample
    #     if n_samples > limit:
    #         n_samples = limit

    #     read_len = n_samples * self.bytes_per_sample
    #     try:
    #         out = [REG_FIFO_R_W | 0x80] + [0x00] * read_len

    #         ts_start = time.time()
    #         resp = self.spi.xfer2(out)
    #         ts_end = time.time()
    #         data = resp[1:]
    #     except Exception as e:
    #         logger.exception(f"[IMU] FIFO burst read error: {e}")
    #         return []

    #     samples = []
    #     ts_now = ts_start
    #     if self.last_ts_now is None:
    #         dt = 1.0 / self.imu_rate if self.imu_rate > 0 else 0.001
    #     else:
    #         dt = (ts_now - self.last_ts_now) / n_samples
            
    #     self.last_ts_now = ts_now

    #     # assign timestamps backwards (oldest first)
    #     for i in range(n_samples):
    #         base = i * self.bytes_per_sample
    #         ax = to_int16(data[base], data[base+1]) / self.accel_scale
    #         ay = to_int16(data[base+2], data[base+3]) / self.accel_scale
    #         az = to_int16(data[base+4], data[base+5]) / self.accel_scale
    #         gx = to_int16(data[base+6], data[base+7]) / self.gyro_scale
    #         gy = to_int16(data[base+8], data[base+9]) / self.gyro_scale
    #         gz = to_int16(data[base+10], data[base+11]) / self.gyro_scale
    #         sample_ts = ts_now - (n_samples - i) * dt
    #         latency = ts_end - ts_now
    #         samples.append((sample_ts, ax, ay, az, gx, gy, gz, latency))
    #     return samples
    def read_fifo(self, max_samples=None):
            """
            Read current FIFO count, if >= one sample, burst-read FIFO_R_W for multiple samples.
            Returns list of (ts, ax, ay, az, gx, gy, gz, latency)
            """
            if not self.use_fifo:
                return self.read_direct()

            try:
                # Read FIFO count as one 2-byte burst and check overflow flag.
                with self._lock:
                    cnt = self.read_regs(self.spi, REG_FIFO_COUNT_H, 2)
                    status = self.read_regs(self.spi, REG_INT_STATUS, 1)
                count = (cnt[0] << 8) | cnt[1]
                overflow = count >= 512 or (bool(status) and bool(status[0] & 0x10))
            except Exception as e:
                # SPI hiccup
                logger.exception(f"FIFO count read error: {e}")
                return []

            if overflow:
                logger.warning(
                    f"[IMU] FIFO overflow detected (count={count}); resetting FIFO"
                )
                self._reset_fifo()
                return []

            if count < self.bytes_per_sample:
                return []

            limit = self.fifo_max_samples if max_samples is None else min(int(max_samples), self.fifo_max_samples)
            limit = max(1, limit)
            n_samples = count // self.bytes_per_sample
            if n_samples > limit:
                n_samples = limit

            read_len = n_samples * self.bytes_per_sample
            try:
                out = [REG_FIFO_R_W | 0x80] + [0x00] * read_len
                with self._lock:
                    ts_start = time.time()
                    resp = self.spi.xfer2(out)
                    ts_end = time.time()
                data = resp[1:]
            except Exception as e:
                logger.exception(f"FIFO burst read error: {e}")
                return []

            samples = []
            ts_now = ts_start
            dt = 1.0 / self.imu_rate if self.imu_rate > 0 else 0.001

            # Backward timestamps, clamped so consecutive bursts never overlap.
            newest_ts = ts_now - dt
            oldest_ts = ts_now - n_samples * dt
            if self._last_sample_ts is not None and oldest_ts <= self._last_sample_ts:
                oldest_ts = self._last_sample_ts + dt
            if n_samples > 1 and oldest_ts >= newest_ts:
                newest_ts = oldest_ts + dt * (n_samples - 1)
            step = (newest_ts - oldest_ts) / (n_samples - 1) if n_samples > 1 else dt
            self._last_sample_ts = newest_ts

            for i in range(n_samples):
                base = i * self.bytes_per_sample
                ax = to_int16(data[base], data[base+1]) / self.accel_scale
                ay = to_int16(data[base+2], data[base+3]) / self.accel_scale
                az = to_int16(data[base+4], data[base+5]) / self.accel_scale
                gx = to_int16(data[base+6], data[base+7]) / self.gyro_scale
                gy = to_int16(data[base+8], data[base+9]) / self.gyro_scale
                gz = to_int16(data[base+10], data[base+11]) / self.gyro_scale
                sample_ts = oldest_ts + i * step
                latency = ts_end - ts_start
                samples.append((sample_ts, ax, ay, az, gx, gy, gz, latency))
            return samples

    def _reset_fifo(self):
        """Reset the MPU-9250 FIFO after an overflow to restore sample framing."""
        try:
            with self._lock:
                self.write_reg(self.spi, REG_USER_CTRL, 0x04)  # FIFO reset
            time.sleep(0.005)
            with self._lock:
                self.write_reg(self.spi, REG_USER_CTRL, 0x60)  # FIFO_EN + I2C_MST_EN
                self.write_reg(self.spi, 0x27, 0x00)  # disable SLV0
            self._last_sample_ts = None
        except Exception as e:
            logger.exception(f"[IMU] FIFO reset error: {e}")

    def read_direct(self):
        """
        Read a single sample directly from sensor registers (no FIFO).
        Returns a list containing one tuple: [(ts, ax, ay, az, gx, gy, gz, latency)]
        """
        try:
            # Read 14 bytes from ACCEL_XOUT_H (0x3B) to GYRO_ZOUT_L (0x48)
            # This includes 6 bytes Accel, 2 bytes Temp, 6 bytes Gyro
            with self._lock:
                # Only read when a new sample is ready (DATA_RDY_INT = bit 0)
                status = self.read_regs(self.spi, REG_INT_STATUS, 1)
                if not status or not (status[0] & 0x01):
                    return []
                ts_start = time.time()
                data = self.read_regs(self.spi, REG_ACCEL_XOUT_H, 14)
                ts_end = time.time()
            
            if len(data) < 14:
                return []
                
            ax = to_int16(data[0], data[1]) / self.accel_scale
            ay = to_int16(data[2], data[3]) / self.accel_scale
            az = to_int16(data[4], data[5]) / self.accel_scale
            
            # data[6], data[7] is temperature, skipped
            
            gx = to_int16(data[8], data[9]) / self.gyro_scale
            gy = to_int16(data[10], data[11]) / self.gyro_scale
            gz = to_int16(data[12], data[13]) / self.gyro_scale
            
            latency = ts_end - ts_start
            return [(ts_start, ax, ay, az, gx, gy, gz, latency)]
            
        except Exception as e:
            logger.error(f"[IMU] Direct IMU read error: {e}")
            return []

    def read_mag(self):
        try:
            # Setup SLV0 for read 7 bytes (data + ST2)
            with self._lock:
                self.write_reg(self.spi, 0x25, 0x0C | 0x80)  # SLV0_ADDR read
                self.write_reg(self.spi, 0x26, 0x03)  # SLV0_REG HXL
                self.write_reg(self.spi, 0x27, 0x87)  # SLV0_CTRL en + 7 bytes

            # Release the bus during conversion; the MPU I2C master runs on its own.
            time.sleep(0.01)

            with self._lock:
                ts = time.time()
                raw = self.read_regs(self.spi, 0x49, 7)  # EXT_SENS_DATA
                ts_end = time.time()
                # disable again to avoid background interference
                self.write_reg(self.spi, 0x27, 0x00)
            if len(raw) < 7:
                return None
            mx = to_int16(raw[1], raw[0])
            my = to_int16(raw[3], raw[2])
            mz = to_int16(raw[5], raw[4])
            # print(f"[BMP] ADC values - mz: {mz}, my: {my}, mx: {mx}")
            latency = ts_end - ts
            return (ts, mx, my, mz, latency)
        except Exception as e:
            logger.exception(f"Mag read error: {e}")
            return None

    def read_bmp(self):
        """
        Read BMP280 using forced mode polling.
        Returns (ts, temp, pressure) or None on failure.
        """
        if not getattr(self, "_bmp_calibrated", False):
            logger.warning("[Sensors] BMP280 calibration missing; skipping read")
            return None
        try:
            # Trigger forced measurement: temp x2, pressure x16, forced mode
            self.write_reg(self.spi_bmp, 0xF4, 0x55)  # 010 << 5 | 101 << 2 | 01
            time.sleep(0.05)  # Max conversion time ~37ms for these oversampling settings

            ts = time.time()
            data = self.read_regs(self.spi_bmp, 0xF7, 6)
            ts_end = time.time()
            latency = ts_end - ts
            
            time_stamp = ts
            
            if len(data) < 6:
                return None

            # MSB-first parsing (per datasheet)
            adc_P = (data[0] << 12) | (data[1] << 4) | (data[2] >> 4)
            adc_T = (data[3] << 12) | (data[4] << 4) | (data[5] >> 4)
            # print(f"[BMP280] ADC values - Temperature: {adc_T}, Pressure: {adc_P}")
            # Compensation (your existing code, unchanged)
            var1 = ((adc_T / 16384.0) - (self.dig_T1 / 1024.0)) * self.dig_T2
            var2 = (((adc_T / 131072.0) - (self.dig_T1 / 8192.0)) ** 2) * self.dig_T3
            t_fine = var1 + var2
            temp = t_fine / 5120.0

            var1 = (t_fine / 2.0) - 64000.0
            var2 = var1 * var1 * self.dig_P6 / 32768.0
            var2 = var2 + var1 * self.dig_P5 * 2.0
            var2 = (var2 / 4.0) + (self.dig_P4 * 65536.0)
            var1 = (self.dig_P3 * var1 * var1 / 524288.0 + self.dig_P2 * var1) / 524288.0
            var1 = (1.0 + var1 / 32768.0) * self.dig_P1
            if var1 == 0:
                pressure = 0
            else:
                p = 1048576.0 - adc_P
                p = (p - (var2 / 4096.0)) * 6250.0 / var1
                var1 = self.dig_P9 * p * p / 2147483648.0
                var2 = p * self.dig_P8 / 32768.0
                pressure = (p + (var1 + var2 + self.dig_P7) / 16.0) / 100.0
            return (time_stamp, temp, pressure, latency)
        except Exception as e:
            logger.exception(f"[Sensors] BMP read error: {e}")
            return None
        
    def close(self):
        try:
            self.spi.close()
        except Exception:
            pass
        try:
            self.spi_bmp.close()
        except Exception:
            pass
