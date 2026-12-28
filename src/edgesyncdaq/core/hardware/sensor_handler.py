r"""SPI driver for the GY-91 sensor board.

The GY-91 contains an MPU-9250 inertial measurement unit, an AK8963
magnetometer (reached through the MPU-9250 I2C master), and a BMP280
barometer. The IMU uses the 512-byte hardware FIFO in burst mode by
default. Direct register polling is available for ablation studies.
"""
from __future__ import annotations

import struct

try:
    import spidev
except Exception:  # pragma: no cover - hardware dependency
    spidev = None
import logging
import threading
import time
from collections import deque

from ...utils.common import (
    MovingAverageWithOutlierRejection,
    TimeKeeper,
    to_int16,
)

logger = logging.getLogger(__name__)

# Reused unpacker for one 12-byte IMU FIFO sample (6 int16 values).
_FIFO_UNPACK = struct.Struct(">6h")



MPU_CS = 0
BMP_CS = 1

# SPI config
SPI_BUS = 0
MPU_SPI_SPEED = 8000000    # 8 MHz; you can lower it if the wiring is long
BMP_SPI_SPEED = 500000

# MPU-9250 FIFO is 512 bytes. One accel+gyro sample is 12 bytes, so the FIFO
# holds at most 42 samples (about 42 ms at 1000 Hz).
FIFO_CAPACITY_BYTES = 512
FIFO_MAX_SAMPLES = FIFO_CAPACITY_BYTES // 12  # 42
DEFAULT_FIFO_MAX_SAMPLES = 40                  # 2 samples of headroom
# AK8963 16-bit output sensitivity (datasheet, typical).
AK8963_UT_PER_LSB = 0.15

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
AK8963_ASAX = 0x10  # FUSE ROM sensitivity adjustment bytes (X, Y, Z)


# --- NEW REGISTERS for No FIFO version---
REG_ACCEL_XOUT_H = 0x3B
REG_GYRO_XOUT_H = 0x43

r"""
implemented for GY-91 module with the MPU-9250 IMU

"""
# ---------------------------
# Sensor handler optimized
# ---------------------------
class SensorHandler:
    r"""Read the MPU-9250 IMU, AK8963 magnetometer, and BMP280 barometer.

    The handler opens two SPI devices on bus 0: chip select 0 for the
    MPU-9250 and chip select 1 for the BMP280. A lock protects the shared
    SPI bus between the IMU and magnetometer threads.

    The IMU sample rate divider uses the ``1000 Hz / (1 + divisor)`` rule, so
    the actual rate can differ from the requested rate. FIFO burst
    timestamps use the real divider period, anchored to each burst arrival
    time, and track slow clock-rate skew.

    Args:
        imu_rate (int | float): Requested IMU output rate in Hz.
        use_fifo (bool, optional): Use hardware FIFO burst reads. When
            ``False``, use direct register polling. Default: ``True``.
        fifo_max_samples (int, optional): Maximum samples read in one FIFO
            burst. Values above 42 are clamped to 42. Default: ``40``.
        fifo_min_samples (int, optional): Minimum samples needed in the FIFO
            before a burst read. Clamped to the range 1..``fifo_max_samples``.
            Default: ``10``.

    Attributes:
        actual_imu_rate (float): Real IMU rate from the sample rate divider.
        dt_nominal (float): Nominal sample period in seconds.
        accel_scale (float): Accelerometer LSB per g at ±16 g.
        gyro_scale (float): Gyroscope LSB per deg/s at ±2000 deg/s.
        mag_scale (tuple[float, float, float]): AK8963 FUSE ROM axis scales.
        bytes_per_sample (int): FIFO bytes for one accel and gyro sample (12).

    Example:
        >>> sens = SensorHandler(imu_rate=1000, fifo_max_samples=40)
        >>> samples = sens.read_fifo()
        >>> ts, ax, ay, az, gx, gy, gz, latency = samples[0]
        >>> sens.close()
    """
    # Slow period tracking for the FIFO burst timestamps (per burst).
    SKEW_ALPHA = 0.02
    # Minimum-delay phase-locked loop for burst anchoring.
    PHASE_WINDOW = 32       # bursts kept for the lower-envelope observation
    PHASE_LOCK_GAIN = 0.1   # phase correction per burst

    # Online lower-envelope fit of cumulative FIFO sample count N_k against
    # burst arrival time t_k. x is passed as N_k * 1e9 ns, so x in seconds is
    # N_k and the fitted slope is the true sample period in nanoseconds per
    # sample. Upward SPI preemption spikes sit above the lower hull.
    IMU_SKEW_WINDOW = 400
    IMU_SKEW_MIN_SPAN_SAMPLES = 64.0
    IMU_SKEW_HISTORY_MAX = 7200

    # Target IMU rate is needed here because of FIFO burst-polling method
    # Mag and BMP are polled sequentially - Rate is controlled by the collector
    def __init__(self, imu_rate, use_fifo=True, fifo_max_samples=DEFAULT_FIFO_MAX_SAMPLES,
                 fifo_min_samples=10):
        r"""Initialize sensor settings (see class docstring for parameters)."""
        if spidev is None or not hasattr(spidev, "SpiDev"):
            raise ImportError("spidev is required for sensor hardware support")
        self.imu_rate = imu_rate
        self.use_fifo = use_fifo
        requested = max(1, int(fifo_max_samples))
        if requested > FIFO_MAX_SAMPLES:
            logger.warning(
                f"[Sensors] fifo_max_samples={requested} exceeds the {FIFO_MAX_SAMPLES}-sample "
                f"FIFO capacity; using {FIFO_MAX_SAMPLES}"
            )
            requested = FIFO_MAX_SAMPLES
        self.fifo_max_samples = requested
        self.fifo_min_samples = max(
            1, min(int(fifo_min_samples), self.fifo_max_samples)
        )

        # Shared SPI0 lock: imu and mag loops use the same bus
        self._lock = threading.Lock()
        # Keeps the AK8963 SLV0 transfer exclusive with FIFO resets.
        self._mag_lock = threading.Lock()
        self.chip_ids = {
            "mpu9250_who_am_i": None,
            "ak8963_wia": None,
            "bmp280_chip_id": None,
        }

        self.spi = None
        self.spi_bmp = None
        try:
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
        except Exception:
            self.close()
            raise

        # precompute scales
        self.accel_scale = 2048.0  # ±16g => 2048 LSB/g
        self.gyro_scale = 16.4     # ±2000 dps => 16.4 LSB/dps

        # to help FIFO reads: one sample size in bytes (accel6 + gyro6)
        self.bytes_per_sample = 12

        mode_str = "FIFO Burst" if self.use_fifo else "Direct Register"
        logger.info(f"[Sensors] Initialized in {mode_str} mode")

        self._last_sample_ts = None
        self._last_burst_ts = None
        self._prev_burst_emptied = False
        self.fifo_overflow_count = 0
        self.last_overflow_samples = 0
        self.fifo_overflow_samples_total = 0
        self._fifo_prev_leftover = 0
        self.fifo_partial_drain_bursts = 0
        self.fifo_partial_drain_samples = 0
        self.fifo_clamp_count = 0
        self.mag_no_data_count = 0
        self._fifo_grid_last_ns = None
        self._fifo_phase_ns = 0
        self._fifo_phase_obs = deque(maxlen=self.PHASE_WINDOW)
        self._fifo_sample_count = 0
        self._imu_clock_est = self._make_imu_clock_est()
        self._imu_skew_history = deque(maxlen=self.IMU_SKEW_HISTORY_MAX)
        self._imu_skew_last_log_ns = None

    def _make_imu_clock_est(self):
        r"""Build a period estimator whose slope limit allows slow rates."""
        dt_nominal = float(getattr(self, "dt_nominal", 0.001) or 0.001)
        return MovingAverageWithOutlierRejection(
            size=self.IMU_SKEW_WINDOW,
            use_lower_envelope=True,
            use_outlier_rejection=False,
            min_skew_span_s=self.IMU_SKEW_MIN_SPAN_SAMPLES,
            max_skew_ppm=max(5000.0, 2.0 * dt_nominal * 1e6),
        )

    def _ensure_imu_clock_est(self):
        r"""Lazily create the FIFO-period estimator for bare instances."""
        est = getattr(self, "_imu_clock_est", None)
        if est is None:
            est = self._make_imu_clock_est()
            self._imu_clock_est = est
            self._fifo_sample_count = 0
        if not hasattr(self, "_imu_skew_history"):
            self._imu_skew_history = deque(maxlen=self.IMU_SKEW_HISTORY_MAX)
            self._imu_skew_last_log_ns = None
        return est

    def _reset_imu_clock_est(self):
        r"""Clear the cumulative sample count and period fit."""
        self._fifo_sample_count = 0
        est = getattr(self, "_imu_clock_est", None)
        if est is not None:
            est.reset()
        if hasattr(self, "_imu_skew_history"):
            self._imu_skew_history.clear()
        self._imu_skew_last_log_ns = None

    def _imu_estimated_period_ns(self):
        r"""Return the lower-envelope period in ns, or None if not locked."""
        est = getattr(self, "_imu_clock_est", None)
        if est is None:
            return None
        period_ns = float(est.slope_ns_per_s)
        nominal_ns = float(getattr(self, "dt_nominal", 0.0)) * 1e9
        if period_ns <= 0 or nominal_ns <= 0:
            return None
        if not (nominal_ns * 0.9 <= period_ns <= nominal_ns * 1.1):
            return None
        return period_ns

    @property
    def imu_clock_skew_ppm(self):
        r"""Return estimated FIFO clock skew vs. nominal rate in ppm."""
        period_ns = self._imu_estimated_period_ns()
        if period_ns is None:
            return 0.0
        nominal_ns = float(getattr(self, "dt_nominal", 0.0)) * 1e9
        if nominal_ns <= 0:
            return 0.0
        return (period_ns - nominal_ns) / nominal_ns * 1e6

    def _log_imu_skew(self, ts_now_ns):
        r"""Store at most one skew sample per second for the summary."""
        if not hasattr(self, "_imu_skew_history"):
            self._imu_skew_history = deque(maxlen=self.IMU_SKEW_HISTORY_MAX)
            self._imu_skew_last_log_ns = None
        last = getattr(self, "_imu_skew_last_log_ns", None)
        if last is not None and ts_now_ns - last < 1_000_000_000:
            return
        self._imu_skew_last_log_ns = ts_now_ns
        self._imu_skew_history.append(
            (int(ts_now_ns), float(self.imu_clock_skew_ppm))
        )

    def get_imu_clock_metadata(self):
        r"""Return the estimated IMU clock period and skew metadata."""
        nominal_ns = float(getattr(self, "dt_nominal", 0.0)) * 1e9
        period_ns = self._imu_estimated_period_ns()
        skew_ppm = None
        if period_ns is not None and nominal_ns > 0:
            skew_ppm = (period_ns - nominal_ns) / nominal_ns * 1e6
        history = [
            {"ts_ns": int(ts), "skew_ppm": float(value)}
            for ts, value in getattr(self, "_imu_skew_history", [])
        ]
        return {
            "mode": "lower_envelope_fifo_period",
            "nominal_period_ns": nominal_ns,
            "estimated_period_ns": period_ns,
            "skew_ppm": skew_ppm,
            "locked": period_ns is not None,
            "fifo_sample_count": int(
                getattr(self, "_fifo_sample_count", 0) or 0
            ),
            "skew_ppm_history": history,
        }

    def write_reg(self, spi_handle, reg, value):
        r"""Write one byte to a sensor register.

        Args:
            spi_handle: Open ``spidev.SpiDev`` handle.
            reg (int): Register address.
            value (int): Byte value to write.
        """
        reg &= 0x7F  # Always mask for write
        spi_handle.xfer2([reg, value])

    def read_regs(self, spi_handle, reg, length):
        r"""Read consecutive bytes from a sensor register.

        Args:
            spi_handle: Open ``spidev.SpiDev`` handle.
            reg (int): Start register address.
            length (int): Number of bytes to read.

        Returns:
            list[int]: Read bytes.
        """
        reg = (reg & 0x7F) | 0x80  # Mask + set read bit
        out = [reg] + [0x00] * length
        resp = spi_handle.xfer2(out)
        return resp[1:]

    def _init_mpu(self):
        r"""Reset and configure the MPU-9250.

        The method sets the sample rate divider, ±16 g accel range,
        ±2000 deg/s gyro range, and either enables FIFO or direct mode.
        """
        # Reset
        self.write_reg(self.spi, REG_PWR_MGMT_1, 0x80)
        time.sleep(0.1)
        # Wake + set clock source
        self.write_reg(self.spi, REG_PWR_MGMT_1, 0x01)
        try:
            who = self.read_regs(self.spi, 0x75, 1)
            if who:
                self.chip_ids["mpu9250_who_am_i"] = int(who[0])
        except Exception:
            logger.debug("[Sensors] Could not read MPU WHO_AM_I", exc_info=True)
        # DLPF config for stability (set to 1 -> 184Hz)
        self.write_reg(self.spi, REG_CONFIG, 0x01)
        # sample rate divider: sampleRate = gyroOutputRate / (1 + SMPLRT_DIV)
        if self.imu_rate is None or self.imu_rate <= 0:
            raise ValueError("imu_rate must be greater than 0")
        smplrt_div = min(255, max(0, round(1000.0 / self.imu_rate) - 1))
        self.write_reg(self.spi, REG_SMPLRT_DIV, smplrt_div)
        # Real divider rate. It differs from the requested rate when
        # 1000 % imu_rate != 0.
        self.smplrt_div = smplrt_div
        self.actual_imu_rate = 1000.0 / (1 + smplrt_div)
        self.dt_nominal = 1.0 / self.actual_imu_rate
        self._dt_est = self.dt_nominal
        # gyro & accel full scale
        self.write_reg(self.spi, REG_GYRO_CONFIG, 0x18)   # ±2000 dps
        self.write_reg(self.spi, REG_ACCEL_CONFIG, 0x18)  # ±16g
        # ACCEL_CONFIG2 (0x1D): enable the accelerometer low-pass filter
        # (average 4 samples, about 44.8 Hz at 1 kHz) to reduce noise.
        self.write_reg(self.spi, 0x1D, 0x03)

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
        # Pace SLV0 reads so the internal master cannot overwrite
        # EXT_SENS_DATA with a second poll during one host burst. Without
        # this delay a 2 ms host wait spans two 1 kHz SLV0 reads, and the
        # second read clears the AK8963 data-ready flag before the host
        # copies the buffered sample.
        self.write_reg(self.spi, 0x67, 0x81)  # I2C_MST_DELAY_CTRL: shadow + SLV0 delay
        self.write_reg(self.spi, 0x34, 4)     # I2C_SLV4_CTRL: DLY=4 (~6 ms)
        # Bypass off
        self.write_reg(self.spi, 0x37, 0x00)

    def _write_ak8963_reg(self, reg, value, wait=0.01):
        r"""Write one AK8963 register through the MPU-9250 I2C master.

        Args:
            reg (int): AK8963 register address.
            value (int): Byte value to write.
            wait (float, optional): Delay after the transfer in seconds.
                Default: ``0.01``.
        """
        mag_lock = getattr(self, '_mag_lock', None)
        if mag_lock is None:
            mag_lock = threading.Lock()
            self._mag_lock = mag_lock
        lock = getattr(self, '_lock', None)
        if lock is None:
            lock = threading.Lock()
            self._lock = lock
        # Keep the SLV0 transfer exclusive with FIFO resets.
        with mag_lock:
            with lock:
                self.write_reg(self.spi, 0x25, 0x0C)   # SLV0_ADDR write (0x0C)
                self.write_reg(self.spi, 0x26, reg)    # SLV0_REG
                self.write_reg(self.spi, 0x63, value)  # SLV0_DO
                self.write_reg(self.spi, 0x27, 0x81)   # SLV0_CTRL en + 1 byte
            time.sleep(wait)
            with lock:
                # disable SLV0 afterwards so it doesn't interfere with FIFO
                self.write_reg(self.spi, 0x27, 0x00)

    def _read_ak8963_regs(self, reg, length, wait=0.01):
        r"""Read AK8963 registers through the MPU-9250 I2C master.

        Args:
            reg (int): Start register address.
            length (int): Number of bytes to read.
            wait (float, optional): Delay before reading the result in
                seconds. Default: ``0.01``.

        Returns:
            list[int]: Read bytes.
        """
        mag_lock = getattr(self, '_mag_lock', None)
        if mag_lock is None:
            mag_lock = threading.Lock()
            self._mag_lock = mag_lock
        lock = getattr(self, '_lock', None)
        if lock is None:
            lock = threading.Lock()
            self._lock = lock
        with mag_lock:
            with lock:
                self.write_reg(self.spi, 0x25, 0x0C | 0x80)  # SLV0_ADDR read
                self.write_reg(self.spi, 0x26, reg)          # SLV0_REG
                self.write_reg(self.spi, 0x27, 0x80 | length)  # SLV0_CTRL en + length bytes
            time.sleep(wait)
            with lock:
                data = self.read_regs(self.spi, 0x49, length)  # EXT_SENS_DATA_00
                self.write_reg(self.spi, 0x27, 0x00)
        return data

    def _init_mag(self):
        r"""Configure the AK8963 magnetometer.

        The method reads the FUSE ROM sensitivity adjustment (ASA) bytes to
        build :attr:`mag_scale`, then starts continuous 16-bit 100 Hz output.
        """
        self.mag_scale = (1.0, 1.0, 1.0)
        try:
            wia = self._read_ak8963_regs(AK8963_WHOAMI, 1, wait=0.01)
            if wia:
                self.chip_ids["ak8963_wia"] = int(wia[0])
        except Exception:
            logger.debug("[Sensors] Could not read AK8963 WIA", exc_info=True)
        try:
            # Datasheet: enter power-down mode before changing the mode.
            self._write_ak8963_reg(AK8963_CNTL1, 0x00, wait=0.01)
            time.sleep(0.01)
            # FUSE ROM access mode: read the sensitivity adjustment (ASA) bytes.
            self._write_ak8963_reg(AK8963_CNTL1, 0x0F, wait=0.02)
            asa = self._read_ak8963_regs(AK8963_ASAX, 3, wait=0.01)
            if len(asa) >= 3 and all(0 < v < 0xFF for v in asa[:3]):
                self.mag_scale = tuple(
                    ((v - 128) * 0.5) / 128.0 + 1.0 for v in asa[:3]
                )
                logger.info(
                    f"[Sensors] AK8963 FUSE ROM ASA={asa[:3]}, scale={self.mag_scale}"
                )
            else:
                logger.warning(
                    f"[Sensors] AK8963 FUSE ROM read invalid ({asa}); using unit scale"
                )
        except Exception as e:
            logger.exception(f"[Sensors] AK8963 FUSE ROM read failed: {e}")

        # Datasheet: return to power-down before continuous mode.
        self._write_ak8963_reg(AK8963_CNTL1, 0x00, wait=0.01)
        time.sleep(0.01)
        # Set AK8963 to continuous 16-bit 100Hz via SLV0 write
        self._write_ak8963_reg(AK8963_CNTL1, 0x16, wait=0.01)

        # Configure the MPU-9250 I2C master to poll AK8963 ST1..ST2
        # autonomously at ~100 Hz, so read_mag() is a single SPI read.
        try:
            with self._lock:
                self.write_reg(self.spi, 0x25, 0x0C | 0x80)  # SLV0_ADDR read
                self.write_reg(self.spi, 0x26, 0x02)          # SLV0_REG ST1
                self.write_reg(self.spi, 0x27, 0x88)          # SLV0_CTRL en + 8 bytes
                self.write_reg(self.spi, 0x67, 0x81)          # I2C_MST_DELAY_CTRL shadow+delay
                dly = min(31, max(0, round(self.actual_imu_rate / 100.0) - 1))
                self.write_reg(self.spi, 0x34, dly)   # I2C_SLV4_CTRL DLY
        except Exception:
            logger.debug("[Sensors] Could not configure autonomous mag polling", exc_info=True)

    def _parse_bmp_cal(self, cal):
        r"""Parse BMP280 compensation coefficients from the calibration block.

        Args:
            cal (bytes | list[int]): 24-byte calibration block from register
                ``0x88``.

        Raises:
            ValueError: If the block is shorter than 24 bytes.
        """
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
        r"""Reset and configure the BMP280 barometer.

        The method checks the chip ID, sets the standby and filter registers,
        puts the sensor in sleep mode for forced polling, and reads the
        compensation coefficients.
        """
        self._bmp_calibrated = False
        logger.info("[Sensors] Initializing BMP280...")
        try:
            # Check chip ID (should be 0x58)
            data = self.read_regs(self.spi_bmp, 0xD0, 1)
            chip_id = data[0] if data else None
            if chip_id is not None:
                self.chip_ids["bmp280_chip_id"] = int(chip_id)
            chip_id_text = f"0x{chip_id:02X}" if chip_id is not None else "None"
            logger.info(f"[Sensors] BMP280 chip ID: {chip_id_text} (expected 0x58)")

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
    def read_fifo(self, max_samples=None, min_samples=None):
        r"""Read available IMU samples from the hardware FIFO.

        The method checks the FIFO count and overflow flag, then burst-reads
        up to ``max_samples`` samples. All timestamp math uses integer
        nanoseconds from :meth:`TimeKeeper.get_time_ns`. Bursts follow a
        continuous predicted sample grid (spacing = tracked period) plus a
        minimum-delay phase-locked offset. Each burst records its arrival
        offset against the predicted grid; the sliding minimum of those
        offsets is the phase target, and a small phase gain moves the offset
        toward it. OS scheduling delay only adds positive offset, so the
        lower envelope stays near the true minimum delay. Inter-burst
        spacing remains smooth, and timestamps are clamped so the newest
        sample never passes the read time. The tracked period follows the
        real IMU clock slowly and is clamped to ±5% of the nominal divider
        period.

        When :attr:`use_fifo` is ``False``, the method delegates to
        :meth:`read_direct`.

        Args:
            max_samples (int, optional): Maximum samples for this read.
                ``None`` uses :attr:`fifo_max_samples`.
                Default: ``None``.
            min_samples (int, optional): Minimum samples needed in the FIFO
                before a burst read. ``None`` uses :attr:`fifo_min_samples`.
                Default: ``None``.

        Returns:
            list[tuple]: Samples as ``(ts, ax, ay, az, gx, gy, gz, latency)``.
            ``ts`` is an ``int`` in nanoseconds on the session clock;
            ``latency`` is in seconds. Accelerometer values are in g; gyro
            values are in deg/s. Returns an empty list when no sample is
            available, on overflow, or on an SPI error. An overflow resets
            the FIFO.
        """
        if not self.use_fifo:
            return self.read_direct()

        overflow = False
        count = 0
        n_samples = 0
        data = None
        try:
            # Hold the lock across the count/status check and the burst
            # read, so other SPI users cannot interleave and the FIFO
            # cannot overflow between the check and the read.
            with self._lock:
                cnt = self.read_regs(self.spi, REG_FIFO_COUNT_H, 2)
                status = self.read_regs(self.spi, REG_INT_STATUS, 1)
                # FIFO_COUNT is 13 bits: the high byte uses bits 4..0 only.
                count = ((cnt[0] & 0x1F) << 8) | cnt[1]
                overflow = count >= 512 or (
                    bool(status) and bool(status[0] & 0x10)
                )
                if not overflow and count >= self.bytes_per_sample:
                    watermark = min_samples if min_samples is not None else getattr(
                        self, "fifo_min_samples", 1
                    )
                    watermark = max(1, int(watermark))
                    if count < watermark * self.bytes_per_sample:
                        # Below the configured burst watermark: leave samples in
                        # the FIFO and let the caller sleep briefly.
                        data = None
                        n_samples = 0
                    else:
                        limit = self.fifo_max_samples if max_samples is None else min(
                            int(max_samples), self.fifo_max_samples
                        )
                        limit = max(1, limit)
                        n_samples = count // self.bytes_per_sample
                        if n_samples > limit:
                            n_samples = limit
                        read_len = n_samples * self.bytes_per_sample
                        out = [REG_FIFO_R_W | 0x80] + [0x00] * read_len
                        ts_start_ns = int(TimeKeeper.get_time_ns())
                        resp = self.spi.xfer2(out)
                        ts_end_ns = int(TimeKeeper.get_time_ns())
                        data = resp[1:]
        except Exception as e:
            # SPI hiccup
            logger.exception(f"FIFO read error: {e}")
            return []

        if overflow:
            self.fifo_overflow_count += 1
            # Exact number of samples lost in this overflow, for drop audits.
            self.last_overflow_samples = min(count, 512) // self.bytes_per_sample
            self.fifo_overflow_samples_total = (
                getattr(self, "fifo_overflow_samples_total", 0)
                + self.last_overflow_samples
            )
            logger.warning(
                f"[IMU] FIFO overflow detected (count={count}); resetting FIFO"
            )
            self._reset_fifo()
            return []

        if data is None or n_samples == 0:
            return []
        expected_bytes = n_samples * self.bytes_per_sample
        if len(data) < expected_bytes:
            logger.error(
                "[IMU] Short FIFO burst response: got %d bytes, expected %d",
                len(data), expected_bytes,
            )
            return []

        samples = []
        ts_now_ns = ts_start_ns

        # Lazily initialize state for objects built without __init__.
        if not hasattr(self, '_fifo_phase_obs'):
            self._fifo_phase_obs = deque(maxlen=self.PHASE_WINDOW)
            self._fifo_grid_last_ns = None
            self._fifo_phase_ns = 0
            self._fifo_prev_leftover = 0

        # Elapsed time between bursts, from integer nanoseconds.
        elapsed_ns = None
        if self._last_burst_ts is not None:
            elapsed_ns = ts_now_ns - self._last_burst_ts
        self._last_burst_ts = ts_now_ns

        total_samples = count // self.bytes_per_sample
        emptied = total_samples <= limit
        if not emptied:
            self.fifo_partial_drain_bursts = (
                getattr(self, "fifo_partial_drain_bursts", 0) + 1
            )
            self.fifo_partial_drain_samples = (
                getattr(self, "fifo_partial_drain_samples", 0)
                + (total_samples - n_samples)
            )
        prev_emptied = getattr(self, '_prev_burst_emptied', False)
        self._prev_burst_emptied = emptied

        # Newer samples still in the FIFO after a partial drain. The newest
        # sample of this burst is that many periods older than the FIFO head.
        remaining_samples = max(0, total_samples - n_samples)
        # Every received sample is new on this read path. The grid and the
        # cumulative count advance by the exact number of emitted samples.
        advance_samples = max(1, n_samples)

        # Arrival time of the newest sample in this burst. Samples left in
        # the FIFO are newer than this burst, so they take time away from
        # the read instant.
        prev_dt_ns = max(1, int(round(self._dt_est * 1e9)))
        obs_arrival_ns = ts_now_ns - remaining_samples * prev_dt_ns

        # Online lower-envelope fit of cumulative FIFO sample count N_k
        # against burst arrival time t_k. SPI preemption delays move an
        # arrival later, above the lower hull, so they do not pull the fit.
        est = self._ensure_imu_clock_est()
        # Reject SPI-preemption spikes once the fit is locked. Before lock,
        # keep all points so the lower hull can find the initial slope.
        est.use_outlier_rejection = (
            self._imu_estimated_period_ns() is not None
        )
        self._fifo_sample_count = (
            int(getattr(self, "_fifo_sample_count", 0)) + advance_samples
        )
        est.update(
            obs_arrival_ns,
            t_cam=self._fifo_sample_count * 1_000_000_000,
        )
        period_ns = self._imu_estimated_period_ns()
        if period_ns is not None:
            # Interpolate this burst with T_imu(t) from the fit.
            self._dt_est = period_ns / 1e9
            self._log_imu_skew(ts_now_ns)
        elif (
            elapsed_ns is not None
            and elapsed_ns > 0
            and emptied
            and prev_emptied
        ):
            # Fallback until the envelope has enough span to lock the period.
            observed_dt = elapsed_ns / 1e9 / n_samples
            lo = self.dt_nominal * 0.95
            hi = self.dt_nominal * 1.05
            if lo <= observed_dt <= hi:
                self._dt_est += self.SKEW_ALPHA * (
                    observed_dt - self._dt_est
                )

        # Integer period for this burst (nanoseconds) from T_imu(t).
        dt_ns = max(1, int(round(self._dt_est * 1e9)))
        # Latest allowed time for the newest sample of this burst. Samples
        # still in the FIFO are older than this burst, so only they take
        # time away from the read instant. A full drain ends at the read.
        obs_newest_ns = ts_now_ns - remaining_samples * dt_ns

        # Phase-locked grid anchoring. The grid advances only by integer
        # period steps. The offset between the observed (minimum-delay)
        # anchor and the grid is tracked with a sliding lower envelope, and
        # a small gain moves the phase toward it without snapping.
        if self._fifo_grid_last_ns is None:
            grid_newest_ns = obs_newest_ns
            self._fifo_phase_ns = 0
            self._fifo_phase_obs.clear()
            self._fifo_phase_obs.append(0)
        else:
            grid_newest_ns = (
                self._fifo_grid_last_ns + advance_samples * dt_ns
            )
            obs_offset = obs_newest_ns - grid_newest_ns
            self._fifo_phase_obs.append(obs_offset)
            target_phase = min(self._fifo_phase_obs)
            delta_phase = target_phase - self._fifo_phase_ns
            step = int(round(delta_phase * self.PHASE_LOCK_GAIN))
            if step == 0 and delta_phase != 0:
                step = 1 if delta_phase > 0 else -1
            self._fifo_phase_ns += step
        self._fifo_grid_last_ns = grid_newest_ns

        newest_ts_ns = grid_newest_ns + self._fifo_phase_ns
        if newest_ts_ns > ts_now_ns:
            # Never stamp a sample after the read time. Bounded to clock.
            newest_ts_ns = ts_now_ns
            self._fifo_phase_ns = newest_ts_ns - grid_newest_ns
        oldest_ts_ns = newest_ts_ns - (n_samples - 1) * dt_ns
        spacing_ns = dt_ns
        allow_future = False
        if (
            self._last_sample_ts is not None
            and oldest_ts_ns <= self._last_sample_ts
        ):
            # Overlap is transient (late burst or rate change). Place the
            # samples evenly in integer nanoseconds so timestamps move
            # forward, never overlap, and never pass the read time. Leave
            # room for samples that are still in the FIFO.
            floor_ns = self._last_sample_ts
            ceiling_ns = ts_now_ns
            target_end = ceiling_ns - remaining_samples * dt_ns
            if target_end <= floor_ns:
                target_end = ceiling_ns
            span = target_end - floor_ns
            if span > 0:
                spacing_ns = max(1, span // (n_samples + 1))
                oldest_ts_ns = floor_ns + spacing_ns
                newest_ts_ns = (
                    oldest_ts_ns + (n_samples - 1) * spacing_ns
                )
                if newest_ts_ns > ceiling_ns:
                    # No room for distinct timestamps in the clock span.
                    # Step by 1 ns and let newest pass the read time by at
                    # most n_samples ns; timestamps stay monotonic.
                    spacing_ns = 1
                    oldest_ts_ns = floor_ns + 1
                    newest_ts_ns = oldest_ts_ns + (n_samples - 1)
                    allow_future = True
                    self.fifo_clamp_count = (
                        getattr(self, "fifo_clamp_count", 0) + 1
                    )
            else:
                # The clock did not advance. Step by 1 ns from the last
                # emitted sample so timestamps stay strictly monotonic.
                spacing_ns = 1
                oldest_ts_ns = floor_ns + 1
                newest_ts_ns = oldest_ts_ns + (n_samples - 1)
                allow_future = True
                self.fifo_clamp_count = (
                    getattr(self, "fifo_clamp_count", 0) + 1
                )
        if not allow_future:
            newest_ts_ns = min(newest_ts_ns, ts_now_ns)
            oldest_ts_ns = min(oldest_ts_ns, ts_now_ns)
        last_emitted_ts = None

        for i, (ax_raw, ay_raw, az_raw, gx_raw, gy_raw, gz_raw) in enumerate(
            _FIFO_UNPACK.iter_unpack(bytes(data[:expected_bytes]))
        ):
            ax = ax_raw / self.accel_scale
            ay = ay_raw / self.accel_scale
            az = az_raw / self.accel_scale
            gx = gx_raw / self.gyro_scale
            gy = gy_raw / self.gyro_scale
            gz = gz_raw / self.gyro_scale
            sample_ts_ns = oldest_ts_ns + i * spacing_ns
            if not allow_future:
                sample_ts_ns = min(sample_ts_ns, ts_now_ns)
            last_emitted_ts = sample_ts_ns
            # Time from this sample's acquisition to the end of the read
            # (FIFO dwell plus SPI transfer), in seconds.
            latency = (ts_end_ns - sample_ts_ns) / 1e9
            samples.append(
                (sample_ts_ns, ax, ay, az, gx, gy, gz, latency)
            )
        # Track the real last emitted timestamp, not a pre-clamp value.
        self._last_sample_ts = (
            last_emitted_ts
            if last_emitted_ts is not None
            else min(newest_ts_ns, ts_now_ns)
        )
        return samples

    def flush_fifo(self):
        r"""Reset the FIFO and drop pre-session samples before recording.

        The reset clears the burst timestamp state, so samples from before
        the session clock anchor cannot enter a new recording. In direct
        mode (``use_fifo`` is ``False``) only the timestamp state is cleared.
        """
        if not self.use_fifo:
            self._last_sample_ts = None
            self._last_burst_ts = None
            self._prev_burst_emptied = False
            self._fifo_grid_last_ns = None
            self._fifo_phase_ns = 0
            self._fifo_phase_obs.clear()
            self._fifo_prev_leftover = 0
            self._reset_imu_clock_est()
            return
        self._reset_fifo()

    def _reset_fifo(self):
        r"""Reset the MPU-9250 FIFO after an overflow.

        The reset restores sample framing and clears the burst timestamp
        state.
        """
        try:
            mag_lock = getattr(self, '_mag_lock', None)
            if mag_lock is None:
                mag_lock = threading.Lock()
                self._mag_lock = mag_lock
            lock = getattr(self, '_lock', None)
            if lock is None:
                lock = threading.Lock()
                self._lock = lock
            # Hold both locks across the whole reset sequence, so a FIFO
            # reset cannot interleave with a magnetometer SLV0 transfer.
            with mag_lock:
                with lock:
                    self.write_reg(self.spi, REG_USER_CTRL, 0x04)  # FIFO reset
                    time.sleep(0.005)
                    self.write_reg(self.spi, REG_USER_CTRL, 0x60)  # FIFO_EN + I2C_MST_EN
                    # Restore autonomous AK8963 SLV0 polling so read_mag() keeps
                    # receiving fresh data after a FIFO reset.
                    self.write_reg(self.spi, 0x25, 0x8C)   # SLV0_ADDR read
                    self.write_reg(self.spi, 0x26, 0x02)   # SLV0_REG ST1
                    self.write_reg(self.spi, 0x27, 0x88)   # SLV0_CTRL en + 8 bytes
                    self._last_sample_ts = None
                    self._last_burst_ts = None
                    self._prev_burst_emptied = False
                    self._fifo_grid_last_ns = None
                    self._fifo_phase_ns = 0
                    self._fifo_phase_obs.clear()
                    self._fifo_prev_leftover = 0
                    self._reset_imu_clock_est()
        except Exception as e:
            logger.exception(f"[IMU] FIFO reset error: {e}")

    def read_direct(self):
        r"""Read one IMU sample directly from the output registers.

        The method returns a sample only when the data-ready interrupt bit
        is set.

        Returns:
            list[tuple]: One tuple
            ``(ts_ns, ax, ay, az, gx, gy, gz, latency_s)`` when a sample is
            ready, else an empty list. ``ts_ns`` is an integer in
            nanoseconds on the session clock; ``latency_s`` is in seconds.
        """
        try:
            # Read 14 bytes from ACCEL_XOUT_H (0x3B) to GYRO_ZOUT_L (0x48)
            # This includes 6 bytes Accel, 2 bytes Temp, 6 bytes Gyro
            with self._lock:
                # Only read when a new sample is ready (DATA_RDY_INT = bit 0)
                status = self.read_regs(self.spi, REG_INT_STATUS, 1)
                if not status or not (status[0] & 0x01):
                    return []
                ts_start = int(TimeKeeper.get_time_ns())
                data = self.read_regs(self.spi, REG_ACCEL_XOUT_H, 14)
                ts_end = int(TimeKeeper.get_time_ns())

            if len(data) < 14:
                return []

            ax = to_int16(data[0], data[1]) / self.accel_scale
            ay = to_int16(data[2], data[3]) / self.accel_scale
            az = to_int16(data[4], data[5]) / self.accel_scale

            # data[6], data[7] is temperature, skipped

            gx = to_int16(data[8], data[9]) / self.gyro_scale
            gy = to_int16(data[10], data[11]) / self.gyro_scale
            gz = to_int16(data[12], data[13]) / self.gyro_scale

            latency = (ts_end - ts_start) / 1e9
            return [(ts_start, ax, ay, az, gx, gy, gz, latency)]

        except Exception as e:
            logger.error(f"[IMU] Direct IMU read error: {e}")
            return []

    def read_mag(self):
        r"""Read one magnetometer sample from the AK8963.

        The method reads ST1, HXL..HZH, and ST2 in one I2C-master burst and
        accepts the sample only when the ST1 data-ready bit is set. The
        method applies the FUSE ROM sensitivity scale and converts the
        result to microtesla.

        Returns:
            tuple | None: ``(ts_ns, mx_uT, my_uT, mz_uT, latency_s)`` on
            success, or ``None`` when no new sample is ready or on a read
            error. ``ts_ns`` is an integer in nanoseconds on the session
            clock; ``latency_s`` is in seconds.
        """
        mag_lock = getattr(self, '_mag_lock', None)
        if mag_lock is None:
            mag_lock = threading.Lock()
            self._mag_lock = mag_lock
        try:
            with mag_lock:
                ts_start = int(TimeKeeper.get_time_ns())
                with self._lock:
                    raw = self.read_regs(self.spi, 0x49, 8)  # EXT_SENS_DATA_00
                    ts_end = int(TimeKeeper.get_time_ns())
            if len(raw) < 8:
                return None
            # ST1 bit 0 is DRDY. Without it the read would repeat an old
            # sample when the poll and the AK8963 update drift in phase.
            if not (raw[0] & 0x01):
                self.mag_no_data_count = (
                    getattr(self, "mag_no_data_count", 0) + 1
                )
                return None
            # Magnetic sensor overflow (HOFL): the sample is saturated.
            if raw[7] & 0x08:
                logger.warning("[Sensors] Magnetometer overflow; sample discarded")
                return None
            # Apply the FUSE ROM sensitivity adjustment and convert to uT.
            mx = to_int16(raw[2], raw[1]) * self.mag_scale[0] * AK8963_UT_PER_LSB
            my = to_int16(raw[4], raw[3]) * self.mag_scale[1] * AK8963_UT_PER_LSB
            mz = to_int16(raw[6], raw[5]) * self.mag_scale[2] * AK8963_UT_PER_LSB
            latency = (ts_end - ts_start) / 1e9
            ts_mid = ts_start + (ts_end - ts_start) // 2
            return (ts_mid, mx, my, mz, latency)
        except Exception as e:
            logger.exception(f"Mag read error: {e}")
            return None

    def read_bmp(self):
        r"""Read one BMP280 temperature and pressure sample.

        The method triggers a forced-mode measurement, waits for the
        conversion, and applies the datasheet compensation formulas.

        Returns:
            tuple | None: ``(ts_ns, temp_c, pressure_hpa, latency_s)`` on
            success, or ``None`` when calibration is missing or a read error
            occurs. ``ts_ns`` is an integer in nanoseconds on the session
            clock; ``latency_s`` is in seconds.
        """
        if not getattr(self, "_bmp_calibrated", False):
            logger.warning("[Sensors] BMP280 calibration missing; skipping read")
            return None
        try:
            # Trigger forced measurement: temp x2, pressure x16, forced mode
            ts_start = int(TimeKeeper.get_time_ns())
            self.write_reg(self.spi_bmp, 0xF4, 0x55)  # 010 << 5 | 101 << 2 | 01

            # Let the chip enter measuring mode before polling STATUS.
            # Bit 3 (0x08) is 1 while a conversion is in progress and 0 when
            # the new result is ready.
            time.sleep(0.002)
            poll_deadline = time.monotonic() + 0.1
            ready = False
            while time.monotonic() < poll_deadline:
                status = self.read_regs(self.spi_bmp, 0xF3, 1)
                if status and (status[0] & 0x08) == 0:
                    ready = True
                    break
                time.sleep(0.001)
            if not ready:
                logger.warning("[Sensors] BMP280 conversion timeout")
                return None
            ts_ready = int(TimeKeeper.get_time_ns())
            # Stamp near the midpoint of the actual conversion window.
            time_stamp = ts_start + (ts_ready - ts_start) // 2
            data = self.read_regs(self.spi_bmp, 0xF7, 6)
            ts_end = int(TimeKeeper.get_time_ns())
            # Latency spans trigger to read end, including the conversion wait.
            latency = (ts_end - ts_start) / 1e9

            if len(data) < 6:
                return None

            # MSB-first parsing (per datasheet)
            adc_P = (data[0] << 12) | (data[1] << 4) | (data[2] >> 4)
            adc_T = (data[3] << 12) | (data[4] << 4) | (data[5] >> 4)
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

    def hardware_info(self):
        r"""Return sensor identity and configuration for the run manifest."""
        return {
            "board": "GY-91",
            "mpu9250_who_am_i": getattr(self, "chip_ids", {}).get(
                "mpu9250_who_am_i"
            ),
            "ak8963_wia": getattr(self, "chip_ids", {}).get("ak8963_wia"),
            "bmp280_chip_id": getattr(self, "chip_ids", {}).get(
                "bmp280_chip_id"
            ),
            "requested_imu_rate_hz": getattr(self, "imu_rate", None),
            "actual_imu_rate_hz": getattr(self, "actual_imu_rate", None),
            "fifo_enabled": bool(getattr(self, "use_fifo", False)),
            "fifo_max_samples": getattr(self, "fifo_max_samples", None),
            "mag_scale": list(getattr(self, "mag_scale", ())),
        }

    def close(self):
        r"""Close both SPI device handles, including partial initialization."""
        for attr in ("spi", "spi_bmp"):
            handle = getattr(self, attr, None)
            if handle is None:
                continue
            try:
                handle.close()
            except Exception:
                logger.debug("[Sensors] Could not close %s", attr, exc_info=True)
            setattr(self, attr, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
