/** @file spi0_handler.cpp
 *  @brief GY-91 SPI0 protocol helpers and hardware handler.
 */
#include "edgesyncdaq/spi0_handler.hpp"

#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <thread>

namespace edgesyncdaq {
namespace {

std::uint16_t read_u16_le(const std::uint8_t* data) {
    return static_cast<std::uint16_t>(data[0]) |
           static_cast<std::uint16_t>(
               static_cast<std::uint16_t>(data[1]) << 8U);
}

std::int16_t read_s16_le(const std::uint8_t* data) {
    return static_cast<std::int16_t>(read_u16_le(data));
}

std::int16_t read_s16_be(const std::uint8_t* data) {
    return static_cast<std::int16_t>(
        static_cast<std::uint16_t>(data[0] << 8U) |
        static_cast<std::uint16_t>(data[1]));
}

int open_spidev(const std::string& device,
                std::uint32_t speed_hz,
                std::string& error) {
    const int fd = ::open(device.c_str(), O_RDWR);
    if (fd < 0) {
        error = "cannot open " + device + ": " + std::strerror(errno);
        return -1;
    }
    std::uint8_t mode = 0U;
    std::uint8_t bits = 8U;
    if (::ioctl(fd, SPI_IOC_WR_MODE, &mode) < 0 ||
        ::ioctl(fd, SPI_IOC_WR_BITS_PER_WORD, &bits) < 0 ||
        ::ioctl(fd, SPI_IOC_WR_MAX_SPEED_HZ, &speed_hz) < 0) {
        error = "SPI configuration failed for " + device + ": " +
                std::strerror(errno);
        ::close(fd);
        return -1;
    }
    return fd;
}

bool transfer(int fd,
              const std::uint8_t* tx,
              std::uint8_t* rx,
              std::size_t length) {
    if (length > 4096U) {
        return false;
    }
    spi_ioc_transfer tr{};
    tr.tx_buf = reinterpret_cast<unsigned long>(tx);
    tr.rx_buf = reinterpret_cast<unsigned long>(rx);
    tr.len = static_cast<std::uint32_t>(length);
    tr.speed_hz = 0U;
    tr.bits_per_word = 8U;
    tr.delay_usecs = 0U;
    int rc = 0;
    do {
        rc = ::ioctl(fd, SPI_IOC_MESSAGE(1), &tr);
    } while (rc < 0 && errno == EINTR);
    return rc >= 0;
}

void sleep_ms(int milliseconds) {
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

}  // namespace

bool BmpCalibration::from_bytes(const std::uint8_t* data,
                                std::size_t length,
                                BmpCalibration& out) {
    if (data == nullptr || length < 24U) {
        return false;
    }
    out.dig_T1 = read_u16_le(data + 0);
    out.dig_T2 = read_s16_le(data + 2);
    out.dig_T3 = read_s16_le(data + 4);
    out.dig_P1 = read_u16_le(data + 6);
    out.dig_P2 = read_s16_le(data + 8);
    out.dig_P3 = read_s16_le(data + 10);
    out.dig_P4 = read_s16_le(data + 12);
    out.dig_P5 = read_s16_le(data + 14);
    out.dig_P6 = read_s16_le(data + 16);
    out.dig_P7 = read_s16_le(data + 18);
    out.dig_P8 = read_s16_le(data + 20);
    out.dig_P9 = read_s16_le(data + 22);
    return true;
}

BmpResult bmp280_compensate(std::uint32_t adc_T,
                            std::uint32_t adc_P,
                            const BmpCalibration& cal) {
    const double adc_temp = static_cast<double>(adc_T);
    const double adc_press = static_cast<double>(adc_P);
    const double t1 = static_cast<double>(cal.dig_T1);
    const double t2 = static_cast<double>(cal.dig_T2);
    const double t3 = static_cast<double>(cal.dig_T3);
    double var1 = ((adc_temp / 16384.0) - (t1 / 1024.0)) * t2;
    double var2 = (((adc_temp / 131072.0) - (t1 / 8192.0)) *
                   ((adc_temp / 131072.0) - (t1 / 8192.0))) * t3;
    const double t_fine = var1 + var2;
    BmpResult result;
    result.temperature_c = t_fine / 5120.0;

    var1 = (t_fine / 2.0) - 64000.0;
    var2 = var1 * var1 * static_cast<double>(cal.dig_P6) / 32768.0;
    var2 = var2 + var1 * static_cast<double>(cal.dig_P5) * 2.0;
    var2 = (var2 / 4.0) + (static_cast<double>(cal.dig_P4) * 65536.0);
    var1 = (static_cast<double>(cal.dig_P3) * var1 * var1 / 524288.0 +
            static_cast<double>(cal.dig_P2) * var1) / 524288.0;
    var1 = (1.0 + var1 / 32768.0) * static_cast<double>(cal.dig_P1);
    if (var1 == 0.0) {
        result.pressure_hpa = 0.0;
        return result;
    }
    double p = 1048576.0 - adc_press;
    p = (p - (var2 / 4096.0)) * 6250.0 / var1;
    var1 = static_cast<double>(cal.dig_P9) * p * p / 2147483648.0;
    var2 = p * static_cast<double>(cal.dig_P8) / 32768.0;
    result.pressure_hpa =
        (p + (var1 + var2 + static_cast<double>(cal.dig_P7)) / 16.0) / 100.0;
    return result;
}

std::array<double, 3> ak8963_scale(const std::uint8_t asa[3]) {
    std::array<double, 3> scale{};
    for (std::size_t index = 0U; index < 3U; ++index) {
        scale[index] =
            ((static_cast<double>(asa[index]) - 128.0) * 0.5) / 128.0 + 1.0;
    }
    return scale;
}

bool parse_ak8963_sample(const std::uint8_t raw[8],
                         const std::uint8_t asa[3],
                         MagSample& out) {
    if ((raw[0] & 0x01U) == 0U) {
        return false;
    }
    if ((raw[7] & 0x08U) != 0U) {
        return false;
    }
    const auto scale = ak8963_scale(asa);
    out.x_uT = static_cast<double>(read_s16_le(raw + 1)) * scale[0] *
               kAk8963UtPerLsb;
    out.y_uT = static_cast<double>(read_s16_le(raw + 3)) * scale[1] *
               kAk8963UtPerLsb;
    out.z_uT = static_cast<double>(read_s16_le(raw + 5)) * scale[2] *
               kAk8963UtPerLsb;
    return true;
}

ImuSample decode_mpu_axes(const std::uint8_t bytes[12]) {
    ImuSample sample;
    sample.ax = static_cast<double>(read_s16_be(bytes + 0)) / kMpuAccelLsbPerG;
    sample.ay = static_cast<double>(read_s16_be(bytes + 2)) / kMpuAccelLsbPerG;
    sample.az = static_cast<double>(read_s16_be(bytes + 4)) / kMpuAccelLsbPerG;
    sample.gx = static_cast<double>(read_s16_be(bytes + 6)) / kMpuGyroLsbPerDps;
    sample.gy = static_cast<double>(read_s16_be(bytes + 8)) / kMpuGyroLsbPerDps;
    sample.gz = static_cast<double>(read_s16_be(bytes + 10)) / kMpuGyroLsbPerDps;
    return sample;
}

Spi0Handler::Spi0Handler(std::string mpu_device, std::string bmp_device)
    : mpu_device_(std::move(mpu_device)),
      bmp_device_(std::move(bmp_device)) {}

Spi0Handler::~Spi0Handler() { close(); }

void Spi0Handler::close() {
    if (mpu_fd_ >= 0) {
        ::close(mpu_fd_);
        mpu_fd_ = -1;
    }
    if (bmp_fd_ >= 0) {
        ::close(bmp_fd_);
        bmp_fd_ = -1;
    }
}

bool Spi0Handler::spi_write(int fd,
                            std::uint8_t reg,
                            std::uint8_t value) const {
    std::uint8_t tx[2] = {static_cast<std::uint8_t>(reg & 0x7FU), value};
    std::uint8_t rx[2] = {0U, 0U};
    return transfer(fd, tx, rx, sizeof(tx));
}

bool Spi0Handler::spi_read(int fd,
                           std::uint8_t reg,
                           std::uint8_t* out,
                           std::size_t length) const {
    if (length > 4095U) {
        return false;
    }
    std::uint8_t tx[4096] = {};
    std::uint8_t rx[4096] = {};
    tx[0] = static_cast<std::uint8_t>(reg | 0x80U);
    if (!transfer(fd, tx, rx, length + 1U)) {
        return false;
    }
    std::memcpy(out, rx + 1, length);
    return true;
}

bool Spi0Handler::ak_write(std::uint8_t reg, std::uint8_t value) {
    if (!spi_write(mpu_fd_, kRegI2cSlv0Addr, kAk8963Address) ||
        !spi_write(mpu_fd_, kRegI2cSlv0Reg, reg) ||
        !spi_write(mpu_fd_, kRegI2cSlv0Do, value) ||
        !spi_write(mpu_fd_, kRegI2cSlv0Ctrl, 0x81U)) {
        return false;
    }
    sleep_ms(10);
    return spi_write(mpu_fd_, kRegI2cSlv0Ctrl, 0x00U);
}

bool Spi0Handler::ak_read(std::uint8_t reg,
                          std::uint8_t* out,
                          std::size_t length) {
    if (length > 31U) {
        return false;
    }
    if (!spi_write(mpu_fd_, kRegI2cSlv0Addr,
                   static_cast<std::uint8_t>(kAk8963Address | 0x80U)) ||
        !spi_write(mpu_fd_, kRegI2cSlv0Reg, reg) ||
        !spi_write(mpu_fd_, kRegI2cSlv0Ctrl,
                   static_cast<std::uint8_t>(0x80U | length))) {
        return false;
    }
    sleep_ms(10);
    const bool ok = spi_read(mpu_fd_, kRegExtSensData00, out, length);
    const bool disabled = spi_write(mpu_fd_, kRegI2cSlv0Ctrl, 0x00U);
    return ok && disabled;
}

bool Spi0Handler::init_mpu(std::string& error) {
    std::uint8_t who = 0U;
    if (spi_read(mpu_fd_, kRegWhoAmI, &who, 1U)) {
        mpu_who_am_i_ = who;
    }
    if (!spi_write(mpu_fd_, kRegPwrMgmt1, 0x80U)) {
        error = "MPU-9250 reset write failed";
        return false;
    }
    sleep_ms(100);
    if (!spi_write(mpu_fd_, kRegPwrMgmt1, 0x01U) ||
        !spi_write(mpu_fd_, kRegSmplrtDiv, 0x00U) ||
        !spi_write(mpu_fd_, kRegConfig, 0x03U) ||
        !spi_write(mpu_fd_, kRegGyroConfig, 0x18U) ||
        !spi_write(mpu_fd_, kRegAccelConfig, 0x18U) ||
        !spi_write(mpu_fd_, kRegAccelConfig2, 0x03U) ||
        !spi_write(mpu_fd_, kRegFifoEn, 0x78U) ||
        !spi_write(mpu_fd_, kRegUserCtrl, 0x04U)) {
        error = "MPU-9250 configuration write failed";
        return false;
    }
    sleep_ms(10);
    if (!spi_write(mpu_fd_, kRegUserCtrl, 0x60U) ||
        !spi_write(mpu_fd_, kRegI2cMstCtrl, 0x0DU) ||
        !spi_write(mpu_fd_, kRegI2cMstDelayCtrl, 0x81U) ||
        !spi_write(mpu_fd_, kRegI2cSlv4Ctrl, 0x04U)) {
        error = "MPU-9250 I2C master setup failed";
        return false;
    }
    return true;
}

bool Spi0Handler::init_mag(std::string& error) {
    std::uint8_t wia = 0U;
    ak_read(kAk8963Wia, &wia, 1U);
    if (!ak_write(kAk8963Cntl1, 0x00U)) {
        error = "AK8963 power-down write failed";
        return false;
    }
    sleep_ms(10);
    if (!ak_write(kAk8963Cntl1, 0x0FU)) {
        error = "AK8963 FUSE ROM mode write failed";
        return false;
    }
    sleep_ms(20);
    std::uint8_t asa[3] = {128U, 128U, 128U};
    if (ak_read(kAk8963Asax, asa, 3U)) {
        bool valid = true;
        for (const std::uint8_t value : asa) {
            if (value == 0U || value == 0xFFU) {
                valid = false;
            }
        }
        if (valid) {
            asa_[0] = asa[0];
            asa_[1] = asa[1];
            asa_[2] = asa[2];
        }
    }
    if (!ak_write(kAk8963Cntl1, 0x00U)) {
        return false;
    }
    sleep_ms(10);
    if (!ak_write(kAk8963Cntl1, 0x16U)) {
        error = "AK8963 continuous mode write failed";
        return false;
    }
    // Autonomous SLV0 polling of ST1..ST2 into EXT_SENS_DATA_00..07.
    if (!spi_write(mpu_fd_, kRegI2cSlv0Addr,
                   static_cast<std::uint8_t>(kAk8963Address | 0x80U)) ||
        !spi_write(mpu_fd_, kRegI2cSlv0Reg, kAk8963St1) ||
        !spi_write(mpu_fd_, kRegI2cSlv0Ctrl, 0x88U)) {
        error = "AK8963 autonomous polling setup failed";
        return false;
    }
    spi_write(mpu_fd_, kRegI2cMstDelayCtrl, 0x81U);
    return true;
}

bool Spi0Handler::init_bmp(std::string& error) {
    std::uint8_t chip_id = 0U;
    if (!spi_read(bmp_fd_, kBmpChipIdReg, &chip_id, 1U)) {
        error = "BMP280 chip ID read failed";
        return false;
    }
    spi_write(bmp_fd_, kBmpResetReg, 0xB6U);
    sleep_ms(20);
    if (!spi_write(bmp_fd_, kBmpConfigReg, 0x10U) ||
        !spi_write(bmp_fd_, kBmpCtrlMeasReg, 0x3FU)) {
        error = "BMP280 configuration failed";
        return false;
    }
    std::uint8_t cal[24] = {};
    if (!spi_read(bmp_fd_, kBmpCalibReg, cal, sizeof(cal)) ||
        !BmpCalibration::from_bytes(cal, sizeof(cal), bmp_cal_)) {
        error = "BMP280 calibration read failed";
        return false;
    }
    bmp_calibrated_ = (chip_id == kBmpChipIdValue) || (chip_id != 0U);
    return true;
}

bool Spi0Handler::open(std::string& error) {
    close();
    mpu_fd_ = open_spidev(mpu_device_, kMpuSpiSpeedHz, error);
    if (mpu_fd_ < 0) {
        return false;
    }
    bmp_fd_ = open_spidev(bmp_device_, kBmpSpiSpeedHz, error);
    if (bmp_fd_ < 0) {
        close();
        return false;
    }
    if (!init_mpu(error) || !init_mag(error) || !init_bmp(error)) {
        close();
        return false;
    }
    return true;
}

bool Spi0Handler::read_imu(ImuSample& out, std::string& error) const {
    std::uint8_t data[14] = {};
    if (mpu_fd_ < 0 || !spi_read(mpu_fd_, kRegAccelXoutH, data, sizeof(data))) {
        error = "MPU-9250 direct read failed";
        return false;
    }
    std::uint8_t axes[12] = {};
    std::memcpy(axes + 0, data + 0, 6U);
    std::memcpy(axes + 6, data + 8, 6U);
    out = decode_mpu_axes(axes);
    return true;
}

bool Spi0Handler::read_mag(MagSample& out, std::string& error) {
    if (mpu_fd_ < 0) {
        error = "MPU-9250 is not open";
        return false;
    }
    std::uint8_t raw[8] = {};
    if (!spi_read(mpu_fd_, kRegExtSensData00, raw, sizeof(raw))) {
        error = "AK8963 burst read failed";
        return false;
    }
    if (!parse_ak8963_sample(raw, asa_, out)) {
        error = "AK8963 sample not ready or overflow";
        return false;
    }
    return true;
}

bool Spi0Handler::read_bmp(BmpResult& out, std::string& error) {
    if (bmp_fd_ < 0 || !bmp_calibrated_) {
        error = "BMP280 is not calibrated";
        return false;
    }
    if (!spi_write(bmp_fd_, kBmpCtrlMeasReg, 0x55U)) {
        error = "BMP280 trigger failed";
        return false;
    }
    sleep_ms(2);
    bool ready = false;
    for (int attempt = 0; attempt < 100; ++attempt) {
        std::uint8_t status = 0U;
        if (!spi_read(bmp_fd_, kBmpStatusReg, &status, 1U)) {
            break;
        }
        if ((status & 0x08U) == 0U) {
            ready = true;
            break;
        }
        sleep_ms(1);
    }
    if (!ready) {
        error = "BMP280 conversion timeout";
        return false;
    }
    std::uint8_t data[6] = {};
    if (!spi_read(bmp_fd_, kBmpDataReg, data, sizeof(data))) {
        error = "BMP280 data read failed";
        return false;
    }
    const std::uint32_t adc_P =
        (static_cast<std::uint32_t>(data[0]) << 12U) |
        (static_cast<std::uint32_t>(data[1]) << 4U) |
        (static_cast<std::uint32_t>(data[2]) >> 4U);
    const std::uint32_t adc_T =
        (static_cast<std::uint32_t>(data[3]) << 12U) |
        (static_cast<std::uint32_t>(data[4]) << 4U) |
        (static_cast<std::uint32_t>(data[5]) >> 4U);
    out = bmp280_compensate(adc_T, adc_P, bmp_cal_);
    return true;
}

bool Spi0Handler::read_fifo(std::vector<ImuSample>& samples,
                            int max_samples,
                            std::string& error) {
    samples.clear();
    if (mpu_fd_ < 0) {
        error = "MPU-9250 is not open";
        return false;
    }
    std::uint8_t count_bytes[2] = {};
    if (!spi_read(mpu_fd_, kRegFifoCountH, count_bytes, 2U)) {
        error = "MPU-9250 FIFO count read failed";
        return false;
    }
    const int bytes = (static_cast<int>(count_bytes[0]) << 8) |
                      static_cast<int>(count_bytes[1]);
    int sample_count = bytes / 12;
    if (sample_count <= 0) {
        return true;
    }
    const int limit = max_samples > 0 ? max_samples : 40;
    if (sample_count > limit) {
        sample_count = limit;
    }
    if (sample_count > 42) {
        sample_count = 42;
    }
    constexpr int kMaxFifoBurstSamples = 42;
    constexpr std::size_t kFifoSampleBytes = 12U;
    constexpr std::size_t kMaxFifoBurstBytes =
        static_cast<std::size_t>(kMaxFifoBurstSamples) * kFifoSampleBytes;
    const std::size_t byte_count =
        static_cast<std::size_t>(sample_count) * kFifoSampleBytes;
    if (samples.capacity() < static_cast<std::size_t>(sample_count)) {
        samples.reserve(static_cast<std::size_t>(sample_count));
    }
    std::array<std::uint8_t, kMaxFifoBurstBytes> raw{};
    if (!spi_read(mpu_fd_, kRegFifoRw, raw.data(), byte_count)) {
        error = "MPU-9250 FIFO burst read failed";
        samples.clear();
        return false;
    }
    for (int index = 0; index < sample_count; ++index) {
        samples.push_back(decode_mpu_axes(
            raw.data() + static_cast<std::size_t>(index) * kFifoSampleBytes));
    }
    return true;
}

}  // namespace edgesyncdaq
