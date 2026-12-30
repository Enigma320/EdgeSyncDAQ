/** @file spi0_handler.hpp
 *  @brief GY-91 SPI0 protocol helpers and hardware handler.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edgesyncdaq {

/** @brief MPU-9250 accelerometer scale at +/-16 g. */
inline constexpr double kMpuAccelLsbPerG = 2048.0;
/** @brief MPU-9250 gyroscope scale at +/-2000 dps. */
inline constexpr double kMpuGyroLsbPerDps = 16.4;
/** @brief AK8963 sensitivity in microtesla per LSB. */
inline constexpr double kAk8963UtPerLsb = 0.15;
/** @brief MPU-9250 chip select device. */
inline constexpr const char* kMpuDevice = "/dev/spidev0.0";
/** @brief BMP280 chip select device. */
inline constexpr const char* kBmpDevice = "/dev/spidev0.1";
/** @brief MPU-9250 SPI clock in hertz. */
inline constexpr std::uint32_t kMpuSpiSpeedHz = 8000000U;
/** @brief BMP280 SPI clock in hertz. */
inline constexpr std::uint32_t kBmpSpiSpeedHz = 500000U;

// MPU-9250 / AK8963 / BMP280 register constants.
inline constexpr std::uint8_t kRegSmplrtDiv = 0x19;
inline constexpr std::uint8_t kRegConfig = 0x1A;
inline constexpr std::uint8_t kRegGyroConfig = 0x1B;
inline constexpr std::uint8_t kRegAccelConfig = 0x1C;
inline constexpr std::uint8_t kRegAccelConfig2 = 0x1D;
inline constexpr std::uint8_t kRegFifoEn = 0x23;
inline constexpr std::uint8_t kRegI2cMstCtrl = 0x24;
inline constexpr std::uint8_t kRegI2cSlv0Addr = 0x25;
inline constexpr std::uint8_t kRegI2cSlv0Reg = 0x26;
inline constexpr std::uint8_t kRegI2cSlv0Ctrl = 0x27;
inline constexpr std::uint8_t kRegI2cMstDelayCtrl = 0x67;
inline constexpr std::uint8_t kRegI2cSlv4Ctrl = 0x34;
inline constexpr std::uint8_t kRegExtSensData00 = 0x49;
inline constexpr std::uint8_t kRegI2cSlv0Do = 0x63;
inline constexpr std::uint8_t kRegUserCtrl = 0x6A;
inline constexpr std::uint8_t kRegPwrMgmt1 = 0x6B;
inline constexpr std::uint8_t kRegFifoCountH = 0x72;
inline constexpr std::uint8_t kRegFifoCountL = 0x73;
inline constexpr std::uint8_t kRegFifoRw = 0x74;
inline constexpr std::uint8_t kRegWhoAmI = 0x75;
inline constexpr std::uint8_t kRegIntStatus = 0x3A;
inline constexpr std::uint8_t kRegAccelXoutH = 0x3B;
inline constexpr std::uint8_t kAk8963Wia = 0x00;
inline constexpr std::uint8_t kAk8963St1 = 0x02;
inline constexpr std::uint8_t kAk8963Hxl = 0x03;
inline constexpr std::uint8_t kAk8963Cntl1 = 0x0A;
inline constexpr std::uint8_t kAk8963Asax = 0x10;
inline constexpr std::uint8_t kAk8963Address = 0x0C;
inline constexpr std::uint8_t kAkWhoAmI = 0x48;
inline constexpr std::uint8_t kBmpChipIdReg = 0xD0;
inline constexpr std::uint8_t kBmpCalibReg = 0x88;
inline constexpr std::uint8_t kBmpStatusReg = 0xF3;
inline constexpr std::uint8_t kBmpCtrlMeasReg = 0xF4;
inline constexpr std::uint8_t kBmpConfigReg = 0xF5;
inline constexpr std::uint8_t kBmpDataReg = 0xF7;
inline constexpr std::uint8_t kBmpResetReg = 0xE0;
inline constexpr std::uint8_t kBmpChipIdValue = 0x58;

/** @brief One scaled IMU sample. */
struct ImuSample {
    double ax = 0.0;  ///< Acceleration X in g.
    double ay = 0.0;  ///< Acceleration Y in g.
    double az = 0.0;  ///< Acceleration Z in g.
    double gx = 0.0;  ///< Angular rate X in deg/s.
    double gy = 0.0;  ///< Angular rate Y in deg/s.
    double gz = 0.0;  ///< Angular rate Z in deg/s.
};

/** @brief One scaled magnetometer sample in microtesla. */
struct MagSample {
    double x_uT = 0.0;
    double y_uT = 0.0;
    double z_uT = 0.0;
};

/** @brief BMP280 factory calibration coefficients. */
struct BmpCalibration {
    std::uint16_t dig_T1 = 0;
    std::int16_t dig_T2 = 0;
    std::int16_t dig_T3 = 0;
    std::uint16_t dig_P1 = 0;
    std::int16_t dig_P2 = 0;
    std::int16_t dig_P3 = 0;
    std::int16_t dig_P4 = 0;
    std::int16_t dig_P5 = 0;
    std::int16_t dig_P6 = 0;
    std::int16_t dig_P7 = 0;
    std::int16_t dig_P8 = 0;
    std::int16_t dig_P9 = 0;

    /** @brief Parse 24 little-endian calibration bytes from register 0x88. */
    static bool from_bytes(const std::uint8_t* data,
                           std::size_t length,
                           BmpCalibration& out);
};

/** @brief Compensated BMP280 measurement. */
struct BmpResult {
    double temperature_c = 0.0;
    double pressure_hpa = 0.0;
};

/** @brief Apply the exact Bosch floating-point compensation formula. */
BmpResult bmp280_compensate(std::uint32_t adc_T,
                            std::uint32_t adc_P,
                            const BmpCalibration& cal);

/** @brief Compute the three AK8963 FUSE ROM axis scale factors. */
std::array<double, 3> ak8963_scale(const std::uint8_t asa[3]);

/** @brief Parse one 8-byte AK8963 ST1..ST2 burst.
 *  @return False when DRDY is clear or HOFL (ST2 bit 3) is set.
 */
bool parse_ak8963_sample(const std::uint8_t raw[8],
                         const std::uint8_t asa[3],
                         MagSample& out);

/** @brief Decode 12 big-endian MPU FIFO/register bytes into scaled axes. */
ImuSample decode_mpu_axes(const std::uint8_t bytes[12]);

/** @brief Live SPI0 sensor handler with RAII file descriptors. */
class Spi0Handler {
public:
    /** @brief Construct with default Linux spidev devices. */
    Spi0Handler(std::string mpu_device = kMpuDevice,
                std::string bmp_device = kBmpDevice);
    ~Spi0Handler();
    Spi0Handler(const Spi0Handler&) = delete;
    Spi0Handler& operator=(const Spi0Handler&) = delete;

    /** @brief Open devices and configure MPU-9250, AK8963, and BMP280. */
    bool open(std::string& error);
    /** @brief Close both SPI device handles. */
    void close();
    /** @brief Read one direct-register IMU sample. */
    bool read_imu(ImuSample& out, std::string& error) const;
    /** @brief Read one magnetometer sample through EXT_SENS_DATA. */
    bool read_mag(MagSample& out, std::string& error);
    /** @brief Trigger and read one compensated BMP280 sample. */
    bool read_bmp(BmpResult& out, std::string& error);
    /** @brief Read and decode complete MPU FIFO samples. */
    bool read_fifo(std::vector<ImuSample>& samples,
                   int max_samples,
                   std::string& error);
    /** @brief Last read WHO_AM_I value. */
    std::uint8_t mpu_who_am_i() const { return mpu_who_am_i_; }

private:
    bool spi_write(int fd, std::uint8_t reg, std::uint8_t value) const;
    bool spi_read(int fd,
                  std::uint8_t reg,
                  std::uint8_t* out,
                  std::size_t length) const;
    bool init_mpu(std::string& error);
    bool init_mag(std::string& error);
    bool init_bmp(std::string& error);
    bool ak_write(std::uint8_t reg, std::uint8_t value);
    bool ak_read(std::uint8_t reg,
                 std::uint8_t* out,
                 std::size_t length);

    std::string mpu_device_;
    std::string bmp_device_;
    int mpu_fd_ = -1;
    int bmp_fd_ = -1;
    std::uint8_t mpu_who_am_i_ = 0;
    std::uint8_t asa_[3] = {128, 128, 128};
    BmpCalibration bmp_cal_;
    bool bmp_calibrated_ = false;
};

}  // namespace edgesyncdaq
