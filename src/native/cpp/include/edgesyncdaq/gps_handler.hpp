/** @file gps_handler.hpp
 *  @brief NMEA GGA, UBX-NAV-PVT, and RAM-only u-blox configuration helpers.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace edgesyncdaq {

inline constexpr std::uint8_t kUbxSync1 = 0xB5;
inline constexpr std::uint8_t kUbxSync2 = 0x62;
inline constexpr std::uint8_t kUbxClassNav = 0x01;
inline constexpr std::uint8_t kUbxClassCfg = 0x06;
inline constexpr std::uint8_t kUbxNavPvtId = 0x07;
inline constexpr std::uint8_t kUbxCfgPrtId = 0x00;
inline constexpr std::uint8_t kUbxCfgMsgId = 0x01;
inline constexpr std::uint8_t kUbxCfgRateId = 0x08;
inline constexpr std::size_t kUbxNavPvtLength = 92U;
inline constexpr std::size_t kUbxMaxPayload = 8192U;

/** @brief One validated NMEA GGA fix. */
struct NmeaFix {
    double latitude = 0.0;  ///< Decimal degrees, south negative.
    double longitude = 0.0;  ///< Decimal degrees, west negative.
    double altitude = 0.0;  ///< Altitude in metres.
    char altitude_units = 'M';  ///< Altitude unit character.
    int num_sats = 0;  ///< Number of satellites in use.
    int gps_qual = 0;  ///< GGA quality indicator.
    double horizontal_dil = 0.0;  ///< Horizontal dilution of precision.
    double time_of_day_s = 0.0;  ///< UTC time of day in seconds.
};

/** @brief Return the XOR checksum of an NMEA sentence body.
 *  @param body Bytes between '$' and '*', not including either delimiter.
 */
std::uint8_t nmea_xor_checksum(std::string_view body);

/** @brief Parse and validate one GGA sentence including its checksum. */
std::optional<NmeaFix> parse_nmea_gga(std::string_view sentence);

/** @brief Return the two Fletcher-8 check bytes of a UBX body. */
std::pair<std::uint8_t, std::uint8_t> ubx_checksum(const std::uint8_t* data,
                                                   std::size_t length);

/** @brief Build one UBX frame with sync bytes and checksum. */
std::vector<std::uint8_t> build_ubx_frame(std::uint8_t msg_class,
                                          std::uint8_t msg_id,
                                          const std::uint8_t* payload,
                                          std::size_t payload_length);

/** @brief Decoded UBX-NAV-PVT fields used by the CSV schema. */
struct UbxNavPvt {
    std::int64_t rx_ts_ns = 0;
    std::int64_t utc_ns = 0;
    bool utc_valid = false;
    double latitude = 0.0;
    double longitude = 0.0;
    double altitude = 0.0;
    int num_sats = 0;
    int gps_qual = 0;
    double horizontal_dil = 0.0;
    double pdop = 0.0;
    std::int64_t t_acc_ns = 0;
    std::int64_t h_acc_mm = 0;
    std::int64_t v_acc_mm = 0;
    double vel_n_mps = 0.0;
    double vel_e_mps = 0.0;
    double vel_d_mps = 0.0;
    std::uint8_t valid = 0;
};

/** @brief Parse a 92-byte UBX-NAV-PVT payload.
 *
 *  The UTC time is derived from the integer calendar fields and the signed
 *  nanosecond field without any floating-point epoch conversion.
 */
std::optional<UbxNavPvt> parse_ubx_nav_pvt(const std::uint8_t* payload,
                                           std::size_t length,
                                           std::int64_t rx_ts_ns,
                                           double max_clock_skew_s = 5.0);

/** @brief One extracted UBX frame from a byte stream. */
struct UbxFrame {
    std::uint8_t msg_class = 0;
    std::uint8_t msg_id = 0;
    std::vector<std::uint8_t> payload;
};

/** @brief Extract valid UBX frames and return the incomplete tail. */
void find_ubx_frames(const std::vector<std::uint8_t>& buffer,
                     std::vector<UbxFrame>& frames,
                     std::vector<std::uint8_t>& remainder);

/** @brief Build RAM-only CFG-PRT, CFG-RATE, and CFG-MSG frames.
 *
 *  The returned byte stream contains no flash-save command.
 */
std::vector<std::uint8_t> build_ubx_ram_config(std::uint32_t baudrate,
                                               int rate_hz,
                                               int out_proto_mask = 0x01);

/** @brief Read GPS fixes from a serial NEO-M8N receiver. */
class GPSHandler {
public:
    /** @brief Construct for a serial port and baud rate. */
    GPSHandler(std::string device = "/dev/ttyAMA0",
               std::uint32_t baudrate = 9600U);
    ~GPSHandler();
    GPSHandler(const GPSHandler&) = delete;
    GPSHandler& operator=(const GPSHandler&) = delete;

    /** @brief Open the UART as 8N1 and configure RAM-only messages. */
    bool open(std::string& error);
    /** @brief Close the UART. */
    void close();
    /** @brief Read and parse the next fix, blocking up to timeout_ms. */
    bool read_fix(UbxNavPvt& out, int timeout_ms, std::string& error);
    /** @brief Send raw bytes to the receiver. */
    bool write_bytes(const std::uint8_t* data, std::size_t length) const;

private:
    std::string device_;
    std::uint32_t baudrate_;
    int fd_ = -1;
    std::vector<std::uint8_t> buffer_;
};

}  // namespace edgesyncdaq
