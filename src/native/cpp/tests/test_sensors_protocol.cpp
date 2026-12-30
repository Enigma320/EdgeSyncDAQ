/** @file test_sensors_protocol.cpp
 *  @brief Bit-exact sensor, BMP280, NMEA, and UBX protocol tests.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "edgesyncdaq/board_handler.hpp"
#include "edgesyncdaq/gps_handler.hpp"
#include "edgesyncdaq/spi0_handler.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__,  \
                         #condition);                                        \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

bool near(double a, double b, double tolerance = 1e-9) {
    return std::fabs(a - b) <= tolerance;
}

void put_u16(std::uint8_t* out, std::uint16_t value) {
    out[0] = static_cast<std::uint8_t>(value & 0xFFU);
    out[1] = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
}

void put_u32(std::uint8_t* out, std::uint32_t value) {
    out[0] = static_cast<std::uint8_t>(value & 0xFFU);
    out[1] = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
    out[2] = static_cast<std::uint8_t>((value >> 16U) & 0xFFU);
    out[3] = static_cast<std::uint8_t>((value >> 24U) & 0xFFU);
}

void test_mpu() {
    std::uint8_t bytes[12] = {
        0x08, 0x00,  // +2048 -> +1 g
        0xF8, 0x00,  // -2048 -> -1 g
        0x00, 0x00,  // 0 g
        0x06, 0x68,  // 1640 -> 100 dps
        0xF9, 0x98,  // -1640 -> -100 dps
        0x00, 0x00,
    };
    const auto sample = edgesyncdaq::decode_mpu_axes(bytes);
    CHECK(near(sample.ax, 1.0));
    CHECK(near(sample.ay, -1.0));
    CHECK(near(sample.az, 0.0));
    CHECK(near(sample.gx, 100.0));
    CHECK(near(sample.gy, -100.0));
    CHECK(near(sample.gz, 0.0));
}

void test_ak8963() {
    const std::uint8_t asa_unit[3] = {128U, 128U, 128U};
    const auto unit = edgesyncdaq::ak8963_scale(asa_unit);
    CHECK(near(unit[0], 1.0));
    const std::uint8_t asa_high[3] = {200U, 56U, 128U};
    const auto scale = edgesyncdaq::ak8963_scale(asa_high);
    CHECK(near(scale[0], ((200.0 - 128.0) * 0.5) / 128.0 + 1.0));
    CHECK(near(scale[1], ((56.0 - 128.0) * 0.5) / 128.0 + 1.0));

    // ST1 DRDY, X=+100, Y=-100, Z=+1000, ST2 no overflow.
    const std::uint8_t good[8] = {
        0x01, 0x64, 0x00, 0x9C, 0xFF, 0xE8, 0x03, 0x00};
    edgesyncdaq::MagSample sample;
    CHECK(edgesyncdaq::parse_ak8963_sample(good, asa_unit, sample));
    CHECK(near(sample.x_uT, 100.0 * 0.15));
    CHECK(near(sample.y_uT, -100.0 * 0.15));
    CHECK(near(sample.z_uT, 1000.0 * 0.15));

    const std::uint8_t no_drdy[8] = {
        0x00, 0x64, 0x00, 0x9C, 0xFF, 0xE8, 0x03, 0x00};
    CHECK(!edgesyncdaq::parse_ak8963_sample(no_drdy, asa_unit, sample));
    const std::uint8_t overflow[8] = {
        0x01, 0x64, 0x00, 0x9C, 0xFF, 0xE8, 0x03, 0x08};
    CHECK(!edgesyncdaq::parse_ak8963_sample(overflow, asa_unit, sample));
}

void test_bmp280_bosch_vector() {
    edgesyncdaq::BmpCalibration cal;
    cal.dig_T1 = 27504U;
    cal.dig_T2 = 26435;
    cal.dig_T3 = -1000;
    cal.dig_P1 = 36477U;
    cal.dig_P2 = -10685;
    cal.dig_P3 = 3024;
    cal.dig_P4 = 2855;
    cal.dig_P5 = 14074;
    cal.dig_P6 = -7;
    cal.dig_P7 = 15500;
    cal.dig_P8 = -14600;
    cal.dig_P9 = 6000;
    const auto result = edgesyncdaq::bmp280_compensate(519888U, 415148U, cal);
    CHECK(near(result.temperature_c, 25.08247793081682, 1e-9));
    CHECK(near(result.pressure_hpa, 1005.9127304185312, 1e-9));

    // Parsing signed little-endian calibration matches field-by-field.
    std::uint8_t raw[24] = {};
    put_u16(raw + 0, 27504U);
    put_u16(raw + 2, static_cast<std::uint16_t>(26435));
    put_u16(raw + 4, static_cast<std::uint16_t>(-1000));
    put_u16(raw + 6, 36477U);
    put_u16(raw + 8, static_cast<std::uint16_t>(-10685));
    put_u16(raw + 10, static_cast<std::uint16_t>(3024));
    put_u16(raw + 12, static_cast<std::uint16_t>(2855));
    put_u16(raw + 14, static_cast<std::uint16_t>(14074));
    put_u16(raw + 16, static_cast<std::uint16_t>(-7));
    put_u16(raw + 18, static_cast<std::uint16_t>(15500));
    put_u16(raw + 20, static_cast<std::uint16_t>(-14600));
    put_u16(raw + 22, static_cast<std::uint16_t>(6000));
    edgesyncdaq::BmpCalibration parsed;
    CHECK(edgesyncdaq::BmpCalibration::from_bytes(raw, 24U, parsed));
    CHECK(parsed.dig_T1 == 27504U);
    CHECK(parsed.dig_T2 == 26435);
    CHECK(parsed.dig_T3 == -1000);
    CHECK(parsed.dig_P1 == 36477U);
    CHECK(parsed.dig_P9 == 6000);
    CHECK(!edgesyncdaq::BmpCalibration::from_bytes(raw, 23U, parsed));
}

void test_nmea() {
    const auto fix = edgesyncdaq::parse_nmea_gga(
        "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47");
    CHECK(fix.has_value());
    if (fix.has_value()) {
        CHECK(near(fix->latitude, 48.0 + 7.038 / 60.0, 1e-9));
        CHECK(near(fix->longitude, 11.0 + 31.0 / 60.0, 1e-9));
        CHECK(fix->gps_qual == 1);
        CHECK(fix->num_sats == 8);
        CHECK(near(fix->horizontal_dil, 0.9));
        CHECK(near(fix->altitude, 545.4));
        CHECK(fix->altitude_units == 'M');
        CHECK(near(fix->time_of_day_s, 12.0 * 3600.0 + 35.0 * 60.0 + 19.0));
    }
    CHECK(!edgesyncdaq::parse_nmea_gga(
        "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*48"));
    CHECK(!edgesyncdaq::parse_nmea_gga("not-a-sentence"));
    CHECK(edgesyncdaq::parse_nmea_gga(
        "$GPGGA,000000,0000.000,S,00000.000,W,0,00,,0.0,M,,M,,*00").has_value() == false);
}

void test_ubx() {
    const std::uint8_t body[8] = {0x01, 0x07, 0x04, 0x00, 0x11, 0x22, 0x33, 0x44};
    const auto checksum = edgesyncdaq::ubx_checksum(body, sizeof(body));
    CHECK(checksum.first == 0xB6);
    CHECK(checksum.second == 0xA5);
    const auto built = edgesyncdaq::build_ubx_frame(0x01, 0x07, body + 4, 4U);
    CHECK(built.size() == 12U);
    CHECK(built[0] == 0xB5 && built[1] == 0x62);

    std::uint8_t payload[92] = {};
    put_u32(payload + 0, 1000U);                 // iTOW
    put_u16(payload + 4, 2026U);                 // year
    payload[6] = 12U;                            // month
    payload[7] = 29U;                            // day
    payload[8] = 12U;                            // hour
    payload[9] = 0U;                             // minute
    payload[10] = 0U;                            // second
    payload[11] = 0x07U;                         // date/time/fully resolved
    put_u32(payload + 12, 15000000U);            // tAcc
    put_u32(payload + 16, 500000000U);           // nano (0.5 s)
    payload[20] = 3U;                            // fixType
    payload[23] = 10U;                           // numSV
    put_u32(payload + 24, 510000000U);           // lon
    put_u32(payload + 28, 350000000U);           // lat
    put_u32(payload + 32, 125000U);              // height
    put_u32(payload + 36, 120000U);              // hMSL
    put_u32(payload + 40, 2500U);                // hAcc
    put_u32(payload + 44, 4000U);                // vAcc
    put_u32(payload + 48, 10U);                  // velN
    put_u32(payload + 52, static_cast<std::uint32_t>(-20));  // velE
    put_u32(payload + 56, 0U);                   // velD
    put_u32(payload + 76, 110U);                 // pDOP
    const std::int64_t rx_ts = 1798545601000000000LL;
    const auto fix = edgesyncdaq::parse_ubx_nav_pvt(payload, sizeof(payload), rx_ts);
    CHECK(fix.has_value());
    if (fix.has_value()) {
        CHECK(near(fix->latitude, 35.0));
        CHECK(near(fix->longitude, 51.0));
        CHECK(near(fix->altitude, 120.0));
        CHECK(fix->num_sats == 10);
        CHECK(fix->gps_qual == 3);
        CHECK(near(fix->horizontal_dil, 1.1));
        CHECK(near(fix->pdop, 1.1));
        CHECK(fix->t_acc_ns == 15000000);
        CHECK(fix->h_acc_mm == 2500);
        CHECK(fix->v_acc_mm == 4000);
        CHECK(near(fix->vel_n_mps, 0.01));
        CHECK(near(fix->vel_e_mps, -0.02));
        CHECK(near(fix->vel_d_mps, 0.0));
        CHECK(fix->utc_valid);
        CHECK(fix->utc_ns == 1798545600500000000LL);
    }
    const auto skewed = edgesyncdaq::parse_ubx_nav_pvt(
        payload, sizeof(payload), 1798545700000000000LL);
    CHECK(skewed.has_value() && !skewed->utc_valid);
    CHECK(!edgesyncdaq::parse_ubx_nav_pvt(payload, 91U, rx_ts).has_value());

    // Stream resynchronization with garbage and an implausible length.
    const auto frame = edgesyncdaq::build_ubx_frame(0x01, 0x07, payload, sizeof(payload));
    std::vector<std::uint8_t> stream = {0x00, 0xB5, 0x62, 0x01, 0x07, 0xFF, 0xFF};
    stream.insert(stream.end(), frame.begin(), frame.end());
    stream.push_back(0xB5);
    stream.push_back(0x62);
    std::vector<edgesyncdaq::UbxFrame> frames;
    std::vector<std::uint8_t> remainder;
    edgesyncdaq::find_ubx_frames(stream, frames, remainder);
    CHECK(frames.size() == 1U);
    CHECK(frames[0].msg_class == 0x01 && frames[0].msg_id == 0x07);
    CHECK(frames[0].payload.size() == 92U);
    CHECK(remainder.size() == 2U);

    const auto config = edgesyncdaq::build_ubx_ram_config(115200U, 5);
    std::vector<edgesyncdaq::UbxFrame> config_frames;
    edgesyncdaq::find_ubx_frames(config, config_frames, remainder);
    CHECK(config_frames.size() == 3U);
    CHECK(config_frames[0].msg_class == 0x06 && config_frames[0].msg_id == 0x00);
    CHECK(config_frames[1].msg_class == 0x06 && config_frames[1].msg_id == 0x08);
    CHECK(config_frames[2].msg_class == 0x06 && config_frames[2].msg_id == 0x01);
    for (const auto& item : config_frames) {
        CHECK(!(item.msg_class == 0x06 && item.msg_id == 0x09));
    }
}

void test_board_flag_masking() {
    const auto sample = edgesyncdaq::BoardHandler::hil_sample(1000000000LL, 0U);
    const auto masked = edgesyncdaq::BoardHandler::apply_flags(sample, false, false);
    CHECK(near(masked.temp_c, 0.0));
    CHECK(near(masked.cpu_util, 0.0));
    CHECK(near(masked.per_core[0], 0.0) && near(masked.per_core[3], 0.0));
    CHECK(near(masked.cpu_freq_mhz, 0.0));
    CHECK(masked.throttled == "0x0");
    CHECK(near(masked.iowait, 0.0));
    CHECK(masked.dirty_kb == 0U && masked.writeback_kb == 0U);
    const auto temp_only = edgesyncdaq::BoardHandler::apply_flags(sample, true, false);
    CHECK(near(temp_only.temp_c, sample.temp_c));
    CHECK(near(temp_only.cpu_util, 0.0));
    const auto cpu_only = edgesyncdaq::BoardHandler::apply_flags(sample, false, true);
    CHECK(near(cpu_only.temp_c, 0.0));
    CHECK(near(cpu_only.cpu_util, sample.cpu_util));
    CHECK(near(cpu_only.per_core[0], sample.per_core[0]));
}

}  // namespace

int main() {
    test_mpu();
    test_ak8963();
    test_bmp280_bosch_vector();
    test_nmea();
    test_ubx();
    test_board_flag_masking();
    if (failures != 0) {
        std::fprintf(stderr, "%d sensor protocol checks failed\n", failures);
        return 1;
    }
    std::printf("sensor protocols: all checks passed\n");
    return 0;
}
