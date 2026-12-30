/** @file gps_handler.cpp
 *  @brief NMEA GGA, UBX-NAV-PVT, and RAM-only u-blox configuration.
 */
#include "edgesyncdaq/gps_handler.hpp"

#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "edgesyncdaq/common.hpp"

namespace edgesyncdaq {
namespace {

std::uint16_t read_u16_le(const std::uint8_t* data) {
    return static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(data[0]) |
        (static_cast<std::uint16_t>(data[1]) << 8U));
}

std::uint32_t read_u32_le(const std::uint8_t* data) {
    return static_cast<std::uint32_t>(data[0]) |
           (static_cast<std::uint32_t>(data[1]) << 8U) |
           (static_cast<std::uint32_t>(data[2]) << 16U) |
           (static_cast<std::uint32_t>(data[3]) << 24U);
}

std::int32_t read_s32_le(const std::uint8_t* data) {
    return static_cast<std::int32_t>(read_u32_le(data));
}

void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
}

bool parse_double_field(const std::string& text, double& out) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0' ||
        !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

bool parse_int_field(const std::string& text, int& out) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<int>(value);
    return true;
}

bool parse_coordinate(const std::string& text,
                      const std::string& hemisphere,
                      unsigned degree_digits,
                      double& out) {
    if (text.empty() || hemisphere.size() != 1U ||
        text.size() <= degree_digits) {
        return false;
    }
    double raw = 0.0;
    if (!parse_double_field(text, raw)) {
        return false;
    }
    const double scale = degree_digits == 3U ? 100.0 : 100.0;
    const double degrees = std::floor(raw / scale);
    const double minutes = raw - degrees * scale;
    double value = degrees + minutes / 60.0;
    const char hemi = hemisphere[0];
    if (hemi == 'S' || hemi == 's' || hemi == 'W' || hemi == 'w') {
        value = -value;
    } else if (hemi != 'N' && hemi != 'n' && hemi != 'E' && hemi != 'e') {
        return false;
    }
    out = value;
    return true;
}

std::int64_t days_from_civil(int year, unsigned month, unsigned day) {
    year -= month <= 2U ? 1 : 0;
    const int era = (year >= 0 ? year : year - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(year - era * 400);
    const unsigned doy =
        (153U * (month + (month > 2U ? static_cast<unsigned>(-3) : 9U)) + 2U) /
            5U +
        day - 1U;
    const unsigned doe = yoe * 365U + yoe / 4U - yoe / 100U + doy;
    return static_cast<std::int64_t>(era) * 146097LL +
           static_cast<std::int64_t>(doe) - 719468LL;
}

bool compute_utc_ns(int year,
                    int month,
                    int day,
                    int hour,
                    int minute,
                    int second,
                    std::int32_t nano,
                    std::int64_t& out) {
    if (year < 1970 || year > 2200 || month < 1 || month > 12 ||
        day < 1 || day > 31 || hour < 0 || hour > 23 ||
        minute < 0 || minute > 59 || second < 0 || second > 60 ||
        nano < -999999999 || nano > 999999999) {
        return false;
    }
    static const int kDaysInMonth[12] = {
        31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int limit = kDaysInMonth[month - 1];
    const bool leap = (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
    if (month == 2 && leap) {
        limit = 29;
    }
    if (day > limit) {
        return false;
    }
    const std::int64_t days = days_from_civil(
        year, static_cast<unsigned>(month), static_cast<unsigned>(day));
    const std::int64_t seconds = days * 86400LL + hour * 3600LL +
                                 minute * 60LL + second;
    out = seconds * 1000000000LL + static_cast<std::int64_t>(nano);
    return true;
}

std::vector<std::string> split_csv(std::string_view text) {
    std::vector<std::string> fields;
    std::size_t start = 0U;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        if (comma == std::string_view::npos) {
            fields.emplace_back(text.substr(start));
            break;
        }
        fields.emplace_back(text.substr(start, comma - start));
        start = comma + 1U;
    }
    return fields;
}

int hex_value(char ch) {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'A' && ch <= 'F') {
        return ch - 'A' + 10;
    }
    if (ch >= 'a' && ch <= 'f') {
        return ch - 'a' + 10;
    }
    return -1;
}

}  // namespace

std::uint8_t nmea_xor_checksum(std::string_view body) {
    std::uint8_t checksum = 0U;
    for (const char ch : body) {
        checksum = static_cast<std::uint8_t>(
            checksum ^ static_cast<std::uint8_t>(ch));
    }
    return checksum;
}

std::optional<NmeaFix> parse_nmea_gga(std::string_view sentence) {
    if (sentence.size() < 12U || sentence.front() != '$') {
        return std::nullopt;
    }
    const std::size_t star = sentence.rfind('*');
    if (star == std::string_view::npos || star + 3U != sentence.size()) {
        return std::nullopt;
    }
    const int hi = hex_value(sentence[star + 1U]);
    const int lo = hex_value(sentence[star + 2U]);
    if (hi < 0 || lo < 0) {
        return std::nullopt;
    }
    const std::string_view body = sentence.substr(1U, star - 1U);
    const auto expected = static_cast<std::uint8_t>((hi << 4) | lo);
    if (nmea_xor_checksum(body) != expected) {
        return std::nullopt;
    }
    const auto fields = split_csv(body);
    if (fields.size() < 11U || fields[0].size() < 3U ||
        fields[0].compare(fields[0].size() - 3U, 3U, "GGA") != 0) {
        return std::nullopt;
    }
    NmeaFix fix;
    if (!parse_coordinate(fields[2], fields[3], 2U, fix.latitude) ||
        !parse_coordinate(fields[4], fields[5], 3U, fix.longitude)) {
        return std::nullopt;
    }
    if (!parse_int_field(fields[6], fix.gps_qual) ||
        !parse_int_field(fields[7], fix.num_sats) ||
        !parse_double_field(fields[8], fix.horizontal_dil) ||
        !parse_double_field(fields[9], fix.altitude)) {
        return std::nullopt;
    }
    fix.altitude_units = fields[10].empty() ? 'M' : fields[10][0];
    if (!fields[1].empty()) {
        std::size_t dot = fields[1].find('.');
        std::string whole = dot == std::string::npos
                                ? fields[1]
                                : fields[1].substr(0U, dot);
        if (whole.size() >= 6U) {
            const int hh = std::stoi(whole.substr(0U, 2U));
            const int mm = std::stoi(whole.substr(2U, 2U));
            const double ss = dot == std::string::npos
                                  ? std::stod(whole.substr(4U))
                                  : std::stod(fields[1].substr(4U));
            fix.time_of_day_s = hh * 3600.0 + mm * 60.0 + ss;
        }
    }
    return fix;
}

std::pair<std::uint8_t, std::uint8_t> ubx_checksum(const std::uint8_t* data,
                                                   std::size_t length) {
    std::uint8_t ck_a = 0U;
    std::uint8_t ck_b = 0U;
    for (std::size_t index = 0U; index < length; ++index) {
        ck_a = static_cast<std::uint8_t>(ck_a + data[index]);
        ck_b = static_cast<std::uint8_t>(ck_b + ck_a);
    }
    return {ck_a, ck_b};
}

std::vector<std::uint8_t> build_ubx_frame(std::uint8_t msg_class,
                                          std::uint8_t msg_id,
                                          const std::uint8_t* payload,
                                          std::size_t payload_length) {
    std::vector<std::uint8_t> frame;
    frame.reserve(payload_length + 8U);
    frame.push_back(kUbxSync1);
    frame.push_back(kUbxSync2);
    frame.push_back(msg_class);
    frame.push_back(msg_id);
    frame.push_back(static_cast<std::uint8_t>(payload_length & 0xFFU));
    frame.push_back(static_cast<std::uint8_t>((payload_length >> 8U) & 0xFFU));
    if (payload != nullptr && payload_length > 0U) {
        frame.insert(frame.end(), payload, payload + payload_length);
    }
    const auto checksum = ubx_checksum(frame.data() + 2U, frame.size() - 2U);
    frame.push_back(checksum.first);
    frame.push_back(checksum.second);
    return frame;
}

std::optional<UbxNavPvt> parse_ubx_nav_pvt(const std::uint8_t* payload,
                                           std::size_t length,
                                           std::int64_t rx_ts_ns,
                                           double max_clock_skew_s) {
    if (payload == nullptr || length < kUbxNavPvtLength) {
        return std::nullopt;
    }
    const std::uint8_t valid = payload[11];
    const std::uint8_t fix_type = payload[20];
    const std::uint8_t num_sv = payload[23];
    const std::int32_t lon = read_s32_le(payload + 24);
    const std::int32_t lat = read_s32_le(payload + 28);
    const std::int32_t hmsl_mm = read_s32_le(payload + 36);
    const std::uint32_t h_acc_mm = read_u32_le(payload + 40);
    const std::uint32_t v_acc_mm = read_u32_le(payload + 44);
    const std::int32_t vel_n = read_s32_le(payload + 48);
    const std::int32_t vel_e = read_s32_le(payload + 52);
    const std::int32_t vel_d = read_s32_le(payload + 56);
    const std::uint16_t p_dop = read_u16_le(payload + 76);
    const std::uint32_t t_acc = read_u32_le(payload + 12);
    const std::int32_t nano = read_s32_le(payload + 16);

    UbxNavPvt fix;
    fix.rx_ts_ns = rx_ts_ns;
    fix.latitude = static_cast<double>(lat) * 1e-7;
    fix.longitude = static_cast<double>(lon) * 1e-7;
    fix.altitude = static_cast<double>(hmsl_mm) / 1000.0;
    fix.num_sats = static_cast<int>(num_sv);
    fix.gps_qual = static_cast<int>(fix_type);
    fix.horizontal_dil = p_dop == 0xFFFFU ? 0.0
                                          : static_cast<double>(p_dop) / 100.0;
    fix.pdop = fix.horizontal_dil;
    fix.t_acc_ns = static_cast<std::int64_t>(t_acc);
    fix.h_acc_mm = static_cast<std::int64_t>(h_acc_mm);
    fix.v_acc_mm = static_cast<std::int64_t>(v_acc_mm);
    fix.vel_n_mps = static_cast<double>(vel_n) / 1000.0;
    fix.vel_e_mps = static_cast<double>(vel_e) / 1000.0;
    fix.vel_d_mps = static_cast<double>(vel_d) / 1000.0;
    fix.valid = valid;

    const bool date_valid = (valid & 0x01U) != 0U;
    const bool time_valid = (valid & 0x02U) != 0U;
    const bool fully_resolved = (valid & 0x04U) != 0U;
    if ((date_valid || fully_resolved) && (time_valid || fully_resolved)) {
        const int year = static_cast<int>(read_u16_le(payload + 4));
        const int month = payload[6];
        const int day = payload[7];
        const int hour = payload[8];
        const int minute = payload[9];
        const int second = payload[10];
        std::int64_t utc_ns = 0;
        if (compute_utc_ns(year, month, day, hour, minute, second,
                           nano, utc_ns)) {
            const double skew_s =
                (static_cast<double>(utc_ns) - static_cast<double>(rx_ts_ns)) /
                1e9;
            if (max_clock_skew_s < 0.0 ||
                std::fabs(skew_s) <= max_clock_skew_s) {
                fix.utc_ns = utc_ns;
                fix.utc_valid = true;
            }
        }
    }
    return fix;
}

void find_ubx_frames(const std::vector<std::uint8_t>& buffer,
                     std::vector<UbxFrame>& frames,
                     std::vector<std::uint8_t>& remainder) {
    frames.clear();
    remainder.clear();
    std::size_t index = 0U;
    const std::size_t size = buffer.size();
    while (index < size) {
        if (buffer[index] != kUbxSync1) {
            ++index;
            continue;
        }
        if (index + 1U >= size) {
            break;
        }
        if (buffer[index + 1U] != kUbxSync2) {
            ++index;
            continue;
        }
        if (index + 6U > size) {
            break;
        }
        const std::size_t length = static_cast<std::size_t>(
            buffer[index + 4U]) |
            (static_cast<std::size_t>(buffer[index + 5U]) << 8U);
        if (length > kUbxMaxPayload) {
            ++index;
            continue;
        }
        const std::size_t end = index + 8U + length;
        if (end > size) {
            break;
        }
        const auto checksum = ubx_checksum(buffer.data() + index + 2U,
                                           length + 4U);
        if (buffer[index + 6U + length] != checksum.first ||
            buffer[index + 7U + length] != checksum.second) {
            ++index;
            continue;
        }
        UbxFrame frame;
        frame.msg_class = buffer[index + 2U];
        frame.msg_id = buffer[index + 3U];
        frame.payload.assign(buffer.begin() + static_cast<std::ptrdiff_t>(index + 6U),
                             buffer.begin() + static_cast<std::ptrdiff_t>(index + 6U + length));
        frames.push_back(std::move(frame));
        index = end;
    }
    if (index < size) {
        remainder.assign(buffer.begin() + static_cast<std::ptrdiff_t>(index),
                         buffer.end());
        if (!remainder.empty() && remainder.front() != kUbxSync1) {
            std::size_t sync_pos = remainder.size();
            for (std::size_t pos = remainder.size(); pos > 0U; --pos) {
                if (remainder[pos - 1U] == kUbxSync1) {
                    sync_pos = pos - 1U;
                    break;
                }
            }
            if (sync_pos < remainder.size()) {
                remainder.erase(remainder.begin(),
                                remainder.begin() +
                                    static_cast<std::ptrdiff_t>(sync_pos));
            } else {
                remainder.clear();
            }
        }
    }
}

std::vector<std::uint8_t> build_ubx_ram_config(std::uint32_t baudrate,
                                               int rate_hz,
                                               int out_proto_mask) {
    std::vector<std::uint8_t> stream;
    // CFG-PRT (RAM only): UART1, 8N1, requested baud rate and protocol mask.
    std::vector<std::uint8_t> prt;
    prt.push_back(1U);
    prt.push_back(0U);
    append_u16_le(prt, 0U);
    append_u32_le(prt, 0x000008D0U);
    append_u32_le(prt, baudrate);
    append_u16_le(prt, 0x0003U);
    append_u16_le(prt, static_cast<std::uint16_t>(out_proto_mask));
    append_u16_le(prt, 0U);
    append_u16_le(prt, 0U);
    const auto prt_frame = build_ubx_frame(kUbxClassCfg, kUbxCfgPrtId,
                                           prt.data(), prt.size());
    stream.insert(stream.end(), prt_frame.begin(), prt_frame.end());

    // CFG-RATE: measurement period and UTC time reference.
    const int clamped_rate = rate_hz > 0 ? rate_hz : 1;
    const std::uint16_t meas_ms = static_cast<std::uint16_t>(
        (1000 + clamped_rate / 2) / clamped_rate);
    std::vector<std::uint8_t> rate;
    append_u16_le(rate, meas_ms < 1U ? 1U : meas_ms);
    append_u16_le(rate, 1U);
    append_u16_le(rate, 0U);
    const auto rate_frame = build_ubx_frame(kUbxClassCfg, kUbxCfgRateId,
                                            rate.data(), rate.size());
    stream.insert(stream.end(), rate_frame.begin(), rate_frame.end());

    // CFG-MSG: enable UBX-NAV-PVT on UART1.
    const std::uint8_t msg[8] = {
        kUbxClassNav, kUbxNavPvtId, 0U, 1U, 0U, 0U, 0U, 0U};
    const auto msg_frame = build_ubx_frame(kUbxClassCfg, kUbxCfgMsgId,
                                           msg, sizeof(msg));
    stream.insert(stream.end(), msg_frame.begin(), msg_frame.end());
    return stream;
}

GPSHandler::GPSHandler(std::string device, std::uint32_t baudrate)
    : device_(std::move(device)), baudrate_(baudrate) {}

GPSHandler::~GPSHandler() { close(); }

void GPSHandler::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool GPSHandler::write_bytes(const std::uint8_t* data,
                             std::size_t length) const {
    if (fd_ < 0) {
        return false;
    }
    std::size_t written = 0U;
    while (written < length) {
        const ssize_t rc = ::write(fd_, data + written, length - written);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        written += static_cast<std::size_t>(rc);
    }
    return true;
}

bool GPSHandler::open(std::string& error) {
    close();
    fd_ = ::open(device_.c_str(), O_RDWR | O_NOCTTY);
    if (fd_ < 0) {
        error = "cannot open GPS device " + device_ + ": " +
                std::strerror(errno);
        return false;
    }
    termios tty{};
    if (tcgetattr(fd_, &tty) != 0) {
        error = "tcgetattr failed";
        close();
        return false;
    }
    cfmakeraw(&tty);
    tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
    tty.c_cflag |= CLOCAL | CREAD;
    tty.c_cflag &= ~(PARENB | PARODD | CSTOPB | CRTSCTS);
    tty.c_iflag &= ~(IXON | IXOFF | IXANY);
    speed_t speed = B9600;
    if (baudrate_ == 38400U) {
        speed = B38400;
    } else if (baudrate_ == 57600U) {
        speed = B57600;
    } else if (baudrate_ == 115200U) {
        speed = B115200;
    }
    cfsetispeed(&tty, speed);
    cfsetospeed(&tty, speed);
    if (tcsetattr(fd_, TCSANOW, &tty) != 0) {
        error = "tcsetattr failed";
        close();
        return false;
    }
    tcflush(fd_, TCIOFLUSH);
    const auto config = build_ubx_ram_config(baudrate_, 1, 0x01);
    if (!write_bytes(config.data(), config.size())) {
        error = "failed to send RAM-only UBX configuration";
        close();
        return false;
    }
    buffer_.clear();
    return true;
}

bool GPSHandler::read_fix(UbxNavPvt& out,
                          int timeout_ms,
                          std::string& error) {
    if (fd_ < 0) {
        error = "GPS device is not open";
        return false;
    }
    const std::int64_t deadline =
        monotonic_now_ns() + static_cast<std::int64_t>(timeout_ms) * 1000000LL;
    while (monotonic_now_ns() <= deadline) {
        pollfd pfd{};
        pfd.fd = fd_;
        pfd.events = POLLIN;
        const int ready = ::poll(&pfd, 1, 50);
        if (ready > 0 && (pfd.revents & POLLIN) != 0) {
            std::uint8_t chunk[256];
            const ssize_t count = ::read(fd_, chunk, sizeof(chunk));
            if (count > 0) {
                buffer_.insert(buffer_.end(), chunk, chunk + count);
            }
            std::vector<UbxFrame> frames;
            std::vector<std::uint8_t> remainder;
            find_ubx_frames(buffer_, frames, remainder);
            buffer_ = std::move(remainder);
            for (const auto& frame : frames) {
                if (frame.msg_class == kUbxClassNav &&
                    frame.msg_id == kUbxNavPvtId) {
                    const auto parsed = parse_ubx_nav_pvt(
                        frame.payload.data(), frame.payload.size(),
                        realtime_now_ns());
                    if (parsed.has_value()) {
                        out = *parsed;
                        return true;
                    }
                }
            }
        }
    }
    error = "GPS fix timeout";
    return false;
}

}  // namespace edgesyncdaq
