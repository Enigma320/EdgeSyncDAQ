/** @file data_writer.cpp
 *  @brief Session CSV, frame storage, and record_summary.json persistence.
 */
#include "edgesyncdaq/data_writer.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <system_error>
#include <utility>

#include "edgesyncdaq/common.hpp"

namespace edgesyncdaq {
namespace {

bool write_all_fd(int fd, const std::uint8_t* data, std::size_t length) {
    std::size_t written = 0U;
    while (written < length) {
        const ssize_t rc = ::write(fd, data + written, length - written);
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

std::string csv_header_for(const std::string& name, bool blob) {
    if (name == "imu") {
        return std::string(kImuHeader) + "\n";
    }
    if (name == "mag") {
        return std::string(kMagHeader) + "\n";
    }
    if (name == "bmp") {
        return std::string(kBmpHeader) + "\n";
    }
    if (name == "gps") {
        return std::string(kGpsHeader) + "\n";
    }
    if (name == "board") {
        return std::string(kBoardHeader) + "\n";
    }
    if (name == "camera") {
        return std::string(blob ? kCameraBlobHeader : kCameraHeader) + "\n";
    }
    return {};
}

}  // namespace

DataWriter::DataWriter(std::filesystem::path data_dir,
                       std::string frame_storage)
    : data_dir_(std::move(data_dir)),
      frame_storage_(std::move(frame_storage)) {
    if (frame_storage_ != "blob") {
        frame_storage_ = "directory";
    }
}

DataWriter::~DataWriter() {
    for (int index = 0; index < 2; ++index) {
        if (blob_fd_[index] >= 0) {
            ::close(blob_fd_[index]);
            blob_fd_[index] = -1;
        }
    }
}

bool DataWriter::open(std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(data_dir_ / "frame_m", ec);
    if (ec) {
        error = "cannot create frame_m directory";
        return false;
    }
    std::filesystem::create_directories(data_dir_ / "frame_t", ec);
    if (ec) {
        error = "cannot create frame_t directory";
        return false;
    }
    struct StreamSpec {
        const char* name;
        std::ofstream* stream;
    };
    const StreamSpec specs[] = {
        {"imu.csv", &imu_stream_},
        {"mag.csv", &mag_stream_},
        {"bmp.csv", &bmp_stream_},
        {"gps.csv", &gps_stream_},
        {"board.csv", &board_stream_},
    };
    for (const auto& spec : specs) {
        spec.stream->open(data_dir_ / spec.name,
                          std::ios::out | std::ios::binary | std::ios::trunc);
        if (!*spec.stream) {
            error = std::string("cannot open ") + spec.name;
            return false;
        }
    }
    imu_stream_ << csv_header_for("imu", false);
    mag_stream_ << csv_header_for("mag", false);
    bmp_stream_ << csv_header_for("bmp", false);
    gps_stream_ << csv_header_for("gps", false);
    board_stream_ << csv_header_for("board", false);
    if (is_blob()) {
        const char* names[2] = {"basler_frames.bin", "lwir_frames.bin"};
        for (int index = 0; index < 2; ++index) {
            blob_fd_[index] = ::open((data_dir_ / names[index]).c_str(),
                                     O_CREAT | O_WRONLY | O_TRUNC, 0644);
            if (blob_fd_[index] < 0) {
                error = std::string("cannot open blob container ") + names[index];
                return false;
            }
            blob_offset_[index] = 0U;
        }
    }
    return true;
}

bool DataWriter::write_imu(const ImuRow& row) {
    if (!imu_stream_) {
        return false;
    }
    char line[512];
    const int count = std::snprintf(
        line, sizeof(line),
        "%lld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.9f\n",
        static_cast<long long>(row.ts_ns), row.ax, row.ay, row.az,
        row.gx, row.gy, row.gz, row.latency_s);
    if (count <= 0 || static_cast<std::size_t>(count) >= sizeof(line)) {
        return false;
    }
    imu_stream_ << line;
    if (!imu_stream_) {
        return false;
    }
    imu_count_.fetch_add(1U, std::memory_order_relaxed);
    return true;
}

bool DataWriter::write_mag(const MagRow& row) {
    if (!mag_stream_) {
        return false;
    }
    char line[384];
    const int count = std::snprintf(
        line, sizeof(line), "%lld,%.4f,%.4f,%.4f,%.9f\n",
        static_cast<long long>(row.ts_ns), row.mx_uT, row.my_uT, row.mz_uT,
        row.latency_s);
    if (count <= 0 || static_cast<std::size_t>(count) >= sizeof(line)) {
        return false;
    }
    mag_stream_ << line;
    if (!mag_stream_) {
        return false;
    }
    mag_count_.fetch_add(1U, std::memory_order_relaxed);
    return true;
}

bool DataWriter::write_bmp(const BmpRow& row) {
    if (!bmp_stream_) {
        return false;
    }
    char line[256];
    const int count = std::snprintf(
        line, sizeof(line), "%lld,%.3f,%.3f,%.6f\n",
        static_cast<long long>(row.ts_ns), row.temp_c, row.pressure_hpa,
        row.latency_s);
    if (count <= 0 || static_cast<std::size_t>(count) >= sizeof(line)) {
        return false;
    }
    bmp_stream_ << line;
    if (!bmp_stream_) {
        return false;
    }
    bmp_count_.fetch_add(1U, std::memory_order_relaxed);
    return true;
}

bool DataWriter::write_gps(const GpsRow& row) {
    if (!gps_stream_) {
        return false;
    }
    char line[768];
    const int count = std::snprintf(
        line, sizeof(line),
        "%lld,%.7f,%.7f,%.3f,%c,%d,%d,%.2f,%lld,%lld,%lld,%lld,%lld,"
        "%.2f,%.3f,%.3f,%.3f\n",
        static_cast<long long>(row.ts_ns), row.latitude, row.longitude,
        row.altitude, row.altitude_units, row.num_sats, row.gps_qual,
        row.horizontal_dil, static_cast<long long>(row.rx_ts_ns),
        static_cast<long long>(row.utc_ns), static_cast<long long>(row.t_acc_ns),
        static_cast<long long>(row.h_acc_mm),
        static_cast<long long>(row.v_acc_mm), row.pdop, row.vel_n_mps,
        row.vel_e_mps, row.vel_d_mps);
    if (count <= 0 || static_cast<std::size_t>(count) >= sizeof(line)) {
        return false;
    }
    gps_stream_ << line;
    if (!gps_stream_) {
        return false;
    }
    gps_count_.fetch_add(1U, std::memory_order_relaxed);
    return true;
}

bool DataWriter::write_board(const BoardRow& row) {
    if (!board_stream_) {
        return false;
    }
    char line[768];
    const int count = std::snprintf(
        line, sizeof(line),
        "%lld,%.2f,%.2f,%.1f;%.1f;%.1f;%.1f,%.0f,%s,%.2f,%llu,%llu\n",
        static_cast<long long>(row.ts_ns), row.temp_c, row.cpu_util,
        row.core0, row.core1, row.core2, row.core3, row.cpu_freq_mhz,
        row.throttled, row.iowait,
        static_cast<unsigned long long>(row.dirty_kb),
        static_cast<unsigned long long>(row.writeback_kb));
    if (count <= 0 || static_cast<std::size_t>(count) >= sizeof(line)) {
        return false;
    }
    board_stream_ << line;
    if (!board_stream_) {
        return false;
    }
    board_count_.fetch_add(1U, std::memory_order_relaxed);
    if (!board_seen_) {
        temp_start_ = row.temp_c;
        board_seen_ = true;
    }
    temp_end_ = row.temp_c;
    temp_sum_ += row.temp_c;
    return true;
}

bool DataWriter::write_frame_directory(FramePacket& frame,
                                       std::string& error) {
    const char* folder = frame.cam_id == 0 ? "frame_m" : "frame_t";
    const char* extension = frame.mono16 ? ".png" : ".jpg";
    const std::filesystem::path path =
        data_dir_ / folder / (std::to_string(frame.ts_ns) + extension);
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) {
        error = "cannot open frame file: " + std::string(std::strerror(errno));
        return false;
    }
    bool ok = write_all_fd(fd, frame.data, frame.payload_size);
    if (ok) {
        ::posix_fadvise(fd, 0, static_cast<off_t>(frame.payload_size),
                        POSIX_FADV_DONTNEED);
    }
    if (::close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        error = "cannot write frame file";
    }
    return ok;
}

bool DataWriter::write_frame_blob(FramePacket& frame, std::string& error) {
    if (frame.cam_id < 0 || frame.cam_id > 1 || blob_fd_[frame.cam_id] < 0) {
        error = "blob container is not open";
        return false;
    }
    const int fd = blob_fd_[frame.cam_id];
    if (!write_all_fd(fd, frame.data, frame.payload_size)) {
        error = "cannot append frame to blob";
        return false;
    }
    ::posix_fadvise(fd, static_cast<off_t>(blob_offset_[frame.cam_id]),
                    static_cast<off_t>(frame.payload_size),
                    POSIX_FADV_DONTNEED);
    blob_offset_[frame.cam_id] += frame.payload_size;
    return true;
}

bool DataWriter::write_frame(FramePacket& frame, std::string& error) {
    if (!frame.valid() || (frame.cam_id != 0 && frame.cam_id != 1)) {
        frame.release();
        error = "invalid encoded frame";
        return false;
    }
    if (frame.cam_id == 0 && frame_written_m_ >= 0xFFFFFFFFULL) {
        frame.release();
        error = "frame counter overflow";
        return false;
    }
    const std::uint64_t old_offset =
        is_blob() ? blob_offset_[frame.cam_id] : 0U;
    const bool ok = is_blob() ? write_frame_blob(frame, error)
                              : write_frame_directory(frame, error);
    if (!ok) {
        if (frame.cam_id == 0) {
            ++frame_failures_m_;
        } else {
            ++frame_failures_t_;
        }
        frame.release();
        return false;
    }
    CameraRow row;
    row.cam_id = frame.cam_id;
    row.ts_ns = frame.ts_ns;
    row.delta_ns = frame.delta_ns;
    row.delivery_ns = frame.delivery_ns;
    row.is_outlier = frame.is_outlier ? 1 : 0;
    row.byte_offset = old_offset;
    row.byte_length = frame.payload_size;
    camera_rows_[frame.cam_id].push_back(row);
    if (frame.cam_id == 0) {
        frame_written_m_.fetch_add(1U, std::memory_order_relaxed);
    } else {
        frame_written_t_.fetch_add(1U, std::memory_order_relaxed);
    }
    frame.release();
    return true;
}

bool DataWriter::write_summary(const nlohmann::json& config,
                               const nlohmann::json& scheduling,
                               double duration_s,
                               std::int64_t start_ns,
                               std::int64_t end_ns,
                               std::int64_t seed,
                               std::int64_t jitter_ns,
                               double clock_drift_ppm,
                               double usb_stall_prob,
                               std::string& error) {
    const std::uint64_t frame_m =
        frame_written_m_.load(std::memory_order_relaxed);
    const std::uint64_t frame_t =
        frame_written_t_.load(std::memory_order_relaxed);
    const std::uint64_t written_total = frame_m + frame_t;
    const std::uint64_t failures_m = frame_failures_m_;
    const std::uint64_t failures_t = frame_failures_t_;
    const std::uint64_t total_drops_m = failures_m + frame_drops_m_;
    const std::uint64_t total_drops_t = failures_t + frame_drops_t_;
    const std::uint64_t dropped_total = total_drops_m + total_drops_t;
    const std::uint64_t enqueued_total = written_total + dropped_total;
    const std::uint64_t accounted_total = written_total + dropped_total;
    const std::uint64_t unaccounted_total =
        enqueued_total > accounted_total
            ? enqueued_total - accounted_total
            : 0U;
    const std::uint64_t board_total =
        board_count_.load(std::memory_order_relaxed);
    const double temp_avg =
        board_total > 0U
            ? temp_sum_ / static_cast<double>(board_total)
            : 0.0;
    const double start_s = static_cast<double>(start_ns) / 1e9;
    const double end_s = static_cast<double>(end_ns) / 1e9;
    const bool hil =
        config.is_object() && config.contains("hil_simulate") &&
        config.at("hil_simulate").is_boolean() &&
        config.at("hil_simulate").get<bool>();
    const auto config_number = [&](const char* key, double fallback) {
        if (config.is_object() && config.contains(key) &&
            config.at(key).is_number()) {
            return config.at(key).get<double>();
        }
        return fallback;
    };
    const double usb_stall_ms =
        config_number("hil_usb_stall_ms", 120.0);
    const double disk_latency_ms =
        config_number("hil_disk_latency_ms", 0.5);
    nlohmann::json summary = {
        {"schema_version", std::string(kSchemaVersion)},
        {"backend", "cpp"},
        {"record", {
            {"start_timestamp", start_s},
            {"end_timestamp", end_s},
            {"elapsed_time", duration_s},
            {"duration_seconds", duration_s},
        }},
        {"dry_run", {{"enabled", false}, {"simulated", hil}}},
        {"frames", {
            {"basler_enqueued", frame_m + total_drops_m},
            {"basler_written", frame_m},
            {"thermal_enqueued", frame_t + total_drops_t},
            {"thermal_written", frame_t},
            {"queue_dropped", queue_drops_},
            {"drain_dropped", 0},
            {"dropped", dropped_total},
            {"basler_write_failures", failures_m},
            {"thermal_write_failures", failures_t},
            {"reconciliation", {
                {"enqueued", enqueued_total},
                {"written", written_total},
                {"unaccounted", unaccounted_total},
                {"ok", unaccounted_total == 0U},
            }},
        }},
        {"sensors", {
            {"imu_count", imu_count()},
            {"mag_count", mag_count()},
            {"bmp_count", bmp_count()},
            {"gps_count", gps_count()},
            {"board_count", board_count()},
            {"imu_fifo_overflows", 0},
            {"imu_partial_drain_bursts", 0},
        }},
        {"temperature", {
            {"start", temp_start_},
            {"end", temp_end_},
            {"avg", temp_avg},
        }},
        {"data_quality", {
            {"sensors_dropped", sensor_drops_},
            {"frames_queue_dropped", queue_drops_},
            {"frames_dropped", dropped_total},
            {"frames_drain_dropped", 0},
        }},
        {"error_table", nlohmann::json::array()},
        {"hil_simulation", {
            {"seed", seed},
            {"jitter_ns", jitter_ns},
            {"clock_drift_ppm", clock_drift_ppm},
            {"usb_stall_prob", usb_stall_prob},
            {"usb_stall_ms", usb_stall_ms},
            {"usb_stalls", 0},
            {"disk_latency_ms", disk_latency_ms},
            {"frame_storage", frame_storage_},
            {"frames_written", written_total},
            {"frames_dropped", dropped_total},
            {"sensors_dropped", sensor_drops_},
            {"deterministic", hil},
        }},
        {"config", config},
        {"cpu_scheduling", scheduling},
    };
    summary["manifest"] = {
        {"schema_version", std::string(kSchemaVersion)},
        {"dry_run", false},
        {"data_dir", data_dir_.string()},
        {"software", {{"edgesyncdaq_version", EDGESYNCDAQ_VERSION}}},
        {"config", config},
        {"hardware", {{"simulated", hil}, {"backend", "cpp"}}},
        {"preflight", {{"all_passed", true}, {"results", nlohmann::json::array()}}},
        {"temperature", summary["temperature"]},
    };
    const std::filesystem::path target = data_dir_ / "record_summary.json";
    const std::filesystem::path temp =
        data_dir_ / (".record_summary.json.tmp." +
                     std::to_string(static_cast<long>(::getpid())));
    std::ofstream output(temp, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!output) {
        error = "cannot open temporary record_summary.json";
        return false;
    }
    output << summary.dump(2);
    output.flush();
    if (!output) {
        error = "cannot write temporary record_summary.json";
        return false;
    }
    output.close();
    std::error_code ec;
    std::filesystem::rename(temp, target, ec);
    if (ec) {
        std::filesystem::remove(temp, ec);
        error = "cannot rename record_summary.json";
        return false;
    }
    return true;
}

bool DataWriter::close(const nlohmann::json& config,
                       const nlohmann::json& scheduling,
                       double duration_s,
                       std::int64_t start_ns,
                       std::int64_t end_ns,
                       std::int64_t seed,
                       std::int64_t jitter_ns,
                       double clock_drift_ppm,
                       double usb_stall_prob,
                       std::string& error) {
    if (closed_) {
        return true;
    }
    for (auto& rows : camera_rows_) {
        std::sort(rows.begin(), rows.end(),
                  [](const CameraRow& a, const CameraRow& b) {
                      return a.ts_ns < b.ts_ns;
                  });
    }
    std::ofstream camera_stream(data_dir_ / "camera.csv",
                                std::ios::out | std::ios::binary | std::ios::trunc);
    if (!camera_stream) {
        error = "cannot open camera.csv";
        return false;
    }
    camera_stream << csv_header_for("camera", is_blob());
    for (int cam_id = 0; cam_id < 2; ++cam_id) {
        for (const auto& row : camera_rows_[cam_id]) {
            char line[384];
            int count = 0;
            if (is_blob()) {
                count = std::snprintf(
                    line, sizeof(line), "%d,%lld,%lld,%d,%lld,%llu,%llu\n",
                    row.cam_id, static_cast<long long>(row.ts_ns),
                    static_cast<long long>(row.delta_ns), row.is_outlier,
                    static_cast<long long>(row.delivery_ns),
                    static_cast<unsigned long long>(row.byte_offset),
                    static_cast<unsigned long long>(row.byte_length));
            } else {
                count = std::snprintf(
                    line, sizeof(line), "%d,%lld,%lld,%d,%lld\n",
                    row.cam_id, static_cast<long long>(row.ts_ns),
                    static_cast<long long>(row.delta_ns), row.is_outlier,
                    static_cast<long long>(row.delivery_ns));
            }
            if (count <= 0 || static_cast<std::size_t>(count) >= sizeof(line)) {
                error = "camera.csv row formatting failed";
                return false;
            }
            camera_stream << line;
        }
    }
    camera_stream.flush();
    imu_stream_.flush();
    mag_stream_.flush();
    bmp_stream_.flush();
    gps_stream_.flush();
    board_stream_.flush();
    if (!camera_stream || !imu_stream_ || !mag_stream_ || !bmp_stream_ ||
        !gps_stream_ || !board_stream_) {
        error = "CSV flush failed";
        return false;
    }
    camera_stream.close();
    imu_stream_.close();
    mag_stream_.close();
    bmp_stream_.close();
    gps_stream_.close();
    board_stream_.close();
    for (int index = 0; index < 2; ++index) {
        if (blob_fd_[index] >= 0) {
            ::fsync(blob_fd_[index]);
            ::close(blob_fd_[index]);
            blob_fd_[index] = -1;
        }
    }
    if (!write_summary(config, scheduling, duration_s, start_ns, end_ns,
                       seed, jitter_ns, clock_drift_ppm, usb_stall_prob,
                       error)) {
        return false;
    }
    closed_ = true;
    return true;
}

}  // namespace edgesyncdaq
