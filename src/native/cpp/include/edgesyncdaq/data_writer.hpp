/** @file data_writer.hpp
 *  @brief Session CSV, frame storage, and record_summary.json persistence.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "edgesyncdaq/frame.hpp"

namespace edgesyncdaq {

/** @brief One IMU CSV row. */
struct ImuRow {
    std::int64_t ts_ns = 0;
    double ax = 0.0, ay = 0.0, az = 0.0;
    double gx = 0.0, gy = 0.0, gz = 0.0;
    double latency_s = 0.0;
};

/** @brief One magnetometer CSV row. */
struct MagRow {
    std::int64_t ts_ns = 0;
    double mx_uT = 0.0, my_uT = 0.0, mz_uT = 0.0;
    double latency_s = 0.0;
};

/** @brief One barometer CSV row. */
struct BmpRow {
    std::int64_t ts_ns = 0;
    double temp_c = 0.0;
    double pressure_hpa = 0.0;
    double latency_s = 0.0;
};

/** @brief One GNSS CSV row. */
struct GpsRow {
    std::int64_t ts_ns = 0;
    double latitude = 0.0;
    double longitude = 0.0;
    double altitude = 0.0;
    char altitude_units = 'M';
    int num_sats = 0;
    int gps_qual = 0;
    double horizontal_dil = 0.0;
    std::int64_t rx_ts_ns = 0;
    std::int64_t utc_ns = 0;
    std::int64_t t_acc_ns = 0;
    std::int64_t h_acc_mm = 0;
    std::int64_t v_acc_mm = 0;
    double pdop = 0.0;
    double vel_n_mps = 0.0;
    double vel_e_mps = 0.0;
    double vel_d_mps = 0.0;
};

/** @brief One board telemetry CSV row. */
struct BoardRow {
    std::int64_t ts_ns = 0;
    double temp_c = 0.0;
    double cpu_util = 0.0;
    double core0 = 0.0, core1 = 0.0, core2 = 0.0, core3 = 0.0;
    double cpu_freq_mhz = 0.0;
    char throttled[16] = "0x0";
    double iowait = 0.0;
    std::uint64_t dirty_kb = 0U;
    std::uint64_t writeback_kb = 0U;
};

/** @brief Buffered camera.csv row. */
struct CameraRow {
    int cam_id = 0;
    std::int64_t ts_ns = 0;
    std::int64_t delta_ns = 0;
    std::int64_t delivery_ns = 0;
    int is_outlier = 0;
    std::uint64_t byte_offset = 0U;
    std::uint64_t byte_length = 0U;
};

/** @brief Session persistence writer for both directory and blob storage. */
class DataWriter {
public:
    /** @brief Construct a writer for a data folder and storage mode. */
    DataWriter(std::filesystem::path data_dir, std::string frame_storage);
    ~DataWriter();
    DataWriter(const DataWriter&) = delete;
    DataWriter& operator=(const DataWriter&) = delete;

    /** @brief Create folders and open all six CSV streams with exact headers. */
    bool open(std::string& error);
    /** @brief Append one IMU row. */
    bool write_imu(const ImuRow& row);
    /** @brief Append one magnetometer row. */
    bool write_mag(const MagRow& row);
    /** @brief Append one barometer row. */
    bool write_bmp(const BmpRow& row);
    /** @brief Append one GNSS row. */
    bool write_gps(const GpsRow& row);
    /** @brief Append one board row. */
    bool write_board(const BoardRow& row);
    /** @brief Persist one encoded frame and buffer its camera.csv row. */
    bool write_frame(FramePacket& frame, std::string& error);
    /** @brief Set the sensor drop count reported in record_summary.json. */
    void set_sensor_drops(std::uint64_t count) { sensor_drops_ = count; }
    /** @brief Set the queue drop count reported in record_summary.json. */
    void set_queue_drops(std::uint64_t count) { queue_drops_ = count; }
    /** @brief Set non-writer frame drops per camera (0=Basler, 1=LWIR). */
    void set_frame_drops(std::uint64_t basler, std::uint64_t thermal) {
        frame_drops_m_ = basler;
        frame_drops_t_ = thermal;
    }
    /** @brief Return write failures for one camera (0=Basler, 1=LWIR). */
    std::uint64_t frame_failures(int cam_id) const {
        return cam_id == 0 ? frame_failures_m_ : frame_failures_t_;
    }
    /** @brief Sort camera.csv, close files, and write record_summary.json. */
    bool close(const nlohmann::json& config,
               const nlohmann::json& scheduling,
               double duration_s,
               std::int64_t start_ns,
               std::int64_t end_ns,
               std::int64_t seed,
               std::int64_t jitter_ns,
               double clock_drift_ppm,
               double usb_stall_prob,
               std::string& error);

    std::uint64_t imu_count() const {
        return imu_count_.load(std::memory_order_relaxed);
    }
    std::uint64_t mag_count() const {
        return mag_count_.load(std::memory_order_relaxed);
    }
    std::uint64_t bmp_count() const {
        return bmp_count_.load(std::memory_order_relaxed);
    }
    std::uint64_t gps_count() const {
        return gps_count_.load(std::memory_order_relaxed);
    }
    std::uint64_t board_count() const {
        return board_count_.load(std::memory_order_relaxed);
    }
    std::uint64_t frame_written(int cam_id) const {
        return cam_id == 0 ? frame_written_m_.load(std::memory_order_relaxed)
                           : frame_written_t_.load(std::memory_order_relaxed);
    }

private:
    bool write_frame_directory(FramePacket& frame, std::string& error);
    bool write_frame_blob(FramePacket& frame, std::string& error);
    bool write_summary(const nlohmann::json& config,
                       const nlohmann::json& scheduling,
                       double duration_s,
                       std::int64_t start_ns,
                       std::int64_t end_ns,
                       std::int64_t seed,
                       std::int64_t jitter_ns,
                       double clock_drift_ppm,
                       double usb_stall_prob,
                       std::string& error);
    bool is_blob() const { return frame_storage_ == "blob"; }

    std::filesystem::path data_dir_;
    std::string frame_storage_;
    std::ofstream imu_stream_;
    std::ofstream mag_stream_;
    std::ofstream bmp_stream_;
    std::ofstream gps_stream_;
    std::ofstream board_stream_;
    std::vector<CameraRow> camera_rows_[2];
    int blob_fd_[2] = {-1, -1};
    std::uint64_t blob_offset_[2] = {0U, 0U};
    std::atomic<std::uint64_t> imu_count_{0U};
    std::atomic<std::uint64_t> mag_count_{0U};
    std::atomic<std::uint64_t> bmp_count_{0U};
    std::atomic<std::uint64_t> gps_count_{0U};
    std::atomic<std::uint64_t> board_count_{0U};
    std::atomic<std::uint64_t> frame_written_m_{0U};
    std::atomic<std::uint64_t> frame_written_t_{0U};
    std::uint64_t frame_failures_m_ = 0U;
    std::uint64_t frame_failures_t_ = 0U;
    std::uint64_t frame_drops_m_ = 0U;
    std::uint64_t frame_drops_t_ = 0U;
    std::uint64_t queue_drops_ = 0U;
    std::uint64_t sensor_drops_ = 0U;
    bool board_seen_ = false;
    double temp_start_ = 0.0;
    double temp_end_ = 0.0;
    double temp_sum_ = 0.0;
    bool closed_ = false;
};

}  // namespace edgesyncdaq
