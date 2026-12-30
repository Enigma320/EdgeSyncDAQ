/** @file main.cpp
 *  @brief Twelve-handler C++20 acquisition daemon (edgesyncdaqd).
 */
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "edgesyncdaq/basler_handler.hpp"
#include "edgesyncdaq/board_handler.hpp"
#include "edgesyncdaq/common.hpp"
#include "edgesyncdaq/cpu_affinity.hpp"
#include "edgesyncdaq/data_writer.hpp"
#include "edgesyncdaq/frame.hpp"
#include "edgesyncdaq/frame_encoder.hpp"
#include "edgesyncdaq/gps_handler.hpp"
#include "edgesyncdaq/lwir_handler.hpp"
#include "edgesyncdaq/slab_pool.hpp"
#include "edgesyncdaq/spi0_handler.hpp"
#include "edgesyncdaq/spsc_ring_buffer.hpp"
#include "edgesyncdaq/state_ipc.hpp"

namespace {

volatile std::sig_atomic_t g_signal_stop = 0;

void handle_signal(int /*signum*/) { g_signal_stop = 1; }

using edgesyncdaq::BoardHandler;
using edgesyncdaq::BoardRow;
using edgesyncdaq::BoardSample;
using edgesyncdaq::BmpRow;
using edgesyncdaq::CpuSchedulingConfig;
using edgesyncdaq::DataWriter;
using edgesyncdaq::DropCounters;
using edgesyncdaq::FrameEncoder;
using edgesyncdaq::FramePacket;
using edgesyncdaq::GpsRow;
using edgesyncdaq::ImuRow;
using edgesyncdaq::MagRow;
using edgesyncdaq::SlabPool;
using edgesyncdaq::SpscRingBuffer;
using edgesyncdaq::StateIpc;

// Shared loop, HIL frame, and synthetic sensor constants.
constexpr int kHilWidth = 64;
constexpr int kHilHeight = 48;
constexpr int kHilFrameRetries = 100;
constexpr auto kHilFrameRetryDelay = std::chrono::microseconds(200);
constexpr auto kPipelinePollInterval = std::chrono::microseconds(200);
constexpr auto kMainWaitPollInterval = std::chrono::milliseconds(20);
constexpr auto kStatePollInterval = std::chrono::milliseconds(100);
constexpr auto kStateSnapshotInterval = std::chrono::seconds(1);
constexpr auto kBoardSampleInterval = std::chrono::seconds(1);
constexpr auto kDeviceRetryInterval = std::chrono::milliseconds(1);
constexpr auto kMagSampleInterval = std::chrono::milliseconds(10);
constexpr auto kBmpSampleInterval = std::chrono::milliseconds(100);
constexpr int kGpsReadTimeoutMs = 250;
constexpr double kPi = 3.141592653589793;
constexpr double kHilImuAccelAmplitude = 0.02;
constexpr double kHilImuAccelFrequencyZ = 0.5;
constexpr double kHilImuAccelFrequencyY = 0.3;
constexpr double kHilImuAccelZ = 1.0;
constexpr double kHilImuGyroAmplitude = 0.001;
constexpr double kHilImuGyroFrequencyX = 11.0;
constexpr double kHilImuGyroFrequencyY = 13.0;
constexpr double kHilImuLatencyBaseS = 0.0001;
constexpr double kHilImuLatencyStepS = 0.00001;
constexpr double kHilMagCenterX = 20.0;
constexpr double kHilMagAmplitudeX = 2.0;
constexpr double kHilMagCenterY = -10.0;
constexpr double kHilMagAmplitudeY = 1.5;
constexpr double kHilMagCenterZ = 42.0;
constexpr double kHilMagLatencyS = 0.00005;
constexpr double kHilBmpTempC = 24.5;
constexpr double kHilBmpPressureHpa = 1013.25;
constexpr double kHilBmpLatencyS = 0.0005;
constexpr double kHilGpsLatitude = 35.0;
constexpr double kHilGpsLongitude = 51.0;
constexpr double kHilGpsAltitude = 120.0;
constexpr std::int64_t kHilGpsUtcOffsetNs = 700000LL;
constexpr double kHilGpsPositionStep = 1e-6;
constexpr int kHilGpsSatellites = 10;
constexpr int kHilGpsQuality = 1;
constexpr double kHilGpsHorizontalDil = 0.9;
constexpr double kHilGpsPdop = 1.1;
constexpr std::int64_t kHilGpsTimeAccuracyNs = 15000000LL;
constexpr std::int64_t kHilGpsHorizontalAccuracyMm = 2500LL;
constexpr std::int64_t kHilGpsVerticalAccuracyMm = 4000LL;
constexpr double kHilGpsVelocityNorth = 0.01;
constexpr double kHilGpsVelocityEast = -0.02;
constexpr double kHilGpsVelocityDown = 0.0;
constexpr double kRealImuLatencyS = 0.001;
constexpr double kRealMagLatencyS = 0.001;
constexpr double kRealBmpLatencyS = 0.003;

struct DaemonConfig {
    double duration = 10.0;
    int imu_rate = 1000;
    int mag_rate = 100;
    int bmp_rate = 10;
    int gps_rate = 1;
    int gps_baudrate = 9600;
    bool enable_basler_cam = true;
    bool enable_thermal_cam = true;
    bool enable_imu = true;
    bool enable_mag = true;
    bool enable_bmp = true;
    bool enable_gps = true;
    bool enable_board_temperature = true;
    bool enable_cpu_monitor = true;
    int cam1_fps = 30;
    int cam2_fps = 30;
    int compression_quality = 70;
    std::string frame_storage = "directory";
    std::uint64_t seed = 12345U;
    std::int64_t jitter_ns = 50000LL;
    double clock_drift_ppm = 5.0;
    double usb_stall_prob = 0.0;
    bool hil_configured = false;
    CpuSchedulingConfig scheduling;
    nlohmann::json raw = nlohmann::json::object();
};

struct SensorQueues {
    SpscRingBuffer<ImuRow, 4096> imu;
    SpscRingBuffer<MagRow, 512> mag;
    SpscRingBuffer<BmpRow, 128> bmp;
    SpscRingBuffer<GpsRow, 128> gps;
    SpscRingBuffer<BoardRow, 64> board;
};

struct FrameQueues {
    SpscRingBuffer<FramePacket, 16> raw_basler;
    SpscRingBuffer<FramePacket, 16> raw_lwir;
    SpscRingBuffer<FramePacket, 32> encoded;
};

const char* policy_name(edgesyncdaq::SchedulingPolicy policy) {
    switch (policy) {
        case edgesyncdaq::SchedulingPolicy::Fifo: return "FIFO";
        case edgesyncdaq::SchedulingPolicy::Rr: return "RR";
        case edgesyncdaq::SchedulingPolicy::Other: return "OTHER";
    }
    return "OTHER";
}

/** @brief Thread-safe record of applied affinity and effective policy. */
class SchedulingReport {
public:
    void record(const std::string& name,
                const edgesyncdaq::HandlerAffinity& requested,
                const edgesyncdaq::ApplyResult& result,
                const std::string& thread_name) {
        nlohmann::json entry = {
            {"cores", requested.cores},
            {"policy", policy_name(requested.policy)},
            {"priority", requested.priority},
            {"effective_policy",
             result.fallback_other ? "OTHER" : policy_name(requested.policy)},
            {"affinity_applied", result.affinity_applied},
            {"realtime_applied", result.realtime_applied},
            {"fallback", result.fallback_other},
            {"threads", nlohmann::json::array({thread_name})},
        };
        std::lock_guard<std::mutex> guard(mutex_);
        const auto existing = applied_.find(name);
        if (existing != applied_.end() &&
            existing->second.contains("threads")) {
            for (const auto& thread : existing->second.at("threads")) {
                if (thread == thread_name) {
                    applied_[name] = entry;
                    return;
                }
            }
            entry["threads"].push_back(thread_name);
        }
        applied_[name] = entry;
    }

    nlohmann::json to_json() const {
        std::lock_guard<std::mutex> guard(mutex_);
        nlohmann::json out = nlohmann::json::object();
        for (const auto& item : applied_) {
            out[item.first] = item.second;
        }
        return out;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, nlohmann::json> applied_;
};

void apply_handler(const CpuSchedulingConfig& scheduling,
                   SchedulingReport& report,
                   const char* name) {
    const auto* affinity = scheduling.find(name);
    if (affinity == nullptr) {
        return;
    }
    const auto result =
        edgesyncdaq::apply_current_thread_scheduling_result(*affinity);
    report.record(name, *affinity, result, name);
}

bool bool_setting(const nlohmann::json& json,
                  const char* key,
                  bool fallback,
                  bool& out,
                  std::string& error) {
    if (!json.contains(key)) {
        out = fallback;
        return true;
    }
    if (!json.at(key).is_boolean()) {
        error = std::string(key) + " must be a boolean";
        return false;
    }
    out = json.at(key).get<bool>();
    return true;
}

bool integer_setting(const nlohmann::json& json,
                     const char* key,
                     int fallback,
                     int minimum,
                     int maximum,
                     int& out,
                     std::string& error) {
    if (!json.contains(key)) {
        out = fallback;
        return true;
    }
    if (!json.at(key).is_number_integer()) {
        error = std::string(key) + " must be an integer";
        return false;
    }
    const long long parsed = json.at(key).get<long long>();
    if (parsed < static_cast<long long>(minimum) ||
        (maximum >= 0 && parsed > static_cast<long long>(maximum)) ||
        parsed > 2147483647LL) {
        error = std::string(key) + " is out of range";
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

bool half_or_int_setting(const nlohmann::json& json,
                         const char* key,
                         double fallback,
                         double minimum,
                         double maximum,
                         double& out,
                         std::string& error) {
    if (!json.contains(key)) {
        out = fallback;
        return true;
    }
    if (!json.at(key).is_number()) {
        error = std::string(key) + " must be a number";
        return false;
    }
    const double parsed = json.at(key).get<double>();
    if (!std::isfinite(parsed) || parsed < minimum ||
        (maximum >= 0.0 && parsed > maximum)) {
        error = std::string(key) + " is out of range";
        return false;
    }
    out = parsed;
    return true;
}

bool reject_bool_setting(const nlohmann::json& json,
                         const char* key,
                         bool expected,
                         std::string& error) {
    if (!json.contains(key)) {
        return true;
    }
    if (!json.at(key).is_boolean() || json.at(key).get<bool>() == expected) {
        return true;
    }
    error = std::string(key) + " is not supported by the native backend";
    return false;
}

bool reject_number_setting(const nlohmann::json& json,
                           const char* key,
                           double expected,
                           std::string& error) {
    if (!json.contains(key)) {
        return true;
    }
    if (json.at(key).is_number() &&
        json.at(key).get<double>() == expected) {
        return true;
    }
    error = std::string(key) + " is not supported by the native backend";
    return false;
}

bool reject_string_setting(const nlohmann::json& json,
                           const char* key,
                           const char* expected,
                           std::string& error) {
    if (!json.contains(key)) {
        return true;
    }
    if (json.at(key).is_string() &&
        json.at(key).get<std::string>() == expected) {
        return true;
    }
    error = std::string(key) + " is not supported by the native backend";
    return false;
}

bool fps_setting(const nlohmann::json& json,
                 const char* key,
                 int fallback,
                 int& out,
                 std::string& error) {
    if (!json.contains(key) || json.at(key).is_null()) {
        out = fallback;
        return true;
    }
    if (!json.at(key).is_number()) {
        error = std::string(key) + " must be a number or null";
        return false;
    }
    const double value = json.at(key).get<double>();
    if (!std::isfinite(value) || value <= 0.0 || value > 1e9) {
        error = std::string(key) + " must be greater than 0 and at most 1e9";
        return false;
    }
    const int rounded = static_cast<int>(std::lround(value));
    if (rounded < 1) {
        error = std::string(key) + " is too small";
        return false;
    }
    out = rounded;
    return true;
}

bool load_config(const std::string& path,
                 bool force_hil,
                 DaemonConfig& config,
                 std::string& error) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        error = "cannot open config file: " + path;
        return false;
    }
    nlohmann::json json = nlohmann::json::parse(input, nullptr, false);
    if (json.is_discarded() || !json.is_object()) {
        error = "config file is not a valid JSON object";
        return false;
    }
    config.raw = json;
    try {
        if (json.contains("duration")) {
            if (!json.at("duration").is_number()) {
                error = "duration must be a number";
                return false;
            }
            config.duration = json.at("duration").get<double>();
        } else {
            config.duration = 10.0;
        }
        if (!std::isfinite(config.duration) || config.duration < 0.0) {
            error = "duration must be finite and non-negative";
            return false;
        }
        if (!integer_setting(json, "target_imu_rate", 1000, 1, -1,
                             config.imu_rate, error) ||
            !integer_setting(json, "target_mag_rate", 100, 1, -1,
                             config.mag_rate, error) ||
            !integer_setting(json, "target_bmp_rate", 10, 1, -1,
                             config.bmp_rate, error)) {
            return false;
        }
        if (json.contains("gps_rate_hz")) {
            if (!integer_setting(json, "gps_rate_hz", 1, 1, 10,
                                 config.gps_rate, error)) {
                return false;
            }
            if (config.gps_rate != 1 && config.gps_rate != 2 &&
                config.gps_rate != 5 && config.gps_rate != 10) {
                error = "gps_rate_hz must be 1, 2, 5, or 10";
                return false;
            }
        } else if (!integer_setting(json, "target_gps_rate", 1, 1, -1,
                                     config.gps_rate, error)) {
            return false;
        }
        if (!integer_setting(json, "gps_baudrate", 9600, 1, -1,
                             config.gps_baudrate, error)) {
            return false;
        }
        if (config.gps_baudrate != 9600 && config.gps_baudrate != 38400 &&
            config.gps_baudrate != 115200) {
            error = "gps_baudrate must be 9600, 38400, or 115200";
            return false;
        }
        if (!fps_setting(json, "cam1_fps_limit", 30, config.cam1_fps, error) ||
            !fps_setting(json, "cam2_fps_limit", 30, config.cam2_fps, error)) {
            return false;
        }
        if (!integer_setting(json, "compression_quality", 70, 0, 100,
                             config.compression_quality, error)) {
            return false;
        }
        if (json.contains("frame_storage")) {
            if (!json.at("frame_storage").is_string()) {
                error = "frame_storage must be a string";
                return false;
            }
            config.frame_storage = json.at("frame_storage").get<std::string>();
        } else {
            config.frame_storage = "directory";
        }
        if (config.frame_storage != "directory" &&
            config.frame_storage != "blob") {
            error = "native backend supports only directory or blob storage";
            return false;
        }
        if (json.contains("hil_seed")) {
            if (!json.at("hil_seed").is_number_integer()) {
                error = "hil_seed must be an integer";
                return false;
            }
            const long long seed = json.at("hil_seed").get<long long>();
            if (seed < 0) {
                error = "hil_seed must be non-negative";
                return false;
            }
            config.seed = static_cast<std::uint64_t>(seed);
        } else {
            config.seed = 12345U;
        }
        if (json.contains("hil_jitter_ns")) {
            if (!json.at("hil_jitter_ns").is_number_integer()) {
                error = "hil_jitter_ns must be an integer";
                return false;
            }
            config.jitter_ns = json.at("hil_jitter_ns").get<std::int64_t>();
            if (config.jitter_ns < 0) {
                error = "hil_jitter_ns must be non-negative";
                return false;
            }
        } else {
            config.jitter_ns = 50000LL;
        }
        double usb_stall_ms = 120.0;
        double disk_latency_ms = 0.5;
        if (!half_or_int_setting(json, "hil_clock_drift_ppm", 5.0,
                                 -1e9, 1e9, config.clock_drift_ppm, error) ||
            !half_or_int_setting(json, "hil_usb_stall_prob", 0.0,
                                 0.0, 1.0, config.usb_stall_prob, error) ||
            !half_or_int_setting(json, "hil_usb_stall_ms", 120.0,
                                 0.0, 1e9, usb_stall_ms, error) ||
            !half_or_int_setting(json, "hil_disk_latency_ms", 0.5,
                                 0.0, 1e9, disk_latency_ms, error)) {
            return false;
        }
        if (!reject_bool_setting(json, "compress_frames", true, error) ||
            !reject_bool_setting(json, "enable_sensor_queue", true, error) ||
            !reject_bool_setting(json, "enable_frame_queue", true, error) ||
            !reject_number_setting(json, "starting_delay", 0.0, error) ||
            !reject_number_setting(json, "num_frame_saver_threads", 2.0,
                                   error) ||
            !reject_number_setting(json, "storage_buffer_bytes", 4194304.0,
                                   error) ||
            !reject_number_setting(json, "shm_ring_slots", 32.0, error) ||
            !reject_string_setting(json, "fsync_mode", "end", error) ||
            !reject_string_setting(json, "frame_worker_backend", "thread",
                                   error) ||
            !reject_string_setting(json, "jpeg_encoder", "opencv", error) ||
            !reject_string_setting(json, "background_save_mode", "enabled",
                                   error) ||
            !reject_string_setting(json, "camera_sync_mode", "auto",
                                   error) ||
            !reject_string_setting(json, "lwir_backend", "opencv", error)) {
            return false;
        }
        if (!bool_setting(json, "hil_simulate", false,
                          config.hil_configured, error) ||
            !bool_setting(json, "enable_basler_cam", true,
                          config.enable_basler_cam, error) ||
            !bool_setting(json, "enable_thermal_cam", true,
                          config.enable_thermal_cam, error) ||
            !bool_setting(json, "enable_imu", true,
                          config.enable_imu, error) ||
            !bool_setting(json, "enable_mag", true,
                          config.enable_mag, error) ||
            !bool_setting(json, "enable_bmp", true,
                          config.enable_bmp, error) ||
            !bool_setting(json, "enable_gps", true,
                          config.enable_gps, error) ||
            !bool_setting(json, "enable_board_temperature", true,
                          config.enable_board_temperature, error) ||
            !bool_setting(json, "enable_cpu_monitor", true,
                          config.enable_cpu_monitor, error)) {
            return false;
        }
        if (force_hil) {
            config.hil_configured = true;
        }
        if (config.hil_configured &&
            (config.jitter_ns != 50000LL ||
             config.clock_drift_ppm != 5.0 ||
             config.usb_stall_prob != 0.0 ||
             usb_stall_ms != 120.0 ||
             disk_latency_ms != 0.5)) {
            error = "native HIL does not simulate jitter, clock drift, "
                    "USB stalls, or disk latency; use default hil_* values "
                    "or backend='python'";
            return false;
        }
        if (json.contains("cpu_scheduling")) {
            if (!CpuSchedulingConfig::from_json(
                    json.at("cpu_scheduling"), config.scheduling, error)) {
                return false;
            }
        } else if (!edgesyncdaq::build_cpu_preset(
                       "hybrid_recommended", config.scheduling, error)) {
            return false;
        }
    } catch (const nlohmann::json::exception& exc) {
        error = std::string("invalid configuration: ") + exc.what();
        return false;
    }
    if (config.hil_configured && config.duration <= 0.0) {
        config.duration = 1.0;
    }
    return true;
}

std::string timestamped_session_name() {
    const auto now = std::chrono::system_clock::now();
    const auto seconds = std::chrono::system_clock::to_time_t(now);
    const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                            now.time_since_epoch())
                            .count() %
                        1000000LL;
    char buffer[64];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%d_%H-%M-%S", std::gmtime(&seconds));
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), "_%06lld", static_cast<long long>(micros));
    return std::string(buffer) + suffix;
}

void print_usage() {
    std::fprintf(stderr,
                 "Usage: edgesyncdaqd --config PATH [--state-dir DIR] "
                 "[--data-dir DIR] [--hil] [--version]\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path;
    std::string state_dir;
    std::string data_dir;
    bool cli_hil = false;

    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];
        if (arg == "--version") {
            std::printf("edgesyncdaqd %s\n", EDGESYNCDAQ_VERSION);
            return 0;
        }
        if (arg == "--hil") {
            cli_hil = true;
            continue;
        }
        if (arg == "--config" || arg == "--state-dir" || arg == "--data-dir") {
            if (index + 1 >= argc) {
                std::fprintf(stderr, "edgesyncdaqd: missing value for %s\n",
                             arg.c_str());
                return 2;
            }
            const std::string value = argv[++index];
            if (arg == "--config") {
                config_path = value;
            } else if (arg == "--state-dir") {
                state_dir = value;
            } else {
                data_dir = value;
            }
            continue;
        }
        std::fprintf(stderr, "edgesyncdaqd: unknown argument %s\n", arg.c_str());
        print_usage();
        return 2;
    }
    if (config_path.empty()) {
        print_usage();
        return 2;
    }

    DaemonConfig config;
    std::string error;
    if (!load_config(config_path, cli_hil, config, error)) {
        std::fprintf(stderr, "edgesyncdaqd: %s\n", error.c_str());
        return 2;
    }
    const bool hil = config.hil_configured;
    if (hil && config.duration <= 0.0) {
        config.duration = 1.0;
    }
    if (state_dir.empty()) {
        state_dir = (std::filesystem::current_path() / "state").string();
    }
    if (data_dir.empty()) {
        data_dir = (std::filesystem::current_path() / "data" /
                    timestamped_session_name())
                       .string();
    }
    std::error_code ec;
    std::filesystem::create_directories(data_dir, ec);
    if (ec) {
        std::fprintf(stderr, "edgesyncdaqd: cannot create data directory\n");
        return 1;
    }

    StateIpc ipc(state_dir);
    if (!ipc.ensure_directories(error)) {
        std::fprintf(stderr, "edgesyncdaqd: %s\n", error.c_str());
        return 1;
    }
    if (!ipc.save_pid(static_cast<long>(::getpid()), error)) {
        std::fprintf(stderr, "edgesyncdaqd: cannot save PID: %s\n", error.c_str());
        return 1;
    }

    const std::size_t raw_slot_size =
        hil ? 64U * 1024U : (1920U * 1200U * 2U);
    const std::size_t encoded_slot_size =
        hil ? 256U * 1024U : (2U * 1024U * 1024U);
    SlabPool raw_pool(raw_slot_size, hil ? 16U : 4U);
    SlabPool encoded_pool(encoded_slot_size, hil ? 32U : 8U);
    if (!raw_pool.valid() || !encoded_pool.valid()) {
        std::fprintf(stderr, "edgesyncdaqd: slab allocation failed\n");
        ipc.clear_pid();
        return 1;
    }
    const std::size_t working_set =
        raw_pool.total_bytes() + encoded_pool.total_bytes();
    std::string memory_message;
    if (!edgesyncdaq::lock_process_memory(config.scheduling.mlock_ram,
                                          working_set, memory_message)) {
        std::fprintf(stderr, "edgesyncdaqd: %s\n", memory_message.c_str());
    }

    DataWriter writer(data_dir, config.frame_storage);
    if (!writer.open(error)) {
        std::fprintf(stderr, "edgesyncdaqd: %s\n", error.c_str());
        ipc.clear_pid();
        return 1;
    }

    SensorQueues sensors;
    FrameQueues frames;
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> user_stopped{false};
    std::atomic<bool> encode_stop{false};
    std::atomic<bool> writer_stop{false};
    std::atomic<std::uint64_t> sensor_drops{0U};
    DropCounters drop_counts;
    auto total_frame_drops = [&]() {
        return drop_counts.frame_drops() +
               writer.frame_failures(0) + writer.frame_failures(1);
    };

    const auto steady_start = std::chrono::steady_clock::now();
    const std::int64_t base_epoch_ns =
        hil ? edgesyncdaq::kHilBaseEpochNs
            : edgesyncdaq::realtime_now_ns();
    const std::int64_t duration_ns =
        static_cast<std::int64_t>(std::llround(config.duration * 1e9));

    auto wait_until_base = [&](std::int64_t offset_ns) {
        if (offset_ns <= 0) {
            return;
        }
        const auto target = steady_start + std::chrono::nanoseconds(offset_ns);
        while (std::chrono::steady_clock::now() < target) {
            if (g_signal_stop != 0 || stop_requested.load()) {
                return;
            }
            const auto remaining = target - std::chrono::steady_clock::now();
            std::this_thread::sleep_for(
                remaining < kMainWaitPollInterval
                    ? remaining
                    : kMainWaitPollInterval);
        }
    };

    SchedulingReport scheduling_report;
    std::mutex spi_mutex;
    edgesyncdaq::Spi0Handler spi_handler;
    bool spi_available = false;
    if (!hil) {
        std::string spi_error;
        if (spi_handler.open(spi_error)) {
            spi_available = true;
        } else {
            std::fprintf(stderr, "edgesyncdaqd: %s\n", spi_error.c_str());
        }
    }
    std::mutex encoded_push_mutex;

    // Thread 1: board telemetry.
    std::thread board_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "board");
        if (!config.enable_board_temperature && !config.enable_cpu_monitor) {
            return;
        }
        BoardHandler handler;
        auto make_board_row = [&](const BoardSample& raw) {
            const BoardSample sample = BoardHandler::apply_flags(
                raw, config.enable_board_temperature, config.enable_cpu_monitor);
            BoardRow row;
            row.ts_ns = sample.ts_ns;
            row.temp_c = sample.temp_c;
            row.cpu_util = sample.cpu_util;
            row.core0 = sample.per_core[0];
            row.core1 = sample.per_core[1];
            row.core2 = sample.per_core[2];
            row.core3 = sample.per_core[3];
            row.cpu_freq_mhz = sample.cpu_freq_mhz;
            std::snprintf(row.throttled, sizeof(row.throttled), "%s",
                          sample.throttled.c_str());
            row.iowait = sample.iowait;
            row.dirty_kb = sample.dirty_kb;
            row.writeback_kb = sample.writeback_kb;
            return row;
        };
        if (hil) {
            const int count = std::max(
                1, static_cast<int>(std::lround(config.duration * 1.0)));
            for (int index = 0; index < count; ++index) {
                if (g_signal_stop != 0 || stop_requested.load()) {
                    break;
                }
                const std::int64_t offset_ns =
                    static_cast<std::int64_t>(index) * 1000000000LL;
                wait_until_base(offset_ns);
                const auto sample = BoardHandler::hil_sample(
                    base_epoch_ns + offset_ns,
                    static_cast<std::uint64_t>(index));
                BoardRow row = make_board_row(sample);
                if (!sensors.board.try_push(row)) {
                    ++sensor_drops;
                }
            }
            return;
        }
        std::int64_t last_ts = 0;
        auto next = steady_start;
        while (!stop_requested.load() && g_signal_stop == 0) {
            BoardSample sample = handler.sample();
            const std::int64_t now = edgesyncdaq::realtime_now_ns();
            sample.ts_ns = now <= last_ts ? last_ts + 1 : now;
            last_ts = sample.ts_ns;
            BoardRow row = make_board_row(sample);
            if (!sensors.board.try_push(row)) {
                ++sensor_drops;
            }
            next += kBoardSampleInterval;
            while (std::chrono::steady_clock::now() < next) {
                if (stop_requested.load() || g_signal_stop != 0) {
                    break;
                }
                std::this_thread::sleep_for(kMainWaitPollInterval);
            }
        }
    });

    // Thread 2: state IPC polling and 1 Hz state snapshots.
    std::thread state_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "state_ipc");
        auto last_update = std::chrono::steady_clock::now();
        while (!stop_requested.load() && g_signal_stop == 0) {
            const auto commands = ipc.poll_commands();
            for (const auto& command : commands) {
                if (command.is_object() &&
                    (command.value("type", "") == "stop" ||
                     command.value("type", "") == "shutdown")) {
                    user_stopped.store(true);
                    stop_requested.store(true);
                    break;
                }
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - last_update >= kStateSnapshotInterval) {
                last_update = now;
                const double elapsed =
                    std::chrono::duration<double>(now - steady_start).count();
                nlohmann::json state = {
                    {"status", "running"},
                    {"backend", "cpp"},
                    {"data_dir", data_dir},
                    {"pid", static_cast<long>(::getpid())},
                    {"elapsed_time", elapsed},
                    {"duration", config.duration},
                    {"imu_count", writer.imu_count()},
                    {"mag_count", writer.mag_count()},
                    {"bmp_count", writer.bmp_count()},
                    {"gps_count", writer.gps_count()},
                    {"board_count", writer.board_count()},
                    {"frame_m_count", writer.frame_written(0)},
                    {"frame_t_count", writer.frame_written(1)},
                    {"frames_dropped", total_frame_drops()},
                    {"frames_queue_dropped", drop_counts.queue_drops()},
                    {"errors", nlohmann::json::array()},
                };
                std::string state_error;
                ipc.save_state(state, state_error);
            }
            std::this_thread::sleep_for(kStatePollInterval);
        }
    });

    // Thread 3: IMU acquisition (MPU-9250 over SPI0).
    std::thread imu_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "imu");
        if (!config.enable_imu) {
            return;
        }
        if (hil) {
            const std::uint64_t n_imu = static_cast<std::uint64_t>(std::max(
                1, static_cast<int>(std::llround(config.duration * config.imu_rate))));
            const std::int64_t period =
                static_cast<std::int64_t>(1000000000LL / config.imu_rate);
            for (std::uint64_t index = 0U; index < n_imu; ++index) {
                if (g_signal_stop != 0 || stop_requested.load()) {
                    break;
                }
                const std::int64_t offset =
                    static_cast<std::int64_t>(index) * period;
                wait_until_base(offset);
                const double t = static_cast<double>(index) /
                                 static_cast<double>(config.imu_rate);
                ImuRow row;
                row.ts_ns = base_epoch_ns + offset;
                row.ax = kHilImuAccelAmplitude *
                         std::sin(2.0 * kPi * kHilImuAccelFrequencyZ * t);
                row.ay = kHilImuAccelAmplitude *
                         std::cos(2.0 * kPi * kHilImuAccelFrequencyY * t);
                row.az = kHilImuAccelZ;
                row.gx = kHilImuGyroAmplitude *
                         std::sin(t * kHilImuGyroFrequencyX);
                row.gy = kHilImuGyroAmplitude *
                         std::cos(t * kHilImuGyroFrequencyY);
                row.gz = 0.0;
                row.latency_s = kHilImuLatencyBaseS + kHilImuLatencyStepS *
                    static_cast<double>(index % 7U);
                if (!sensors.imu.try_push(row)) {
                    ++sensor_drops;
                }
            }
            return;
        }
        if (!spi_available) {
            return;
        }
        std::int64_t last_ts = 0;
        std::string spi_error;
        while (!stop_requested.load() && g_signal_stop == 0) {
            edgesyncdaq::ImuSample sample;
            bool ok = false;
            {
                std::lock_guard<std::mutex> guard(spi_mutex);
                ok = spi_handler.read_imu(sample, spi_error);
            }
            if (ok) {
                ImuRow row;
                const std::int64_t now = edgesyncdaq::realtime_now_ns();
                row.ts_ns = now <= last_ts ? last_ts + 1 : now;
                last_ts = row.ts_ns;
                row.ax = sample.ax;
                row.ay = sample.ay;
                row.az = sample.az;
                row.gx = sample.gx;
                row.gy = sample.gy;
                row.gz = sample.gz;
                row.latency_s = kRealImuLatencyS;
                if (!sensors.imu.try_push(row)) {
                    ++sensor_drops;
                }
            }
            std::this_thread::sleep_for(kDeviceRetryInterval);
        }
    });

    // Thread 4: magnetometer acquisition (AK8963 over SPI0).
    std::thread mag_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "mag");
        if (!config.enable_mag) {
            return;
        }
        if (hil) {
            const std::uint64_t n_mag = static_cast<std::uint64_t>(std::max(
                1, static_cast<int>(std::llround(config.duration * config.mag_rate))));
            const std::int64_t period =
                static_cast<std::int64_t>(1000000000LL / config.mag_rate);
            for (std::uint64_t index = 0U; index < n_mag; ++index) {
                if (g_signal_stop != 0 || stop_requested.load()) {
                    break;
                }
                const std::int64_t offset =
                    static_cast<std::int64_t>(index) * period;
                wait_until_base(offset);
                const double t = static_cast<double>(index) /
                                 static_cast<double>(config.mag_rate);
                MagRow row;
                row.ts_ns = base_epoch_ns + offset;
                row.mx_uT = kHilMagCenterX + kHilMagAmplitudeX * std::sin(t);
                row.my_uT = kHilMagCenterY + kHilMagAmplitudeY * std::cos(t);
                row.mz_uT = kHilMagCenterZ;
                row.latency_s = kHilMagLatencyS;
                if (!sensors.mag.try_push(row)) {
                    ++sensor_drops;
                }
            }
            return;
        }
        if (!spi_available) {
            return;
        }
        std::int64_t last_ts = 0;
        std::string spi_error;
        auto next = steady_start;
        while (!stop_requested.load() && g_signal_stop == 0) {
            if (std::chrono::steady_clock::now() >= next) {
                edgesyncdaq::MagSample mag;
                bool ok = false;
                {
                    std::lock_guard<std::mutex> guard(spi_mutex);
                    ok = spi_handler.read_mag(mag, spi_error);
                }
                if (ok) {
                    MagRow row;
                    row.ts_ns = edgesyncdaq::realtime_now_ns();
                    row.ts_ns = row.ts_ns <= last_ts ? last_ts + 1 : row.ts_ns;
                    last_ts = row.ts_ns;
                    row.mx_uT = mag.x_uT;
                    row.my_uT = mag.y_uT;
                    row.mz_uT = mag.z_uT;
                    row.latency_s = kRealMagLatencyS;
                    if (!sensors.mag.try_push(row)) {
                        ++sensor_drops;
                    }
                }
                next += kMagSampleInterval;
            }
            std::this_thread::sleep_for(kDeviceRetryInterval);
        }
    });

    // Thread 5: barometer acquisition (BMP280 over SPI0).
    std::thread bmp_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "bmp");
        if (!config.enable_bmp) {
            return;
        }
        if (hil) {
            const std::uint64_t n_bmp = static_cast<std::uint64_t>(std::max(
                1, static_cast<int>(std::llround(config.duration * config.bmp_rate))));
            const std::int64_t period =
                static_cast<std::int64_t>(1000000000LL / config.bmp_rate);
            for (std::uint64_t index = 0U; index < n_bmp; ++index) {
                if (g_signal_stop != 0 || stop_requested.load()) {
                    break;
                }
                const std::int64_t offset =
                    static_cast<std::int64_t>(index) * period;
                wait_until_base(offset);
                BmpRow row;
                row.ts_ns = base_epoch_ns + offset;
                row.temp_c = kHilBmpTempC;
                row.pressure_hpa = kHilBmpPressureHpa;
                row.latency_s = kHilBmpLatencyS;
                if (!sensors.bmp.try_push(row)) {
                    ++sensor_drops;
                }
            }
            return;
        }
        if (!spi_available) {
            return;
        }
        std::int64_t last_ts = 0;
        std::string spi_error;
        auto next = steady_start;
        while (!stop_requested.load() && g_signal_stop == 0) {
            if (std::chrono::steady_clock::now() >= next) {
                edgesyncdaq::BmpResult bmp;
                bool ok = false;
                {
                    std::lock_guard<std::mutex> guard(spi_mutex);
                    ok = spi_handler.read_bmp(bmp, spi_error);
                }
                if (ok) {
                    BmpRow row;
                    row.ts_ns = edgesyncdaq::realtime_now_ns();
                    row.ts_ns = row.ts_ns <= last_ts ? last_ts + 1 : row.ts_ns;
                    last_ts = row.ts_ns;
                    row.temp_c = bmp.temperature_c;
                    row.pressure_hpa = bmp.pressure_hpa;
                    row.latency_s = kRealBmpLatencyS;
                    if (!sensors.bmp.try_push(row)) {
                        ++sensor_drops;
                    }
                }
                next += kBmpSampleInterval;
            }
            std::this_thread::sleep_for(kDeviceRetryInterval);
        }
    });

    // Thread 4: GNSS receiver.
    std::thread gps_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "gps");
        if (!config.enable_gps) {
            return;
        }
        if (hil) {
            const int count = std::max(
                1, static_cast<int>(std::lround(config.duration * config.gps_rate)));
            const std::int64_t period_ns =
                static_cast<std::int64_t>(1000000000LL / config.gps_rate);
            for (int index = 0; index < count; ++index) {
                if (g_signal_stop != 0 || stop_requested.load()) {
                    break;
                }
                const std::int64_t offset_ns =
                    static_cast<std::int64_t>(index) * period_ns;
                wait_until_base(offset_ns);
                GpsRow row;
                row.ts_ns = base_epoch_ns + offset_ns;
                row.rx_ts_ns = row.ts_ns;
                row.utc_ns = row.ts_ns + kHilGpsUtcOffsetNs;
                row.latitude = kHilGpsLatitude +
                               static_cast<double>(index) * kHilGpsPositionStep;
                row.longitude = kHilGpsLongitude +
                                static_cast<double>(index) * kHilGpsPositionStep;
                row.altitude = kHilGpsAltitude;
                row.altitude_units = 'M';
                row.num_sats = kHilGpsSatellites;
                row.gps_qual = kHilGpsQuality;
                row.horizontal_dil = kHilGpsHorizontalDil;
                row.pdop = kHilGpsPdop;
                row.t_acc_ns = kHilGpsTimeAccuracyNs;
                row.h_acc_mm = kHilGpsHorizontalAccuracyMm;
                row.v_acc_mm = kHilGpsVerticalAccuracyMm;
                row.vel_n_mps = kHilGpsVelocityNorth;
                row.vel_e_mps = kHilGpsVelocityEast;
                row.vel_d_mps = kHilGpsVelocityDown;
                if (!sensors.gps.try_push(row)) {
                    ++sensor_drops;
                }
            }
            return;
        }
        edgesyncdaq::GPSHandler handler("/dev/ttyAMA0", config.gps_baudrate);
        if (!handler.open(error)) {
            std::fprintf(stderr, "edgesyncdaqd: %s\n", error.c_str());
            return;
        }
        std::int64_t last_ts = 0;
        while (!stop_requested.load() && g_signal_stop == 0) {
            edgesyncdaq::UbxNavPvt fix;
            std::string gps_error;
            if (handler.read_fix(fix, kGpsReadTimeoutMs, gps_error)) {
                GpsRow row;
                row.ts_ns = fix.rx_ts_ns;
                row.rx_ts_ns = fix.rx_ts_ns;
                row.utc_ns = fix.utc_valid ? fix.utc_ns : fix.rx_ts_ns;
                row.ts_ns = row.ts_ns <= last_ts ? last_ts + 1 : row.ts_ns;
                last_ts = row.ts_ns;
                row.latitude = fix.latitude;
                row.longitude = fix.longitude;
                row.altitude = fix.altitude;
                row.altitude_units = 'M';
                row.num_sats = fix.num_sats;
                row.gps_qual = fix.gps_qual;
                row.horizontal_dil = fix.horizontal_dil;
                row.t_acc_ns = fix.t_acc_ns;
                row.h_acc_mm = fix.h_acc_mm;
                row.v_acc_mm = fix.v_acc_mm;
                row.pdop = fix.pdop;
                row.vel_n_mps = fix.vel_n_mps;
                row.vel_e_mps = fix.vel_e_mps;
                row.vel_d_mps = fix.vel_d_mps;
                if (!sensors.gps.try_push(row)) {
                    ++sensor_drops;
                }
            }
        }
    });

    // Thread 5: Basler grabber.
    std::thread basler_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "basler_grab");
        if (!config.enable_basler_cam) {
            return;
        }
        if (hil) {
            const int count = std::max(
                1, static_cast<int>(std::lround(config.duration * config.cam1_fps)));
            const std::int64_t period_ns =
                static_cast<std::int64_t>(1000000000LL / config.cam1_fps);
            for (int index = 0; index < count; ++index) {
                if (g_signal_stop != 0 || stop_requested.load()) {
                    break;
                }
                const std::int64_t offset_ns =
                    static_cast<std::int64_t>(index) * period_ns;
                wait_until_base(offset_ns);
                FramePacket packet;
                bool made = false;
                for (int attempt = 0;
                     attempt < kHilFrameRetries && !made; ++attempt) {
                    made = edgesyncdaq::BaslerHandler::make_hil_frame(
                        static_cast<std::uint64_t>(index),
                        kHilWidth, kHilHeight, config.seed,
                        base_epoch_ns + offset_ns, packet, raw_pool);
                    if (!made) {
                        std::this_thread::sleep_for(kHilFrameRetryDelay);
                    }
                }
                if (!made) {
                    drop_counts.note_frame_drop(0);
                    continue;
                }
                if (!frames.raw_basler.try_push(packet)) {
                    packet.release();
                    drop_counts.note_queue_drop(0);
                }
            }
            return;
        }
        edgesyncdaq::BaslerHandler handler;
        std::string basler_error;
        if (!handler.open(basler_error)) {
            std::fprintf(stderr, "edgesyncdaqd: %s\n", basler_error.c_str());
            return;
        }
        std::uint64_t sequence = 0U;
        while (!stop_requested.load() && g_signal_stop == 0) {
            FramePacket packet;
            if (!handler.grab(packet, raw_pool, basler_error)) {
                std::this_thread::sleep_for(kDeviceRetryInterval);
                continue;
            }
            packet.sequence = sequence++;
            if (!frames.raw_basler.try_push(packet)) {
                packet.release();
                drop_counts.note_queue_drop(0);
            }
        }
        handler.close();
    });

    // Thread 6: LWIR grabber.
    std::thread lwir_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "lwir_grab");
        if (!config.enable_thermal_cam) {
            return;
        }
        if (hil) {
            const int count = std::max(
                1, static_cast<int>(std::lround(config.duration * config.cam2_fps)));
            const std::int64_t period_ns =
                static_cast<std::int64_t>(1000000000LL / config.cam2_fps);
            for (int index = 0; index < count; ++index) {
                if (g_signal_stop != 0 || stop_requested.load()) {
                    break;
                }
                const std::int64_t offset_ns =
                    static_cast<std::int64_t>(index) * period_ns;
                wait_until_base(offset_ns);
                FramePacket packet;
                bool made = false;
                for (int attempt = 0;
                     attempt < kHilFrameRetries && !made; ++attempt) {
                    made = edgesyncdaq::LwirHandler::make_hil_frame(
                        static_cast<std::uint64_t>(index),
                        kHilWidth, kHilHeight, config.seed,
                        base_epoch_ns + offset_ns, packet, raw_pool);
                    if (!made) {
                        std::this_thread::sleep_for(kHilFrameRetryDelay);
                    }
                }
                if (!made) {
                    drop_counts.note_frame_drop(1);
                    continue;
                }
                if (!frames.raw_lwir.try_push(packet)) {
                    packet.release();
                    drop_counts.note_queue_drop(1);
                }
            }
            return;
        }
        edgesyncdaq::LwirHandler handler;
        std::string lwir_error;
        if (!handler.open(lwir_error)) {
            std::fprintf(stderr, "edgesyncdaqd: %s\n", lwir_error.c_str());
            return;
        }
        std::uint64_t sequence = 0U;
        while (!stop_requested.load() && g_signal_stop == 0) {
            FramePacket packet;
            if (!handler.grab(packet, raw_pool, lwir_error)) {
                std::this_thread::sleep_for(kDeviceRetryInterval);
                continue;
            }
            packet.sequence = sequence++;
            if (!frames.raw_lwir.try_push(packet)) {
                packet.release();
                drop_counts.note_queue_drop(1);
            }
        }
        handler.close();
    });

    auto push_encoded = [&](FramePacket& encoded) {
        std::lock_guard<std::mutex> guard(encoded_push_mutex);
        if (!frames.encoded.try_push(encoded)) {
            const int cam_id = encoded.cam_id;
            encoded.release();
            drop_counts.note_queue_drop(cam_id);
        }
    };

    // Thread 8: Basler encoder.
    std::thread basler_encode_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "basler_encode");
        if (!config.enable_basler_cam) {
            return;
        }
        FrameEncoder encoder(config.compression_quality);
        while (!encode_stop.load() || !frames.raw_basler.empty()) {
            FramePacket raw;
            if (!frames.raw_basler.try_pop(raw)) {
                std::this_thread::sleep_for(kPipelinePollInterval);
                continue;
            }
            FramePacket encoded;
            std::string encode_error;
            if (encoder.encode(raw, encoded_pool, encoded, encode_error)) {
                raw.release();
                push_encoded(encoded);
            } else {
                raw.release();
                drop_counts.note_frame_drop(0);
            }
        }
    });

    // Thread 9: LWIR encoder.
    std::thread lwir_encode_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "lwir_encode");
        if (!config.enable_thermal_cam) {
            return;
        }
        FrameEncoder encoder(config.compression_quality);
        while (!encode_stop.load() || !frames.raw_lwir.empty()) {
            FramePacket raw;
            if (!frames.raw_lwir.try_pop(raw)) {
                std::this_thread::sleep_for(kPipelinePollInterval);
                continue;
            }
            FramePacket encoded;
            std::string encode_error;
            if (encoder.encode(raw, encoded_pool, encoded, encode_error)) {
                raw.release();
                push_encoded(encoded);
            } else {
                raw.release();
                drop_counts.note_frame_drop(1);
            }
        }
    });

    // Thread 10: frame writer (encoded frames and camera.csv).
    std::thread frame_writer_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "frame_writer");
        while (true) {
            bool did_work = false;
            FramePacket encoded;
            while (frames.encoded.try_pop(encoded)) {
                did_work = true;
                std::string write_error;
                (void)writer.write_frame(encoded, write_error);
            }
            if (writer_stop.load() && frames.encoded.empty()) {
                break;
            }
            if (!did_work) {
                std::this_thread::sleep_for(kPipelinePollInterval);
            }
        }
    });

    // Thread 11: sensor writer (six sensor CSV files).
    std::thread sensor_writer_thread([&]() {
        apply_handler(config.scheduling, scheduling_report, "sensor_writer");
        while (true) {
            bool did_work = false;
            ImuRow imu;
            while (sensors.imu.try_pop(imu)) {
                did_work = true;
                (void)writer.write_imu(imu);
            }
            MagRow mag;
            while (sensors.mag.try_pop(mag)) {
                did_work = true;
                (void)writer.write_mag(mag);
            }
            BmpRow bmp;
            while (sensors.bmp.try_pop(bmp)) {
                did_work = true;
                (void)writer.write_bmp(bmp);
            }
            GpsRow gps;
            while (sensors.gps.try_pop(gps)) {
                did_work = true;
                (void)writer.write_gps(gps);
            }
            BoardRow board;
            while (sensors.board.try_pop(board)) {
                did_work = true;
                (void)writer.write_board(board);
            }
            if (writer_stop.load() && sensors.imu.empty() &&
                sensors.mag.empty() && sensors.bmp.empty() &&
                sensors.gps.empty() && sensors.board.empty()) {
                break;
            }
            if (!did_work) {
                std::this_thread::sleep_for(kPipelinePollInterval);
            }
        }
    });

    // Install signal handlers after threads start (handlers only set a flag).
    struct sigaction action {};
    action.sa_handler = handle_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    sigaction(SIGTERM, &action, nullptr);

    const auto deadline = steady_start + std::chrono::nanoseconds(
        duration_ns > 0 ? duration_ns : 1000000000LL);
    while (true) {
        if (g_signal_stop != 0 || stop_requested.load()) {
            user_stopped.store(true);
            break;
        }
        if (config.duration > 0.0 &&
            std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        std::this_thread::sleep_for(kMainWaitPollInterval);
    }
    stop_requested.store(true);

    board_thread.join();
    imu_thread.join();
    mag_thread.join();
    bmp_thread.join();
    gps_thread.join();
    basler_thread.join();
    lwir_thread.join();
    encode_stop.store(true);
    basler_encode_thread.join();
    lwir_encode_thread.join();
    writer_stop.store(true);
    frame_writer_thread.join();
    sensor_writer_thread.join();
    state_thread.join();

    const std::int64_t end_epoch_ns = hil
        ? base_epoch_ns + duration_ns
        : edgesyncdaq::realtime_now_ns();
    nlohmann::json config_for_summary = config.raw;
    config_for_summary["frame_storage"] = config.frame_storage;
    config_for_summary["backend"] = "cpp";
    config_for_summary["hil_simulate"] = hil;
    nlohmann::json scheduling_summary = config.scheduling.to_json();
    scheduling_summary["applied"] = scheduling_report.to_json();
    writer.set_sensor_drops(sensor_drops.load());
    writer.set_queue_drops(drop_counts.queue_drops());
    writer.set_frame_drops(
        drop_counts.camera_drops(0), drop_counts.camera_drops(1));
    const double summary_duration = config.duration > 0.0 ? config.duration : 0.0;
    const bool closed = writer.close(
        config_for_summary, scheduling_summary, summary_duration,
        base_epoch_ns, end_epoch_ns, static_cast<std::int64_t>(config.seed),
        config.jitter_ns, config.clock_drift_ppm, config.usb_stall_prob, error);
    if (!closed) {
        std::fprintf(stderr, "edgesyncdaqd: %s\n", error.c_str());
    }
    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - steady_start).count();
    const bool stopped = user_stopped.load();
    nlohmann::json final_state = {
        {"status", !closed ? "error" : (stopped ? "stopped" : "completed")},
        {"backend", "cpp"},
        {"data_dir", data_dir},
        {"pid", static_cast<long>(::getpid())},
        {"elapsed_time", stopped ? elapsed_s : config.duration},
        {"duration", config.duration},
        {"progress", closed && !stopped ? 1.0 : 0.0},
        {"imu_count", writer.imu_count()},
        {"mag_count", writer.mag_count()},
        {"bmp_count", writer.bmp_count()},
        {"gps_count", writer.gps_count()},
        {"board_count", writer.board_count()},
        {"frame_m_count", writer.frame_written(0)},
        {"frame_t_count", writer.frame_written(1)},
        {"frames_dropped", total_frame_drops()},
        {"frames_queue_dropped", drop_counts.queue_drops()},
        {"sensors_dropped", sensor_drops.load()},
        {"errors", closed ? nlohmann::json::array()
                            : nlohmann::json::array({error})},
    };
    std::string state_error;
    ipc.save_state(final_state, state_error);
    nlohmann::json history = {
        {"Timestamp", edgesyncdaq::realtime_now_ns()},
        {"Backend", "cpp"},
        {"Data Dir", data_dir},
        {"Duration", config.duration},
        {"IMU Samples", writer.imu_count()},
        {"Mag Samples", writer.mag_count()},
        {"BMP Samples", writer.bmp_count()},
        {"Board Samples", writer.board_count()},
        {"GPS Points", writer.gps_count()},
        {"Frames", writer.frame_written(0) + writer.frame_written(1)},
        {"Frames Dropped", total_frame_drops()},
        {"Sensors Dropped", sensor_drops.load()},
    };
    std::string history_error;
    (void)ipc.append_history(history, history_error);
    if (ipc.load_pid().has_value() &&
        *ipc.load_pid() == static_cast<long>(::getpid())) {
        ipc.clear_pid();
    }
    return closed ? 0 : 1;
}
