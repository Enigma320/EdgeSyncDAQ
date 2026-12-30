/** @file common.hpp
 *  @brief Shared constants and small time helpers for edgesyncdaqd.
 */
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <time.h>

namespace edgesyncdaq {

/** @brief Schema identifier required in record_summary.json. */
inline constexpr std::string_view kSchemaVersion = "edgesyncdaq.session.v2";

/** @brief Six authoritative CSV headers. */
inline constexpr std::string_view kImuHeader =
    "ts_ns,ax,ay,az,gx,gy,gz,latency_s";
inline constexpr std::string_view kMagHeader =
    "ts_ns,mx_uT,my_uT,mz_uT,latency_s";
inline constexpr std::string_view kBmpHeader =
    "ts_ns,temp,pressure,latency_s";
inline constexpr std::string_view kGpsHeader =
    "ts_ns,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,"
    "horizontal_dil,rx_ts_ns,utc_ns,t_acc_ns,h_acc_mm,v_acc_mm,pdop,"
    "vel_n_mps,vel_e_mps,vel_d_mps";
inline constexpr std::string_view kBoardHeader =
    "ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,iowait,"
    "dirty_kb,writeback_kb";
inline constexpr std::string_view kCameraHeader =
    "cam_id,ts_ns,delta,is_outlier,delivery_ns";
inline constexpr std::string_view kCameraBlobHeader =
    "cam_id,ts_ns,delta,is_outlier,delivery_ns,byte_offset,byte_length";

/** @brief Count frame drops from queue, encode, and write failures. */
class DropCounters {
public:
    /** @brief Record one frame lost after a grab or encode failure. */
    void note_frame_drop(int cam_id = -1) {
        frame_drops_.fetch_add(1U, std::memory_order_relaxed);
        note_camera_drop(cam_id);
    }
    /** @brief Record one frame lost because a queue was full. */
    void note_queue_drop(int cam_id = -1) {
        frame_drops_.fetch_add(1U, std::memory_order_relaxed);
        queue_drops_.fetch_add(1U, std::memory_order_relaxed);
        note_camera_drop(cam_id);
    }
    /** @brief Return all frame drops. */
    std::uint64_t frame_drops() const {
        return frame_drops_.load(std::memory_order_relaxed);
    }
    /** @brief Return frame drops caused by full queues. */
    std::uint64_t queue_drops() const {
        return queue_drops_.load(std::memory_order_relaxed);
    }
    /** @brief Return frame drops for one camera (0=Basler, 1=LWIR). */
    std::uint64_t camera_drops(int cam_id) const {
        if (cam_id < 0 || cam_id > 1) {
            return 0U;
        }
        return camera_drops_[cam_id].load(std::memory_order_relaxed);
    }

private:
    void note_camera_drop(int cam_id) {
        if (cam_id >= 0 && cam_id <= 1) {
            camera_drops_[cam_id].fetch_add(1U, std::memory_order_relaxed);
        }
    }

    std::atomic<std::uint64_t> frame_drops_{0U};
    std::atomic<std::uint64_t> queue_drops_{0U};
    std::atomic<std::uint64_t> camera_drops_[2]{{0U}, {0U}};
};

/** @brief Fixed epoch used by deterministic HIL sessions. */
inline constexpr std::int64_t kHilBaseEpochNs = 1700000000000000000LL;

/** @brief Authoritative 12 CPU scheduling handler names. */
inline constexpr std::array<std::string_view, 12> kHandlerNames = {
    "board", "state_ipc", "imu", "mag", "bmp", "gps",
    "basler_grab", "lwir_grab", "basler_encode", "lwir_encode",
    "sensor_writer", "frame_writer"};

/** @brief Return a timestamp from a POSIX clock in nanoseconds. */
inline std::int64_t clock_now_ns(clockid_t clock_id) {
    timespec ts{};
    if (clock_gettime(clock_id, &ts) != 0) {
        return 0;
    }
    return static_cast<std::int64_t>(ts.tv_sec) * 1000000000LL +
           static_cast<std::int64_t>(ts.tv_nsec);
}

/** @brief Return wall-clock epoch nanoseconds. */
inline std::int64_t realtime_now_ns() { return clock_now_ns(CLOCK_REALTIME); }

/** @brief Return monotonic nanoseconds. */
inline std::int64_t monotonic_now_ns() { return clock_now_ns(CLOCK_MONOTONIC); }

/** @brief Deterministic 64-bit linear congruential generator. */
class DeterministicRng {
public:
    /** @brief Construct with a seed. */
    explicit DeterministicRng(std::uint64_t seed) : state_(seed ? seed : 1U) {}
    /** @brief Return the next unsigned 32-bit value. */
    std::uint32_t next_u32() {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state_ >> 32U);
    }
    /** @brief Return a value in [-amplitude, amplitude]. */
    std::int64_t jitter(std::int64_t amplitude) {
        if (amplitude <= 0) {
            return 0;
        }
        const auto span = static_cast<std::uint64_t>(2 * amplitude + 1);
        return static_cast<std::int64_t>(next_u32() % span) - amplitude;
    }
private:
    std::uint64_t state_;
};

}  // namespace edgesyncdaq
