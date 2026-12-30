/** @file board_handler.hpp
 *  @brief Raspberry Pi 5 SoC temperature, CPU, and memory telemetry.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace edgesyncdaq {

/** @brief One 1 Hz board telemetry sample. */
struct BoardSample {
    std::int64_t ts_ns = 0;
    double temp_c = 0.0;
    double cpu_util = 0.0;
    std::array<double, 4> per_core = {0.0, 0.0, 0.0, 0.0};
    double cpu_freq_mhz = 0.0;
    std::string throttled = "0x0";
    double iowait = 0.0;
    std::uint64_t dirty_kb = 0U;
    std::uint64_t writeback_kb = 0U;
};

/** @brief Read Linux telemetry files with deterministic HIL fallback. */
class BoardHandler {
public:
    /** @brief Sample thermal, CPU, and memory telemetry now. */
    BoardSample sample();
    /** @brief Build a deterministic HIL telemetry sample. */
    static BoardSample hil_sample(std::int64_t ts_ns, std::uint64_t index);
    /** @brief Apply temperature and CPU monitor flags to a sample. */
    static BoardSample apply_flags(BoardSample sample,
                                   bool enable_board_temperature,
                                   bool enable_cpu_monitor);

private:
    bool have_previous_ = false;
    std::array<std::uint64_t, 5> previous_total_ = {0U, 0U, 0U, 0U, 0U};
    std::array<std::uint64_t, 4> previous_idle_ = {0U, 0U, 0U, 0U};
};

}  // namespace edgesyncdaq
