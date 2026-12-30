/** @file board_handler.cpp
 *  @brief Raspberry Pi 5 SoC temperature, CPU, and memory telemetry.
 */
#include "edgesyncdaq/board_handler.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace edgesyncdaq {
namespace {

std::string read_first_line(const char* path) {
    std::ifstream input(path);
    std::string line;
    if (input) {
        std::getline(input, line);
    }
    return line;
}

bool read_meminfo(const char* key, std::uint64_t& value) {
    std::ifstream input("/proc/meminfo");
    std::string line;
    while (input && std::getline(input, line)) {
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        if (line.substr(0U, colon) != key) {
            continue;
        }
        std::istringstream stream(line.substr(colon + 1U));
        if (stream >> value) {
            return true;
        }
    }
    return false;
}

struct ProcStatSample {
    std::uint64_t total = 0U;
    std::uint64_t idle = 0U;
    std::uint64_t iowait = 0U;
    std::uint64_t total_all = 0U;
    std::uint64_t idle_all = 0U;
};

bool read_proc_stat(std::array<ProcStatSample, 4>& cores,
                    ProcStatSample& aggregate) {
    std::ifstream input("/proc/stat");
    if (!input) {
        return false;
    }
    bool have_aggregate = false;
    std::array<bool, 4> have_core = {false, false, false, false};
    aggregate = ProcStatSample{};
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("cpu", 0U) != 0U) {
            continue;
        }
        std::istringstream stream(line);
        std::string label;
        std::uint64_t user = 0U;
        std::uint64_t nice = 0U;
        std::uint64_t system = 0U;
        std::uint64_t idle = 0U;
        std::uint64_t iowait = 0U;
        stream >> label >> user >> nice >> system >> idle >> iowait;
        ProcStatSample sample;
        sample.idle = idle;
        sample.iowait = iowait;
        sample.total = user + nice + system + idle + iowait;
        sample.total_all = sample.total;
        sample.idle_all = idle + iowait;
        if (label == "cpu") {
            aggregate = sample;
            have_aggregate = true;
        } else if (label.size() == 4U && label[3] >= '0' && label[3] <= '3') {
            const int core = label[3] - '0';
            cores[static_cast<std::size_t>(core)] = sample;
            have_core[static_cast<std::size_t>(core)] = true;
        }
    }
    return have_aggregate;
}

double usage_percent(std::uint64_t total_delta, std::uint64_t idle_delta) {
    if (total_delta == 0U) {
        return 0.0;
    }
    const double busy = static_cast<double>(total_delta > idle_delta
                                                ? total_delta - idle_delta
                                                : 0U);
    return 100.0 * busy / static_cast<double>(total_delta);
}

constexpr double kHilBoardTempBaseC = 44.0;
constexpr double kHilBoardTempSlope = 0.5;
constexpr double kHilBoardTempWaveAmplitude = 0.25;
constexpr double kHilBoardTempWaveFrequency = 0.7;
constexpr double kHilBoardCpuUtilBase = 32.0;
constexpr double kHilBoardCpuUtilAmplitude = 5.0;
constexpr double kHilBoardCpuUtilFrequency = 0.3;
constexpr std::array<double, 4> kHilBoardPerCore = {8.5, 9.0, 7.5, 8.0};
constexpr double kHilBoardCpuFreqBaseMhz = 1500.0;
constexpr double kHilBoardCpuFreqStepMhz = 10.0;
constexpr std::uint64_t kHilBoardCpuFreqMod = 5U;
constexpr const char* kHilBoardThrottled = "0x0";
constexpr double kHilBoardIowait = 0.10;
constexpr std::uint64_t kHilBoardDirtyMod = 16U;
constexpr std::uint64_t kHilBoardWritebackMod = 8U;

}  // namespace

BoardSample BoardHandler::apply_flags(BoardSample sample,
                                      bool enable_board_temperature,
                                      bool enable_cpu_monitor) {
    if (!enable_board_temperature) {
        sample.temp_c = 0.0;
    }
    if (!enable_cpu_monitor) {
        sample.cpu_util = 0.0;
        sample.per_core = {0.0, 0.0, 0.0, 0.0};
        sample.cpu_freq_mhz = 0.0;
        sample.throttled = "0x0";
        sample.iowait = 0.0;
        sample.dirty_kb = 0U;
        sample.writeback_kb = 0U;
    }
    return sample;
}

BoardSample BoardHandler::hil_sample(std::int64_t ts_ns,
                                     std::uint64_t index) {
    BoardSample sample;
    sample.ts_ns = ts_ns;
    const double t = static_cast<double>(index) * 1.0;
    sample.temp_c = kHilBoardTempBaseC + kHilBoardTempSlope * t +
                    kHilBoardTempWaveAmplitude *
                        std::sin(t * kHilBoardTempWaveFrequency);
    sample.cpu_util = kHilBoardCpuUtilBase +
                      kHilBoardCpuUtilAmplitude *
                          std::sin(t * kHilBoardCpuUtilFrequency);
    sample.per_core = kHilBoardPerCore;
    sample.cpu_freq_mhz = kHilBoardCpuFreqBaseMhz +
                          static_cast<double>(index % kHilBoardCpuFreqMod) *
                              kHilBoardCpuFreqStepMhz;
    sample.throttled = kHilBoardThrottled;
    sample.iowait = kHilBoardIowait;
    sample.dirty_kb = index % kHilBoardDirtyMod;
    sample.writeback_kb = index % kHilBoardWritebackMod;
    return sample;
}

BoardSample BoardHandler::sample() {
    BoardSample out;
    out.ts_ns = 0;
    const std::string temp_text =
        read_first_line("/sys/class/thermal/thermal_zone0/temp");
    if (!temp_text.empty()) {
        char* end = nullptr;
        const long milli = std::strtol(temp_text.c_str(), &end, 10);
        if (end != temp_text.c_str()) {
            out.temp_c = static_cast<double>(milli) / 1000.0;
        }
    }
    const std::string freq_text =
        read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
    if (!freq_text.empty()) {
        char* end = nullptr;
        const long khz = std::strtol(freq_text.c_str(), &end, 10);
        if (end != freq_text.c_str()) {
            out.cpu_freq_mhz = static_cast<double>(khz) / 1000.0;
        }
    }
    std::array<ProcStatSample, 4> cores{};
    ProcStatSample aggregate{};
    if (read_proc_stat(cores, aggregate)) {
        const std::uint64_t delta_total = aggregate.total - previous_total_[0];
        const std::uint64_t delta_idle = aggregate.idle_all - previous_idle_[0];
        out.cpu_util = have_previous_ ? usage_percent(delta_total, delta_idle)
                                      : 0.0;
        out.iowait = aggregate.total > 0U
                         ? 100.0 * static_cast<double>(aggregate.iowait) /
                               static_cast<double>(aggregate.total)
                         : 0.0;
        for (std::size_t core = 0U; core < 4U; ++core) {
            if (have_previous_) {
                const std::uint64_t core_total =
                    cores[core].total - previous_total_[core + 1U];
                const std::uint64_t core_idle =
                    cores[core].idle_all - previous_idle_[core];
                out.per_core[core] = usage_percent(core_total, core_idle);
            }
            previous_total_[core + 1U] = cores[core].total;
            previous_idle_[core] = cores[core].idle_all;
        }
        previous_total_[0] = aggregate.total;
        previous_idle_[0] = aggregate.idle_all;
        have_previous_ = true;
    }
    out.dirty_kb = 0U;
    out.writeback_kb = 0U;
    read_meminfo("Dirty", out.dirty_kb);
    read_meminfo("Writeback", out.writeback_kb);
    const std::string throttle =
        read_first_line("/sys/devices/platform/fe340000.mmc/thermal_throttle");
    out.throttled = throttle.empty() ? "0x0" : throttle;
    return out;
}

}  // namespace edgesyncdaq
