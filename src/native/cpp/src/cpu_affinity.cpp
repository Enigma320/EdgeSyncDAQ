/** @file cpu_affinity.cpp
 *  @brief CPU scheduling presets and validation.
 */
#include "edgesyncdaq/cpu_affinity.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string_view>

#include "edgesyncdaq/common.hpp"

namespace edgesyncdaq {
namespace {

HandlerAffinity make_affinity(std::vector<int> cores,
                              SchedulingPolicy policy = SchedulingPolicy::Other,
                              int priority = 0) {
    HandlerAffinity value;
    value.cores = std::move(cores);
    value.policy = policy;
    value.priority = priority;
    return value;
}

const char* policy_name(SchedulingPolicy policy) {
    switch (policy) {
        case SchedulingPolicy::Fifo: return "FIFO";
        case SchedulingPolicy::Rr: return "RR";
        case SchedulingPolicy::Other: return "OTHER";
    }
    return "OTHER";
}

bool parse_policy(const std::string& text,
                  SchedulingPolicy& out,
                  int priority,
                  std::string& error) {
    std::string policy = text;
    std::transform(policy.begin(), policy.end(), policy.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    if (policy == "OTHER") {
        if (priority != 0) {
            error = "SCHED_OTHER priority must be 0";
            return false;
        }
        out = SchedulingPolicy::Other;
        return true;
    }
    if (policy == "FIFO") {
        if (priority < 1 || priority > 99) {
            error = "SCHED_FIFO priority must be in 1..99";
            return false;
        }
        out = SchedulingPolicy::Fifo;
        return true;
    }
    if (policy == "RR") {
        if (priority < 1 || priority > 99) {
            error = "SCHED_RR priority must be in 1..99";
            return false;
        }
        out = SchedulingPolicy::Rr;
        return true;
    }
    error = "policy must be OTHER, FIFO, or RR";
    return false;
}

std::string lower_text(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

}  // namespace

bool build_cpu_preset(const std::string& preset,
                      CpuSchedulingConfig& out,
                      std::string& error) {
    out = CpuSchedulingConfig{};
    out.handlers.clear();
    if (preset == "unpinned") {
        out.preset = preset;
        for (const auto name : kHandlerNames) {
            out.handlers.emplace(std::string(name),
                                 make_affinity({0, 1, 2, 3}));
        }
        return true;
    }
    if (preset == "hybrid_recommended") {
        out.preset = preset;
        out.handlers["board"] = make_affinity({0});
        out.handlers["state_ipc"] = make_affinity({0});
        out.handlers["imu"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["mag"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["bmp"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["gps"] = make_affinity({1}, SchedulingPolicy::Fifo, 70);
        out.handlers["basler_grab"] =
            make_affinity({2}, SchedulingPolicy::Fifo, 75);
        out.handlers["lwir_grab"] =
            make_affinity({2}, SchedulingPolicy::Fifo, 72);
        out.handlers["basler_encode"] =
            make_affinity({3}, SchedulingPolicy::Rr, 55);
        out.handlers["lwir_encode"] =
            make_affinity({3}, SchedulingPolicy::Rr, 55);
        out.handlers["sensor_writer"] = make_affinity({3});
        out.handlers["frame_writer"] = make_affinity({3});
        return true;
    }
    if (preset == "subsystem") {
        out.preset = preset;
        out.handlers["board"] = make_affinity({0});
        out.handlers["state_ipc"] = make_affinity({0});
        out.handlers["imu"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["mag"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["bmp"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["gps"] = make_affinity({1}, SchedulingPolicy::Fifo, 70);
        out.handlers["basler_grab"] =
            make_affinity({2}, SchedulingPolicy::Fifo, 75);
        out.handlers["lwir_grab"] =
            make_affinity({2}, SchedulingPolicy::Fifo, 72);
        out.handlers["basler_encode"] =
            make_affinity({2}, SchedulingPolicy::Rr, 55);
        out.handlers["lwir_encode"] =
            make_affinity({2}, SchedulingPolicy::Rr, 55);
        out.handlers["sensor_writer"] = make_affinity({3});
        out.handlers["frame_writer"] = make_affinity({3});
        return true;
    }
    if (preset == "pipeline") {
        out.preset = preset;
        out.handlers["board"] = make_affinity({0});
        out.handlers["state_ipc"] = make_affinity({0});
        out.handlers["imu"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["mag"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["bmp"] = make_affinity({1}, SchedulingPolicy::Fifo, 80);
        out.handlers["gps"] = make_affinity({1}, SchedulingPolicy::Fifo, 70);
        out.handlers["basler_grab"] =
            make_affinity({1}, SchedulingPolicy::Fifo, 75);
        out.handlers["lwir_grab"] =
            make_affinity({1}, SchedulingPolicy::Fifo, 72);
        out.handlers["basler_encode"] =
            make_affinity({2}, SchedulingPolicy::Rr, 55);
        out.handlers["lwir_encode"] =
            make_affinity({2}, SchedulingPolicy::Rr, 55);
        out.handlers["sensor_writer"] = make_affinity({3});
        out.handlers["frame_writer"] = make_affinity({3});
        return true;
    }
    if (preset == "custom") {
        if (!build_cpu_preset("hybrid_recommended", out, error)) {
            return false;
        }
        out.preset = "custom";
        return true;
    }
    error = "unknown CPU scheduling preset: " + preset;
    return false;
}

bool CpuSchedulingConfig::from_json(const nlohmann::json& value,
                                    CpuSchedulingConfig& out,
                                    std::string& error) {
    if (!value.is_object()) {
        error = "cpu_scheduling must be a JSON object";
        return false;
    }
    std::string preset = "hybrid_recommended";
    if (value.contains("preset")) {
        if (!value.at("preset").is_string()) {
            error = "cpu_scheduling.preset must be a string";
            return false;
        }
        preset = lower_text(value.at("preset").get<std::string>());
    }
    CpuSchedulingConfig built;
    if (!build_cpu_preset(preset, built, error)) {
        return false;
    }
    if (value.contains("mlock_ram")) {
        if (!value.at("mlock_ram").is_boolean()) {
            error = "cpu_scheduling.mlock_ram must be a boolean";
            return false;
        }
        built.mlock_ram = value.at("mlock_ram").get<bool>();
    }
    if (value.contains("spi0_shared_thread")) {
        if (!value.at("spi0_shared_thread").is_boolean()) {
            error = "cpu_scheduling.spi0_shared_thread must be a boolean";
            return false;
        }
        built.spi0_shared_thread = value.at("spi0_shared_thread").get<bool>();
    }
    if (value.contains("handlers")) {
        if (!value.at("handlers").is_object()) {
            error = "cpu_scheduling.handlers must be an object";
            return false;
        }
        for (const auto& item : value.at("handlers").items()) {
            const std::string& name = item.key();
            bool known = false;
            for (const auto candidate : kHandlerNames) {
                if (candidate == name) {
                    known = true;
                    break;
                }
            }
            if (!known) {
                error = "unknown CPU scheduling handler: " + name;
                return false;
            }
            const auto& spec = item.value();
            if (!spec.is_object() || !spec.contains("cores") ||
                !spec.at("cores").is_array()) {
                error = "handler " + name + " needs a cores array";
                return false;
            }
            HandlerAffinity affinity;
            for (const auto& core : spec.at("cores")) {
                if (!core.is_number_integer()) {
                    error = "core identifiers must be integers";
                    return false;
                }
                const long long number = core.get<long long>();
                if (number < 0 || number > 3) {
                    error = "core identifiers must be in 0..3";
                    return false;
                }
                affinity.cores.push_back(static_cast<int>(number));
            }
            if (affinity.cores.empty()) {
                error = "cores must not be empty";
                return false;
            }
            std::sort(affinity.cores.begin(), affinity.cores.end());
            affinity.cores.erase(
                std::unique(affinity.cores.begin(), affinity.cores.end()),
                affinity.cores.end());
            std::string policy = "OTHER";
            if (spec.contains("policy")) {
                if (!spec.at("policy").is_string()) {
                    error = "handler policy must be a string";
                    return false;
                }
                policy = spec.at("policy").get<std::string>();
            }
            long long priority = 0;
            if (spec.contains("priority")) {
                if (!spec.at("priority").is_number_integer()) {
                    error = "handler priority must be an integer";
                    return false;
                }
                priority = spec.at("priority").get<long long>();
                if (priority < -2147483648LL || priority > 2147483647LL) {
                    error = "handler priority is out of range";
                    return false;
                }
            }
            affinity.priority = static_cast<int>(priority);
            if (!parse_policy(policy, affinity.policy,
                              affinity.priority, error)) {
                return false;
            }
            built.handlers[name] = std::move(affinity);
        }
    }
    out = std::move(built);
    return true;
}

nlohmann::json CpuSchedulingConfig::to_json() const {
    nlohmann::json handlers_json = nlohmann::json::object();
    for (const auto name : kHandlerNames) {
        const auto it = handlers.find(std::string(name));
        if (it == handlers.end()) {
            continue;
        }
        handlers_json[std::string(name)] = {
            {"cores", it->second.cores},
            {"policy", policy_name(it->second.policy)},
            {"priority", it->second.priority},
        };
    }
    return {
        {"preset", preset},
        {"mlock_ram", mlock_ram},
        {"spi0_shared_thread", spi0_shared_thread},
        {"handlers", handlers_json},
    };
}

const HandlerAffinity* CpuSchedulingConfig::find(
    const std::string& name) const {
    const auto it = handlers.find(name);
    return it == handlers.end() ? nullptr : &it->second;
}

ApplyResult apply_current_thread_scheduling_result(
    const HandlerAffinity& affinity,
    bool quiet_eperm) {
    ApplyResult result;
    if (affinity.cores.empty()) {
        return result;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const int core : affinity.cores) {
        CPU_SET(core, &set);
    }
    const int rc = pthread_setaffinity_np(
        pthread_self(), sizeof(cpu_set_t), &set);
    if (rc != 0) {
        std::fprintf(stderr,
                     "edgesyncdaqd: pthread_setaffinity_np failed: %s\n",
                     std::strerror(rc));
    } else {
        result.affinity_applied = true;
    }

    int policy = SCHED_OTHER;
    if (affinity.policy == SchedulingPolicy::Fifo) {
        policy = SCHED_FIFO;
    } else if (affinity.policy == SchedulingPolicy::Rr) {
        policy = SCHED_RR;
    }
    sched_param param{};
    param.sched_priority = affinity.priority;
    const int sched_rc = sched_setscheduler(0, policy, &param);
    if (sched_rc != 0) {
        const int saved = errno;
        result.fallback_other = true;
        if (!(quiet_eperm && saved == EPERM)) {
            std::fprintf(stderr,
                         "edgesyncdaqd: sched_setscheduler fallback to OTHER: %s\n",
                         std::strerror(saved));
        }
    } else {
        result.realtime_applied =
            affinity.policy != SchedulingPolicy::Other;
    }
    return result;
}

bool apply_current_thread_scheduling(const HandlerAffinity& affinity,
                                     bool quiet_eperm) {
    return apply_current_thread_scheduling_result(affinity, quiet_eperm)
        .affinity_applied;
}

bool lock_process_memory(bool enabled,
                         std::size_t working_set_bytes,
                         std::string& message) {
    if (!enabled) {
        message = "mlock disabled by configuration";
        return false;
    }
    rlimit limit{};
    if (getrlimit(RLIMIT_MEMLOCK, &limit) != 0) {
        message = "getrlimit(RLIMIT_MEMLOCK) failed";
        return false;
    }
    const std::size_t required_bytes =
        std::max<std::size_t>(working_set_bytes, 256U * 1024U * 1024U);
    if (limit.rlim_cur != RLIM_INFINITY &&
        static_cast<std::size_t>(limit.rlim_cur) < required_bytes) {
        message = "RLIMIT_MEMLOCK below 256 MiB or working set; skipping mlockall";
        return false;
    }
    // Require generous RLIMIT_MEMLOCK above so MCL_FUTURE cannot make later
    // thread stack allocations fail with EAGAIN.
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        message = "mlockall failed; continuing without locked memory";
        return false;
    }
    message = "mlockall succeeded";
    return true;
}

}  // namespace edgesyncdaq
