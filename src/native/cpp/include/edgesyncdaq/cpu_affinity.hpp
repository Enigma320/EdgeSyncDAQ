/** @file cpu_affinity.hpp
 *  @brief Declarative 12-handler CPU affinity and scheduler control.
 */
#pragma once

#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <pthread.h>

#include <array>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace edgesyncdaq {

/** @brief Scheduling policy for one handler. */
enum class SchedulingPolicy { Other, Fifo, Rr };

/** @brief Affinity and scheduler settings for one handler. */
struct HandlerAffinity {
    std::vector<int> cores;
    SchedulingPolicy policy = SchedulingPolicy::Other;
    int priority = 0;
};

/** @brief Complete 12-handler CPU scheduling configuration. */
struct CpuSchedulingConfig {
    std::string preset = "hybrid_recommended";
    bool mlock_ram = true;
    bool spi0_shared_thread = true;
    std::unordered_map<std::string, HandlerAffinity> handlers;

    /** @brief Parse and validate a scheduling JSON object. */
    static bool from_json(const nlohmann::json& value,
                          CpuSchedulingConfig& out,
                          std::string& error);
    /** @brief Serialize the configuration back to JSON. */
    nlohmann::json to_json() const;
    /** @brief Return the affinity for a handler, or nullptr when missing. */
    const HandlerAffinity* find(const std::string& name) const;
};

/** @brief Build a preset configuration with all 12 handlers. */
bool build_cpu_preset(const std::string& preset,
                      CpuSchedulingConfig& out,
                      std::string& error);

/** @brief Runtime outcome of applying one handler's CPU scheduling. */
struct ApplyResult {
    bool affinity_applied = false;  ///< True when pthread_setaffinity_np succeeded.
    bool realtime_applied = false;  ///< True when FIFO/RR was accepted.
    bool fallback_other = false;    ///< True when policy fell back to OTHER.
};

/** @brief Apply affinity and scheduler policy and return the outcome.
 *
 *  Affinity is always applied.  EPERM from sched_setscheduler is a warning,
 *  not a fatal error; the thread continues under SCHED_OTHER.
 */
ApplyResult apply_current_thread_scheduling_result(
    const HandlerAffinity& affinity,
    bool quiet_eperm = false);

/** @brief Apply affinity then scheduler policy to the current thread.
 *
 *  Affinity is always applied.  EPERM from sched_setscheduler is a warning,
 *  not a fatal error; the thread continues under SCHED_OTHER.
 */
bool apply_current_thread_scheduling(const HandlerAffinity& affinity,
                                     bool quiet_eperm = false);

/** @brief Query RLIMIT_MEMLOCK and call mlockall after buffer allocation.
 *
 *  Returns false and fills message when skipped, without treating the skip as
 *  a daemon error.
 */
bool lock_process_memory(bool enabled,
                         std::size_t working_set_bytes,
                         std::string& message);

}  // namespace edgesyncdaq
