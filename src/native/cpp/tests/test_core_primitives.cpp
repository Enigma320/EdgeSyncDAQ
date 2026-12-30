/** @file test_core_primitives.cpp
 *  @brief Tests for SPSC queue, slab pool, state IPC, and CPU presets.
 */
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <nlohmann/json.hpp>

#include "edgesyncdaq/common.hpp"
#include "edgesyncdaq/cpu_affinity.hpp"
#include "edgesyncdaq/slab_pool.hpp"
#include "edgesyncdaq/spsc_ring_buffer.hpp"
#include "edgesyncdaq/state_ipc.hpp"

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

std::filesystem::path temp_dir(const std::string& name) {
    const auto path = std::filesystem::temp_directory_path() /
                      ("edgesyncdaq_test_" + name + "_" +
                       std::to_string(static_cast<long>(::getpid())));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path;
}

void test_spsc() {
    using edgesyncdaq::SpscRingBuffer;
    SpscRingBuffer<std::uint64_t, 64> queue;
    CHECK(queue.empty());
    for (std::uint64_t value = 0U; value < 64U; ++value) {
        CHECK(queue.try_push(value));
    }
    CHECK(queue.size() == 64U);
    CHECK(!queue.try_push(999U));
    for (std::uint64_t value = 0U; value < 64U; ++value) {
        std::uint64_t popped = 0U;
        CHECK(queue.try_pop(popped));
        CHECK(popped == value);
    }
    CHECK(queue.empty());
    std::uint64_t value = 0U;
    CHECK(!queue.try_pop(value));

    SpscRingBuffer<std::uint64_t, 128> threaded;
    constexpr std::uint64_t kItems = 200000U;
    std::atomic<bool> ok{true};
    std::thread producer([&]() {
        for (std::uint64_t index = 0U; index < kItems; ++index) {
            while (!threaded.try_push(index)) {
                std::this_thread::yield();
            }
        }
    });
    std::thread consumer([&]() {
        for (std::uint64_t index = 0U; index < kItems; ++index) {
            std::uint64_t out = 0U;
            while (!threaded.try_pop(out)) {
                std::this_thread::yield();
            }
            if (out != index) {
                ok.store(false);
            }
        }
    });
    producer.join();
    consumer.join();
    CHECK(ok.load());
    CHECK(threaded.empty());
    CHECK(alignof(SpscRingBuffer<std::uint64_t, 64>) >= 64U);
}

void test_slab_pool() {
    using edgesyncdaq::SlabPool;
    SlabPool pool(5000U, 4U);
    CHECK(pool.valid());
    CHECK(pool.slot_size() == 8192U);
    CHECK(pool.free_count() == 4U);
    std::vector<SlabPool::Handle> handles;
    for (int index = 0; index < 4; ++index) {
        handles.push_back(pool.acquire());
        CHECK(static_cast<bool>(handles.back()));
        CHECK(reinterpret_cast<std::uintptr_t>(handles.back().data()) % 4096U == 0U);
        CHECK(handles.back().data()[0] == 0U);
    }
    CHECK(pool.free_count() == 0U);
    auto extra = pool.acquire();
    CHECK(!static_cast<bool>(extra));
    {
        auto moved = std::move(handles[0]);
        CHECK(static_cast<bool>(moved));
        CHECK(!static_cast<bool>(handles[0]));
        handles[0] = std::move(moved);
    }
    handles.clear();
    CHECK(pool.free_count() == 4U);
    SlabPool bad(0U, 4U);
    CHECK(!bad.valid());
}

void test_cpu_presets() {
    using edgesyncdaq::CpuSchedulingConfig;
    for (const std::string preset :
         {"unpinned", "subsystem", "hybrid_recommended", "pipeline", "custom"}) {
        CpuSchedulingConfig config;
        std::string error;
        CHECK(edgesyncdaq::build_cpu_preset(preset, config, error));
        CHECK(config.handlers.size() == 12U);
        CHECK(config.find("basler_grab") != nullptr);
        CHECK(config.find("frame_writer") != nullptr);
    }
    CpuSchedulingConfig hybrid;
    std::string error;
    CHECK(edgesyncdaq::build_cpu_preset("hybrid_recommended", hybrid, error));
    CHECK(hybrid.find("imu")->cores == std::vector<int>{1});
    CHECK(hybrid.find("imu")->policy == edgesyncdaq::SchedulingPolicy::Fifo);
    CHECK(hybrid.find("imu")->priority == 80);
    CHECK(hybrid.find("basler_encode")->cores == std::vector<int>{3});
    CHECK(hybrid.find("basler_encode")->policy == edgesyncdaq::SchedulingPolicy::Rr);
    CHECK(hybrid.find("sensor_writer")->policy == edgesyncdaq::SchedulingPolicy::Other);

    nlohmann::json json = hybrid.to_json();
    CpuSchedulingConfig parsed;
    CHECK(CpuSchedulingConfig::from_json(json, parsed, error));
    CHECK(parsed.find("gps")->priority == 70);
    CHECK(parsed.to_json() == json);

    nlohmann::json invalid = json;
    invalid["handlers"]["imu"]["cores"] = {4};
    CHECK(!CpuSchedulingConfig::from_json(invalid, parsed, error));
    nlohmann::json bad_priority = json;
    bad_priority["handlers"]["imu"]["priority"] = 0;
    CHECK(!CpuSchedulingConfig::from_json(bad_priority, parsed, error));
    CHECK(!edgesyncdaq::build_cpu_preset("turbo", parsed, error));
    std::string message;
    CHECK(!edgesyncdaq::lock_process_memory(false, 1024U, message));
}

void test_drop_counters() {
    edgesyncdaq::DropCounters counters;
    counters.note_frame_drop();
    counters.note_queue_drop();
    CHECK(counters.frame_drops() == 2U);
    CHECK(counters.queue_drops() == 1U);
}

void test_state_ipc() {
    using edgesyncdaq::StateIpc;
    const auto dir = temp_dir("state");
    StateIpc ipc(dir / "state");
    std::string error;
    CHECK(ipc.ensure_directories(error));
    CHECK(ipc.save_pid(4321L, error));
    CHECK(ipc.load_pid().has_value() && *ipc.load_pid() == 4321L);
    ipc.clear_pid();
    CHECK(!ipc.load_pid().has_value());

    nlohmann::json state = {{"status", "running"}, {"imu_count", 7}};
    CHECK(ipc.save_state(state, error));
    const auto loaded = ipc.load_state();
    CHECK(loaded.at("status") == "running");
    CHECK(loaded.at("imu_count") == 7);
    CHECK(loaded.contains("last_update"));

    for (int index = 0; index < 60; ++index) {
        CHECK(ipc.append_history(nlohmann::json{{"index", index}}, error));
    }
    const auto history = ipc.load_history();
    CHECK(history.size() == 50U);
    CHECK(history.front().at("index") == 10);
    CHECK(history.back().at("index") == 59);

    CHECK(ipc.write_json_atomic(
        ipc.commands_dir() / "cmd_200_b.json",
        nlohmann::json{{"id", "b"}, {"type", "stop"}}, true, error));
    CHECK(ipc.write_json_atomic(
        ipc.commands_dir() / "cmd_100_a.json",
        nlohmann::json{{"id", "a"}, {"type", "start"}}, true, error));
    const auto commands = ipc.poll_commands();
    CHECK(commands.size() == 2U);
    if (commands.size() == 2U) {
        CHECK(commands[0].at("id") == "a");
        CHECK(commands[1].at("id") == "b");
    }
    CHECK(std::filesystem::exists(ipc.commands_dir() / "processed" / "cmd_100_a.json"));
    CHECK(ipc.poll_commands().empty());

    // Corrupt state must fall back to idle without throwing.
    std::ofstream corrupt(ipc.state_file(), std::ios::binary | std::ios::trunc);
    corrupt << "{not-json";
    corrupt.close();
    CHECK(ipc.load_state().at("status") == "idle");
    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    test_spsc();
    test_slab_pool();
    test_cpu_presets();
    test_drop_counters();
    test_state_ipc();
    if (failures != 0) {
        std::fprintf(stderr, "%d core primitive checks failed\n", failures);
        return 1;
    }
    std::printf("core primitives: all checks passed\n");
    return 0;
}
