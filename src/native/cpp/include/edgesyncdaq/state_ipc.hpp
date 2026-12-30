/** @file state_ipc.hpp
 *  @brief Sidecar-locked JSON state IPC compatible with Python StateManager.
 */
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace edgesyncdaq {

/** @brief File-based state, PID, history, and command IPC store. */
class StateIpc {
public:
    /** @brief Create a store rooted at state_dir. */
    explicit StateIpc(std::filesystem::path state_dir);

    /** @brief Create the state and command folders. */
    bool ensure_directories(std::string& error) const;

    /** @brief Atomically write JSON under a sidecar flock. */
    bool write_json_atomic(const std::filesystem::path& path,
                           const nlohmann::json& value,
                           bool fsync_file,
                           std::string& error) const;

    /** @brief Read JSON under a shared/exclusive sidecar flock. */
    std::optional<nlohmann::json> read_json(
        const std::filesystem::path& path) const;

    /** @brief Save the daemon state JSON (no fsync for 1 Hz updates). */
    bool save_state(const nlohmann::json& state, std::string& error) const;
    /** @brief Load daemon state, returning a default object when absent. */
    nlohmann::json load_state() const;
    /** @brief Save the current PID. */
    bool save_pid(long pid, std::string& error) const;
    /** @brief Load the saved PID. */
    std::optional<long> load_pid() const;
    /** @brief Remove the PID file when it exists. */
    void clear_pid() const;

    /** @brief Append one run history entry, keeping the newest 50. */
    bool append_history(const nlohmann::json& entry, std::string& error) const;
    /** @brief Return the saved run history array. */
    nlohmann::json load_history() const;

    /** @brief Read pending commands in timestamp order and archive them. */
    std::vector<nlohmann::json> poll_commands() const;

    const std::filesystem::path& state_dir() const { return state_dir_; }
    const std::filesystem::path& state_file() const { return state_file_; }
    const std::filesystem::path& pid_file() const { return pid_file_; }
    const std::filesystem::path& history_file() const { return history_file_; }
    const std::filesystem::path& commands_dir() const { return commands_dir_; }

private:
    std::filesystem::path state_dir_;
    std::filesystem::path state_file_;
    std::filesystem::path pid_file_;
    std::filesystem::path history_file_;
    std::filesystem::path config_file_;
    std::filesystem::path commands_dir_;
};

}  // namespace edgesyncdaq
