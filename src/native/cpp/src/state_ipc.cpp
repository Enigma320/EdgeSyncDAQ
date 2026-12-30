/** @file state_ipc.cpp
 *  @brief Sidecar-locked JSON state IPC compatible with Python StateManager.
 */
#include "edgesyncdaq/state_ipc.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace edgesyncdaq {
namespace {

class FileLock {
public:
    explicit FileLock(const std::filesystem::path& target) {
        const std::string lock_name = target.string() + ".lock";
        fd_ = ::open(lock_name.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd_ >= 0) {
            while (::flock(fd_, LOCK_EX) != 0 && errno == EINTR) {
            }
        }
    }
    ~FileLock() {
        if (fd_ >= 0) {
            ::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
    }
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;
    bool valid() const { return fd_ >= 0; }
private:
    int fd_ = -1;
};

bool write_all(int fd, const char* data, std::size_t size) {
    std::size_t written = 0U;
    while (written < size) {
        const ssize_t rc = ::write(fd, data + written, size - written);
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

bool write_json_unlocked(const std::filesystem::path& path,
                         const nlohmann::json& value,
                         bool fsync_file,
                         std::string& error) {
    std::error_code ec;
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            error = "cannot create directory for " + path.string();
            return false;
        }
    }
    const std::string text = value.dump(2);
    const std::filesystem::path temp =
        path.string() + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    const int fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        error = "cannot open temporary state file: " +
                std::string(std::strerror(errno));
        return false;
    }
    bool ok = write_all(fd, text.data(), text.size());
    if (ok && fsync_file && ::fsync(fd) != 0) {
        ok = false;
    }
    if (::close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        ::unlink(temp.c_str());
        error = "cannot write temporary state file";
        return false;
    }
    if (::rename(temp.c_str(), path.c_str()) != 0) {
        ::unlink(temp.c_str());
        error = "cannot rename temporary state file: " +
                std::string(std::strerror(errno));
        return false;
    }
    if (fsync_file && !parent.empty()) {
        const int dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
        if (dir_fd >= 0) {
            ::fsync(dir_fd);
            ::close(dir_fd);
        }
    }
    return true;
}

std::optional<nlohmann::json> read_json_unlocked(
    const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return std::nullopt;
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    const std::string text = buffer.str();
    if (text.empty()) {
        return std::nullopt;
    }
    nlohmann::json parsed = nlohmann::json::parse(text, nullptr, false);
    if (parsed.is_discarded()) {
        return std::nullopt;
    }
    return parsed;
}

std::string command_sort_key(const std::string& name,
                             const std::filesystem::directory_entry& entry) {
    const auto first = name.find('_');
    const auto second = name.find('_', first == std::string::npos ? 0 : first + 1);
    if (first != std::string::npos && second != std::string::npos) {
        try {
            const long long stamp = std::stoll(
                name.substr(first + 1, second - first - 1));
            char buffer[32];
            std::snprintf(buffer, sizeof(buffer), "%020lld", stamp);
            return std::string(buffer) + "_" + name;
        } catch (...) {
            // Fall through to the wall-clock fallback below.
        }
    }
    std::error_code ec;
    const auto stamp = std::filesystem::last_write_time(entry.path(), ec);
    const auto ticks = ec ? 0LL
                          : static_cast<long long>(stamp.time_since_epoch().count());
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%020lld", ticks);
    return std::string(buffer) + "_" + name;
}

nlohmann::json default_state() {
    return {
        {"status", "idle"},
        {"start_time", nullptr},
        {"elapsed_time", 0.0},
        {"duration", 0.0},
        {"progress", 0.0},
        {"frame_m_count", 0},
        {"frame_t_count", 0},
        {"frames_dropped", 0},
        {"frames_queue_dropped", 0},
        {"data_dir", nullptr},
        {"sensors_dropped", 0},
        {"imu_count", 0},
        {"mag_count", 0},
        {"bmp_count", 0},
        {"gps_count", 0},
        {"board_count", 0},
        {"write_count", 0},
        {"errors", nlohmann::json::array()},
    };
}

}  // namespace

StateIpc::StateIpc(std::filesystem::path state_dir)
    : state_dir_(std::move(state_dir)),
      state_file_(state_dir_ / "collector_state.json"),
      pid_file_(state_dir_ / "collector_pid.txt"),
      history_file_(state_dir_ / "run_history.json"),
      config_file_(state_dir_ / "collector_settings.json"),
      commands_dir_(state_dir_ / "commands") {}

bool StateIpc::ensure_directories(std::string& error) const {
    std::error_code ec;
    std::filesystem::create_directories(state_dir_, ec);
    if (ec) {
        error = "cannot create state directory";
        return false;
    }
    std::filesystem::create_directories(commands_dir_, ec);
    if (ec) {
        error = "cannot create commands directory";
        return false;
    }
    std::filesystem::create_directories(commands_dir_ / "processed", ec);
    if (ec) {
        error = "cannot create processed commands directory";
        return false;
    }
    for (const auto& path : {state_file_, pid_file_, config_file_, history_file_}) {
        if (!std::filesystem::exists(path, ec)) {
            const int fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0644);
            if (fd < 0) {
                error = "cannot create state file " + path.string();
                return false;
            }
            ::close(fd);
        }
    }
    return true;
}

bool StateIpc::write_json_atomic(const std::filesystem::path& path,
                                 const nlohmann::json& value,
                                 bool fsync_file,
                                 std::string& error) const {
    FileLock lock(path);
    if (!lock.valid()) {
        error = "cannot acquire sidecar lock for " + path.string();
        return false;
    }
    return write_json_unlocked(path, value, fsync_file, error);
}

std::optional<nlohmann::json> StateIpc::read_json(
    const std::filesystem::path& path) const {
    if (!std::filesystem::exists(path)) {
        return std::nullopt;
    }
    FileLock lock(path);
    return read_json_unlocked(path);
}

bool StateIpc::save_state(const nlohmann::json& state,
                          std::string& error) const {
    nlohmann::json copy = state;
    const auto now = std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    copy["last_update"] = now;
    return write_json_atomic(state_file_, copy, false, error);
}

nlohmann::json StateIpc::load_state() const {
    const auto value = read_json(state_file_);
    if (!value.has_value() || !value->is_object()) {
        return default_state();
    }
    return *value;
}

bool StateIpc::save_pid(long pid, std::string& error) const {
    return write_json_atomic(pid_file_, nlohmann::json{{"pid", pid}},
                             true, error);
}

std::optional<long> StateIpc::load_pid() const {
    const auto value = read_json(pid_file_);
    if (!value.has_value() || !value->is_object() ||
        !value->contains("pid") || !value->at("pid").is_number_integer()) {
        return std::nullopt;
    }
    return value->at("pid").get<long>();
}

void StateIpc::clear_pid() const {
    std::error_code ec;
    std::filesystem::remove(pid_file_, ec);
}

bool StateIpc::append_history(const nlohmann::json& entry,
                              std::string& error) const {
    FileLock lock(history_file_);
    if (!lock.valid()) {
        error = "cannot lock run history";
        return false;
    }
    const auto current = read_json_unlocked(history_file_);
    nlohmann::json history = nlohmann::json::array();
    if (current.has_value() && current->is_array()) {
        history = *current;
    }
    history.push_back(entry);
    if (history.size() > 50U) {
        nlohmann::json kept = nlohmann::json::array();
        const std::size_t begin = history.size() - 50U;
        for (std::size_t index = begin; index < history.size(); ++index) {
            kept.push_back(history.at(index));
        }
        history = std::move(kept);
    }
    return write_json_unlocked(history_file_, history, true, error);
}

nlohmann::json StateIpc::load_history() const {
    const auto value = read_json(history_file_);
    if (!value.has_value() || !value->is_array()) {
        return nlohmann::json::array();
    }
    return *value;
}

std::vector<nlohmann::json> StateIpc::poll_commands() const {
    std::vector<nlohmann::json> commands;
    std::error_code ec;
    if (!std::filesystem::is_directory(commands_dir_, ec)) {
        return commands;
    }
    std::filesystem::create_directories(commands_dir_ / "processed", ec);
    struct Entry {
        std::string key;
        std::filesystem::path path;
    };
    std::vector<Entry> entries;
    for (const auto& item : std::filesystem::directory_iterator(commands_dir_, ec)) {
        if (ec) {
            break;
        }
        if (!item.is_regular_file()) {
            continue;
        }
        const std::string name = item.path().filename().string();
        if (name.rfind("cmd_", 0U) == 0U &&
            name.size() >= 5U &&
            name.substr(name.size() - 5U) == ".json") {
            entries.push_back({command_sort_key(name, item), item.path()});
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key; });
    const auto processed = commands_dir_ / "processed";
    for (const auto& entry : entries) {
        FileLock lock(entry.path);
        const auto value = read_json_unlocked(entry.path);
        if (value.has_value()) {
            commands.push_back(*value);
        }
        const auto archived = processed / entry.path.filename();
        std::error_code arch_ec;
        std::filesystem::remove(archived, arch_ec);
        std::filesystem::rename(entry.path, archived, arch_ec);
        if (arch_ec) {
            std::filesystem::remove(entry.path, arch_ec);
        }
    }
    // Bound archived command files to the newest 200 entries.
    std::vector<std::pair<std::filesystem::file_time_type,
                          std::filesystem::path>> archived_entries;
    for (const auto& item : std::filesystem::directory_iterator(processed, ec)) {
        if (ec) {
            break;
        }
        if (item.is_regular_file()) {
            const auto name = item.path().filename().string();
            if (name.rfind("cmd_", 0U) == 0U) {
                archived_entries.emplace_back(item.last_write_time(ec),
                                              item.path());
            }
        }
    }
    std::sort(archived_entries.begin(), archived_entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    if (archived_entries.size() > 200U) {
        const std::size_t remove_count = archived_entries.size() - 200U;
        for (std::size_t index = 0U; index < remove_count; ++index) {
            std::filesystem::remove(archived_entries[index].second, ec);
        }
    }
    return commands;
}

}  // namespace edgesyncdaq
