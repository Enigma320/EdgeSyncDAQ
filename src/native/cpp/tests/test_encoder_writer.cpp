/** @file test_encoder_writer.cpp
 *  @brief Tests for JPEG/PNG encoding, pass-through, and session writer.
 */
#include <turbojpeg.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "edgesyncdaq/data_writer.hpp"
#include "edgesyncdaq/frame_encoder.hpp"
#include "edgesyncdaq/slab_pool.hpp"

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
                      ("edgesyncdaq_enc_" + name + "_" +
                       std::to_string(static_cast<long>(::getpid())));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

#ifndef EDGESYNCDAQ_SUMMARY_SCHEMA_PATH
#define EDGESYNCDAQ_SUMMARY_SCHEMA_PATH "../summary_schema.json"
#endif

std::vector<std::string> sorted_keys(const nlohmann::json& object) {
    std::vector<std::string> keys;
    for (auto it = object.begin(); it != object.end(); ++it) {
        keys.push_back(it.key());
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

void check_summary_schema(const nlohmann::json& summary) {
    const auto schema_path = std::filesystem::path(EDGESYNCDAQ_SUMMARY_SCHEMA_PATH);
    const auto schema = nlohmann::json::parse(read_file(schema_path), nullptr, false);
    CHECK(!schema.is_discarded() && schema.is_object());
    CHECK(summary.at("schema_version") == schema.at("schema_version"));
    auto expected_top = schema.at("top_level").get<std::vector<std::string>>();
    std::sort(expected_top.begin(), expected_top.end());
    CHECK(sorted_keys(summary) == expected_top);
    const auto& sections = schema.at("sections");
    for (auto it = sections.begin(); it != sections.end(); ++it) {
        const std::string section_path = it.key();
        const auto& expected_value = it.value();
        const nlohmann::json* node = &summary;
        std::size_t start = 0U;
        while (node != nullptr && start <= section_path.size()) {
            const std::size_t dot = section_path.find('.', start);
            const std::string part = section_path.substr(
                start, dot == std::string::npos ? std::string::npos : dot - start);
            if (!node->is_object() || !node->contains(part)) {
                node = nullptr;
                break;
            }
            node = &node->at(part);
            if (dot == std::string::npos) {
                break;
            }
            start = dot + 1U;
        }
        CHECK(node != nullptr && node->is_object());
        if (node != nullptr && node->is_object()) {
            auto expected = expected_value.get<std::vector<std::string>>();
            std::sort(expected.begin(), expected.end());
            const auto actual = sorted_keys(*node);
            if (actual != expected) {
                std::fprintf(stderr, "summary schema mismatch in %s\n",
                             section_path.c_str());
            }
            CHECK(actual == expected);
        }
    }
}

edgesyncdaq::FramePacket make_raw(edgesyncdaq::SlabPool& pool,
                                  int cam_id,
                                  int width,
                                  int height,
                                  bool mono16) {
    const std::size_t bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
        (mono16 ? 2U : 1U);
    auto handle = pool.acquire();
    edgesyncdaq::FramePacket packet;
    if (!handle || bytes > handle.size()) {
        return packet;
    }
    for (std::size_t index = 0U; index < bytes; ++index) {
        handle.data()[index] = static_cast<std::uint8_t>((index * 37U) % 256U);
    }
    packet.cam_id = cam_id;
    packet.width = width;
    packet.height = height;
    packet.mono16 = mono16;
    packet.ts_ns = 1700000000000000000LL;
    packet.delta_ns = 2000000LL;
    packet.delivery_ns = 500000LL;
    packet.payload_size = bytes;
    packet.data = handle.data();
    packet.owner = &pool;
    packet.slot = handle.detach();
    return packet;
}

void test_encoder() {
    edgesyncdaq::SlabPool raw_pool(64U * 1024U, 4U);
    edgesyncdaq::SlabPool encoded_pool(64U * 1024U, 4U);
    edgesyncdaq::FrameEncoder encoder(75);
    CHECK(encoder.valid());

    auto raw = make_raw(raw_pool, 0, 32, 24, false);
    edgesyncdaq::FramePacket encoded;
    std::string error;
    CHECK(encoder.encode(raw, encoded_pool, encoded, error));
    CHECK(encoded.valid());
    CHECK(encoded.payload_size > 2U);
    CHECK(encoded.data[0] == 0xFFU && encoded.data[1] == 0xD8U);
    tjhandle decompressor = tjInitDecompress();
    int width = 0;
    int height = 0;
    int subsampling = 0;
    int colorspace = 0;
    CHECK(tjDecompressHeader3(decompressor,
                              encoded.data,
                              static_cast<unsigned long>(encoded.payload_size),
                              &width, &height, &subsampling, &colorspace) == 0);
    CHECK(width == 32 && height == 24);
    tjDestroy(decompressor);
    encoded.release();
    raw.release();

    auto thermal = make_raw(raw_pool, 1, 16, 8, true);
    edgesyncdaq::FramePacket png;
    CHECK(encoder.encode(thermal, encoded_pool, png, error));
    CHECK(png.valid());
    CHECK(png.payload_size > 33U);
    const std::uint8_t signature[8] = {
        0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU, 0x1AU, 0x0AU};
    CHECK(std::memcmp(png.data, signature, 8U) == 0);
    CHECK(png.data[24] == 16U);  // IHDR bit depth
    CHECK(png.data[25] == 0U);   // grayscale colour type
    CHECK(png.data[16] == 0U && png.data[17] == 0U && png.data[18] == 0U &&
          png.data[19] == 16U);
    CHECK(png.data[20] == 0U && png.data[21] == 0U && png.data[22] == 0U &&
          png.data[23] == 8U);
    png.release();
    thermal.release();

    auto mjpeg_raw = make_raw(raw_pool, 1, 4, 4, false);
    mjpeg_raw.mjpeg = true;
    mjpeg_raw.payload_size = 7U;
    const std::uint8_t marker[7] = {0xFFU, 0xD8U, 1U, 2U, 3U, 4U, 0xFFU};
    std::memcpy(mjpeg_raw.data, marker, sizeof(marker));
    edgesyncdaq::FramePacket pass;
    CHECK(encoder.encode(mjpeg_raw, encoded_pool, pass, error));
    CHECK(pass.mjpeg);
    CHECK(pass.payload_size == 7U);
    CHECK(std::memcmp(pass.data, marker, sizeof(marker)) == 0);
    pass.release();
    mjpeg_raw.release();
}

void test_writer_directory() {
    const auto dir = temp_dir("directory");
    nlohmann::json config = {{"frame_storage", "directory"}, {"hil_seed", 12345}};
    nlohmann::json scheduling = {{"preset", "hybrid_recommended"}};
    edgesyncdaq::DataWriter writer(dir, "directory");
    std::string error;
    CHECK(writer.open(error));
    CHECK(writer.write_imu({1000000000LL, 0.1, 0.2, 1.0, 0.0, 0.0, 0.0, 0.001}));
    CHECK(writer.write_mag({1000000000LL, 20.0, -10.0, 42.0, 0.0001}));
    CHECK(writer.write_bmp({1000000000LL, 24.5, 1013.25, 0.0005}));
    CHECK(writer.write_gps({1000000000LL, 35.0, 51.0, 120.0, 'M', 10, 1, 0.9,
                            1000000000LL, 1700000700000000000LL, 15000000, 2500,
                            4000, 1.1, 0.01, -0.02, 0.0}));
    edgesyncdaq::BoardRow board;
    board.ts_ns = 1000000000LL;
    board.temp_c = 45.0;
    board.cpu_util = 32.0;
    board.core0 = 8.5;
    board.core1 = 9.0;
    board.core2 = 7.5;
    board.core3 = 8.0;
    board.cpu_freq_mhz = 1500.0;
    board.iowait = 0.1;
    board.dirty_kb = 1U;
    board.writeback_kb = 2U;
    CHECK(writer.write_board(board));

    edgesyncdaq::SlabPool pool(64U * 1024U, 4U);
    auto frame_late = make_raw(pool, 0, 16, 16, false);
    frame_late.ts_ns = 2000000000LL;
    CHECK(writer.write_frame(frame_late, error));
    auto frame_early = make_raw(pool, 0, 16, 16, false);
    frame_early.ts_ns = 1000000000LL;
    CHECK(writer.write_frame(frame_early, error));
    auto thermal = make_raw(pool, 1, 16, 8, true);
    thermal.ts_ns = 1500000000LL;
    CHECK(writer.write_frame(thermal, error));
    CHECK(writer.close(config, scheduling, 1.0, 500000000LL, 3000000000LL,
                       12345, 50000, 5.0, 0.0, error));

    CHECK(read_file(dir / "imu.csv").rfind("ts_ns,ax,ay,az,gx,gy,gz,latency_s\n", 0) == 0);
    CHECK(read_file(dir / "mag.csv").rfind("ts_ns,mx_uT,my_uT,mz_uT,latency_s\n", 0) == 0);
    CHECK(read_file(dir / "bmp.csv").rfind("ts_ns,temp,pressure,latency_s\n", 0) == 0);
    CHECK(read_file(dir / "gps.csv").rfind(
        "ts_ns,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,"
        "horizontal_dil,rx_ts_ns,utc_ns,t_acc_ns,h_acc_mm,v_acc_mm,pdop,"
        "vel_n_mps,vel_e_mps,vel_d_mps\n", 0) == 0);
    CHECK(read_file(dir / "board.csv").rfind(
        "ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,iowait,"
        "dirty_kb,writeback_kb\n", 0) == 0);
    const std::string camera = read_file(dir / "camera.csv");
    CHECK(camera.rfind("cam_id,ts_ns,delta,is_outlier,delivery_ns\n", 0) == 0);
    const std::size_t early_pos = camera.find("0,1000000000,");
    const std::size_t late_pos = camera.find("0,2000000000,");
    CHECK(early_pos != std::string::npos && late_pos != std::string::npos &&
          early_pos < late_pos);
    CHECK(std::filesystem::exists(dir / "frame_m" / "1000000000.jpg"));
    CHECK(std::filesystem::exists(dir / "frame_m" / "2000000000.jpg"));
    CHECK(std::filesystem::exists(dir / "frame_t" / "1500000000.png"));
    const auto summary = nlohmann::json::parse(read_file(dir / "record_summary.json"));
    check_summary_schema(summary);
    CHECK(summary.at("schema_version") == "edgesyncdaq.session.v2");
    CHECK(summary.at("sensors").at("imu_count") == 1);
    CHECK(summary.at("frames").at("basler_written") == 2);
    CHECK(summary.at("frames").at("thermal_written") == 1);
    CHECK(summary.at("frames").at("reconciliation").at("ok") == true);
    CHECK(summary.at("dry_run").at("simulated") == false);
    CHECK(summary.at("manifest").at("hardware").at("simulated") == false);
    CHECK(summary.at("hil_simulation").at("deterministic") == false);
    CHECK(summary.at("manifest").at("schema_version") == "edgesyncdaq.session.v2");
    std::filesystem::remove_all(dir);
}

void test_writer_blob() {
    const auto dir = temp_dir("blob");
    nlohmann::json config = {{"frame_storage", "blob"}, {"hil_seed", 1}};
    nlohmann::json scheduling = {{"preset", "unpinned"}};
    edgesyncdaq::DataWriter writer(dir, "blob");
    std::string error;
    CHECK(writer.open(error));
    writer.set_sensor_drops(3U);
    writer.set_queue_drops(2U);
    writer.set_frame_drops(1U, 2U);
    edgesyncdaq::SlabPool pool(64U * 1024U, 4U);
    auto frame = make_raw(pool, 0, 16, 16, false);
    frame.ts_ns = 1000000000LL;
    CHECK(writer.write_frame(frame, error));
    auto thermal = make_raw(pool, 1, 16, 8, true);
    thermal.ts_ns = 1500000000LL;
    CHECK(writer.write_frame(thermal, error));
    CHECK(writer.close(config, scheduling, 1.0, 500000000LL, 3000000000LL,
                       1, 50000, 5.0, 0.0, error));
    const std::string camera = read_file(dir / "camera.csv");
    CHECK(camera.rfind(
        "cam_id,ts_ns,delta,is_outlier,delivery_ns,byte_offset,byte_length\n", 0) == 0);
    CHECK(camera.find("0,1000000000,") != std::string::npos);
    const auto summary = nlohmann::json::parse(read_file(dir / "record_summary.json"));
    CHECK(summary.at("frames").at("queue_dropped") == 2);
    CHECK(summary.at("frames").at("dropped") == 3);
    CHECK(summary.at("frames").at("reconciliation").at("unaccounted") == 0);
    CHECK(summary.at("frames").at("reconciliation").at("ok") == true);
    CHECK(summary.at("data_quality").at("frames_dropped") == 3);
    CHECK(summary.at("data_quality").at("frames_queue_dropped") == 2);
    CHECK(summary.at("data_quality").at("sensors_dropped") == 3);
    CHECK(summary.at("hil_simulation").at("sensors_dropped") == 3);
    CHECK(std::filesystem::file_size(dir / "basler_frames.bin") == 16U * 16U);
    CHECK(std::filesystem::file_size(dir / "lwir_frames.bin") == 16U * 8U * 2U);
    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    test_encoder();
    test_writer_directory();
    test_writer_blob();
    if (failures != 0) {
        std::fprintf(stderr, "%d encoder/writer checks failed\n", failures);
        return 1;
    }
    std::printf("encoder/writer: all checks passed\n");
    return 0;
}
