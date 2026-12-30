/** @file lwir_handler.hpp
 *  @brief DatumVision Ivaster V4L2 MMAP capture and HIL frames.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "edgesyncdaq/frame.hpp"

namespace edgesyncdaq {

/** @brief V4L2 MMAP thermal camera handler with deterministic HIL output. */
class LwirHandler {
public:
    /** @brief Construct for a V4L2 device node. */
    explicit LwirHandler(std::string device = "/dev/video0");
    ~LwirHandler();
    LwirHandler(const LwirHandler&) = delete;
    LwirHandler& operator=(const LwirHandler&) = delete;

    /** @brief Open V4L2, negotiate format, and map MMAP buffers. */
    bool open(std::string& error);
    /** @brief Stop streaming, unmap buffers, and close the device. */
    void close();
    /** @brief Dequeue one frame and copy it into a slab slot. */
    bool grab(FramePacket& out, SlabPool& pool, std::string& error);
    /** @brief Generate one deterministic 16-bit thermal HIL frame. */
    static bool make_hil_frame(std::uint64_t sequence,
                               int width,
                               int height,
                               std::uint64_t seed,
                               std::int64_t ts_ns,
                               FramePacket& out,
                               SlabPool& pool);

private:
    struct Buffer {
        void* start = nullptr;
        std::size_t length = 0U;
    };
    std::string device_;
    int fd_ = -1;
    int width_ = 0;
    int height_ = 0;
    std::uint32_t pixelformat_ = 0U;
    bool streaming_ = false;
    std::vector<Buffer> buffers_;
};

}  // namespace edgesyncdaq
