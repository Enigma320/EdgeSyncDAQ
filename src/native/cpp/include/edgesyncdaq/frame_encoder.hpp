/** @file frame_encoder.hpp
 *  @brief libjpeg-turbo and libpng encoding with zero-copy MJPG pass-through.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <turbojpeg.h>

#include "edgesyncdaq/frame.hpp"

namespace edgesyncdaq {

/** @brief Encode camera frames into slabs without heap allocation per frame. */
class FrameEncoder {
public:
    /** @brief Initialize the libjpeg-turbo compressor handle. */
    explicit FrameEncoder(int quality = 70);
    ~FrameEncoder();
    FrameEncoder(const FrameEncoder&) = delete;
    FrameEncoder& operator=(const FrameEncoder&) = delete;

    /** @brief Encode or pass through one frame into the output pool.
     *  @param input Raw or MJPG frame.
     *  @param output_pool Pool that owns the encoded bytes.
     *  @param out Receives the encoded frame packet.
     *  @param error Human-readable failure reason.
     *  @return True on success.
     */
    bool encode(const FramePacket& input,
                SlabPool& output_pool,
                FramePacket& out,
                std::string& error);

    /** @brief True when the libjpeg-turbo handle is valid. */
    bool valid() const { return handle_ != nullptr; }

private:
    bool encode_jpeg(const FramePacket& input,
                     SlabPool& pool,
                     FramePacket& out,
                     std::string& error);
    bool encode_png16(const FramePacket& input,
                      SlabPool& pool,
                      FramePacket& out,
                      std::string& error);
    bool copy_pass_through(const FramePacket& input,
                           SlabPool& pool,
                           FramePacket& out,
                           std::string& error);

    tjhandle handle_ = nullptr;
    int quality_ = 70;
    std::vector<std::uint8_t> png_row_;
};

}  // namespace edgesyncdaq
