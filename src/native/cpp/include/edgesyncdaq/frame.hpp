/** @file frame.hpp
 *  @brief Frame packet shared by grabbers, the encoder, and the writer.
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "edgesyncdaq/slab_pool.hpp"

namespace edgesyncdaq {

/** @brief Pool-backed camera frame with zero hot-path allocation. */
struct FramePacket {
    int cam_id = 0;  ///< 0 = Basler, 1 = LWIR.
    std::uint64_t sequence = 0U;  ///< Per-camera sequence number.
    std::int64_t ts_ns = 0;  ///< Camera timestamp on the epoch clock.
    std::int64_t delta_ns = 0;  ///< Estimated camera clock offset.
    std::int64_t delivery_ns = 0;  ///< Read-minus-published delivery offset.
    int width = 0;  ///< Frame width in pixels.
    int height = 0;  ///< Frame height in pixels.
    bool mono16 = false;  ///< 16-bit little-endian grayscale payload.
    bool bgr = false;  ///< 8-bit BGR payload.
    bool mjpeg = false;  ///< Already-compressed MJPG payload.
    bool is_outlier = false;  ///< Online sync estimator outlier marker.
    std::size_t payload_size = 0U;  ///< Valid bytes at data.
    std::uint8_t* data = nullptr;  ///< Payload pointer inside owner pool.
    SlabPool* owner = nullptr;  ///< Pool that owns the slot, or nullptr.
    std::size_t slot = 0U;  ///< Slot index in owner.

    /** @brief True when the packet points at a valid payload. */
    bool valid() const { return data != nullptr && payload_size > 0U; }

    /** @brief Return the owned slot to its pool and clear the packet. */
    void release() {
        if (owner != nullptr) {
            owner->release(slot);
        }
        data = nullptr;
        owner = nullptr;
        slot = 0U;
        payload_size = 0U;
    }
};

}  // namespace edgesyncdaq
