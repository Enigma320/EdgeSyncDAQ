/** @file basler_handler.hpp
 *  @brief Basler Pylon capture wrapper, clock offset estimator, and HIL frames.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "edgesyncdaq/frame.hpp"

namespace edgesyncdaq {

/** @brief Sliding trimmed estimator for camera-to-host clock offset. */
class ClockOffsetEstimator {
public:
    /** @brief Construct with a window size and outlier threshold. */
    explicit ClockOffsetEstimator(std::size_t window = 32U,
                                  std::int64_t outlier_threshold_ns = 5000000LL);
    /** @brief Add one observed offset sample. */
    void add_sample(std::int64_t delta_ns, std::int64_t delivery_ns);
    /** @brief Reset all samples. */
    void reset();
    /** @brief True once at least one sample has been accepted. */
    bool ready() const { return count_ > 0U; }
    /** @brief Number of retained samples. */
    std::size_t size() const { return count_; }
    /** @brief Median offset in nanoseconds, or nullopt when empty. */
    std::optional<std::int64_t> offset_ns() const;

private:
    std::array<std::int64_t, 64> samples_{};
    std::size_t window_ = 32U;
    std::size_t count_ = 0U;
    std::size_t next_ = 0U;
    std::int64_t threshold_ns_ = 5000000LL;
};

/** @brief Basler acA1920-155um capture with Pylon guard and HIL fallback. */
class BaslerHandler {
public:
    BaslerHandler();
    ~BaslerHandler();
    BaslerHandler(const BaslerHandler&) = delete;
    BaslerHandler& operator=(const BaslerHandler&) = delete;

    /** @brief Open the first Pylon camera, or report that Pylon is absent. */
    bool open(std::string& error);
    /** @brief Stop grabbing and close Pylon handles. */
    void close();
    /** @brief Grab one Mono8 frame into a slab slot. */
    bool grab(FramePacket& out, SlabPool& pool, std::string& error);
    /** @brief Generate one deterministic Mono8 HIL frame. */
    static bool make_hil_frame(std::uint64_t sequence,
                               int width,
                               int height,
                               std::uint64_t seed,
                               std::int64_t ts_ns,
                               FramePacket& out,
                               SlabPool& pool);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace edgesyncdaq
