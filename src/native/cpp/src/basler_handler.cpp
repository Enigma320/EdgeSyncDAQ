/** @file basler_handler.cpp
 *  @brief Basler Pylon capture wrapper, clock offset estimator, and HIL frames.
 */
#include "edgesyncdaq/basler_handler.hpp"

#include <algorithm>
#include <cstring>

#include "edgesyncdaq/common.hpp"

#if HAVE_PYLON
#include <pylon/PylonIncludes.h>
#endif

namespace edgesyncdaq {

ClockOffsetEstimator::ClockOffsetEstimator(
    std::size_t window,
    std::int64_t outlier_threshold_ns)
    : window_(window == 0U ? 1U : std::min<std::size_t>(window, 64U)),
      threshold_ns_(outlier_threshold_ns) {}

std::optional<std::int64_t> ClockOffsetEstimator::offset_ns() const {
    if (count_ == 0U) {
        return std::nullopt;
    }
    std::array<std::int64_t, 64> ordered{};
    for (std::size_t index = 0U; index < count_; ++index) {
        ordered[index] = samples_[index];
    }
    std::sort(ordered.begin(),
              ordered.begin() + static_cast<std::ptrdiff_t>(count_));
    if ((count_ % 2U) == 1U) {
        return ordered[count_ / 2U];
    }
    const std::int64_t low = ordered[count_ / 2U - 1U];
    const std::int64_t high = ordered[count_ / 2U];
    return low + (high - low) / 2;
}

void ClockOffsetEstimator::add_sample(std::int64_t delta_ns,
                                      std::int64_t delivery_ns) {
    const std::int64_t sample = delta_ns - delivery_ns;
    if (count_ > 0U) {
        const auto current = offset_ns();
        if (current.has_value() &&
            std::abs(sample - *current) > threshold_ns_) {
            return;
        }
    }
    samples_[next_] = sample;
    next_ = (next_ + 1U) % window_;
    if (count_ < window_) {
        ++count_;
    }
}

void ClockOffsetEstimator::reset() {
    count_ = 0U;
    next_ = 0U;
}

struct BaslerHandler::Impl {
#if HAVE_PYLON
    Pylon::PylonAutoInitTerm auto_init;
    Pylon::CInstantCamera camera;
    bool opened = false;
#else
    bool opened = false;
#endif
    ClockOffsetEstimator estimator;
};

BaslerHandler::BaslerHandler() : impl_(new Impl()) {}

BaslerHandler::~BaslerHandler() {
    close();
    delete impl_;
    impl_ = nullptr;
}

bool BaslerHandler::open(std::string& error) {
    if (impl_ == nullptr) {
        error = "Basler handler is not initialized";
        return false;
    }
#if HAVE_PYLON
    try {
        impl_->camera.Attach(
            Pylon::CTlFactory::GetInstance().CreateFirstDevice());
        impl_->camera.Open();
        Pylon::GenApi::INodeMap& nodes = impl_->camera.GetNodeMap();
        Pylon::CIntegerParameter width(nodes, "Width");
        Pylon::CIntegerParameter height(nodes, "Height");
        Pylon::CEnumParameter pixel_format(nodes, "PixelFormat");
        if (width.IsWritable()) {
            width.TrySetValue(1920);
        }
        if (height.IsWritable()) {
            height.TrySetValue(1200);
        }
        if (pixel_format.IsWritable()) {
            pixel_format.TrySetValue("Mono8");
        }
        impl_->camera.StartGrabbing(Pylon::GrabStrategy_LatestImageOnly);
        impl_->opened = true;
        return true;
    } catch (const Pylon::GenericException& exc) {
        error = std::string("Pylon open failed: ") + exc.what();
        return false;
    }
#else
    error = "Basler Pylon SDK was not found at build time; using HIL only";
    return false;
#endif
}

void BaslerHandler::close() {
    if (impl_ == nullptr) {
        return;
    }
#if HAVE_PYLON
    if (impl_->opened) {
        try {
            impl_->camera.StopGrabbing();
            impl_->camera.Close();
        } catch (const Pylon::GenericException&) {
            // Closing must never throw during shutdown.
        }
        impl_->opened = false;
    }
#endif
}

bool BaslerHandler::grab(FramePacket& out,
                         SlabPool& pool,
                         std::string& error) {
    if (impl_ == nullptr) {
        error = "Basler handler is not initialized";
        return false;
    }
#if HAVE_PYLON
    if (!impl_->opened) {
        error = "Basler camera is not open";
        return false;
    }
    try {
        Pylon::CGrabResultPtr result;
        impl_->camera.GrabOne(1000, result);
        if (!result.IsValid() || !result->GrabSucceeded()) {
            error = "Pylon grab failed";
            return false;
        }
        const int width = static_cast<int>(result->GetWidth());
        const int height = static_cast<int>(result->GetHeight());
        const std::size_t bytes =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        auto slot = pool.acquire();
        if (!slot) {
            error = "raw slab pool exhausted";
            return false;
        }
        if (bytes > slot.size()) {
            error = "Basler payload exceeds slab slot";
            return false;
        }
        std::memcpy(slot.data(), result->GetBuffer(), bytes);
        const std::int64_t now = realtime_now_ns();
        out.cam_id = 0;
        out.sequence = 0U;
        out.ts_ns = now;
        out.delta_ns = impl_->estimator.offset_ns().value_or(0LL);
        out.delivery_ns = 0;
        out.width = width;
        out.height = height;
        out.mono16 = false;
        out.bgr = false;
        out.mjpeg = false;
        out.is_outlier = false;
        out.payload_size = bytes;
        out.data = slot.data();
        out.owner = &pool;
        out.slot = slot.detach();
        return true;
    } catch (const Pylon::GenericException& exc) {
        error = std::string("Pylon grab failed: ") + exc.what();
        return false;
    }
#else
    (void)out;
    (void)pool;
    error = "Basler Pylon SDK was not found at build time";
    return false;
#endif
}

bool BaslerHandler::make_hil_frame(std::uint64_t sequence,
                                   int width,
                                   int height,
                                   std::uint64_t seed,
                                   std::int64_t ts_ns,
                                   FramePacket& out,
                                   SlabPool& pool) {
    if (width <= 0 || height <= 0) {
        return false;
    }
    const std::size_t bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    auto slot = pool.acquire();
    if (!slot || bytes > slot.size()) {
        return false;
    }
    std::uint8_t* data = slot.data();
    for (int row = 0; row < height; ++row) {
        for (int column = 0; column < width; ++column) {
            const std::uint32_t value =
                (static_cast<std::uint32_t>(column) * 17U +
                 static_cast<std::uint32_t>(row) * 29U +
                 static_cast<std::uint32_t>(seed) +
                 static_cast<std::uint32_t>(sequence) * 7U) % 256U;
            data[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(column)] =
                static_cast<std::uint8_t>(value);
        }
    }
    DeterministicRng rng(seed * 131U + sequence * 977U + 1U);
    out = FramePacket{};
    out.cam_id = 0;
    out.sequence = sequence;
    out.ts_ns = ts_ns;
    out.delta_ns = 2000000LL + rng.jitter(25000LL);
    out.delivery_ns = 500000LL + static_cast<std::int64_t>(rng.next_u32() % 50000U);
    out.width = width;
    out.height = height;
    out.mono16 = false;
    out.bgr = false;
    out.mjpeg = false;
    out.is_outlier = (sequence % 997U) == 996U;
    out.payload_size = bytes;
    out.data = data;
    out.owner = &pool;
    out.slot = slot.detach();
    return true;
}

}  // namespace edgesyncdaq
