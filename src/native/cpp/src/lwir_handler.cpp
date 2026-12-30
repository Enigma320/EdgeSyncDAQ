/** @file lwir_handler.cpp
 *  @brief DatumVision Ivaster V4L2 MMAP capture and HIL frames.
 */
#include "edgesyncdaq/lwir_handler.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <utility>

#include "edgesyncdaq/common.hpp"

namespace edgesyncdaq {
namespace {

int xioctl(int fd, unsigned long request, void* argument) {
    int rc = 0;
    do {
        rc = ::ioctl(fd, request, argument);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

}  // namespace

LwirHandler::LwirHandler(std::string device) : device_(std::move(device)) {}

LwirHandler::~LwirHandler() { close(); }

bool LwirHandler::open(std::string& error) {
    close();
    fd_ = ::open(device_.c_str(), O_RDWR | O_NONBLOCK);
    if (fd_ < 0) {
        error = "cannot open LWIR device " + device_ + ": " +
                std::strerror(errno);
        return false;
    }
    v4l2_format format{};
    format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    format.fmt.pix.width = 640U;
    format.fmt.pix.height = 480U;
    format.fmt.pix.pixelformat = V4L2_PIX_FMT_Y16;
    format.fmt.pix.field = V4L2_FIELD_ANY;
    if (xioctl(fd_, VIDIOC_S_FMT, &format) < 0) {
        format.fmt.pix.pixelformat = V4L2_PIX_FMT_GREY;
        if (xioctl(fd_, VIDIOC_S_FMT, &format) < 0) {
            error = "VIDIOC_S_FMT failed: " + std::string(std::strerror(errno));
            close();
            return false;
        }
    }
    width_ = static_cast<int>(format.fmt.pix.width);
    height_ = static_cast<int>(format.fmt.pix.height);
    pixelformat_ = format.fmt.pix.pixelformat;
    v4l2_requestbuffers request{};
    request.count = 4U;
    request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    request.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &request) < 0 || request.count == 0U) {
        error = "VIDIOC_REQBUFS failed: " + std::string(std::strerror(errno));
        close();
        return false;
    }
    buffers_.reserve(request.count);
    for (std::uint32_t index = 0U; index < request.count; ++index) {
        v4l2_buffer buffer{};
        buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buffer.memory = V4L2_MEMORY_MMAP;
        buffer.index = index;
        if (xioctl(fd_, VIDIOC_QUERYBUF, &buffer) < 0) {
            error = "VIDIOC_QUERYBUF failed";
            close();
            return false;
        }
        void* mapped = ::mmap(nullptr, buffer.length, PROT_READ | PROT_WRITE,
                              MAP_SHARED, fd_,
                              static_cast<off_t>(buffer.m.offset));
        if (mapped == MAP_FAILED) {
            error = "mmap failed for V4L2 buffer";
            close();
            return false;
        }
        buffers_.push_back(Buffer{mapped, buffer.length});
        if (xioctl(fd_, VIDIOC_QBUF, &buffer) < 0) {
            error = "VIDIOC_QBUF failed";
            close();
            return false;
        }
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) < 0) {
        error = "VIDIOC_STREAMON failed: " + std::string(std::strerror(errno));
        close();
        return false;
    }
    streaming_ = true;
    return true;
}

void LwirHandler::close() {
    if (fd_ >= 0) {
        if (streaming_) {
            v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            xioctl(fd_, VIDIOC_STREAMOFF, &type);
            streaming_ = false;
        }
        for (const auto& buffer : buffers_) {
            if (buffer.start != nullptr) {
                ::munmap(buffer.start, buffer.length);
            }
        }
        buffers_.clear();
        ::close(fd_);
        fd_ = -1;
    }
    width_ = 0;
    height_ = 0;
    pixelformat_ = 0U;
}

bool LwirHandler::grab(FramePacket& out,
                       SlabPool& pool,
                       std::string& error) {
    if (fd_ < 0 || !streaming_) {
        error = "LWIR device is not streaming";
        return false;
    }
    pollfd pfd{};
    pfd.fd = fd_;
    pfd.events = POLLIN;
    const int ready = ::poll(&pfd, 1, 1000);
    if (ready <= 0) {
        error = "LWIR poll timeout";
        return false;
    }
    v4l2_buffer buffer{};
    buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buffer.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_DQBUF, &buffer) < 0) {
        error = "VIDIOC_DQBUF failed";
        return false;
    }
    if (buffer.index >= buffers_.size()) {
        error = "V4L2 returned an invalid buffer index";
        return false;
    }
    const std::size_t raw_length = buffer.bytesused;
    auto slot = pool.acquire();
    if (!slot) {
        xioctl(fd_, VIDIOC_QBUF, &buffer);
        error = "raw slab pool exhausted";
        return false;
    }
    const bool is_mjpeg = pixelformat_ == V4L2_PIX_FMT_MJPEG ||
                          pixelformat_ == V4L2_PIX_FMT_JPEG;
    const bool is_y16 = pixelformat_ == V4L2_PIX_FMT_Y16 ||
                        pixelformat_ == V4L2_PIX_FMT_Y16_BE;
    std::size_t copy_length = raw_length;
    if (!is_mjpeg) {
        const std::size_t wanted =
            static_cast<std::size_t>(width_) *
            static_cast<std::size_t>(height_) * (is_y16 ? 2U : 1U);
        if (copy_length > wanted) {
            copy_length = wanted;
        }
    }
    if (copy_length > slot.size()) {
        xioctl(fd_, VIDIOC_QBUF, &buffer);
        error = "LWIR payload exceeds slab slot";
        return false;
    }
    std::memcpy(slot.data(), buffers_[buffer.index].start, copy_length);
    xioctl(fd_, VIDIOC_QBUF, &buffer);

    const std::int64_t now = realtime_now_ns();
    out = FramePacket{};
    out.cam_id = 1;
    out.ts_ns = now;
    out.width = width_;
    out.height = height_;
    out.mono16 = is_y16;
    out.bgr = false;
    out.mjpeg = is_mjpeg;
    out.payload_size = copy_length;
    out.data = slot.data();
    out.owner = &pool;
    out.slot = slot.detach();
    return true;
}

bool LwirHandler::make_hil_frame(std::uint64_t sequence,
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
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 2U;
    auto slot = pool.acquire();
    if (!slot || bytes > slot.size()) {
        return false;
    }
    std::uint8_t* data = slot.data();
    for (int row = 0; row < height; ++row) {
        for (int column = 0; column < width; ++column) {
            const std::uint16_t value = static_cast<std::uint16_t>(
                2000U + ((static_cast<std::uint32_t>(column) * 13U +
                          static_cast<std::uint32_t>(row) * 7U +
                          static_cast<std::uint32_t>(seed) +
                          static_cast<std::uint32_t>(sequence)) % 1000U));
            const std::size_t index =
                (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(column)) * 2U;
            data[index] = static_cast<std::uint8_t>(value & 0xFFU);
            data[index + 1U] = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
        }
    }
    DeterministicRng rng(seed * 193U + sequence * 619U + 2U);
    out = FramePacket{};
    out.cam_id = 1;
    out.sequence = sequence;
    out.ts_ns = ts_ns;
    out.delta_ns = 2000000LL + rng.jitter(25000LL);
    out.delivery_ns = 500000LL + static_cast<std::int64_t>(rng.next_u32() % 50000U);
    out.width = width;
    out.height = height;
    out.mono16 = true;
    out.bgr = false;
    out.mjpeg = false;
    out.is_outlier = false;
    out.payload_size = bytes;
    out.data = data;
    out.owner = &pool;
    out.slot = slot.detach();
    return true;
}

}  // namespace edgesyncdaq
