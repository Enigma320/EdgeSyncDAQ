/** @file frame_encoder.cpp
 *  @brief libjpeg-turbo and libpng encoding with zero-copy MJPG pass-through.
 */
#include "edgesyncdaq/frame_encoder.hpp"

#include <png.h>

#include <algorithm>
#include <csetjmp>
#include <cstdio>
#include <cstring>

namespace edgesyncdaq {
namespace {

struct PngWriteState {
    std::uint8_t* data = nullptr;
    std::size_t capacity = 0U;
    std::size_t used = 0U;
};

void png_write_callback(png_structp png_ptr,
                        png_bytep data,
                        png_size_t length) {
    auto* state = static_cast<PngWriteState*>(png_get_io_ptr(png_ptr));
    if (state == nullptr || state->used + length > state->capacity) {
        png_error(png_ptr, "PNG output buffer full");
        return;
    }
    std::memcpy(state->data + state->used, data, length);
    state->used += length;
}

void png_flush_callback(png_structp /*png_ptr*/) {}

}  // namespace

FrameEncoder::FrameEncoder(int quality) : quality_(quality) {
    if (quality_ < 0) {
        quality_ = 0;
    }
    if (quality_ > 100) {
        quality_ = 100;
    }
    handle_ = tjInitCompress();
}

FrameEncoder::~FrameEncoder() {
    if (handle_ != nullptr) {
        tjDestroy(handle_);
        handle_ = nullptr;
    }
}

bool FrameEncoder::copy_pass_through(const FramePacket& input,
                                     SlabPool& pool,
                                     FramePacket& out,
                                     std::string& error) {
    if (!input.valid()) {
        error = "empty frame packet";
        return false;
    }
    auto handle = pool.acquire();
    if (!handle) {
        error = "encoder slab pool exhausted";
        return false;
    }
    if (input.payload_size > handle.size()) {
        error = "MJPG frame exceeds slab slot";
        return false;
    }
    std::memcpy(handle.data(), input.data, input.payload_size);
    out = input;
    out.data = handle.data();
    out.owner = &pool;
    out.slot = handle.detach();
    out.payload_size = input.payload_size;
    out.mjpeg = true;
    out.mono16 = false;
    return true;
}

bool FrameEncoder::encode_jpeg(const FramePacket& input,
                               SlabPool& pool,
                               FramePacket& out,
                               std::string& error) {
    if (handle_ == nullptr) {
        error = "libjpeg-turbo compressor is unavailable";
        return false;
    }
    if (input.width <= 0 || input.height <= 0 || !input.valid()) {
        error = "invalid JPEG frame dimensions or payload";
        return false;
    }
    const int components = input.bgr ? 3 : 1;
    const std::size_t expected = static_cast<std::size_t>(input.width) *
                                 static_cast<std::size_t>(input.height) *
                                 static_cast<std::size_t>(components);
    if (input.payload_size < expected) {
        error = "JPEG input payload is shorter than width*height";
        return false;
    }
    auto handle = pool.acquire();
    if (!handle) {
        error = "encoder slab pool exhausted";
        return false;
    }
    unsigned char* jpeg_buffer = nullptr;
    unsigned long jpeg_size = 0UL;
    const int pixel_format = input.bgr ? TJPF_BGR : TJPF_GRAY;
    const int subsampling = input.bgr ? TJSAMP_420 : TJSAMP_GRAY;
    const int rc = tjCompress2(
        handle_, const_cast<unsigned char*>(input.data),
        input.width, input.width * components, input.height,
        pixel_format, &jpeg_buffer, &jpeg_size, subsampling,
        quality_, TJFLAG_FASTDCT);
    if (rc != 0 || jpeg_buffer == nullptr || jpeg_size == 0UL) {
        if (jpeg_buffer != nullptr) {
            tjFree(jpeg_buffer);
        }
        error = "libjpeg-turbo compression failed";
        return false;
    }
    if (jpeg_size > handle.size()) {
        tjFree(jpeg_buffer);
        error = "JPEG payload exceeds slab slot";
        return false;
    }
    std::memcpy(handle.data(), jpeg_buffer, jpeg_size);
    tjFree(jpeg_buffer);
    out = input;
    out.data = handle.data();
    out.owner = &pool;
    out.slot = handle.detach();
    out.payload_size = static_cast<std::size_t>(jpeg_size);
    out.mono16 = false;
    out.mjpeg = false;
    return true;
}

bool FrameEncoder::encode_png16(const FramePacket& input,
                                SlabPool& pool,
                                FramePacket& out,
                                std::string& error) {
    if (input.width <= 0 || input.height <= 0 || !input.valid()) {
        error = "invalid PNG frame dimensions or payload";
        return false;
    }
    const std::size_t expected = static_cast<std::size_t>(input.width) *
                                 static_cast<std::size_t>(input.height) * 2U;
    if (input.payload_size < expected) {
        error = "PNG input payload is shorter than width*height*2";
        return false;
    }
    auto handle = pool.acquire();
    if (!handle) {
        error = "encoder slab pool exhausted";
        return false;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(input.width) * 2U;
    if (png_row_.size() < row_bytes) {
        png_row_.resize(row_bytes);
    }
    PngWriteState state;
    state.data = handle.data();
    state.capacity = handle.size();

    png_structp png_ptr = png_create_write_struct(
        PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (png_ptr == nullptr) {
        error = "libpng write struct allocation failed";
        return false;
    }
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (info_ptr == nullptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        error = "libpng info struct allocation failed";
        return false;
    }
    if (setjmp(png_jmpbuf(png_ptr)) != 0) {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        error = state.used == state.capacity
                    ? "PNG payload exceeds slab slot"
                    : "libpng encoding failed";
        return false;
    }
    png_set_write_fn(png_ptr, &state, png_write_callback, png_flush_callback);
    png_set_compression_level(png_ptr, 1);
    png_set_IHDR(png_ptr, info_ptr,
                 static_cast<png_uint_32>(input.width),
                 static_cast<png_uint_32>(input.height),
                 16, PNG_COLOR_TYPE_GRAY, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png_ptr, info_ptr);
    for (int row = 0; row < input.height; ++row) {
        const std::uint8_t* src = input.data +
            static_cast<std::size_t>(row) * row_bytes;
        for (int column = 0; column < input.width; ++column) {
            const std::size_t index = static_cast<std::size_t>(column) * 2U;
            const std::uint16_t value = static_cast<std::uint16_t>(
                src[index] | (static_cast<std::uint16_t>(src[index + 1U]) << 8U));
            png_row_[index] = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
            png_row_[index + 1U] = static_cast<std::uint8_t>(value & 0xFFU);
        }
        png_write_row(png_ptr, png_row_.data());
    }
    png_write_end(png_ptr, nullptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    out = input;
    out.data = handle.data();
    out.owner = &pool;
    out.slot = handle.detach();
    out.payload_size = state.used;
    out.mono16 = true;
    out.mjpeg = false;
    return true;
}

bool FrameEncoder::encode(const FramePacket& input,
                          SlabPool& output_pool,
                          FramePacket& out,
                          std::string& error) {
    if (input.mjpeg) {
        return copy_pass_through(input, output_pool, out, error);
    }
    if (input.mono16) {
        return encode_png16(input, output_pool, out, error);
    }
    return encode_jpeg(input, output_pool, out, error);
}

}  // namespace edgesyncdaq
